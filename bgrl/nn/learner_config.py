"""LearnerConfig (RunConfig.learner) as a core.config section.

TORCH-FREE (like model_config / server_config) so the run driver and the
self-play stage can read the derived row quota without importing
torch. The Learner, run_epoch and learn.sampling read their knobs with
getattr(cfg, name, default), so `as_options()` -- a plain namespace of every
field, with JSON-only key types converted back (entropy_floor phase indices,
phase_cap / phase_weight ints) -- is what the train stage passes them.

Defaults equal nn.learner.LearnerOptions, nn.epoch.EpochOptions,
learn.sampling.SamplingConfig and learn.targets.TargetConfig (kept in step
by tests/unit/nn/test_learner_config.py). All fields are FREE, including
the run-level window_shards / cross_segment, which change what the learner
reads (applied at the next stage).
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

from bgrl.core.config import Schedule, config_section, knob, to_dict
from bgrl.core.errors import ConfigError
from bgrl.learn.strata import BalanceSpec

DEFAULT_REFS = ({"kind": "ema", "name": "magnet", "alpha": 0.05,
                 "lag": {"unit": "steps", "value": 2000}},)


def _int_keys(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        out[int(k) if isinstance(k, str) and k.lstrip("-").isdigit() else k] = v
    return out


@config_section
class LearnerConfig:
    """Learner, epoch, sampling and target knobs."""
    # -- epoch / run level
    batch_size: int = knob(256, unit="rows", doc="rows per optimiser step")
    steps_per_epoch: int = knob(2000, unit="steps", doc="optimiser steps per epoch")
    epochs_per_cycle: int = knob(1, unit="epochs", doc="epochs per train stage (cycle)")
    need_rows: int | None = knob(
        None, unit="rows", doc="rows the draw plan aims for; None: steps_per_epoch * batch")
    row_margin: float = knob(
        1.2, doc="self-play quota = steps_per_epoch * batch * row_margin usable rows")
    seed: int = knob(0, doc="extra seed mixed into the train-stage rng and model init")
    # -- optimiser
    lr: float | Schedule = knob(5e-4, doc="Adam lr")
    betas: tuple[float, float] = knob((0.9, 0.999), doc="Adam betas")
    eps: float = knob(1e-8, doc="Adam eps")
    weight_decay: float = knob(0.0, doc="weight decay: L2 for 'adam'; decoupled, on weight "
                                    "matrices only, for 'adamw'")
    optimizer: str = knob("adam", choices=("adam", "adamw"),
                          doc="'adam' | 'adamw' (decoupled weight decay; "
                              "keeps weights / attention logits bounded)")
    grad_clip: float | None = knob(None, doc="global grad-norm clip; None: off (norm logged)")
    ratio_tol: float = knob(0.02, doc="step-0 pi/mu tolerance")
    # -- loss
    operator: str = knob("neurd", choices=("neurd", "ppo_mmd", "pg"), doc="policy operator")
    neurd_beta: float = knob(2.0, doc="NeuRD logit threshold")
    neurd_clip: float = knob(100.0, doc="NeuRD advantage clip")
    adv_norm: str = knob("none", choices=("none", "batch", "batch_scale"),
                         doc="per-batch advantage normalisation")
    stream_weights: dict[str, float] | None = knob(
        None, doc="{stream: weight} for the combined advantage; None: primary only")
    refs: tuple = knob(DEFAULT_REFS, doc="reference models (EMA magnet by default)")
    value_coef: dict[str, float] = knob({}, doc="{stream: value-loss weight}")
    value_loss: dict[str, str] = knob({}, doc="{stream: value loss override}")
    huber_delta: float = knob(1.0, doc="huber delta for real streams")
    aux: tuple = knob((), doc="aux loss specs")
    prox: dict = knob({"mode": "off", "coef": 0.0, "kl_target": 0.02},
                      doc="proximal KL term {mode off|fixed|adaptive, coef, kl_target}")
    ppo_clip: float = knob(0.2, doc="ppo_mmd clip")
    pg_rho_bar: float = knob(1.0, doc="pg ratio clip")
    entropy_floor: dict[str, float] = knob({}, doc="{phase index: normalised entropy floor}")
    c_ent: float = knob(1.0, doc="entropy-floor penalty weight")
    c_ce: float = knob(0.0, doc="cross-entropy to target_policy weight")
    # -- targets
    targets: str = knob("vtrace", choices=("vtrace", "gae", "mc"), doc="target kind")
    targets_from: str = knob("logged", choices=("logged", "snapshot"),
                             doc="logged values when the record came from the snapshot")
    lam: dict = knob({}, doc="{stream: lambda} for the v-trace / GAE traces, overriding the "
                                 "game's StreamSpec.lam (default 1.0 = Monte-Carlo-like "
                                 "returns); e.g. {'win': 0.95}")
    rho_bar: float = knob(1.0, doc="v-trace / GAE rho clip")
    c_bar: float = knob(1.0, doc="v-trace c clip")
    gamma: float = knob(1.0, doc="discount per time_unit")
    time_unit: str = knob(
        "decision", choices=("decision", "turn", "game"),
        doc="what lambda and gamma are counted in, between a seat's own decisions. decision: "
            "every decision; turn: no decay between decisions of the same turn; game: the "
            "engine's own clock (GameState.game_time)")
    k_shape: float | Schedule | dict[str, float | Schedule] = knob(
        0.0, doc="potential-shaping coefficient for the advantage (0 = off; needs "
                 "GameHooks.shaping_potential); a Schedule anneals it, e.g. to 0; "
                 "{stream: number or Schedule} sets it per stream (unlisted: 0)")
    tempered: str = knob("correct", choices=("correct", "exclude"),
                         doc="rows sampled at T != 1: ratio-corrected or excluded")
    adv_epoch_mode: str = knob("none", choices=("none", "rms_to_mc"),
                               doc="epoch-level advantage scaling. rms_to_mc: scale each stream "
                                   "to the RMS of its Monte-Carlo advantages")
    probe_rows: int = knob(1024, unit="rows", doc="probe set size (KL monitor)")
    probe_every: int = knob(100, unit="steps", doc="steps between probe KLs (0: epoch end)")
    kl_stop: dict = knob({"mode": "off", "kl_target": 0.1, "lr_factor": 0.5},
                         doc="probe-KL trust region {mode off|stop|lr_cut, kl_target, "
                             "lr_factor}")
    alarms: dict = knob({}, doc="nn.metrics alarm threshold overrides ({}: DEFAULT_ALARMS)")
    forward_batch: int = knob(2048, unit="rows",
                              doc="snapshot refresh chunk: off-policy rows of many games "
                                  "are forwarded together in chunks of this many rows")
    # -- sampling (learn/sampling.py)
    window: dict = knob({"unit": "all", "size": 0}, doc="draw-time window {unit, size}")
    value_window: dict | None = knob(None, doc="value-row window; None: window")
    cap: int = knob(64, unit="rows", doc="most learner rows drawn per cap_unit and epoch")
    cap_unit: str = knob(
        "game", choices=("game", "seat"),
        doc="what cap counts: all learner seats of a game together, or each learner seat. "
            "'seat' keeps more rows per game, so the row quota is met by fewer games: set "
            "selfplay.min_games to keep the game count")
    other_cap: int = knob(16, unit="rows",
                          doc="role-other rows per game (per game for every cap_unit)")
    value_rows_per_seat_game: int = knob(
        12, unit="rows", doc="value rows per seat-game")
    unsampled_value_rows: bool = knob(False, doc="value rows on unsampled steps")
    phase_weight: dict[str, float] = knob({}, doc="{phase: row weight}")
    phase_cap: dict[str, int] = knob({}, doc="{phase: max rows per game} (per game for "
                                              "every cap_unit)")
    family_weight: dict[str, float] = knob({}, doc="{spec_family: row weight}")
    other_row_weight: float = knob(1.0, doc="weight of role-other rows")
    balance: dict = knob(
        {"mode": "off", "n0": 1.0, "tau": 0.5, "by_seat": False, "min_rows": 8,
         "weight_cap": None, "value_rows": "uniform"},
        doc="draw rare kinds of decision (phase + chosen head) more often and weight them "
            "down to match. mode: off | log (recommended) | temperature | inverse, from mild "
            "to equal shares; n0: log strength in rows per seat and game (smaller is "
            "stronger); tau: temperature strength, 0 natural .. 1 inverse; by_seat: also "
            "separate seats; min_rows: kinds with fewer rows are not boosted; weight_cap: "
            "largest importance weight (null: none, no bias); value_rows: uniform | balanced")
    min_pool_ratio: float = knob(
        4.0, doc="pool thinner than this x batch is a shortfall; self-play min_games "
                 "= min_pool_ratio * batch")
    window_shards: int = knob(1, unit="shards", doc="newest finished shards per epoch")
    max_window_shards: int = knob(1, unit="shards", doc="ladder rung 3 widens to this")
    shortfall_widen_window: bool = knob(False, doc="ladder rung 5 (changes the curriculum)")
    cross_segment: bool = knob(
        False, doc="allow the shard window to span config segments (the changed fields "
                   "must be declared compatible)")

    def __post_init__(self) -> None:
        for name in ("batch_size", "steps_per_epoch", "epochs_per_cycle", "window_shards",
                     "max_window_shards", "forward_batch"):
            if getattr(self, name) < 1:
                raise ConfigError(f"learner.{name} must be >= 1", context={"field": name})
        if self.max_window_shards < self.window_shards:
            raise ConfigError("learner.max_window_shards must be >= window_shards",
                              context={"field": "max_window_shards"})
        if not (math.isfinite(self.row_margin) and self.row_margin > 0):
            raise ConfigError("learner.row_margin must be > 0")
        if self.need_rows is not None and self.need_rows < 1:
            raise ConfigError("learner.need_rows must be >= 1 or None")
        b = BalanceSpec.of(self.balance)
        if b.mode != "off" and b.value_rows == "uniform" and self.value_rows_per_seat_game == 0:
            raise ConfigError("learner.balance has no effect when every drawn row is a value "
                              "row (value_rows_per_seat_game 0): set a budget, or "
                              "balance.value_rows 'balanced'", context={"field": "balance"})
        if b.mode != "off" and self.adv_epoch_mode != "none":
            raise ConfigError("learner.balance needs adv_epoch_mode 'none': the epoch-wide "
                              "scale does not use the row weights", context={"field": "balance"})

    def as_options(self, log_others: str = "none") -> SimpleNamespace:
        """Every field as a plain attribute for the nn / learn readers;
        `log_others` is copied from selfplay.play (SamplingConfig reads it)."""
        d: dict[str, Any] = {k: getattr(self, k) for k in to_dict(self)}
        for k in ("entropy_floor", "phase_weight", "phase_cap"):
            d[k] = _int_keys(dict(d[k]))
        d["refs"] = tuple(dict(r) for r in self.refs)
        d["aux"] = tuple(self.aux)
        d["kl_stop"] = dict(self.kl_stop or {})
        d["alarms"] = dict(self.alarms or {})
        d["balance"] = dict(self.balance)
        d["log_others"] = log_others
        return SimpleNamespace(**d)


__all__ = ["LearnerConfig", "DEFAULT_REFS"]

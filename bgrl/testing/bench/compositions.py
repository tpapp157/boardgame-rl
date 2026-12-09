"""Named learner compositions the algorithm bench compares.

A Composition is a set of LearnerConfig / ModelConfig OVERRIDES on top of
the per-game bench base (GameBench: model size, games and optimiser steps
per epoch, and advantage weights win = 0, chips = 1, since NashConv is
measured in chips). Everything not overridden is the framework default, so
'default' is exactly the framework defaults (neurd, EMA magnet,
sigmoid_scalar, prox off, KL stop off).

TORCH-FREE: resolving a composition builds the two torch-free config
sections only (layering T8); the runner imports torch.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from bgrl.core.errors import ConfigError

# ---------------------------------------------------------------------------
# per-game bench base
# ---------------------------------------------------------------------------
NASHCONV_STREAM_WEIGHTS = {"win": 0.0, "chips": 1.0}       # train on the stream NashConv uses


@dataclass(frozen=True)
class GameBench:
    """How the bench trains on one toy game (shared by every composition).

    games_per_epoch  fresh self-play games per epoch (all seats the current
                     learner, logged; generator = the epoch's snapshot id,
                     so targets use logged values with ratio 1)
    learner          LearnerConfig overrides common to every composition
    model            ModelConfig overrides (a small reference trunk)
    """
    name: str
    game: str                                         # 'module:ATTR'
    games_per_epoch: int
    learner: Mapping[str, Any]
    model: Mapping[str, Any]
    doc: str = ""


def _base_learner(steps: int, batch: int, lag_epochs: int) -> dict[str, Any]:
    return {
        "stream_weights": dict(NASHCONV_STREAM_WEIGHTS),
        "steps_per_epoch": steps,
        "batch_size": batch,
        "probe_rows": 256,
        "probe_every": max(1, steps // 2),
        # the EMA magnet's horizon scales with the bench's (short) run: the
        # framework default 2000 steps would pin the magnet to the init for
        # most of a bench cell. Alpha and the 'ema' kind stay the defaults.
        "refs": ({"kind": "ema", "name": "magnet", "alpha": 0.05,
                  "lag": {"unit": "epochs", "value": lag_epochs}},),
    }


_SMALL_MODEL = {"dim": 32, "blocks": 1, "heads": 4}

GAMES: dict[str, GameBench] = {
    "kuhn2": GameBench("kuhn2", "bgrl.games.kuhn:KUHN2", games_per_epoch=256,
                       learner=_base_learner(steps=8, batch=128, lag_epochs=10),
                       model=_SMALL_MODEL, doc="2p Kuhn poker (12 infosets)"),
    "kuhn3": GameBench("kuhn3", "bgrl.games.kuhn:KUHN3", games_per_epoch=256,
                       learner=_base_learner(steps=8, batch=128, lag_epochs=10),
                       model=_SMALL_MODEL, doc="3p Kuhn poker (48 infosets)"),
    "leduc": GameBench("leduc", "bgrl.games.leduc:LEDUC", games_per_epoch=256,
                       learner=_base_learner(steps=8, batch=128, lag_epochs=10),
                       model=_SMALL_MODEL, doc="2p Leduc poker (288 rank infosets)"),
}


# ---------------------------------------------------------------------------
# compositions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Composition:
    """learner / model: overrides on top of GameBench; seat_targets: feed
    learn.aux_targets.final_returns to run_epoch (the seat_vector family
    trains every seat's slot from them, else slot 0 only); question: a
    short label of the design question it informs; games: the games it is meant
    for (() = all; others still run, the grid just skips them by default)."""
    name: str
    doc: str
    learner: Mapping[str, Any] = field(default_factory=dict)
    model: Mapping[str, Any] = field(default_factory=dict)
    seat_targets: bool = False
    question: str = ""
    games: tuple[str, ...] = ()

    def applies_to(self, game: str) -> bool:
        return not self.games or game in self.games


_PROX_ADAPTIVE = {"mode": "adaptive", "coef": 0.1, "kl_target": 0.02}


def _mix_refs(eps: float) -> tuple:
    # the KL term uses the mix only (alpha on the mix, 0 on its base)
    return ({"kind": "ema", "name": "ema", "alpha": 0.0, "lag": None},
            {"kind": "mix", "name": "magnet", "base": "ema", "eps": eps, "alpha": None})


COMPOSITIONS: dict[str, Composition] = {c.name: c for c in (
    Composition("default", "neurd + EMA magnet, sigmoid_scalar / real_scalar values, prox "
                          "off, KL stop off (the framework defaults)",
                question="baseline"),
    Composition("neurd_prox", "default + adaptive proximal KL to the epoch snapshot",
                learner={"prox": _PROX_ADAPTIVE}, question="prox/kl"),
    # kl_target 0.01, not the config default 0.1: bench epochs are short and
    # their epoch-end probe KL is ~0.002-0.015, so 0.1
    # would never fire and the composition would equal default.
    Composition("kl_stop", "default + probe-KL stop (ends the epoch above kl_target 0.01)",
                learner={"kl_stop": {"mode": "stop", "kl_target": 0.01, "lr_factor": 0.5}},
                question="prox/kl"),
    Composition("kl_lr_cut", "default + probe-KL LR cut (x0.5 for the rest of the epoch "
                             "above kl_target 0.01)",
                learner={"kl_stop": {"mode": "lr_cut", "kl_target": 0.01, "lr_factor": 0.5}},
                question="prox/kl"),
    Composition("adv_batch", "default + per-batch advantage normalisation",
                learner={"adv_norm": "batch"}, question="op/adv_norm"),
    Composition("ppo_mmd", "ppo_mmd operator + EMA magnet, adv_norm none, prox off",
                learner={"operator": "ppo_mmd"}, question="op/adv_norm"),
    Composition("ppo_mmd_batch", "ppo_mmd + per-batch advantage normalisation",
                learner={"operator": "ppo_mmd", "adv_norm": "batch"}, question="op/adv_norm"),
    Composition("ppo_mmd_prox", "ppo_mmd + EMA magnet + adaptive prox",
                learner={"operator": "ppo_mmd", "prox": _PROX_ADAPTIVE}, question="op/adv_norm"),
    Composition("pg_mmd", "pg operator + EMA magnet", learner={"operator": "pg"},
                question="op/adv_norm"),
    Composition("uniform_mix", "magnet = mix(EMA, uniform 0.1) instead of the EMA",
                learner={"refs": "mix:0.1"}, question="magnet"),
    Composition("seat_vector", "default with value_family seat_vector on every stream "
                               "(all seats' returns as targets)",
                model={"value_family": {"win": "seat_vector", "chips": "seat_vector"}},
                seat_targets=True, question="value_head", games=("kuhn3",)),
    Composition("hlgauss", "default with the real 'chips' stream on an HL-Gauss head",
                model={"value_family": {"chips": "hlgauss"},
                       "hlgauss": {"chips": {"lo": -1.0, "hi": 1.0, "bins": 41}}},
                question="value_head", games=("leduc",)),
)}

DEFAULT = "default"


def get(name: str) -> Composition:
    try:
        return COMPOSITIONS[name]
    except KeyError:
        raise ConfigError(f"unknown bench composition {name!r} (have "
                          f"{sorted(COMPOSITIONS)})") from None


def get_game(name: str) -> GameBench:
    try:
        return GAMES[name]
    except KeyError:
        raise ConfigError(f"unknown bench game {name!r} (have {sorted(GAMES)})") from None


def _refs(base_refs: tuple, override: Any) -> tuple:
    """The base EMA magnet's alpha / lag carried into named override forms."""
    base = dict(base_refs[0])
    if isinstance(override, str) and override.startswith("mix:"):
        eps = float(override.split(":", 1)[1])
        ema, mix = (dict(r) for r in _mix_refs(eps))
        ema["lag"] = base["lag"]
        mix["alpha"] = base["alpha"]
        return (ema, mix)
    if isinstance(override, str):
        raise ConfigError(f"bench refs override {override!r} not understood")
    return tuple(dict(r) for r in override)


@dataclass(frozen=True)
class Resolved:
    """A (game, composition) pair as config sections + runner flags."""
    game: GameBench
    composition: Composition
    learner: Any                                       # nn.learner_config.LearnerConfig
    model: Any                                         # nn.model_config.ModelConfig

    def describe(self) -> dict[str, Any]:
        from bgrl.core.config import to_dict
        return {"game": self.game.name, "game_module": self.game.game,
                "composition": self.composition.name,
                "games_per_epoch": self.game.games_per_epoch,
                "seat_targets": self.composition.seat_targets,
                "learner": to_dict(self.learner), "model": to_dict(self.model)}


def resolve(game: str, composition: str, *, learner_extra: Mapping[str, Any] | None = None
            ) -> Resolved:
    """Build the LearnerConfig and ModelConfig of one bench cell (ConfigError
    on unknown names or invalid overrides)."""
    from bgrl.nn.learner_config import LearnerConfig
    from bgrl.nn.model_config import ModelConfig
    gb, comp = get_game(game), get(composition)
    lk: dict[str, Any] = dict(gb.learner)
    for k, v in comp.learner.items():
        lk[k] = _refs(tuple(gb.learner["refs"]), v) if k == "refs" else v
    if learner_extra:
        lk.update(learner_extra)
    mk = {**dict(gb.model), **dict(comp.model)}
    try:
        lc = LearnerConfig(**lk)
        mc = ModelConfig(**mk)
    except TypeError as exc:                           # unknown field name
        raise ConfigError(f"bench {game}/{composition}: {exc}") from None
    return Resolved(gb, comp, lc, mc)


__all__ = ["Composition", "GameBench", "Resolved", "COMPOSITIONS", "GAMES", "DEFAULT",
           "NASHCONV_STREAM_WEIGHTS", "get", "get_game", "resolve"]

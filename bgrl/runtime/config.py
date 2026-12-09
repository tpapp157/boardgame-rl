"""RunConfig: the one config of a run. Torch-free: the run driver and the
self-play stage import it.

  RunConfig
    config_version
    game        dict   the game's GameConfig as JSON (gm.config_cls)
    selfplay    SelfPlayConfig (play: PlayConfig, specs, seating, server, ...)
    learner     LearnerConfig (bgrl.nn.learner_config, torch-free)
    model       ModelConfig  (bgrl.nn.model_config, torch-free; STRUCTURAL)
    train       TrainConfig  (device of the train stage)
    retention   RetentionConfig
    report, gpumon, eval   cycle report, GPU counters, the mini-eval stage
    dash        DashStageConfig (the opt-in dashboard checkpoint-job stage)

`derived(cfg)` computes the derived quantities (self-play quota) in ONE
place; `load_run_config` / `fresh_config` build a RunConfig from config.json
or from defaults + the game's `defaults` overrides. Clocks
for a stage come from clocks.json (written by the driver) or the latest checkpoint meta + state.json (`stage_clocks`).
"""

from __future__ import annotations

import dataclasses
import math
import os
from typing import Any

from bgrl.core.config import (PlayConfig, RunClocks, apply_overrides, config_hashes,
                              config_section, from_dict, is_section, knob, to_dict)
from bgrl.core.errors import ConfigError
from bgrl.core.io import atomic_write_json, read_json
from bgrl.core.mixture import SeatingEntry, SpecEntry
from bgrl.core.resolve import read_latest
from bgrl.nn.learner_config import LearnerConfig
from bgrl.nn.model_config import ModelConfig
from bgrl.nn.server_config import ServerConfig

CONFIG_VERSION = 1
DEFAULT_SERVER_ENTRY = "bgrl.nn.server:serve_entry"


@config_section
class SelfPlayConfig:
    """The self-play stage."""
    play: PlayConfig = knob(PlayConfig(), doc="how games are played (core.config)")
    specs: tuple[SpecEntry, ...] = knob(
        (), cls="data", doc="spec mixture; empty: one 'default' family")
    seating: tuple[SeatingEntry, ...] = knob(
        (), cls="data", doc="seating mixture; empty: mirror (the learner in every seat)")
    server: ServerConfig = knob(ServerConfig(), doc="inference server")
    server_entry: str = knob(
        DEFAULT_SERVER_ENTRY, doc="'module:fn' spawned as the server (tests use a stub)")
    server_extra: dict = knob({}, doc="extra keys merged into the server spec cfg")
    actors: int | None = knob(
        None, doc="actor processes P; None: physical cores - 2 (min 1)")
    k: int | None = knob(None, doc="games in flight per actor; None: ceil(target_inflight / P)")
    target_inflight: int = knob(512, unit="games", doc="total games in flight over all actors")
    target_rows: int | None = knob(
        None, unit="rows", doc="usable-row quota; None: derived from the learner")
    min_games: int | None = knob(
        None, unit="games", doc="minimum games per round; None: learner.min_pool_ratio * batch")
    count_truncated: bool = knob(
        False, doc="truncated games' rows fill the quota (default: counted apart)")
    max_games: int | None = knob(None, unit="games", doc="budget: end the round after this")
    wall_minutes: float | None = knob(None, unit="min", doc="budget: end the round after this "
                                      "much generation time (counted once the server and "
                                      "actors are ready; startup excluded)")
    max_abandoned: int = knob(0, unit="games", doc="abandoned games tolerated (exit 4 above)")
    tolerate_actor_loss: bool = knob(False, doc="an actor dying before kill is not fatal")
    ready_timeout_s: float = knob(300.0, unit="s", doc="server 'ready' handshake timeout")
    perf_interval_s: float = knob(5.0, unit="s", doc="actor perf message cadence")
    progress_s: float = knob(10.0, unit="s", doc="progress log line cadence")
    cold_start: bool = knob(
        True, doc="no checkpoint yet: build a fresh model as archive/0 before the "
                  "first round; off only for stub servers")
    bot_actors: dict = knob(
        {}, doc="{'bot:<name>': n_actors}: games seating that bot run on a dedicated "
                "actor group 'slow:<name>' of n actors with K = slow_K; bots "
                "declared @bot(cost='slow') get such a group (1 actor) by default")
    slow_K: int = knob(4, unit="games", doc="games in flight per actor of a slow-bot group")
    bot_inline_budget_ms: float = knob(
        50.0, unit="ms", doc="warn (event 'bot_budget') when a bot's p99 decision time on "
                             "the shared actors exceeds this")

    def __post_init__(self) -> None:
        if self.actors is not None and self.actors < 1:
            raise ConfigError("selfplay.actors must be >= 1 or None")
        if self.slow_K < 1 or not self.bot_inline_budget_ms > 0:
            raise ConfigError("selfplay.slow_K must be >= 1 and bot_inline_budget_ms > 0")
        for b, n in dict(self.bot_actors).items():
            if not isinstance(b, str) or not b or isinstance(n, bool) or not isinstance(
                    n, int) or n < 1:
                raise ConfigError(f"selfplay.bot_actors: {{bot id: n_actors >= 1}}, got "
                                  f"{b!r}: {n!r}")
        if self.k is not None and self.k < 1:
            raise ConfigError("selfplay.k must be >= 1 or None")
        if self.target_inflight < 1 or self.max_abandoned < 0:
            raise ConfigError("selfplay.target_inflight >= 1 and max_abandoned >= 0")
        if ":" not in self.server_entry:
            raise ConfigError(f"selfplay.server_entry must be 'module:fn', "
                              f"got {self.server_entry!r}")


@config_section
class TrainConfig:
    """The train stage process."""
    device: str = knob("cuda", doc="'cuda' or 'cpu' for the learner")
    memory_fraction: float = knob(
        0.5, doc="torch per-process memory fraction on cuda (above it: an out-of-memory "
                 "error instead of a silent spill to system RAM)")
    threads: int = knob(4, doc="torch intra-op threads")

    def __post_init__(self) -> None:
        if self.device.split(":")[0] not in ("cuda", "cpu"):
            raise ConfigError(f"train.device {self.device!r}: 'cuda' | 'cpu'")
        if not 0.0 < self.memory_fraction <= 1.0 or self.threads < 1:
            raise ConfigError("train.memory_fraction in (0, 1], threads >= 1")


@config_section
class RetentionConfig:
    keep_shards: int = knob(
        4, unit="shards", doc="finished shards kept in experience/ (summaries kept "
                              "forever)")

    def __post_init__(self) -> None:
        if self.keep_shards < 1:
            raise ConfigError("retention.keep_shards must be >= 1")


ALARM_OPS = (">", ">=", "<", "<=")


@config_section
class ReportConfig:
    """The cycle report."""
    alarms: dict = knob(
        {}, doc="{column: [op, threshold]} over cycle-table columns (framework keys such as "
                "'trunc', 'res', 'kl', 'r95', 'gpu_shared_mb', or a game column key); op "
                "'>' '>=' '<' '<='. Learner alarms (learner.alarms) and abandoned > 0 are "
                "always reported")

    def __post_init__(self) -> None:
        for k, v in dict(self.alarms).items():
            ok = (isinstance(v, (list, tuple)) and len(v) == 2 and v[0] in ALARM_OPS
                  and isinstance(v[1], (int, float)) and not isinstance(v[1], bool))
            if not ok:
                raise ConfigError(f"report.alarms[{k!r}] must be [op, number] with op in "
                                  f"{ALARM_OPS}, got {v!r}")


@config_section
class GpuMonConfig:
    """Windows GPU memory counters sampled by the run driver. Watch
    SHARED usage: the baseline is ~150-200 MB, growth means VRAM spills to
    system RAM."""
    enabled: bool = knob(True, doc="sample Get-Counter while stages run (no-op off Windows)")
    interval_s: float = knob(30.0, unit="s", doc="seconds between samples")
    timeout_s: float = knob(20.0, unit="s", doc="Get-Counter call timeout (a failure "
                                                "disables the sampler with one warning)")

    def __post_init__(self) -> None:
        if self.interval_s <= 0 or self.timeout_s <= 0:
            raise ConfigError("gpumon.interval_s and timeout_s must be > 0")


@config_section
class MiniEvalConfig:
    """The per-cycle mini-eval stage. Ledgered under
    runs/<id>/eval/mini_c<cycle>/; self-play results never enter a ledger."""
    enabled: bool = knob(True, doc="run the mini-eval after each train stage (--no-mini-eval "
                                   "skips it for one invocation)")
    anchors: tuple[str, ...] = knob(("bot:random",), doc="fixed anchor entrants; the first "
                                                         "is Elo 0 in the report")
    include_seating: bool = knob(True, doc="also seat every fixed agent named in the "
                                           "current seating mixture")
    include_prev: bool = knob(True, doc="also play the previous checkpoint")
    games_per_cell: int = knob(8, unit="games", doc="games per cell and rotation (small: a "
                                                    "trend, not a verdict)")
    families: tuple[str, ...] | None = knob(None, doc="eval spec families (None: all)")
    actors: int = knob(2, doc="actor processes of the mini-eval")
    k: int = knob(8, doc="games multiplexed per actor")
    device: str = knob("cpu", choices=("cpu", "cuda"),
                       doc="server device; 'cpu' keeps eval off a shared GPU")
    n_boot: int = knob(100, doc="bootstrap resamples for the rating CIs")

    def __post_init__(self) -> None:
        if self.games_per_cell < 1 or self.actors < 1 or self.k < 1 or self.n_boot < 1:
            raise ConfigError("eval.games_per_cell, actors, k and n_boot must be >= 1")


@config_section
class DashStageConfig:
    """The opt-in per-cycle 'dash' stage: after the mini-eval, compute the
    dashboard's checkpoint jobs for the newest checkpoint while self-play is
    idle. Non-fatal like the
    mini-eval; CPU only; skipped when a manual `bgrl-dash compute` holds the
    job lock. FREE: no knob here changes what the run trains on."""
    enabled: bool = knob(False, doc="run the dashboard's checkpoint jobs after each mini-eval "
                                    "(off by default; --no-dash skips it for one invocation)")
    jobs: tuple[str, ...] = knob(("probe",), doc="checkpoint jobs to compute (names known to "
                                                 "bgrl.dash.jobs; an unknown name fails the "
                                                 "stage, and the run continues)")
    every: int = knob(1, unit="cycles", doc="run the stage on cycles divisible by this; a "
                                            "skipped checkpoint is computed later with "
                                            "`bgrl-dash compute RUN --missing`")
    threads: int = knob(4, doc="CPU thread cap of the stage (OMP / MKL / torch); the stage "
                               "never uses the GPU")

    def __post_init__(self) -> None:
        if self.every < 1 or self.threads < 1:
            raise ConfigError("dash.every and dash.threads must be >= 1")
        if not self.jobs or not all(isinstance(j, str) and j for j in self.jobs):
            raise ConfigError("dash.jobs must be a non-empty list of job names")


@config_section
class RunConfig:
    config_version: int = knob(CONFIG_VERSION, doc="config schema version (migrations)")
    game: dict = knob({}, cls="data", doc="the game's GameConfig (gm.config_cls) as JSON")
    selfplay: SelfPlayConfig = knob(SelfPlayConfig(), doc="self-play stage")
    learner: LearnerConfig = knob(LearnerConfig(), doc="learner / train stage")
    model: ModelConfig = knob(ModelConfig(), cls="structural", doc="model architecture")
    train: TrainConfig = knob(TrainConfig(), doc="train stage process")
    retention: RetentionConfig = knob(RetentionConfig(), doc="disk retention")
    report: ReportConfig = knob(ReportConfig(), doc="cycle report and alarms")
    gpumon: GpuMonConfig = knob(GpuMonConfig(), doc="GPU memory counters")
    eval: MiniEvalConfig = knob(MiniEvalConfig(), doc="per-cycle mini-eval")
    dash: DashStageConfig = knob(DashStageConfig(), doc="opt-in dashboard checkpoint-job "
                                                        "stage")

    def __post_init__(self) -> None:
        if self.retention.keep_shards < self.learner.max_window_shards:
            raise ConfigError(f"retention.keep_shards ({self.retention.keep_shards}) must "
                              f"be >= learner.max_window_shards "
                              f"({self.learner.max_window_shards})")


# ----------------------------------------------------------------------------
# construction / IO
# ----------------------------------------------------------------------------
def game_defaults(gm: Any) -> list[str]:
    """The game's `defaults` ({'dotted.path': value}) as override strings."""
    import json
    return [f"{k}={json.dumps(v)}" for k, v in dict(getattr(gm, "defaults", {}) or {}).items()]


def fresh_config(gm: Any, overrides: list[str] | tuple[str, ...] = ()) -> RunConfig:
    """Defaults + the game's defaults + overrides (validated)."""
    cfg = apply_overrides(RunConfig(), game_defaults(gm))
    return apply_overrides(cfg, list(overrides))


def load_run_config(path: str | os.PathLike, *, defaults_applied: list | None = None
                    ) -> RunConfig:
    """RunConfig from a config.json (missing keys take defaults and are
    listed in `defaults_applied`)."""
    return from_dict(RunConfig, read_json(path), defaults_applied=defaults_applied)


def save_run_config(path: str | os.PathLike, cfg: RunConfig) -> None:
    atomic_write_json(path, to_dict(cfg))


def game_cfg_cls(gm: Any) -> type | None:
    """gm.config_cls when it is a config section (then its data fields count
    in data_hash), else None."""
    cls = getattr(gm, "config_cls", None)
    return cls if cls is not None and is_section(cls) else None


def game_config(gm: Any, cfg: RunConfig) -> Any:
    """The GameConfig instance from cfg.game."""
    cls = gm.config_cls
    d = dict(cfg.game)
    if is_section(cls):
        return from_dict(cls, d)
    try:
        return cls(**d)
    except TypeError as exc:
        raise ConfigError(f"game config: {exc}", context={"game": d}) from None


def hashes(cfg: RunConfig, gm: Any) -> tuple[str, str]:
    """(data_hash, full_hash) of a run config (core.config.config_hashes)."""
    return config_hashes(cfg, game_cfg_cls=game_cfg_cls(gm))


# ----------------------------------------------------------------------------
# derived quantities (computed only here)
# ----------------------------------------------------------------------------
def physical_cores() -> int:
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
    except ImportError:              # pragma: no cover - psutil is in the env
        n = None
    return int(n or max(1, (os.cpu_count() or 2) // 2))


def derived(cfg: RunConfig) -> dict[str, int]:
    """target_rows, min_games, actors (P) and k (K) for a self-play round."""
    sp, lr = cfg.selfplay, cfg.learner
    target = sp.target_rows
    if target is None:
        target = math.ceil(lr.steps_per_epoch * lr.batch_size * lr.row_margin)
    min_games = sp.min_games
    if min_games is None:
        min_games = math.ceil(lr.min_pool_ratio * lr.batch_size)
    p = sp.actors if sp.actors is not None else max(1, physical_cores() - 2)
    k = sp.k if sp.k is not None else max(1, math.ceil(sp.target_inflight / p))
    return {"target_rows": int(target), "min_games": int(min_games), "actors": int(p),
            "k": int(k)}


# ----------------------------------------------------------------------------
# clocks
# ----------------------------------------------------------------------------
def checkpoint_clocks(run_path: str | os.PathLike) -> dict[str, int]:
    """{step, epoch} from the latest checkpoint's meta.json (zeros if none);
    torch-free (meta is JSON)."""
    from pathlib import Path
    step = read_latest(run_path)
    if step is None:
        return {"step": 0, "epoch": 0}
    from bgrl.core.resolve import step_dirname
    meta_p = Path(run_path) / "archive" / step_dirname(step) / "meta.json"
    meta = read_json(meta_p) if meta_p.exists() else {}
    c = dict(meta.get("clocks") or {})
    return {"step": int(c.get("step", step)), "epoch": int(c.get("epoch", 0))}


def stage_clocks(rd: Any) -> RunClocks:
    """The run clocks a stage evaluates schedules at: clocks.json when the
    driver wrote it, else the latest checkpoint meta + state.json cycle."""
    if rd.clocks_json.exists():
        d = read_json(rd.clocks_json)
        return RunClocks(**{k: int(d.get(k, 0)) for k in ("step", "epoch", "cycle")})
    st = rd.read_state()
    c = checkpoint_clocks(rd.path)
    return RunClocks(step=c["step"], epoch=c["epoch"], cycle=st.cycle if st else 0)


def clocks_dict(clocks: RunClocks) -> dict[str, int]:
    return {f.name: int(getattr(clocks, f.name)) for f in dataclasses.fields(clocks)}


def game_schema_hash(gm: Any) -> str:
    from bgrl.core.schema import schema_hash
    enc = gm.encoder
    return schema_hash(enc.schema, enc.actions, getattr(enc, "encoder_version", ""))


def init_run_dir(rd: Any, game_ref: str, cfg: RunConfig) -> Any:
    """Create a NEW run: directories, config.json, state.json (schema hash
    of the game), segments.json segment 0. Returns the RunState."""
    from bgrl.core.game import load_game
    from bgrl.runtime.rundir import RunState
    if rd.state_json.exists():
        raise ConfigError(f"run {rd.run_id} already exists", context={"path": str(rd.path)})
    gm = load_game(game_ref)
    rd.create()
    save_run_config(rd.config_json, cfg)
    rd.append_segment(hashes(cfg, gm)[0], 0, "initial")
    return rd.write_state(RunState(run_id=rd.run_id, game=game_ref,
                                   schema_hash=game_schema_hash(gm)))


__all__ = ["RunConfig", "SelfPlayConfig", "TrainConfig", "RetentionConfig", "ReportConfig",
           "MiniEvalConfig", "DashStageConfig",
           "GpuMonConfig", "ALARM_OPS", "CONFIG_VERSION",
           "DEFAULT_SERVER_ENTRY", "fresh_config", "load_run_config", "save_run_config",
           "game_config", "game_cfg_cls", "game_defaults", "hashes", "derived",
           "physical_cores", "checkpoint_clocks", "stage_clocks", "clocks_dict",
           "game_schema_hash", "init_run_dir"]

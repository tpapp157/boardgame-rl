"""Approximate best response (ABR) job.

    bgrl-eval abr TARGET --cycles N [--warm] [--series STEP_LIST] [--set k=v ...]

    ev = run_abr("main/40000", AbrConfig(cycles=3), runs_root=root)

TRAIN. A short exploiter run `abr_<run>_<step>[_warm]` (or --run-id) is
trained for a FIXED budget of N cycles with the real run machinery
(runtime.run.run_cycles: self-play -> train stages). Its config is the
TARGET's config at that checkpoint (runtime.fork.parent_config, so the
architecture and learner settings match) plus the ABR overrides (abr_sets)
plus the caller's --set:
  * selfplay.seating = [{name: 'abr', learner_slots: 1,
                         others: [{agent: TARGET}]}]
    -- the frozen target sits in every non-learner seat;
  * every reference's alpha = 0 and learner.prox off ("no magnet": the
    exploiter is pulled towards nothing but the best response);
  * eval.enabled = false (no per-cycle mini-eval inside the job).
Fresh init (default): a NEW run, cold-started by the self-play stage (a
model initialised from the exploiter's own run-id seed). --warm: a fork of
TARGET via runtime.fork with --init model --clock reset, so its
lineage (state.json / every checkpoint meta 'parent') names TARGET. The
run dir holds abr.json {target, weights_hash, warm, cycles}; rerunning the
same job resumes the run up to the budget (a different target or mode
under the same run id is refused).

EVALUATE. A ledgered exploiter-vs-target tournament (study
'abr_<exploiter step>_<crc of the settings>' under the exploiter run's
eval/, see study_name; a rerun with the same settings resumes it): one composition
{exploiter: 1, TARGET: n - 1} per eval-spec table size n, every rotation,
`games` games per cell and rotation (CRN seeding as any study). NN entrants
SAMPLE at temperature 1 by default (--greedy plays argmax): the target is
measured as the mixed strategy it is, which is what a best response
exploits. (TournamentConfig.play is shared by all NN entrants, so the
exploiter samples too; its result is then a slight under-estimate of a
greedy best response.)

RESULT. The exploiter's mean primary return per table size with a 95%
percentile-bootstrap CI over CRN clusters (cell, game_in_cell), the
'fair' share (1/n for a prob stream, else 0) and the mean of every stream.
For N > 2 this is a best-response PROXY only: the exploiter trains against
N - 1 copies of the target. Logged as one metrics record kind 'eval', job
'abr' ('job'/'target_step' because 'kind'/'step' are core.metrics.log's own
parameters) in the EXPLOITER run's logs/metrics.jsonl -- never in the target
run's, which may be training (one writer per run). --series repeats the job over archive steps of
one run; the series table goes to <runs_root>/_eval/<series study>/
series.json and as an 'eval' record (job 'abr', field 'series') to that
directory's metrics.jsonl.
"""

from __future__ import annotations

import json
import logging
import math
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from bgrl.core import metrics
from bgrl.core.config import apply_overrides
from bgrl.core.errors import ConfigError, InfraError
from bgrl.core.game import load_game
from bgrl.core.io import atomic_write_json, ensure_dir, read_json
from bgrl.core.resolve import Resolved, list_checkpoints, resolve, runs_root as _runs_root
from bgrl.eval import design
from bgrl.eval import ledger as L
from bgrl.eval import stats

log = logging.getLogger("bgrl.eval.abr")

JOB = "abr"
SEATING_ENTRY = "abr"
ABR_FILE = "abr.json"
STUDY_PREFIX = "abr"


@dataclass(frozen=True)
class AbrConfig:
    """cycles: the exploiter's training budget (cycles of the run driver).
    warm: fork TARGET's model instead of a fresh init. games: eval games per
    cell and rotation. sets: exploiter config overrides (after abr_sets).
    run_id: exploiter run id (default exploiter_run_id). specs: eval specs
    by family (None: the game's eval_specs). families: subset of them."""
    cycles: int
    warm: bool = False
    games: int = 100
    sets: tuple[str, ...] = ()
    run_id: str | None = None
    specs: Mapping[str, Sequence[Mapping[str, Any]]] | None = None
    families: tuple[str, ...] | None = None
    max_rotations: int = 120
    n_boot: int = 1000
    seed: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.cycles, bool) or not isinstance(self.cycles, int) or self.cycles < 1:
            raise ConfigError(f"abr: --cycles must be an int >= 1, got {self.cycles!r}")
        if self.games < 1 or self.n_boot < 1:
            raise ConfigError("abr: games and n_boot must be >= 1")


# =============================================================================
# TARGETS, RUN IDS, CONFIG
# =============================================================================
def resolve_target(target: str, root: Path) -> Resolved:
    r = resolve(str(target), root)
    if r.kind != "run" or r.path is None or r.step is None:
        raise ConfigError(f"abr target {target!r} is not a checkpoint id ('<run>/<step>' or "
                          f"'<run>/latest'); bots have no archive to "
                          f"track", context={"target": target})
    return r


def exploiter_run_id(target: str, warm: bool = False) -> str:
    """'main/40000' -> 'abr_main_40000' ('_warm' appended for --warm)."""
    run, _, step = str(target).rpartition("/")
    return f"abr_{run.replace('/', '-')}_{step}" + ("_warm" if warm else "")


def abr_sets(cfg: Any, target: str) -> list[str]:
    """Override strings turning TARGET's config into the exploiter's (module
    docstring): the one-entry seating, every ref alpha 0, prox off, no
    mini-eval."""
    seating = [{"name": SEATING_ENTRY, "learner_slots": 1, "others": [{"agent": target}]}]
    out = ["selfplay.seating=" + json.dumps(seating), "eval.enabled=false",
           'learner.prox.mode="off"', "learner.prox.coef=0.0"]
    for i, ref in enumerate(cfg.learner.refs):
        if "alpha" in dict(ref):
            out.append(f"learner.refs.{i}.alpha=0.0")
    return out


def _game_of(r: Resolved, root: Path) -> str:
    g = r.meta.get("game")
    if not g and r.run_id:
        for name in ("state.json", "config.json"):
            p = root / r.run_id / name
            if p.exists():
                d = read_json(p)
                g = d.get("game") if isinstance(d, dict) else None
                if g:
                    break
    if not isinstance(g, str) or not g:
        raise ConfigError(f"abr target {r.canonical_id}: cannot tell the game (no 'game' in "
                          f"its meta.json or the run's state.json)")
    return g


class _LogStream:
    """A TextIO stand-in for run_cycles' stage echo when the caller gives
    none: whole lines go to the module logger (library code never prints)."""

    def __init__(self) -> None:
        self._buf = ""

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                log.info("%s", line)
        return len(s)

    def flush(self) -> None:
        pass


# =============================================================================
# TRAIN
# =============================================================================
@dataclass(frozen=True)
class Exploiter:
    run_id: str
    ckpt: str                  # canonical id of the exploiter's newest checkpoint
    cycles_trained: int
    created: bool
    config: Any = field(repr=False, default=None)


def train_exploiter(target: str, cfg: AbrConfig, *, runs_root: str | Path | None = None,
                    stage_modules: Mapping[str, str] | None = None, out: TextIO | None = None,
                    gpumon: Any = None) -> Exploiter:
    """Create (or resume) the exploiter run and train it to cfg.cycles."""
    from bgrl.runtime import run as R
    from bgrl.runtime.config import hashes, init_run_dir, load_run_config
    from bgrl.runtime.fork import is_empty_run, parent_config, plan_fork, fork_run
    from bgrl.runtime.rundir import RunDir, now_iso
    root = _runs_root(runs_root)
    r = resolve_target(target, root)
    target = r.canonical_id
    game = _game_of(r, root)
    rid = cfg.run_id or exploiter_run_id(target, cfg.warm)
    if rid == r.run_id:
        raise ConfigError(f"abr: exploiter run id {rid!r} is the target's own run")
    rd = RunDir(rid, root)
    meta_path = rd.path / ABR_FILE
    created = False
    if rd.read_state() is None:
        if not is_empty_run(rd):
            raise ConfigError(f"abr: {rd.path} exists but is not a run; pick another --run-id")
        base = parent_config(r)
        sets = abr_sets(base, target) + list(cfg.sets)
        if cfg.warm:
            plan = plan_fork(rd, game, target, sets, init="model", clock="reset")
            fork_run(rd, plan)
            run_cfg = plan.cfg
        else:
            gm = load_game(game)
            run_cfg = apply_overrides(base, sets)
            init_run_dir(rd, game, run_cfg)
            metrics.configure(rd.metrics_path, stage="run")
            metrics.log("event", None, name="fresh", run=rid, game=game, sets=sets,
                        data_hash=hashes(run_cfg, gm)[0], abr_target=target)
        atomic_write_json(meta_path, {"job": JOB, "target": target,
                                      "weights_hash": r.weights_hash, "warm": cfg.warm,
                                      "cycles": cfg.cycles, "sets": list(cfg.sets),
                                      "created": now_iso()})
        created = True
        log.info("abr: exploiter run %s created (%s) against %s", rid,
                 "warm fork" if cfg.warm else "fresh init", target)
    else:
        meta = read_json(meta_path) if meta_path.exists() else None
        if not isinstance(meta, dict) or meta.get("target") != target:
            raise ConfigError(f"abr: run {rid} exists but is not an ABR run against {target} "
                              f"({ABR_FILE}: {meta!r}); pick another --run-id",
                              context={"run": rid, "target": target})
        if bool(meta.get("warm")) != cfg.warm:
            raise ConfigError(f"abr: run {rid} was created with warm={meta.get('warm')}; "
                              f"pick another --run-id for warm={cfg.warm}")
        if meta.get("weights_hash") and r.weights_hash and meta["weights_hash"] != r.weights_hash:
            raise ConfigError(f"abr: target {target} weights changed since run {rid} was "
                              f"created", context={"run": rid})
        if cfg.sets:
            log.warning("abr: run %s exists; --set is ignored on resume", rid)
        run_cfg = load_run_config(rd.config_json)
        metrics.configure(rd.metrics_path, stage="run")
    st = rd.read_state()
    remaining = cfg.cycles - st.cycle
    if remaining > 0:
        modules = {**R.STAGE_MODULES, **dict(stage_modules or {})}
        rc = R.run_cycles(rd, run_cfg, remaining, skip_first=False, stage_modules=modules,
                          out=out if out is not None else _LogStream(), gpumon=gpumon,
                          mini_eval=False)
        if rc == 2:
            raise ConfigError(f"abr: exploiter run {rid} refused (stage exit 2); see its logs/")
        if rc != 0:
            raise InfraError(f"abr: exploiter run {rid} stopped (stage exit {rc}); see its "
                             f"logs/", context={"run": rid, "exit": rc})
    elif remaining < 0:
        log.warning("abr: run %s already trained %d cycles (> budget %d); its newest "
                    "checkpoint is evaluated", rid, st.cycle, cfg.cycles)
    ckpts = list_checkpoints(rid, root)
    if not ckpts:
        raise InfraError(f"abr: exploiter run {rid} has no checkpoint after training")
    return Exploiter(rid, ckpts[-1].canonical_id, int(rd.read_state().cycle), created, run_cfg)


# =============================================================================
# EVALUATE
# =============================================================================
def build_plan(exploiter: str, target: str, specs: Mapping[str, Sequence[Mapping[str, Any]]],
               games: int, *, study: str, families: Sequence[str] | None = None,
               max_rotations: int = 120, seed: int = 0) -> design.Plan:
    """{exploiter: 1, target: n - 1} for every table size n of the specs."""
    fams = list(specs) if families is None else list(families)
    sizes = sorted({int(s.get("num_players", 2)) for f in fams for s in specs.get(f, [])})
    comps = [{exploiter: 1, target: n - 1} for n in sizes if n >= 2]
    return design.plan([exploiter, target], [], specs, games, table_sizes=(), study=study,
                       families=fams, compositions=comps, max_rotations=max_rotations,
                       seed=seed)


def study_name(step: int, target: str, specs: Mapping[str, Any], cfg: AbrConfig, tcfg: Any
               ) -> str:
    """'abr_<exploiter step>_<crc>': the crc covers everything that changes
    what a game means (target, specs, games, families, rotations, seed, how
    NN entrants play), so a rerun with other settings is a NEW study instead
    of mixing rows into (or being refused by) the old one."""
    key = {"target": target, "specs": specs, "games": cfg.games,
           "families": list(cfg.families) if cfg.families else None,
           "max_rotations": cfg.max_rotations, "seed": cfg.seed,
           "greedy": bool(tcfg.play.greedy), "temperature": tcfg.play.temperature,
           "opening_plies": tcfg.opening_plies, "turn_cap": tcfg.turn_cap}
    h = zlib.crc32(json.dumps(key, sort_keys=True, default=str).encode()) & 0xFFFFFFFF
    return f"{STUDY_PREFIX}_{int(step):08d}_{h:08x}"


def _ci(values: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int
        ) -> tuple[float, float]:
    """95% percentile bootstrap of the mean, resampling whole clusters."""
    if values.size == 0:
        return math.nan, math.nan
    keys, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=keys.size)
    cnts = np.bincount(inv, minlength=keys.size).astype(np.float64)
    if keys.size < 2:
        m = float(values.mean())
        return m, m
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, keys.size, size=(n_boot, keys.size))
    means = sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def exploiter_result(rows: Sequence[Mapping[str, Any]], exploiter: str, *,
                     streams: Sequence[Any], primary_stream: str, truncated_as: str = "tie",
                     n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """{str(n): {games, truncated, primary: {mean, lo, hi}, fair, excess,
    elo (2p prob streams), streams: {name: mean}}} over the ledger rows
    seating the exploiter once. Truncated games score the table mean under
    'tie' and are dropped under 'exclude'; duplicates are dropped."""
    if truncated_as not in ("tie", "exclude"):
        raise ConfigError("truncated_as must be 'tie' or 'exclude'")
    kinds = {getattr(s, "name", None): getattr(s, "kind", None) for s in streams}
    names = [n for n in kinds if n]
    by_n: dict[int, dict[str, list]] = {}
    for r in rows:
        if r.get("duplicate_of") is not None:
            continue
        seats = [int(s["seat"]) for s in r["slots"] if s["entrant"] == exploiter]
        if len(seats) != 1:
            continue
        seat, n = seats[0], int(r["num_players"])
        finished = bool(r.get("finished", True))
        if not finished and truncated_as == "exclude":
            continue
        d = by_n.setdefault(n, {"cluster": [], "trunc": [], **{s: [] for s in names}})
        rets = r.get("returns") or {}
        for s in names:
            vals = rets.get(s)
            if vals is None:
                v = (1.0 / n if kinds[s] == "prob" else 0.0)
            elif finished:
                v = float(vals[seat])
            else:
                v = float(np.mean(np.asarray(vals, dtype=np.float64)))
            d[s].append(v)
        d["trunc"].append(not finished)
        d["cluster"].append(f"{r.get('study')}|{r.get('cell')}|{r.get('game_in_cell')}")
    out: dict[str, Any] = {}
    for n, d in sorted(by_n.items()):
        v = np.asarray(d[primary_stream], dtype=np.float64)
        lo, hi = _ci(v, np.asarray(d["cluster"]), n_boot, seed)
        mean = float(v.mean()) if v.size else math.nan
        prob = kinds.get(primary_stream) == "prob"
        fair = 1.0 / n if prob else 0.0
        res = {"games": int(v.size), "truncated": int(sum(d["trunc"])),
               "primary": {"mean": mean, "lo": lo, "hi": hi}, "fair": fair,
               "excess": mean - fair,
               "streams": {s: float(np.mean(d[s])) for s in names}}
        if prob and n == 2 and v.size:
            clip = lambda x: min(max(x, 1e-3), 1 - 1e-3)   # noqa: E731
            res["elo"] = {"elo": stats.score_to_elo(clip(mean)),
                          "lo": stats.score_to_elo(clip(lo)),
                          "hi": stats.score_to_elo(clip(hi))}
        out[str(n)] = res
    return out


def _headline(by_players: Mapping[str, Any]) -> dict[str, Any] | None:
    """The smallest table size's result (the 2p number when there is one)."""
    if not by_players:
        return None
    n = min(by_players, key=int)
    return {"num_players": int(n), **by_players[n]}


def evaluate(exploiter: Exploiter | str, target: str, cfg: AbrConfig, tcfg: Any = None, *,
             game: str, runs_root: str | Path | None = None,
             eval_root: str | Path | None = None) -> dict[str, Any]:
    """The ledgered exploiter-vs-target tournament and its result fields."""
    from bgrl.eval import tournament as T
    from bgrl.runtime.config import game_config
    root = _runs_root(runs_root)
    gm = load_game(game)
    ex_id = exploiter.ckpt if isinstance(exploiter, Exploiter) else resolve(exploiter, root
                                                                             ).canonical_id
    ex_run = exploiter.run_id if isinstance(exploiter, Exploiter) else ex_id.rpartition("/")[0]
    if cfg.specs is not None:
        specs = {k: [dict(s) for s in v] for k, v in cfg.specs.items()}
    else:
        run_cfg = exploiter.config if isinstance(exploiter, Exploiter) else None
        gcfg = game_config(gm, run_cfg) if run_cfg is not None else gm.config_cls()
        specs = {k: [dict(s) for s in v] for k, v in gm.eval_specs(gcfg).items()}
    if tcfg is None:
        from bgrl.core.config import PlayConfig
        tcfg = T.TournamentConfig(play=PlayConfig(temperature=1.0, greedy=False,
                                                  bootstrap="none"))
    step = resolve(ex_id, root).step
    study = study_name(int(step or 0), target, specs, cfg, tcfg)
    plan = build_plan(ex_id, target, specs, cfg.games, study=study, families=cfg.families,
                      max_rotations=cfg.max_rotations, seed=cfg.seed)
    if not plan.cells:
        raise ConfigError("abr: no eval spec seats 2 or more players",
                          context={"families": cfg.families})
    eroot = Path(eval_root) if eval_root else root / ex_run / "eval"
    res = T.run_study(study, plan, tcfg, game=game, eval_root=eroot, runs_root=root)
    if res.exit_code != 0:
        raise InfraError(f"abr: exploiter-vs-target tournament exited {res.exit_code}",
                         context={"study": study})
    rows = L.read(res.ledger_path)
    by_players = exploiter_result(rows, ex_id, streams=gm.streams,
                                  primary_stream=gm.primary_stream,
                                  truncated_as=tcfg.truncated_as, n_boot=cfg.n_boot,
                                  seed=cfg.seed)
    return {"study": study, "ledger": str(res.ledger_path), "exploiter": ex_id,
            "games": len(rows), "played": res.played, "abandoned": res.abandoned,
            "primary_stream": gm.primary_stream, "sampled": not tcfg.play.greedy,
            "temperature": tcfg.play.temperature,
            "by_players": by_players, "result": _headline(by_players)}


# =============================================================================
# JOB
# =============================================================================
def run_abr(target: str, cfg: AbrConfig, tcfg: Any = None, *,
            runs_root: str | Path | None = None, stage_modules: Mapping[str, str] | None = None,
            out: TextIO | None = None, gpumon: Any = None, log_event: bool = True
            ) -> dict[str, Any]:
    """Train the exploiter (train_exploiter), play it against TARGET
    (evaluate), log the 'eval' record (job 'abr') in the exploiter run's
    metrics.jsonl and return its fields."""
    root = _runs_root(runs_root)
    r = resolve_target(target, root)
    target = r.canonical_id
    game = _game_of(r, root)
    ex = train_exploiter(target, cfg, runs_root=root, stage_modules=stage_modules, out=out,
                         gpumon=gpumon)
    ev = evaluate(ex, target, cfg, tcfg, game=game, runs_root=root)
    ev.update({"target": target, "target_weights_hash": r.weights_hash,
               "target_step": int(r.step), "exploiter_run": ex.run_id, "warm": cfg.warm,
               "cycles": cfg.cycles, "cycles_trained": ex.cycles_trained,
               "entrants": [ev["exploiter"], target], "game": game,
               "proxy_only": any(int(n) > 2 for n in ev["by_players"])})
    if log_event:
        from bgrl.runtime.rundir import RunDir
        metrics.configure(RunDir(ex.run_id, root).metrics_path, stage="eval")
        metrics.log("eval", None, job=JOB, **ev)
    return ev


def series_targets(target: str, steps: str | Sequence[int] | None, root: Path) -> list[str]:
    """--series: 'all' (every archive step of TARGET's run) or a comma list
    of steps; TARGET may be a run id or any checkpoint id of the run."""
    run = str(target).rpartition("/")[0] if "/" in str(target) else str(target)
    have = {c.step: c.canonical_id for c in list_checkpoints(run, root)}
    if not have:
        raise ConfigError(f"abr --series: run {run!r} has no checkpoints")
    if steps is None or steps == "all":
        return [have[s] for s in sorted(have)]
    items = steps.split(",") if isinstance(steps, str) else list(steps)
    try:
        want = [int(str(s).strip()) for s in items if str(s).strip()]
    except ValueError as exc:
        raise ConfigError(f"abr --series: steps must be integers or 'all': {exc}") from None
    missing = [s for s in want if s not in have]
    if missing:
        raise ConfigError(f"abr --series: run {run} has no checkpoint at steps {missing} "
                          f"(archive: {sorted(have)})", context={"missing": missing})
    return [have[s] for s in want]


def run_series(target: str, steps: str | Sequence[int] | None, cfg: AbrConfig,
               tcfg: Any = None, *, runs_root: str | Path | None = None,
               stage_modules: Mapping[str, str] | None = None, out: TextIO | None = None,
               gpumon: Any = None) -> dict[str, Any]:
    """run_abr for every listed archive checkpoint (each its own exploiter
    run); the series table -> <runs_root>/_eval/<study>/series.json plus an
    'eval' record (job 'abr', 'series') in that directory's metrics.jsonl."""
    if cfg.run_id is not None:
        raise ConfigError("abr --series: --run-id names ONE exploiter run; omit it")
    root = _runs_root(runs_root)
    targets = series_targets(target, steps, root)
    table, events = [], []
    for t in targets:
        ev = run_abr(t, cfg, tcfg, runs_root=root, stage_modules=stage_modules, out=out,
                     gpumon=gpumon)
        events.append(ev)
        h = ev["result"] or {}
        table.append({"target": t, "target_step": ev["target_step"],
                      "exploiter": ev["exploiter"], "num_players": h.get("num_players"),
                      "mean": (h.get("primary") or {}).get("mean"),
                      "lo": (h.get("primary") or {}).get("lo"),
                      "hi": (h.get("primary") or {}).get("hi"),
                      "fair": h.get("fair"), "games": h.get("games")})
    run = targets[0].rpartition("/")[0]
    key = zlib.crc32(json.dumps([targets, cfg.cycles, cfg.warm, list(cfg.sets)]).encode())
    study = f"{STUDY_PREFIX}_series_{run.replace('/', '-')}_{key & 0xFFFFFFFF:08x}"
    d = root / "_eval" / study
    summary = {"job": JOB, "study": study, "run": run, "warm": cfg.warm, "cycles": cfg.cycles,
               "primary_stream": events[0]["primary_stream"] if events else None,
               "series": table}
    ensure_dir(d)
    atomic_write_json(d / "series.json", summary)
    metrics.configure(d / "metrics.jsonl", stage="eval")
    metrics.log("eval", None, job=JOB, study=study, entrants=targets, target_step=None,
                games=sum(int(e["games"]) for e in events), series=table, warm=cfg.warm,
                cycles=cfg.cycles)
    return {**summary, "path": str(d / "series.json"), "events": events}


def format_report(ev: Mapping[str, Any]) -> str:
    """Text for the CLI (one job or a series)."""
    if "series" in ev:
        lines = [f"ABR series over {ev['run']} ({'warm' if ev['warm'] else 'fresh'}, "
                 f"{ev['cycles']} cycles; primary {ev.get('primary_stream')}):",
                 "  target_step   exploiter result [95% CI]   fair   games"]
        for t in ev["series"]:
            lines.append(f"  {t['target_step']:>11}   {_fmt(t['mean'])} [{_fmt(t['lo'])}, "
                         f"{_fmt(t['hi'])}]   {_fmt(t['fair'])}   {t['games']}")
        lines.append(f"series {ev['path']}")
        return "\n".join(lines)
    lines = [f"ABR {ev['exploiter']} vs {ev['target']} ({'warm' if ev['warm'] else 'fresh'}, "
             f"{ev['cycles_trained']} cycles; study {ev['study']}):"]
    for n, r in ev["by_players"].items():
        p = r["primary"]
        streams = ", ".join(f"{k} {_fmt(v)}" for k, v in r["streams"].items())
        lines.append(f"  {n}p: {ev['primary_stream']} {_fmt(p['mean'])} [{_fmt(p['lo'])}, "
                     f"{_fmt(p['hi'])}] (fair {_fmt(r['fair'])}) over {r['games']} games; "
                     f"{streams}")
    if ev.get("proxy_only"):
        lines.append("  (N > 2: a best-response proxy only)")
    lines.append(f"ledger {ev['ledger']}")
    return "\n".join(lines)


def _fmt(x: Any) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    return "nan" if not math.isfinite(v) else f"{v:.3f}"


__all__ = ["AbrConfig", "Exploiter", "abr_sets", "build_plan", "evaluate", "exploiter_result",
           "exploiter_run_id", "format_report", "resolve_target", "run_abr", "run_series",
           "series_targets", "study_name", "train_exploiter", "JOB"]

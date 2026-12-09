"""Forks: a NEW run seeded from any checkpoint.

  bgrl-run --run NEW --init-from SRC [--init model,refs,snapshot,optim]
           [--clock continue|reset] [--set ...]

  plan_fork(rd, game, src, sets, init=, clock=)   torch-free validation, nothing
      written: NEW must not exist; SRC resolved by core.resolve (any
      '<run>/<step>' | '<run>/latest'); the game's schema_hash must equal
      the checkpoint's; config = the parent's config AT THAT CHECKPOINT (its
      meta, else the parent run's config.json) + --set; a STRUCTURAL diff vs
      the parent -> ConfigError (the weights are loaded exactly).
  fork_run(rd, plan)    nn.checkpoint.init_from in a spawned CPU child (this
      process stays torch-free, like the cold start) writes archive/<step>
      and latest.json; then config.json, segments.json (segment 0),
      state.json with parent {ckpt_id, weights_hash} and the clocks; the
      diff vs the parent goes to config_history/0001.json and is the run's
      FIRST 'config_change' event; then event 'fork'.

Optimizer hyperparameters are re-asserted from the new config at every load
(nn.checkpoint.load_learner); seeds differ from the parent's because
derive_seed hashes the run_id. Every later checkpoint of NEW carries the
lineage too (train writes state.parent into meta.json).
"""

from __future__ import annotations

import dataclasses
import logging
import multiprocessing as mp
import os
import shutil
import sys
from dataclasses import dataclass
from typing import Any, Sequence

from bgrl.core import metrics
from bgrl.core.config import apply_overrides, from_dict, to_dict
from bgrl.core.errors import BgrlError, ConfigError, InfraError, SchemaError
from bgrl.core.game import load_game
from bgrl.core.io import read_json
from bgrl.core.resolve import Resolved, resolve
from bgrl.runtime.config import RunConfig, game_schema_hash, init_run_dir
from bgrl.runtime.configchange import STRUCTURAL, classes, classify
from bgrl.runtime.rundir import RunDir, RunState

log = logging.getLogger("bgrl.fork")

# mirrors bgrl.nn.checkpoint.COMPONENTS / DEFAULT_INIT / CLOCK_MODES (the driver
# must not import torch; a unit test asserts they agree)
FORK_COMPONENTS = ("model", "refs", "snapshot", "optim")
DEFAULT_INIT = ("model", "refs", "snapshot")
CLOCK_MODES = ("continue", "reset")
ARCHIVED_PREFIX = "_archived_"


def parse_init(spec: str | Sequence[str] | None) -> tuple[str, ...]:
    """--init 'model,refs' -> ('model', 'refs') in canonical order; None ->
    the default (model, refs, snapshot). Unknown names or no 'model' ->
    ConfigError."""
    if spec is None:
        return DEFAULT_INIT
    items = [s.strip() for s in (spec.split(",") if isinstance(spec, str) else spec)]
    items = [s for s in items if s]
    unknown = sorted(set(items) - set(FORK_COMPONENTS))
    if unknown:
        raise ConfigError(f"--init: unknown components {unknown} (known: "
                          f"{list(FORK_COMPONENTS)})")
    if "model" not in items:
        raise ConfigError("--init must include 'model' (a fork starts from the parent's "
                          "weights; the other components are rebuilt from them)")
    return tuple(c for c in FORK_COMPONENTS if c in items)


def is_empty_run(rd: RunDir) -> bool:
    """True when runs/<NEW> does not exist or holds only _archived_* (--fresh)."""
    if not rd.path.is_dir():
        return True
    return all(p.name.startswith(ARCHIVED_PREFIX) for p in rd.path.iterdir())


def parent_config(r: Resolved) -> RunConfig:
    """The parent's RunConfig at the checkpoint: meta['config'] (written by
    the train stage), else the parent run's current config.json."""
    d = r.meta.get("config")
    if not isinstance(d, dict) and r.path is not None:
        p = r.path.parent.parent / "config.json"
        if p.exists():
            d = read_json(p)
    if not isinstance(d, dict):
        raise ConfigError(f"--init-from {r.canonical_id}: no config in its meta.json and no "
                          f"config.json in the parent run", context={"src": r.canonical_id})
    return from_dict(RunConfig, d)


def _parent_schema(r: Resolved) -> str | None:
    if r.meta.get("schema_hash"):
        return str(r.meta["schema_hash"])
    if r.path is not None:
        st = r.path.parent.parent / "state.json"
        if st.exists():
            return read_json(st).get("schema_hash")
    return None


@dataclass(frozen=True)
class ForkPlan:
    game: str
    src: str                        # canonical parent checkpoint id
    src_dir: str
    parent: dict                    # {ckpt_id, weights_hash}
    parent_cfg: RunConfig
    cfg: RunConfig
    rows: list                      # diff vs the parent (configchange.classify rows)
    components: tuple[str, ...]
    clock: str


def plan_fork(rd: RunDir, game: str, src: str, sets: Sequence[str] = (), *,
              init: str | Sequence[str] | None = None, clock: str | None = None
              ) -> ForkPlan:
    """Validate a fork; writes nothing (module docstring)."""
    comps = parse_init(init)
    clock = clock or "continue"
    if clock not in CLOCK_MODES:
        raise ConfigError(f"--clock must be one of {CLOCK_MODES}, got {clock!r}")
    if not is_empty_run(rd):
        raise ConfigError(f"--init-from: run {rd.run_id} already exists at {rd.path}; a fork "
                          f"needs a NEW run id (or --fresh to move the old one aside). To "
                          f"resume the fork, drop --init-from / --init / --clock",
                          context={"run": rd.run_id})
    r = resolve(src, rd.runs_root)
    if r.kind != "run" or r.path is None:
        raise ConfigError(f"--init-from {src!r} is not a checkpoint id ('<run>/<step>' or "
                          f"'<run>/latest'); bot ids cannot seed a run",
                          context={"src": src})
    if r.run_id == rd.run_id:
        raise ConfigError(f"--init-from {src!r}: a run cannot fork into itself")
    gm = load_game(game)
    mine, theirs = game_schema_hash(gm), _parent_schema(r)
    if theirs is not None and theirs != mine:
        raise SchemaError(f"--init-from {r.canonical_id}: schema_hash {str(theirs)[:16]} != "
                          f"game {game}'s {mine[:16]} (STRUCTURAL: a fork loads the parent's "
                          f"weights exactly)",
                          context={"checkpoint": theirs, "game": mine})
    parent_cfg = parent_config(r)
    cfg = apply_overrides(parent_cfg, list(sets))
    rows = classify(parent_cfg, cfg, gm)
    bad = [x for x in rows if x["class"] == STRUCTURAL]
    if bad:
        shown = ", ".join(f"{x['path']} ({x['old']!r} -> {x['new']!r})" for x in bad)
        raise ConfigError(f"--init-from {r.canonical_id}: STRUCTURAL change vs the parent "
                          f"refused: {shown}. A fork loads the parent's weights "
                          f"exactly; a new architecture needs a fresh run",
                          context={"fields": [x["path"] for x in bad]})
    parent = {"ckpt_id": r.canonical_id, "weights_hash": r.weights_hash}
    return ForkPlan(game=game, src=r.canonical_id, src_dir=str(r.path), parent=parent,
                    parent_cfg=parent_cfg, cfg=cfg, rows=rows, components=comps, clock=clock)


def init_process(src_dir: str, components: Sequence[str], run_dir: str, clock: str,
                 meta_extra: dict) -> None:
    """Spawn target: nn.checkpoint.init_from on the CPU. Exit 0 / 2 / 3."""
    metrics.setup_logging("fork")
    code = 0
    try:
        from bgrl.nn import checkpoint as ck
        ck.init_from(src_dir, components, run_dir, clock, meta_extra=meta_extra)
    except (ConfigError, SchemaError) as exc:
        log.error("fork refused: %s", exc)
        code = 2
    except BgrlError as exc:
        log.error("fork failed: %s", exc)
        code = 3
    sys.exit(code)


def _run_init(plan: ForkPlan, rd: RunDir, meta_extra: dict, timeout_s: float) -> None:
    ctx = mp.get_context("spawn")
    p = ctx.Process(target=init_process, name="bgrl-fork-init",
                    args=(plan.src_dir, list(plan.components), str(rd.path), plan.clock,
                          meta_extra))
    old = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"     # not "": on Windows that unsets the variable
    try:
        p.start()
    finally:
        if old is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join(5.0)
        raise InfraError("fork init timed out", context={"timeout_s": timeout_s})
    if p.exitcode == 2:
        raise ConfigError("fork init refused (see the log above)")
    if p.exitcode != 0:
        raise InfraError(f"fork init failed (exit {p.exitcode})")


def cycles_completed(clocks: dict) -> int:
    """state.json 'cycle' (cycles completed) for a fork's clocks: a trained
    checkpoint (step > 0) was written IN cycle clocks.cycle, so the fork
    continues with the next one, as the parent would have; an untrained
    archive/0 (or --clock reset) starts at its own cycle value."""
    c = int(clocks.get("cycle", 0))
    return c + 1 if int(clocks.get("step", 0)) > 0 else c


def fork_run(rd: RunDir, plan: ForkPlan, *, timeout_s: float = 600.0) -> RunState:
    """Create NEW from a validated plan (module docstring). On a failed init
    what this call created is removed again (NEW was empty, plan_fork
    checked; _archived_* is never touched), so the command can be retried."""
    if not is_empty_run(rd):
        raise ConfigError(f"run {rd.run_id} already exists at {rd.path}")
    existed = rd.path.is_dir()
    meta_extra = {"run_id": rd.run_id, "game": plan.game, "config": to_dict(plan.cfg),
                  "config_segment": 0, "parent": dict(plan.parent)}
    try:
        _run_init(plan, rd, meta_extra, timeout_s)
    except BaseException:
        if not existed:
            shutil.rmtree(rd.path, ignore_errors=True)
        elif rd.path.is_dir():
            for p in rd.path.iterdir():
                if p.name.startswith(ARCHIVED_PREFIX):
                    continue
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
        raise
    ck_meta = read_json(rd.checkpoint_dir(rd.latest_step()) / "meta.json")
    clocks = {k: int(v) for k, v in dict(ck_meta.get("clocks") or {}).items()}
    st = init_run_dir(rd, plan.game, plan.cfg)
    st = rd.write_state(dataclasses.replace(st, parent=dict(plan.parent),
                                            cycle=cycles_completed(clocks)))
    metrics.configure(rd.metrics_path, stage="run")
    at = {"cycle": st.cycle, "step": int(clocks.get("step", 0))}
    if plan.rows:
        rd.append_config_history(to_dict(plan.parent_cfg), plan.rows, at)
    metrics.log("event", None, name="config_change", diff=plan.rows, classes=classes(plan.rows),
                clocks={**clocks, "cycle": st.cycle}, config_segment=0, parent=plan.src,
                fork=True)
    metrics.log("event", None, name="fork", parent=dict(plan.parent),
                components=list(plan.components), clock=plan.clock,
                ckpt_step=int(ck_meta.get("step", 0)), clocks=clocks, cycle=st.cycle,
                weights_hash=ck_meta.get("weights_hash"))
    log.info("forked %s from %s (%s, clock %s) at step %s", rd.run_id, plan.src,
             ",".join(plan.components), plan.clock, ck_meta.get("step"))
    return st


__all__ = ["ForkPlan", "plan_fork", "fork_run", "parse_init", "parent_config",
           "is_empty_run", "cycles_completed", "init_process", "FORK_COMPONENTS",
           "DEFAULT_INIT", "CLOCK_MODES"]

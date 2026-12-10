"""Run driver `bgrl-run`.

  bgrl-run [--run-file F.json] [--game mod:GAME] [--run ID] --cycles N
           [--fresh] [--set k=v ...] [--skip-selfplay-first] [--runs-root PATH]
           [--no-mini-eval] [--no-dash]
           [--init-from CKPT [--init model,refs,snapshot,optim]
            [--clock continue|reset]] [--rollback-to STEP [--dry-run]]

--run-file F.json supplies --game, --run and --set from a file
(runtime.runfile); the command line wins, and its --set is applied
after the file's. From there on a run file is the same as typing those
flags: new run, resume and fork apply it through the paths below. Once the
run is open the file is copied to <run>/run_file.json; an invocation
without --run-file leaves that copy alone.

--init-from forks a NEW run from any checkpoint id (runtime.fork):
config = the parent's at that checkpoint + --set, a
STRUCTURAL diff refused, archive/<step> + latest.json written by
nn.checkpoint.init_from in a spawned child, lineage in state.json and the
checkpoint meta, the diff vs the parent as the first 'config_change' event.
Rerunning the same command without --init-from resumes the fork.

--rollback-to STEP rewinds the SAME run to archive/STEP first
(runtime.rollback: later checkpoints, the shards they generated and their
cycles' mini-evals are moved to _rollback/<stamp>/, state.json and the
latest pointers are rewritten, a 'rollback' event makes the cycle report
drop the discarded rows); --dry-run prints the plan only.

per cycle:  selfplay (subprocess) -> train (subprocess) -> mini-eval
(subprocess bgrl.eval.mini when eval.enabled and not --no-mini-eval;
a failure is reported and the run CONTINUES: it is a diagnostic) -> dash
(subprocess bgrl.dash.stage, only when dash.enabled, cycle % dash.every == 0
and not --no-dash: the dashboard's checkpoint jobs for the newest
checkpoint, CPU only; non-fatal like the mini-eval) -> report
(in-process, runtime.report: cycle table, alarms). After the dash stage the
driver logs event 'cycle_time' {cycle, eval_s, dash_s}: the wall seconds of
the two stages, null for one that did not run (a failed stage did run). The
round and epoch events already time self-play and training. Each stage is
`python -u -m <module> --run-dir D --round R --cycle C` with a tee to
logs/<stage>_<cycle:04d>.log. A non-zero stage exit stops the run with a
one-line reason; every artifact stays in place and state.json is not
advanced for that cycle.

New run: config = defaults + the game's `defaults` + --set; state.json,
segments.json (segment 0). Existing run (resume, the default): config.json
+ --set, through runtime.configchange: a
STRUCTURAL change is refused before anything is written; any other change
goes to config_history/NNNN.json and event 'config_change' {diff, classes,
clocks}; a DATA change opens a new config segment right away (the train
stage would otherwise refuse the old shards of the "same" segment), and
with --skip-selfplay-first it is refused (the new segment has no shard).

PAUSE: before each cycle the driver checks for the file runs/<id>/PAUSE; if
present it is DELETED and the driver exits 0 ("PAUSED before cycle N"), so
`touch runs/<id>/PAUSE` stops a run cleanly after its current cycle and the
same command resumes it.

CODE: every invocation writes runs/<id>/code.json (game and bgrl code
fingerprints, runtime.codehash) and logs 'code_change' when the code
differs from the previous invocation; each stage logs 'code_drift' when the
code it imports differs from code.json (an edit while the run trains).

--fresh MOVES runs/<id>/* (except _archived_*) into
runs/<id>/_archived_<stamp>/; nothing is deleted.

This process NEVER imports torch (asserted in tests): the latest pointer
and checkpoint meta are JSON.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence, TextIO

import numpy as np

from bgrl.core import metrics
from bgrl.core.config import apply_overrides
from bgrl.core.errors import BgrlError, ConfigError, InfraError, SchemaError
from bgrl.core.game import load_game, read_game_time
from bgrl.core.io import atomic_write_json, with_retry
from bgrl.runtime.config import (RunConfig, checkpoint_clocks, fresh_config, game_config,
                                 game_schema_hash, hashes, init_run_dir, load_run_config,
                                 stage_clocks)
from bgrl.runtime import report
from bgrl.runtime.configchange import apply_change, require_shards
from bgrl.runtime.fork import fork_run, plan_fork
from bgrl.runtime.codehash import record_at_start
from bgrl.runtime.gpumon import GpuMonitor
from bgrl.runtime.mixture import SpecMixture
from bgrl.runtime.rollback import apply_rollback, plan_rollback
from bgrl.runtime.rundir import RunDir, now_iso
from bgrl.runtime.runfile import RunFile, load_run_file
from bgrl.runtime.stage import run_stage

log = logging.getLogger("bgrl.run")

# "dash" is launched by module string only: runtime never imports bgrl.dash
# (layering: the dashboard sits on top of everything).
STAGE_MODULES = {"selfplay": "bgrl.runtime.selfplay", "train": "bgrl.runtime.train",
                 "mini_eval": "bgrl.eval.mini", "dash": "bgrl.dash.stage"}
DASH_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
ARCHIVED_PREFIX = "_archived_"
PAUSE_FILE = "PAUSE"
EXIT_OK, EXIT_CONFIG, EXIT_INFRA = 0, 2, 3


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bgrl-run", description="selfplay -> train cycles")
    ap.add_argument("--run-file", default=None, metavar="F.json",
                    help="JSON {game, run, set: {dotted.key: value}, _doc, tags}: the defaults "
                         "for --game, --run and --set; copied to <run>/run_file.json")
    ap.add_argument("--game", default=None, help="'module:attr' of the GameModule (required "
                                                 "unless the run file has it)")
    ap.add_argument("--run", default=None, help="run id (directory under runs_root; required "
                                                "unless the run file has it)")
    ap.add_argument("--cycles", type=int, required=True, help="cycles to run now")
    ap.add_argument("--fresh", action="store_true",
                    help="move an existing run aside (_archived_<stamp>/) and start over")
    ap.add_argument("--set", action="append", default=[], metavar="PATH=VALUE",
                    help="config override (repeatable), e.g. learner.lr=3e-4; "
                         "applied after the run file's \"set\"")
    ap.add_argument("--skip-selfplay-first", action="store_true",
                    help="first cycle trains on the existing shards")
    ap.add_argument("--runs-root", default=None, help="runs root (default $BGRL_RUNS, else runs/ beside the bgrl checkout)")
    ap.add_argument("--init-from", default=None,
                    help="fork a NEW run from a checkpoint id ('<run>/<step>', '<run>/latest')")
    ap.add_argument("--init", default=None,
                    help="components copied from the parent: model,refs,snapshot,optim "
                         "(default model,refs,snapshot; the rest is rebuilt from the model)")
    ap.add_argument("--clock", choices=("continue", "reset"), default=None,
                    help="fork clocks: keep the parent's step/epoch/cycle (continue, default) "
                         "or start at 0 (reset)")
    ap.add_argument("--no-mini-eval", action="store_true",
                    help="skip the per-cycle mini-eval for this invocation")
    ap.add_argument("--no-dash", action="store_true",
                    help="skip the dashboard's checkpoint-job stage (dash.enabled) for this "
                         "invocation")
    ap.add_argument("--rollback-to", type=int, default=None, metavar="STEP",
                    help="rewind this run to checkpoint archive/STEP before running "
                         "(discarded checkpoints / shards / mini-evals are MOVED to "
                         "_rollback/; see runtime.rollback); combine with --cycles 0 to "
                         "only roll back, and with --skip-selfplay-first to retrain on the "
                         "kept shard")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --rollback-to: print the plan and change nothing")
    return ap


def apply_run_file(a: argparse.Namespace) -> RunFile | None:
    """Fill a.game / a.run and prepend the file's overrides to a.set (the
    command line wins). ConfigError when the game or run id is in neither."""
    rf = load_run_file(a.run_file) if a.run_file is not None else None
    if rf is not None:
        a.game = a.game or rf.game
        a.run = a.run or rf.run
        a.set = rf.sets + a.set
    missing = [k for k in ("game", "run") if not getattr(a, k)]
    if missing:
        where = "" if rf is None else f" and {rf.path} has no {' / '.join(map(repr, missing))}"
        raise ConfigError(f"{', '.join('--' + k for k in missing)} not given{where}")
    return rf


# ----------------------------------------------------------------------------
# run directory lifecycle
# ----------------------------------------------------------------------------
def prepare_fresh(rd: RunDir) -> Path | None:
    """Move every entry of the run dir except _archived_* into a new
    _archived_<stamp>/ (MOVE, never delete). None when there was nothing."""
    if not rd.path.is_dir():
        return None
    entries = [p for p in rd.path.iterdir() if not p.name.startswith(ARCHIVED_PREFIX)]
    if not entries:
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = rd.path / f"{ARCHIVED_PREFIX}{stamp}"
    n = 1
    while dest.exists():
        n += 1
        dest = rd.path / f"{ARCHIVED_PREFIX}{stamp}_{n}"
    dest.mkdir()
    for p in entries:
        with_retry(lambda p=p: os.replace(p, dest / p.name), what=f"move {p}")
    return dest


def open_run(rd: RunDir, game: str, sets: Sequence[str], *, skip_selfplay_first: bool = False
             ) -> tuple[RunConfig, Any, bool]:
    """(config, state, created). A new run is initialised; an existing one
    gets --set applied through configchange.apply_change (STRUCTURAL
    refused before any write; DATA opens a segment; history + event)."""
    gm = load_game(game)
    st = rd.read_state()
    if st is None:
        cfg = fresh_config(gm, list(sets))
        st = init_run_dir(rd, game, cfg)
        metrics.configure(rd.metrics_path, stage="run")
        metrics.log("event", None, name="fresh", run=rd.run_id, game=game,
                    sets=list(sets), data_hash=hashes(cfg, gm)[0])
        return cfg, st, True
    metrics.configure(rd.metrics_path, stage="run")
    if st.game != game:
        raise ConfigError(f"run {rd.run_id} plays {st.game}, not {game} (use a new run id "
                          f"or --fresh)", context={"run_game": st.game, "game": game})
    got = game_schema_hash(gm)
    if got != st.schema_hash:
        raise SchemaError(f"game {game} schema_hash {got[:16]} != run's {st.schema_hash[:16]} "
                          f"(STRUCTURAL: fork into a new run with --init-from)",
                          context={"game": got, "run": st.schema_hash})
    old = load_run_config(rd.config_json)
    cfg = apply_overrides(old, list(sets))
    ck = checkpoint_clocks(rd.path)
    st = apply_change(rd, st, old, cfg, gm, clocks={**ck, "cycle": st.cycle},
                      skip_selfplay_first=skip_selfplay_first).state
    metrics.log("event", None, name="resume", clocks={**ck, "cycle": st.cycle},
                round=rd.next_round(), config_segment=st.config_segment)
    return cfg, st, False


def write_clocks(rd: RunDir, cycle: int) -> dict:
    """runs/<id>/clocks.json: the clock values stages evaluate schedules at
    -- step/epoch from the latest checkpoint, cycle here."""
    c = {**checkpoint_clocks(rd.path), "cycle": int(cycle)}
    atomic_write_json(rd.clocks_json, c)
    return c


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def open_fork(rd: RunDir, a: argparse.Namespace) -> tuple[RunConfig, Any]:
    """--init-from: create NEW as a fork (runtime.fork). Validation
    (STRUCTURAL diff, schema, NEW exists) happens before anything is written."""
    plan = plan_fork(rd, a.game, a.init_from, a.set, init=a.init, clock=a.clock)
    if a.skip_selfplay_first:
        raise ConfigError("--skip-selfplay-first: a fork has no shard to train on yet")
    st = fork_run(rd, plan)
    return plan.cfg, st


def check_run_aux(game: str, cfg: RunConfig) -> None:
    """Every model.aux head must have a target the train stage can build;
    refused here, before any self-play."""
    from bgrl.learn.aux_targets import check_aux_names
    from bgrl.nn.model_config import aux_specs
    names = [a.name for a in aux_specs(cfg.model.aux)]
    if names:
        check_aux_names(load_game(game), names)


def check_run_time(game: str, cfg: RunConfig, clocks: Any) -> list[str]:
    """ConfigError when learner.time_unit 'game' meets a game without
    game_time, before any self-play. Returns warnings for the console."""
    lc = cfg.learner
    if lc.time_unit == "game":
        gm = load_game(game)
        game_cfg = game_config(gm, cfg)
        rng = np.random.default_rng(0)
        _, _, spec = SpecMixture.from_config(cfg.selfplay.specs, gm).draw_spec(
            rng, game_cfg, clocks)
        if read_game_time(gm.new_state(spec, 0, game_cfg)) is None:
            raise ConfigError(f"learner.time_unit 'game': the states of {gm.name!r} have no "
                              f"game_time (docs/topics/long_games.md, \"A game clock\")",
                              context={"field": "learner.time_unit"})
    seat = sorted(s for s, f in (cfg.model.value_family or {}).items() if f == "seat_vector")
    if lc.gamma < 1.0 and seat:
        return [f"learner.gamma is {lc.gamma}, but the seat_vector value heads {seat} learn "
                f"undiscounted results: advantages will be biased. Use gamma 1 or another "
                f"value family"]
    return []


def make_gpumon(cfg: RunConfig) -> GpuMonitor:
    """The driver's GPU counter sampler; tests replace this."""
    g = cfg.gpumon
    return GpuMonitor(g.interval_s, timeout_s=g.timeout_s, enabled=g.enabled)


def _log_gpu(mon: GpuMonitor, stage: str, cycle: int, round_: int | None) -> None:
    s = mon.take()
    if s is not None:
        metrics.log("event", None, name="gpu", stage=stage, cycle=cycle, round=round_, **s)


def run_cycles(rd: RunDir, cfg: RunConfig, n_cycles: int, *, skip_first: bool,
               stage_modules: Mapping[str, str], out: TextIO,
               gpumon: GpuMonitor | None = None, mini_eval: bool = True,
               dash: bool = True) -> int:
    st = rd.read_state()
    since = st.cycle
    hooks = getattr(load_game(st.game), "hooks", None)
    game_columns = getattr(hooks, "cycle_report_columns", None) or ()
    mon = (gpumon or make_gpumon(cfg)).start()
    try:
        for i in range(n_cycles):
            st = rd.read_state()
            cycle = st.cycle
            if take_pause(rd):
                out.write(f"PAUSED before cycle {cycle}: {rd.path / PAUSE_FILE} was found "
                          f"(and removed); rerun the same command to resume\n")
                out.flush()
                metrics.log("event", None, name="paused", cycle=cycle, at=now_iso())
                break
            do_selfplay = not (skip_first and i == 0)
            round_ = rd.next_round() if do_selfplay else None
            write_clocks(rd, cycle)
            common = ["--run-dir", str(rd.path), "--cycle", str(cycle)]
            if do_selfplay:
                rc = run_stage(stage_modules["selfplay"], common + ["--round", str(round_)],
                               rd.stage_log("selfplay", cycle), echo=out)
                _log_gpu(mon, "selfplay", cycle, round_)
                if rc != 0:
                    return _stop(rd, out, "selfplay", rc, cycle, round_)
            train_args = common + (["--round", str(round_)] if round_ is not None else [])
            rc = run_stage(stage_modules["train"], train_args, rd.stage_log("train", cycle),
                           echo=out)
            _log_gpu(mon, "train", cycle, round_)
            if rc != 0:
                return _stop(rd, out, "train", rc, cycle, round_)
            eval_s = dash_s = None
            if mini_eval and cfg.eval.enabled:
                t0 = time.monotonic()
                rc = run_stage(stage_modules["mini_eval"], common,
                               rd.stage_log("mini_eval", cycle), echo=out)
                eval_s = time.monotonic() - t0
                if rc != 0:
                    out.write(f"WARNING: mini-eval exited {rc} in cycle {cycle}; the run "
                              f"continues; see {rd.stage_log('mini_eval', cycle)}\n")
                    metrics.log("event", None, name="stage_fail", stage="mini_eval", exit=rc,
                                cycle=cycle, round=round_, at=now_iso())
            if dash and cfg.dash.enabled and cycle % cfg.dash.every == 0:
                t0 = time.monotonic()
                run_dash_stage(rd, cfg, cycle, round_, stage_modules["dash"], out)
                dash_s = time.monotonic() - t0
            metrics.log("event", None, name="cycle_time", cycle=cycle, eval_s=eval_s,
                        dash_s=dash_s)
            st = rd.read_state()
            st = rd.write_state(dataclasses.replace(
                st, cycle=cycle + 1, round=(round_ + 1) if round_ is not None else st.round))
            removed = rd.prune(cfg.retention.keep_shards)
            if removed:
                log.info("pruned %s", [p.name for p in removed])
            out.write(report.cycle_report(rd.metrics_path, cycle, since_cycle=since,
                                          alarms_cfg=cfg.report.alarms,
                                          game_columns=game_columns) + "\n")
            out.flush()
    finally:
        mon.stop()
    return EXIT_OK


def run_dash_stage(rd: RunDir, cfg: RunConfig, cycle: int, round_: int | None, module: str,
                   out: TextIO) -> int:
    """The opt-in dashboard stage: the checkpoint jobs of the newest
    checkpoint, CPU only (CUDA hidden, threads capped), while self-play is
    idle. NON-FATAL like the mini-eval: a failure is a warning plus a
    'stage_fail' event and the run continues."""
    env = {"CUDA_VISIBLE_DEVICES": "-1",       # not "": on Windows that unsets the variable
           **{v: str(cfg.dash.threads) for v in DASH_THREAD_VARS}}
    args = ["--run-dir", str(rd.path), "--cycle", str(cycle),
            "--jobs", ",".join(cfg.dash.jobs), "--threads", str(cfg.dash.threads)]
    rc = run_stage(module, args, rd.stage_log("dash", cycle), env=env, echo=out)
    if rc != 0:
        out.write(f"WARNING: dash stage exited {rc} in cycle {cycle}; the run continues; "
                  f"see {rd.stage_log('dash', cycle)}\n")
        metrics.log("event", None, name="stage_fail", stage="dash", exit=rc, cycle=cycle,
                    round=round_, at=now_iso())
    return rc


def take_pause(rd: RunDir) -> bool:
    """True (and the PAUSE file removed) when runs/<id>/PAUSE exists."""
    p = rd.path / PAUSE_FILE
    if not p.exists():
        return False
    with_retry(lambda: p.unlink(missing_ok=True))
    return True


def _stop(rd: RunDir, out: TextIO, stage: str, rc: int, cycle: int, round_: int | None) -> int:
    reason = {2: "schema/config refusal", 3: "infrastructure failure",
              4: "abandoned games over the limit"}.get(rc, "failed")
    line = (f"STOPPED: {stage} stage exited {rc} ({reason}) in cycle {cycle}"
            + (f", round {round_}" if round_ is not None else "")
            + f"; see {rd.stage_log(stage, cycle)}")
    out.write(line + "\n")
    out.flush()
    metrics.log("event", None, name="stage_fail", stage=stage, exit=rc, cycle=cycle,
                round=round_, at=now_iso())
    return rc


def main(argv: Sequence[str] | None = None, *, stage_modules: Mapping[str, str] | None = None,
         out: TextIO | None = None, gpumon: GpuMonitor | None = None) -> int:
    out = sys.stdout if out is None else out
    a = build_parser().parse_args(argv)
    metrics.setup_logging("run")
    if a.cycles < 0:
        out.write("--cycles must be >= 0\n")
        return EXIT_CONFIG
    modules = {**STAGE_MODULES, **dict(stage_modules or {})}
    try:
        run_file = apply_run_file(a)
        rd = RunDir(a.run, a.runs_root)
        if a.init_from is None and (a.init is not None or a.clock is not None):
            raise ConfigError("--init / --clock apply only with --init-from (a fork)")
        if a.rollback_to is not None:
            if a.init_from is not None or a.fresh:
                raise ConfigError("--rollback-to cannot be combined with --init-from / --fresh")
            if rd.read_state() is None:
                raise ConfigError(f"--rollback-to: run {rd.run_id} does not exist")
            plan = plan_rollback(rd, int(a.rollback_to))
            out.write(plan.describe() + "\n")
            if a.dry_run:
                out.write("--dry-run: nothing changed\n")
                return EXIT_OK
            dest = apply_rollback(rd, plan)
            out.write(f"rolled back; discarded files are in {dest}\n")
        elif a.dry_run:
            raise ConfigError("--dry-run applies only with --rollback-to")
        if a.fresh:
            moved = prepare_fresh(rd)
            if moved is not None:
                out.write(f"--fresh: previous run moved to {moved}\n")
        if a.init_from is not None:
            cfg, st = open_fork(rd, a)
            created, how = True, f"forked from {st.parent['ckpt_id']}"
        else:
            cfg, st, created = open_run(rd, a.game, a.set,
                                        skip_selfplay_first=a.skip_selfplay_first)
            how = "new" if created else "resumed"
        if run_file is not None:                # after open: a refused change copies nothing
            run_file.save_copy(rd.run_file_json)
        if a.skip_selfplay_first:
            require_shards(rd, st)
        check_run_aux(st.game, cfg)
        for note in check_run_time(st.game, cfg, stage_clocks(rd)):
            out.write(f"WARNING: {note}\n")
        metrics.configure(rd.metrics_path, stage="run")
        changed = record_at_start(rd.path, st.game)
        if changed and not created:
            out.write(f"NOTE: the code of {changed} changed since the previous invocation of "
                      f"this run (event 'code_change' in metrics.jsonl)\n")
        out.write(f"run {rd.run_id} ({how}) at {rd.path}: "
                  f"cycle {st.cycle}, next round {rd.next_round()}, segment "
                  f"{st.config_segment}\n")
        since = st.cycle
        rc = run_cycles(rd, cfg, a.cycles, skip_first=a.skip_selfplay_first,
                        stage_modules=modules, out=out, gpumon=gpumon,
                        mini_eval=not a.no_mini_eval, dash=not a.no_dash)
    except (ConfigError, SchemaError) as exc:
        out.write(f"REFUSED: {type(exc).__name__}: {exc}\n")
        return EXIT_CONFIG
    except (InfraError, BgrlError) as exc:
        out.write(f"FAILED: {type(exc).__name__}: {exc}\n")
        return EXIT_INFRA
    out.write(report.footer(rd, since) + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["main", "build_parser", "apply_run_file", "prepare_fresh", "open_run", "run_cycles",
           "write_clocks", "make_gpumon", "take_pause", "run_dash_stage", "STAGE_MODULES",
           "PAUSE_FILE"]

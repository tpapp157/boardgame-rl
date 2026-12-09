"""The bgrl-run 'dash' stage.

    python -u -m bgrl.dash.stage --run-dir D --cycle C [--jobs probe,...] [--threads N]

Launched by the run driver (runtime.run.run_dash_stage, by module string)
after the mini-eval when dash.enabled, while self-play is idle. It computes
the missing checkpoint-job results of the run's NEWEST archived checkpoint
(dash.jobs.run_compute; older gaps are `bgrl-dash compute RUN --missing`):

  * CPU only: the analysis CPU guard runs first (CUDA_VISIBLE_DEVICES=-1,
    CUDA asserted unavailable, threads capped);
  * the store is the dashboard's (<runs_root>/_dash/<pkg>/, or
    $BGRL_DASH_STORE), so `bgrl-dash serve` sees the results;
  * when a manual `bgrl-dash compute` holds the job lock, the stage SKIPS
    with a note (exit 0) instead of waiting: the cycle must not stall.

Exit codes: 0 done / skipped / nothing to do, 1 a job failed on the
checkpoint, 2 config (unknown job, not a run dir). The driver treats any
non-zero exit as a warning (stage_fail event) and the run continues.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bgrl.dash.stage",
                                 description="dashboard checkpoint jobs for a run's newest "
                                             "checkpoint")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--cycle", type=int, default=None)
    ap.add_argument("--round", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--jobs", default="", help="comma-separated job names (default: all)")
    ap.add_argument("--threads", type=int, default=4)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    from bgrl.analysis.cpu import cpu_guard
    guard = cpu_guard(gpu=False, threads=a.threads)        # first: before any torch import
    from bgrl.core.errors import ConfigError
    from bgrl.dash import computed, jobs
    from bgrl.dash.meta import run_meta
    from bgrl.dash.store import Store
    path = Path(a.run_dir)
    meta = run_meta(path)
    if meta is None:
        print(f"dash stage: {path} is not a run dir (no state.json)", flush=True)
        return 2
    names = [j for j in a.jobs.split(",") if j] or None
    try:
        names = jobs.check_jobs(names)
    except ConfigError as exc:
        print(f"dash stage: {exc}", flush=True)
        return 2
    index = computed.ckpt_index(path)
    if not index:
        print("dash stage: no archived checkpoint yet; nothing to compute", flush=True)
        return 0
    step = max(index)
    store = Store(path.parent, meta.pkg).ensure()
    print(f"dash stage: {meta.run_id} cycle {a.cycle}, checkpoint {step}, jobs "
          f"{', '.join(names)}, device {guard.device}, {guard.threads} threads, store "
          f"{store.root}", flush=True)
    try:
        st = jobs.run_compute(store, meta, jobs=names, steps=[step], guard=guard,
                              out=lambda s: print(s, flush=True))
    except jobs.LockHeld as exc:
        print(f"dash stage: skipped: {exc.args[0]}", flush=True)
        return 0
    except ConfigError as exc:                 # e.g. no shard to build the probe set from
        print(f"dash stage: {exc}", flush=True)
        return 2
    print(f"dash stage: {st['done']} computed, {st['skipped']} already there, "
          f"{st['failed']} failed", flush=True)
    return 0 if not st["failed"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = ["main", "build_parser"]

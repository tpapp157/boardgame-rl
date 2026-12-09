"""Train stage: shard window selection, refusal of foreign shards, learner
epochs, checkpoint.

  python -m bgrl.runtime.train --run-dir D --round N [--cycle C]
  python -m bgrl.runtime.train --run-dir D --cold-start

Module scope is TORCH-FREE (the layering check imports every runtime
module); torch, the learner and checkpoint IO are imported inside the
functions that run in the stage process. The run driver never imports
this module's torch paths.

Exit codes: 0 ok, 2 SchemaError / ConfigError (incl. refused shards),
3 InfraError (no shard to train on, no rows, IO).

Cold start: before the first self-play round a fresh
model is saved as archive/00000000 (CPU, seeded from the run id), the
generator of round 0; the first epoch then loads it, so the learner adopts
the generating model instead of training off-policy from a different init.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from bgrl.core import metrics
from bgrl.core.config import diff, from_dict, to_dict
from bgrl.core.errors import BgrlError, ConfigError, InfraError, SchemaError
from bgrl.core.game import load_game
from bgrl.core.records import ShardReader
from bgrl.core.rng import derive
from bgrl.learn.targets import zero_weight_streams
from bgrl.runtime.config import (RunConfig, game_cfg_cls, hashes, load_run_config,
                                 stage_clocks)
from bgrl.runtime.configchange import mixable_segments
from bgrl.runtime.codehash import check_stage
from bgrl.runtime.rundir import RunDir, shard_round

log = logging.getLogger("bgrl.train")

EXIT_OK, EXIT_CONFIG, EXIT_INFRA = 0, 2, 3
STAGE = "train"


# ----------------------------------------------------------------------------
# shard window (torch-free)
# ----------------------------------------------------------------------------
def select_shards(rd: RunDir, cfg: RunConfig, config_segment: int, *,
                  n: int | None = None) -> list[Path]:
    """The newest `n` (default learner.window_shards) FINISHED shards whose
    header config_segment == config_segment; with learner.cross_segment also
    the earlier segments reachable over boundaries whose DATA fields are all
    declared compatible (configchange.mixable_segments). '.partial'
    files are never listed. Oldest first."""
    n = cfg.learner.window_shards if n is None else int(n)
    if cfg.learner.cross_segment:
        segs = set(mixable_segments(rd, int(config_segment)))
        shards = [p for p in rd.finished_shards()
                  if ShardReader(p).header.get("config_segment") in segs]
    else:
        shards = rd.finished_shards(int(config_segment))
    return shards[-n:] if n > 0 else []


def _segment_hashes(rd: RunDir) -> dict[int, str]:
    return {int(s["config_segment"]): str(s["data_hash"]) for s in rd.read_segments()
            if "data_hash" in s}


def expected_header(rd: RunDir, cfg: RunConfig, gm: Any) -> dict[str, Any]:
    st = rd.read_state()
    if st is None:
        raise ConfigError(f"run {rd.run_id}: no state.json (start it with bgrl-run)")
    data_hash, _ = hashes(cfg, gm)
    return {"schema_hash": st.schema_hash, "data_hash": data_hash, "game": st.game}


def _differing_fields(rd: RunDir, gm: Any, cfg: RunConfig, shard_data_hash: str) -> list[str]:
    """Data fields that differ between the current config and the config
    (in config_history) whose data_hash produced the shard, if known."""
    for h in reversed(rd.read_config_history()):
        try:
            old = from_dict(RunConfig, h["config"], strict=False)
        except (BgrlError, KeyError, TypeError):
            continue
        if hashes(old, gm)[0] == shard_data_hash or hashes(old, gm)[0].startswith(
                shard_data_hash):
            return [p for p, _a, _b, c in diff(old, cfg, game_cfg_cls=game_cfg_cls(gm))
                    if c == "data"]
    return []


def check_shards(rd: RunDir, cfg: RunConfig, gm: Any, paths: Sequence[Path]) -> None:
    """Refuse (SchemaError) any shard whose schema_hash / data_hash / game
    differs from the run's, naming both hashes and, when the old config is
    in config_history, the differing data fields. With
    learner.cross_segment, a shard of an earlier compatible segment is held
    to that segment's data_hash (segments.json) instead."""
    expect = expected_header(rd, cfg, gm)
    current = rd.read_state().config_segment
    seg_hash = _segment_hashes(rd) if cfg.learner.cross_segment else {}
    for p in paths:
        want = expect
        if seg_hash:
            seg = ShardReader(p).header.get("config_segment")
            if seg != current and seg in seg_hash:
                want = {**expect, "data_hash": seg_hash[seg]}
        try:
            ShardReader(p, expect=want)
        except SchemaError as exc:
            ctx = dict(exc.context)
            field = ctx.get("field")
            msg = (f"train refused {p.name}: {field} {ctx.get('header')} != run's "
                   f"{ctx.get('expected')}")
            if field == "data_hash" and isinstance(ctx.get("header"), str):
                fields = _differing_fields(rd, gm, cfg, ctx["header"])
                if fields:
                    ctx["fields"] = fields
                    msg += f" (differing data fields: {', '.join(fields)})"
                msg += "; a DATA change needs a new config segment"
            raise SchemaError(msg, context={**ctx, "shard": str(p)}) from exc


def load_records(paths: Sequence[Path], expect: Mapping[str, Any], *, offset: int = 0
                 ) -> dict[tuple[int, int], dict]:
    """{(shard index, game_idx): record} of finished shards (trailer verified)."""
    out: dict[tuple[int, int], dict] = {}
    for i, p in enumerate(paths):
        for rec in ShardReader(p, expect=expect):
            out[(offset + i, int(rec["meta"]["game_idx"]))] = rec
    return out


# ----------------------------------------------------------------------------
# learner (torch inside)
# ----------------------------------------------------------------------------
def _seed(run_id: str, purpose: str, ctx: int, extra: int) -> int:
    hi, lo = (int(x) for x in derive(run_id, ctx, extra, purpose).generate_state(2, np.uint32))
    return ((hi << 32) | lo) & ((1 << 63) - 1)


def build_learner(gm: Any, cfg: RunConfig, device: Any, *, crash_dir: Any = None,
                  clocks: Any = None) -> Any:
    """A fresh Learner on the reference (or configured) builder."""
    from bgrl.nn.learner import Learner
    from bgrl.nn.model import build_for_game
    enc = gm.encoder

    def builder() -> Any:
        return build_for_game(gm, cfg.model)
    return Learner(builder, enc.schema, enc.actions, gm.streams,
                   cfg.learner.as_options(cfg.selfplay.play.log_others), device,
                   crash_dir=crash_dir, clocks=clocks)


def aux_names(cfg: RunConfig, learner: Any = None) -> list[str]:
    """Aux head names the loss will read: the built model's aux_specs (a
    custom builder may declare its own), else cfg.model.aux."""
    specs = getattr(getattr(learner, "net", None), "aux_specs", None) if learner else None
    if specs is None:
        from bgrl.nn.model_config import aux_specs
        specs = aux_specs(cfg.model.aux)
    return [a.name for a in specs]


def aux_targets_for(gm: Any, cfg: RunConfig, learner: Any = None) -> list:
    """learn.aux_targets.targets_for for this run: every aux head's target
    by name plus 'returns:<s>' for seat_vector value streams. Empty when the model has neither."""
    from bgrl.learn.aux_targets import targets_for
    from bgrl.runtime.config import game_config
    fam = dict(getattr(getattr(learner, "model", None), "value_family", None)
               or cfg.model.value_family or {})
    seat = [s for s, f in fam.items() if f == "seat_vector"]
    names = aux_names(cfg, learner)
    if not names and not seat:
        return []
    return targets_for(gm, names, seat_vector_streams=seat, game_cfg=game_config(gm, cfg))


def _meta_extra(rd: RunDir, cfg: RunConfig, st: Any, metrics_: Any = None) -> dict:
    return {"run_id": rd.run_id, "game": st.game, "config": to_dict(cfg),
            "config_segment": st.config_segment, "parent": st.parent, "metrics": metrics_}


def _setup(cfg: RunConfig, device: str | None = None) -> Any:
    dev = device or cfg.train.device
    if dev.split(":")[0] == "cpu":
        # before torch initialises; not "": on Windows that unsets the variable
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from bgrl.nn.gpu import setup_process
    return setup_process(dev, memory_fraction=cfg.train.memory_fraction,
                         threads=cfg.train.threads)


def cold_start(rd: RunDir, cfg: RunConfig | None = None) -> Path:
    """archive/00000000 = a fresh model (CPU), unless a checkpoint exists.
    Returns the checkpoint dir of the latest step."""
    from bgrl.nn import checkpoint as ck
    step = rd.latest_step()
    if step is not None:
        return rd.checkpoint_dir(step)
    cfg = cfg or load_run_config(rd.config_json)
    st = rd.read_state()
    if st is None:
        raise ConfigError(f"run {rd.run_id}: no state.json")
    import torch
    gm = load_game(st.game)
    dev = _setup(cfg, "cpu")
    torch.manual_seed(_seed(rd.run_id, "init", 0, cfg.learner.seed))
    learner = build_learner(gm, cfg, dev, crash_dir=rd.crash_dir)
    path = ck.save(learner, rd.path, step=0, meta_extra=_meta_extra(rd, cfg, st))
    log.info("cold start: fresh model saved as %s", path)
    del learner
    return path


def cold_start_process(runs_root: str, run_id: str) -> None:
    """multiprocessing spawn target used by the self-play stage (its parent
    stays torch-free). Exit 0 / 2 / 3."""
    metrics.setup_logging("cold_start")
    code = EXIT_OK
    try:
        cold_start(RunDir(run_id, runs_root))
    except (ConfigError, SchemaError) as exc:
        log.error("cold start refused: %s", exc)
        code = EXIT_CONFIG
    except BgrlError as exc:
        log.error("cold start failed: %s", exc)
        code = EXIT_INFRA
    sys.exit(code)


def train_round(rd: RunDir, round_: int, *, cycle: int | None = None) -> dict:
    """One train stage: select + refuse shards, epochs_per_cycle epochs,
    one checkpoint. Returns a small summary (also logged). This process is
    the stage parent, so it is the run's metrics writer."""
    t0 = time.monotonic()
    metrics.configure(rd.metrics_path, stage=STAGE)
    cfg = load_run_config(rd.config_json)
    st = rd.read_state()
    if st is None:
        raise ConfigError(f"run {rd.run_id}: no state.json")
    gm = load_game(st.game)
    check_stage(rd.path, st.game, STAGE)                    # code edited mid-run?
    paths = select_shards(rd, cfg, st.config_segment)
    if not paths:
        raise InfraError(f"no finished shard in config segment {st.config_segment} "
                         f"(self-play has not produced data)",
                         context={"config_segment": st.config_segment})
    check_shards(rd, cfg, gm, paths)
    expect = expected_header(rd, cfg, gm)
    if cfg.learner.cross_segment:     # data_hash checked per segment by check_shards
        expect = {k: v for k, v in expect.items() if k != "data_hash"}
    records = load_records(paths, expect)
    log.info("train round %d: %d games from %s", round_, len(records),
             [p.name for p in paths])

    def more_records(n: int) -> dict:
        wide = select_shards(rd, cfg, st.config_segment, n=n)
        extra = [p for p in wide if p not in paths]
        check_shards(rd, cfg, gm, extra)
        return load_records(extra, expect, offset=len(paths))

    dev = _setup(cfg)
    import torch
    from bgrl.nn import checkpoint as ck
    from bgrl.nn.epoch import run_epoch
    from bgrl.nn.gpu import clear_cache
    torch.manual_seed(_seed(rd.run_id, "train", round_, cfg.learner.seed))
    clocks = stage_clocks(rd)
    learner = build_learner(gm, cfg, dev, crash_dir=rd.crash_dir, clocks=clocks)
    latest = rd.latest_step()
    snapshot_id = None
    if latest is not None:
        rep = ck.load_learner(learner, rd.checkpoint_dir(latest))
        snapshot_id = f"{rd.run_id}/{latest}"
        log.info("resumed learner from %s (step %s)", rep.get("dir"), rep.get("step"))
    clocks = dataclasses.replace(learner.clocks,
                                 cycle=st.cycle if cycle is None else int(cycle))
    rng = np.random.Generator(np.random.PCG64(derive(rd.run_id, round_, cfg.learner.seed,
                                                     "train")))
    opts = cfg.learner.as_options(cfg.selfplay.play.log_others)
    idle = zero_weight_streams(gm.streams, opts.stream_weights)
    if idle:
        log.info("streams with a value head but no policy weight: %s "
                 "(learner.stream_weights %s)", ", ".join(idle),
                 "unset: first stream only" if opts.stream_weights is None
                 else dict(opts.stream_weights))
    aux = aux_targets_for(gm, cfg, learner)
    if aux:
        log.info("aux targets: %s", [a.name for a in aux])
    results = []
    for e in range(cfg.learner.epochs_per_cycle):
        res = run_epoch(learner, records, opts, rng, clocks,
                        more_records=more_records if e == 0 else None, game=gm,
                        snapshot_id=snapshot_id if e == 0 else None, aux_targets=aux)
        clocks = learner.clocks
        d = res.to_dict()
        metrics.log("epoch", int(clocks.step), round=round_, cycle=clocks.cycle,
                    config_segment=st.config_segment, shards=[p.name for p in paths],
                    **d)
        results.append(d)
        log.info("epoch %d: %d steps (%s), parts %s", clocks.epoch, res.steps, res.stopped,
                 {k: round(v, 4) for k, v in res.parts_median.items()})
    steps = sum(r["steps"] for r in results)
    if steps == 0:
        raise InfraError("train: no optimiser step was taken (no rows)",
                         context={"stopped": [r["stopped"] for r in results]})
    summary = {"round": round_, "steps": steps, "step": int(learner.clocks.step),
               "epoch": int(learner.clocks.epoch),
               "parts_median": results[-1]["parts_median"],
               "stopped": [r["stopped"] for r in results],
               "shards": [p.name for p in paths], "minutes": (time.monotonic() - t0) / 60}
    path = ck.save(learner, rd.path, meta_extra=_meta_extra(rd, cfg, st, summary))
    summary["checkpoint"] = path.name
    del learner
    clear_cache(dev)
    log.info("saved %s", path)
    return summary


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def run_dir_arg(path: str) -> RunDir:
    p = Path(path).resolve()
    return RunDir(p.name, p.parent)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bgrl.runtime.train")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--cycle", type=int, default=None)
    ap.add_argument("--cold-start", action="store_true",
                    help="only write archive/00000000 if no checkpoint exists")
    a = ap.parse_args(argv)
    metrics.setup_logging(STAGE)
    rd = run_dir_arg(a.run_dir)
    error: BaseException | None = None
    try:
        metrics.configure(rd.metrics_path, stage=STAGE)
        if a.cold_start:
            cold_start(rd)
        else:
            r = a.round
            if r is None:
                st = rd.read_state()
                done = [shard_round(p) for p in rd.finished_shards()]
                r = max(done) if done else (st.round if st else 0)
            train_round(rd, int(r), cycle=a.cycle)
    except BgrlError as exc:
        error = exc
        log.error("train stage failed: %s: %s", type(exc).__name__, exc)
        try:
            metrics.log("event", None, name="stage_fail", stage=STAGE,
                        error=type(exc).__name__, message=str(exc))
        except BgrlError:
            pass
    if isinstance(error, (ConfigError, SchemaError)):
        return EXIT_CONFIG
    if error is not None:
        return EXIT_INFRA
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["select_shards", "check_shards", "load_records", "expected_header", "build_learner",
           "cold_start", "cold_start_process", "train_round", "main"]

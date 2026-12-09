"""Token distinctness and policy width of a run's checkpoints (read-only, CPU).

    python -I tools/probe_checkpoints.py RUN_DIR [STEP ...] [--rows 512]
        [--games 200] [--shard -1] [--json OUT]

Forwards decisions from one experience shard of the run (the first --games
games of it, the same --rows rows for every checkpoint) and prints the numbers
the learner logs as metrics.tokens, metrics.trunk and metrics.policy_width
(nn/metrics.py), for runs that were trained before those existed:
  tokens   per entity set / grid: token_std at the heads (token_std_distinct;
           '*' = below the default token_std_min alarm), at the input, and the
           residual rms
  block    per block of the trunk and stream: residual size and attention
  width    all phases and heads together, per legal-count bucket: rows, mean
           and p90 top probability, gate_top (runs with operator 'neurd')
Default steps: every archived checkpoint. The game package must be importable.
A late shard shows early checkpoints states they would not reach themselves.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"             # "" would not hide it on Windows
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import torch  # noqa: E402

CHUNK = 128


def batches(run: Path, gm, shard: int, n_games: int, n_rows: int) -> tuple[str, list]:
    from bgrl.core.records import ShardReader, list_shards
    from bgrl.learn.rows import Row, collate_rows
    from bgrl.nn.learner import to_torch
    path = list_shards(run / "experience")[shard]
    recs = {(0, i): r for i, r in enumerate(itertools.islice(ShardReader(path), n_games))}
    at = [(k, t) for k, r in recs.items() for t in range(len(r["steps"]["player"]))]
    pick = np.random.default_rng(0).permutation(len(at))[:n_rows]
    rows = [Row(game=k, step=t, phase=int(recs[k]["steps"]["phase"][t]))
            for k, t in (at[i] for i in pick)]
    enc = gm.encoder
    return path.name, [to_torch(collate_rows(rows[a:a + CHUNK], recs, enc.schema, enc.actions,
                                             gm.streams), torch.device("cpu"))
                       for a in range(0, len(rows), CHUNK)]


@torch.no_grad()
def probe(ckpt: Path, gm, data: list, beta: float | None) -> dict:
    from bgrl.nn import metrics as M
    from bgrl.nn.checkpoint import load_model
    pv, _ = load_model(ckpt, "cpu", gm=gm)
    if hasattr(pv.model, "emit_token_streams"):
        pv.model.emit_token_streams = True
    tok, trunk = M.TokenAccumulator(), M.TrunkAccumulator()
    width, pooled = M.WidthAccumulator(), M.WidthAccumulator()
    for b in data:
        out = pv(b)
        tok.add(out.pop("token_streams", None))
        trunk.add(out.pop("trunk_stats", None))
        width.add(out, b["phase"])
        pooled.add(out, np.zeros(len(b["phase"])))
    return {"tokens": tok.summary(), "trunk": trunk.summary(),
            "policy_width": width.summary(list(gm.phases), beta),
            "all_phases": pooled.summary(["all"], beta).get("all", {}).get("joint", {})}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("steps", nargs="*", type=int)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--shard", type=int, default=-1, help="index into the kept shards")
    ap.add_argument("--json", type=Path, help="also write every number here")
    a = ap.parse_args()
    assert not torch.cuda.is_available()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    from bgrl.core.game import load_game
    from bgrl.nn import metrics as M
    arch = a.run / "archive"
    steps = a.steps or sorted(int(p.name) for p in arch.iterdir() if p.name.isdigit())
    gm = load_game(json.loads((a.run / "state.json").read_text(encoding="utf-8"))["game"])
    learner = json.loads((a.run / "config.json").read_text(encoding="utf-8"))["learner"]
    beta = learner["neurd_beta"] if learner["operator"] == "neurd" else None
    shard, data = batches(a.run, gm, a.shard, a.games, a.rows)
    print(f"{a.run.name}: {sum(len(b['phase']) for b in data)} decisions of {shard}, "
          f"operator {learner['operator']}, beta {beta}")
    res = {}
    for st in steps:
        r = res[st] = probe(arch / f"{st:08d}", gm, data, beta)
        print(f"step {st}")
        for s, t in r["tokens"].items():
            v = t.get("token_std_distinct", float("nan"))
            low = "*" if v < M.DEFAULT_ALARMS["token_std_min"] else " "
            print(f"  tokens {s:12s} std {v:.4f}{low} in {t['token_std_in']:.3f}  "
                  f"resid rms {t['resid_rms']:9.1f}  items {t['items_distinct']}/{t['items']}")
        for i, streams in r["trunk"].items():
            for s, d in streams.items():
                print(f"  block {i} {s:11s} " + "  ".join(f"{k} {v:.3f}" for k, v in d.items()))
        for w, d in r["all_phases"].items():
            gate = f"  gate_top {d['gate_top']:.2f}" if "gate_top" in d else ""
            print(f"  width  {w:12s} n {d['n']:5d}  p_top {d['p_top']:.3f}  "
                  f"p90 {d['p_top_p90']:.3f}{gate}", flush=True)
    if a.json:
        a.json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""F10: the toy pipeline end to end on CPU.

    bgrl-run --game bgrl.games.goofspiel:GOOFSPIEL --run f10 --cycles 2
    bgrl-eval match f10/latest bot:random --spec '{"num_players": 2, "n_cards": 4}'

(both in-process through their main(); the stages and the eval server /
actors are real spawned processes; CUDA hidden by the conftest guard).
Completes in < 60 s wall, ledgers the match, and the new checkpoint beats
random by MIN_WIN.

Run config: framework defaults are GPU-sized (2000 steps x 256 rows,
train/server device cuda), so the test sets a CPU-sized run with --set:
device cpu, a small model (dim 32, 1 block), 4096 rows / round, 300 steps
x 64 rows at lr 1e-3, 2p n_cards 4 for both self-play and the eval spec.
Nothing in the framework defaults is changed.

n_cards 4 because with n_cards 6 (the default eval spec) two cycles do not
beat random reliably. The run id seeds the run, but actor timing can still
change it: run id 'f10' scored 0.6625 vs random in 13 of 16 calibration
runs and about 0.71 in the rest; other run ids range from 0.50 to 0.86.
MIN_WIN = 0.58 sits below that and above untrained checkpoints (about
0.4 - 0.55): the test checks that the pipeline learns at all, not how well.
A third cycle does not help: on a toy game this small, strength swings
from cycle to cycle.
"""

import contextlib
import io
import json
import time
from pathlib import Path

import pytest

from bgrl.eval.cli import main as eval_main
from bgrl.runtime import run
from bgrl.runtime.rundir import RunDir

pytestmark = pytest.mark.slow

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
N_CARDS = 4
EVAL_SPEC = {"num_players": 2, "n_cards": N_CARDS}
WALL_S = 60.0
EVAL_GAMES = 100                       # per rotation; 2 rotations -> 200 games
MIN_WIN = 0.58                        # model's mean primary ('win') vs random
SETS = [
    "train.device=cpu", "selfplay.server.device=cpu", "eval.enabled=false",
    "model.dim=32", "model.blocks=1", "model.heads=4",
    "selfplay.actors=2", "selfplay.k=16", "selfplay.target_rows=4096",
    "learner.batch_size=64", "learner.steps_per_epoch=300", "learner.lr=0.001",
    "learner.probe_rows=64",
    "selfplay.specs=" + json.dumps([{"family": "default", "gen": "default",
                                     "params": EVAL_SPEC}]),
]


def test_toy_pipeline(tmp_path):
    t0 = time.monotonic()
    out = io.StringIO()
    argv = ["--game", GOOF, "--run", "f10", "--runs-root", str(tmp_path), "--cycles", "2"]
    for s in SETS:
        argv += ["--set", s]
    rc = run.main(argv, out=out)
    assert rc == 0, out.getvalue()
    rd = RunDir("f10", tmp_path)
    assert rd.latest_step() == 600
    assert [p.name for p in rd.finished_shards()] == ["shard_000000.bgrl.gz",
                                                      "shard_000001.bgrl.gz"]

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = eval_main(["match", "f10/latest", "bot:random", "--runs-root", str(tmp_path),
                          "--device", "cpu", "--games", str(EVAL_GAMES), "--study", "f10",
                          "--json", "--n-boot", "50", "--spec", json.dumps(EVAL_SPEC)])
    wall = time.monotonic() - t0
    assert code == 0, buf.getvalue()
    res = json.loads(buf.getvalue().strip().splitlines()[-1])

    ledger = Path(res["ledger"])
    assert ledger == tmp_path / "f10" / "eval" / "f10" / "results.jsonl" and ledger.exists()
    assert len(ledger.read_text().splitlines()) == 2 * EVAL_GAMES
    assert res["result"]["played"] == 2 * EVAL_GAMES and res["result"]["abandoned"] == 0

    by = res["summary"]["by_agent"]
    model = by["cli|2p|f10/600"]
    rand = by["cli|2p|bot:random"]
    assert model["n"] == rand["n"] == 2 * EVAL_GAMES
    assert model["mean"] >= MIN_WIN, (model, rand)
    assert model["mean"] > rand["mean"]
    assert wall < WALL_S, f"F10 took {wall:.1f} s"

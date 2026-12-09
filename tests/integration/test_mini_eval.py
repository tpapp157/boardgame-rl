"""The per-cycle mini-eval stage in the run driver."""

import io
import json
import os
from pathlib import Path

import pytest

from bgrl.core import metrics
from bgrl.eval import ledger as L
from bgrl.eval import mini
from bgrl.runtime import report, run
from bgrl.runtime.gpumon import GpuMonitor
from bgrl.runtime.rundir import RunDir
from bgrl.runtime.seating import latest_ratings

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
TESTS = str(Path(__file__).resolve().parents[1])
SEATING = [{"name": "mirror", "weight": 0.8},
           {"name": "vs_match", "weight": 0.2, "learner_slots": 1,
            "others": [{"agent": "bot:match"}]}]
SETS = ["model.dim=32", "model.blocks=1", "model.heads=4", "train.device=cpu",
        "selfplay.server.device=cpu", "selfplay.actors=2", "selfplay.k=8",
        "selfplay.target_rows=64", "selfplay.min_games=16", "learner.batch_size=16",
        "learner.steps_per_epoch=4", "learner.probe_rows=16", "selfplay.ready_timeout_s=120",
        'selfplay.specs=[{"family": "small", "gen": "small"}]',
        "selfplay.seating=" + json.dumps(SEATING),
        "eval.games_per_cell=2", 'eval.anchors=["bot:random"]']


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    pp = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", TESTS + (os.pathsep + pp if pp else ""))
    yield
    metrics.configure(None)


def test_seating_agents_and_line():
    from bgrl.core.config import apply_overrides
    from bgrl.runtime.config import RunConfig
    cfg = apply_overrides(RunConfig(), ["selfplay.seating=" + json.dumps(SEATING)])
    assert mini.seating_agents(cfg) == ["bot:match"]
    ev = {"study": "mini", "cycle": 1, "latest": "r/8", "prev": "r/4", "anchor": "bot:random",
          "ratings": {"r/8": {"elo": 120.4, "lo": 60.0, "hi": 180.0}},
          "vs_prev": {"score": 0.6, "n": 8, "elo": 70.4, "lo": -50.0, "hi": 190.0},
          "vs": {"r/4": {"score": 0.6, "n": 8}, "bot:match": {"score": 0.25, "n": 8}}}
    line = report.mini_eval_line(ev)
    assert line == ("mini-eval: r/8 Elo +120 [+60, +180] (anchor bot:random); "
                    "vs prev +70 [-50, +190]; vs bot:match 0.25 (8)")


@pytest.mark.slow
def test_mini_eval_in_driver(tmp_path):
    out = io.StringIO()
    argv = ["--game", GOOF, "--run", "r", "--runs-root", str(tmp_path), "--cycles", "2"]
    for s in SETS:
        argv += ["--set", s]
    rc = run.main(argv, out=out, gpumon=GpuMonitor(enabled=False))
    text = out.getvalue()
    assert rc == 0, text
    assert "WARNING: mini-eval" not in text, text
    rd = RunDir("r", tmp_path)
    evs = [json.loads(x) for x in rd.metrics_path.read_text().splitlines()]
    ev = [e for e in evs if e.get("kind") == "event" and e.get("name") == "eval"]
    assert [e["cycle"] for e in ev] == [0, 1]
    last = ev[-1]
    assert last["latest"] == "r/8" and last["prev"] == "r/4" and last["anchor"] == "bot:random"
    # the seating mixture's fixed bot is a mini-eval entrant
    assert "bot:match" in last["vs"] and "bot:match" in last["ratings"]
    assert last["vs_prev"]["n"] > 0 and last["ratings"]["bot:random"]["elo"] == 0.0
    assert {"r/4", "r/8"} <= set(last["ratings"])
    # 'band' pools find the ratings this stage logged
    assert latest_ratings(rd.metrics_path, mini.STUDY) == last["ratings"]
    assert sum("mini-eval: r/" in ln for ln in text.splitlines()) == 2
    # ledgers: one study per cycle, eval rows only (no self-play record)
    paths = sorted(rd.eval_root.glob("mini_c*/results.jsonl"))
    assert [p.parent.name for p in paths] == ["mini_c0000", "mini_c0001"]
    rows = L.read(paths)
    assert rows and all(r["study"].startswith("mini_c") for r in rows)
    assert not any("seating_entry" in r for r in rows)
    entrants = {s["entrant"] for r in rows for s in r["slots"]}
    assert entrants <= {"r/0", "r/4", "r/8", "bot:random", "bot:match"}

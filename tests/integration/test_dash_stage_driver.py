"""The 'dash' stage on a real Goofspiel
toy run -- real selfplay / train stages on the CPU, dash.enabled, the real
probe job computing each new checkpoint after the cycle's train stage."""

import io
import json
import os
from pathlib import Path

import pytest

from bgrl.core import metrics
from bgrl.dash import computed, jobs_probe
from bgrl.dash.meta import run_meta
from bgrl.dash.store import STORE_ENV, Store
from bgrl.runtime import run
from bgrl.runtime.gpumon import GpuMonitor
from bgrl.runtime.rundir import RunDir

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
TESTS = str(Path(__file__).resolve().parents[1])
SETS = ["model.dim=32", "model.blocks=1", "model.heads=4", "train.device=cpu",
        "selfplay.server.device=cpu", "selfplay.actors=2", "selfplay.k=8",
        "selfplay.target_rows=64", "selfplay.min_games=16", "learner.batch_size=16",
        "learner.steps_per_epoch=4", "learner.probe_rows=16", "selfplay.ready_timeout_s=120",
        'selfplay.specs=[{"family": "small", "gen": "small"}]',
        "eval.enabled=false", "dash.enabled=true", "dash.threads=2"]


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    pp = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", TESTS + (os.pathsep + pp if pp else ""))
    monkeypatch.setenv(STORE_ENV, str(tmp_path / "dashstore"))
    yield
    metrics.configure(None)


@pytest.mark.slow
def test_dash_stage_in_driver(tmp_path):
    out = io.StringIO()
    argv = ["--game", GOOF, "--run", "r", "--runs-root", str(tmp_path / "runs"), "--cycles", "2"]
    for s in SETS:
        argv += ["--set", s]
    rc = run.main(argv, out=out, gpumon=GpuMonitor(enabled=False))
    text = out.getvalue()
    assert rc == 0, text
    assert "WARNING: dash stage" not in text, text
    rd = RunDir("r", tmp_path / "runs")
    for c in (0, 1):
        log = rd.stage_log("dash", c).read_text(encoding="utf-8")
        assert "jobs probe, device cpu, 2 threads" in log and "1 computed" in log, log
    evs = [json.loads(x) for x in rd.metrics_path.read_text().splitlines()]
    assert not [e for e in evs if e.get("name") == "stage_fail"]
    # the newest checkpoint of each cycle has its probe record in the dashboard's store
    meta = run_meta(rd.path)
    store = Store(rd.path.parent, meta.pkg)
    spec = jobs_probe.current_inputs(meta, store)
    index = computed.ckpt_index(rd.path)
    have = computed.coverage(store, index, "probe", spec.hash)
    assert sum(have.values()) == 2 and have[max(index)]
    assert not (rd.path / "probe").exists()                     # never written into the run

"""`bgrl-dash status --json` and `bgrl-dash export` succeed on the Goofspiel
toy run.

The toy run is made by the real run driver with the stage stubs
(tests/fixtures/stub_selfplay, stub_train; as test_run_driver), three
cycles, no mini-eval: a few seconds, torch-free. The dashboard reads it
through the CLI with the store in tmp. CPU only."""

import io
import json
import os
import re
from pathlib import Path

import pytest

from bgrl.core import metrics
from bgrl.dash import cli
from bgrl.runtime import run
from bgrl.runtime.gpumon import GpuMonitor

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
TESTS = str(Path(__file__).resolve().parents[2])
STUBS = {"selfplay": "fixtures.stub_selfplay", "train": "fixtures.stub_train"}


@pytest.fixture
def toy_runs(tmp_path, monkeypatch):
    pp = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", TESTS + (os.pathsep + pp if pp else ""))
    root = tmp_path / "runs"
    try:
        rc = run.main(["--game", GOOF, "--run", "goof_toy", "--runs-root", str(root),
                       "--cycles", "3", "--no-mini-eval"], stage_modules=STUBS,
                      out=io.StringIO(), gpumon=GpuMonitor(enabled=False))
    finally:
        metrics.configure(None)
    assert rc == 0
    monkeypatch.setenv("BGRL_DASH_STORE", str(tmp_path / "store"))
    return root


def test_conformance_dash_smoke(toy_runs, tmp_path, capsys):
    scope = GOOF.split(":")[0]
    assert cli.main(["status", "--game", scope, "--runs-root", str(toy_runs), "--json"]) == 0
    p = json.loads(capsys.readouterr().out)
    assert p["status"]["runs"] == ["goof_toy"]
    row = p["table"]["rows"][0]
    assert row["run"] == "goof_toy" and row["cycle"] is not None
    assert cli.main(["status", "--game", scope, "--runs-root", str(toy_runs)]) == 0
    assert "goof_toy" in capsys.readouterr().out
    out = tmp_path / "out"
    for view in ("runs", "health", "curves"):
        assert cli.main(["export", "--game", scope, "--runs-root", str(toy_runs),
                         "--view", view, "--out", str(out)]) == 0
    files = sorted(f.name for f in out.iterdir())
    assert len(files) == 3 and all(re.fullmatch(r"bgrl_\d{4}-\d\d-\d\d_\w+\.html", f)
                                   for f in files)
    html = (out / files[1]).read_text(encoding="utf-8")       # health
    # the banner names the game by its display name (the GameModule name)
    assert "Snapshot of goofspiel ·" in html and "1 run · read-only" in html
    assert not (toy_runs / "_dash").exists()                   # store in tmp only

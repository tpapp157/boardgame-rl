"""runtime.codehash: the driver records the game / bgrl code of a run and
each stage reports code edited while the run trains."""

from __future__ import annotations

import json
import sys

import pytest

from bgrl.core import metrics
from bgrl.runtime import codehash as CH


@pytest.fixture(autouse=True)
def _metrics_reset():
    yield
    metrics.configure(None)


@pytest.fixture
def pkg(tmp_path, monkeypatch):
    root = tmp_path / "src"
    (root / "fakegame").mkdir(parents=True)
    (root / "fakegame" / "__init__.py").write_text("X = 1\n")
    (root / "fakegame" / "engine.py").write_text("def f():\n    return 1\n")
    monkeypatch.syspath_prepend(str(root))
    yield root / "fakegame"
    sys.modules.pop("fakegame", None)


def test_fingerprint_tracks_source(pkg):
    a = CH.fingerprint("fakegame")
    assert a["files"] == 2 and a["source_hash"]
    assert CH.fingerprint("fakegame") == a
    (pkg / "engine.py").write_text("def f():\n    return 2\n")
    assert CH.fingerprint("fakegame")["source_hash"] != a["source_hash"]
    assert CH.fingerprint("no_such_pkg_xyz")["source_hash"] is None


def test_record_and_stage_drift(pkg, tmp_path):
    run = tmp_path / "run"
    (run / "logs").mkdir(parents=True)
    metrics.configure(run / "logs" / "metrics.jsonl", stage="run")
    game = "fakegame.game:GAME"
    assert CH.record_at_start(run, game) == []                # new run
    assert CH.check_stage(run, game, "train") == []
    (pkg / "engine.py").write_text("def f():\n    return 3\n")  # edited mid-run
    assert CH.check_stage(run, game, "train") == ["game"]
    assert CH.record_at_start(run, game) == ["game"]          # next invocation
    assert CH.check_stage(run, game, "selfplay") == []
    ev = [json.loads(x) for x in (run / "logs" / "metrics.jsonl").read_text().splitlines()]
    names = [e.get("name") for e in ev]
    assert "code_drift" in names and "code_change" in names
    assert CH.check_stage(tmp_path / "elsewhere", game, "train") == []   # no code.json

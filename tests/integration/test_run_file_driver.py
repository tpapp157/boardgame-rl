"""bgrl-run --run-file, with stage stubs or no cycles."""

import io
import json
import os

import pytest

from bgrl.core import metrics
from bgrl.dash.meta import run_meta
from bgrl.runtime import run
from bgrl.runtime.gpumon import GpuMonitor
from bgrl.runtime.rundir import RunDir

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
SET = {"learner.lr": 0.0005, "train.device": "cpu", "model.dim": 32,
       "selfplay.specs": [{"family": "two", "gen": "default", "weight": 1.0,
                           "params": {"num_players": 2}}]}
FILE = {"_doc": "a test run", "tags": ["t1", "t2"], "game": GOOF, "run": "from_file", "set": SET}


@pytest.fixture(autouse=True)
def _metrics():
    yield
    metrics.configure(None)


def drive(root, *args):
    out = io.StringIO()
    rc = run.main(["--runs-root", str(root), "--cycles", "0", *args], out=out,
                  gpumon=GpuMonitor(enabled=False))
    return rc, out.getvalue()


def write(tmp_path, d=FILE, name="f.json"):
    (tmp_path / name).write_text(json.dumps(d), encoding="utf-8")
    return str(tmp_path / name)


def config(rd):
    return json.loads(rd.config_json.read_text())


def test_file_equals_flags_and_is_copied(tmp_path):
    root = tmp_path / "runs"
    env = dict(os.environ)
    rc, text = drive(root, "--run-file", write(tmp_path))
    assert rc == 0, text
    assert dict(os.environ) == env                      # the GPU setting is not touched
    flags = [x for k, v in SET.items() for x in ("--set", f"{k}={json.dumps(v)}")]
    assert drive(root, "--game", GOOF, "--run", "from_flags", *flags)[0] == 0
    a, b = RunDir("from_file", root), RunDir("from_flags", root)
    assert config(a) == config(b) and config(a)["learner"]["lr"] == 0.0005
    assert a.read_segments()[0]["data_hash"] == b.read_segments()[0]["data_hash"]
    assert a.read_state().game == b.read_state().game == GOOF
    assert json.loads(a.run_file_json.read_text()) == FILE
    assert not b.run_file_json.exists()
    m = run_meta(a.path)                                # the dashboard reads the copy
    assert (m.doc, m.tags) == ("a test run", ["t1", "t2"])


def test_command_line_wins(tmp_path):
    root = tmp_path / "runs"
    game = "bgrl.games.goofspiel:GOOFSPIEL_PTR"
    rc, text = drive(root, "--run-file", write(tmp_path), "--run", "other", "--game", game,
                     "--set", "learner.lr=0.001", "--set", "selfplay.specs.0.weight=0.5")
    assert rc == 0, text
    rd = RunDir("other", root)
    c = config(rd)
    assert rd.read_state().game == game and not (root / "from_file").exists()
    assert c["learner"]["lr"] == 0.001 and c["model"]["dim"] == 32
    assert c["selfplay"]["specs"][0]["weight"] == 0.5
    assert json.loads(rd.run_file_json.read_text()) == FILE         # as given


def test_resume_uses_the_config_change_rules(tmp_path):
    root = tmp_path / "runs"
    f = write(tmp_path)
    assert drive(root, "--run-file", f)[0] == 0
    rd = RunDir("from_file", root)
    # the same file again changes nothing
    rc, text = drive(root, "--run-file", f)
    assert rc == 0 and "resumed" in text and rd.read_config_history() == []
    # without --run-file: the copy stays
    assert drive(root, "--game", GOOF, "--run", "from_file", "--set", "learner.lr=0.002")[0] == 0
    assert json.loads(rd.run_file_json.read_text()) == FILE
    assert len(rd.read_config_history()) == 1
    # an edited file goes through config_history and replaces the copy
    new = {**FILE, "_doc": "edited", "set": {**SET, "learner.lr": 0.003}}
    assert drive(root, "--run-file", write(tmp_path, new))[0] == 0
    hist = rd.read_config_history()
    assert [d["path"] for d in hist[1]["diff"]] == ["learner.lr"]
    assert config(rd)["learner"]["lr"] == 0.003
    assert json.loads(rd.run_file_json.read_text()) == new
    # a refused (STRUCTURAL) change writes neither the config nor the copy
    rc, text = drive(root, "--run-file",
                     write(tmp_path, {**new, "set": {**SET, "model.dim": 64}}))
    assert rc == 2 and "REFUSED" in text
    assert config(rd)["model"]["dim"] == 32
    assert json.loads(rd.run_file_json.read_text()) == new


def test_refusals(tmp_path):
    root = tmp_path / "runs"
    rc, text = drive(root, "--run-file", write(tmp_path, {**FILE, "cycles": 3}))
    assert rc == 2 and "unknown keys ['cycles']" in text
    rc, text = drive(root, "--run-file", write(tmp_path, {"game": GOOF}))
    assert rc == 2 and "--run not given" in text and "f.json" in text
    rc, text = drive(root, "--run", "x")
    assert rc == 2 and "--game not given" in text
    rc, text = drive(root, "--run-file", write(tmp_path, {**FILE, "set": {"learner.nope": 1}}))
    assert rc == 2 and "unknown config key" in text
    assert not root.exists() or not any(root.iterdir())

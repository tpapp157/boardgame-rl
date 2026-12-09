"""F6 run level (continuing a run): a
FREE --set on resume applies, a DATA --set opens a new config segment, a
STRUCTURAL --set is refused with nothing written, and a schedule edited
mid-run is evaluated at the current clock. The learner half of F6
(optimizer hyperparameters re-asserted) is in test_F2_F5."""

import io
import json
import os
from pathlib import Path

import pytest

from bgrl.core import metrics
from bgrl.core.config import resolve
from bgrl.core.io import atomic_write_json
from bgrl.core.game import load_game
from bgrl.runtime import configchange, run, train
from bgrl.runtime.config import load_run_config, stage_clocks
from bgrl.runtime.gpumon import GpuMonitor
from bgrl.runtime.rundir import RunDir

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
TESTS = str(Path(__file__).resolve().parents[1])
STUBS = {"selfplay": "fixtures.stub_selfplay", "train": "fixtures.stub_train"}
DATA_SET = "selfplay.play.random_opening_plies=1"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    pp = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", TESTS + (os.pathsep + pp if pp else ""))
    yield
    metrics.configure(None)


def drive(tmp_path, *extra):
    out = io.StringIO()
    rc = run.main(["--game", GOOF, "--run", "r", "--runs-root", str(tmp_path), *extra],
                  stage_modules=STUBS, out=out, gpumon=GpuMonitor(enabled=False))
    return rc, out.getvalue()


def events(rd, name=None):
    evs = [json.loads(x) for x in rd.metrics_path.read_text().splitlines()]
    evs = [e for e in evs if e["kind"] == "event"]
    return [e for e in evs if name is None or e["name"] == name]


def snapshot(rd):
    """Every file's bytes except the event stream."""
    return {p.relative_to(rd.path).as_posix(): p.read_bytes() for p in rd.path.rglob("*")
            if p.is_file() and p != rd.metrics_path}


def fake_checkpoint(rd, step, epoch):
    d = rd.path / "archive" / f"{step:08d}"
    d.mkdir(parents=True)
    atomic_write_json(d / "meta.json", {"clocks": {"step": step, "epoch": epoch}})
    atomic_write_json(rd.latest_json, {"step": step, "ckpt_id": f"r/{step}"})


def test_free_set_applies(tmp_path):
    assert drive(tmp_path, "--cycles", "1")[0] == 0
    rd = RunDir("r", tmp_path)
    rc, _ = drive(tmp_path, "--cycles", "1", "--set", "learner.lr=0.002")
    assert rc == 0
    assert load_run_config(rd.config_json).learner.lr == 0.002
    hist = rd.read_config_history()
    assert len(hist) == 1 and hist[0]["config"]["learner"]["lr"] == 0.0005
    assert hist[0]["diff"] == [{"path": "learner.lr", "old": 0.0005, "new": 0.002,
                                "class": "FREE", "compatible": False}]
    (ev,) = events(rd, "config_change")
    assert ev["classes"] == {"FREE": ["learner.lr"]}
    assert ev["clocks"] == {"step": 0, "epoch": 0, "cycle": 1}
    assert ev["diff"][0]["path"] == "learner.lr"
    assert not events(rd, "segment_start")
    assert rd.read_state().config_segment == 0 and len(rd.read_segments()) == 1


def test_data_set_opens_segment(tmp_path):
    assert drive(tmp_path, "--cycles", "1")[0] == 0
    rd = RunDir("r", tmp_path)
    # --skip-selfplay-first together with the DATA change: refused, nothing written
    before = snapshot(rd)
    rc, text = drive(tmp_path, "--cycles", "1", "--skip-selfplay-first", "--set", DATA_SET)
    assert rc == 2 and "selfplay.play.random_opening_plies" in text
    assert snapshot(rd) == before
    # the DATA change on its own: segment 1, the next train stage sees only it
    rc, _ = drive(tmp_path, "--cycles", "1", "--set", DATA_SET)
    assert rc == 0
    st = rd.read_state()
    assert st.config_segment == 1
    segs = rd.read_segments()
    assert segs[1] == {"config_segment": 1, "data_hash": segs[1]["data_hash"],
                       "started_round": 1, "reason": "config_change",
                       "fields": ["selfplay.play.random_opening_plies"], "compatible": False}
    (ev,) = events(rd, "segment_start")
    assert ev["config_segment"] == 1 and ev["fields"] == ["selfplay.play.random_opening_plies"]
    cfg = load_run_config(rd.config_json)
    paths = train.select_shards(rd, cfg, st.config_segment, n=10)
    assert paths == [rd.shard_path(1)]
    train.check_shards(rd, cfg, load_game(GOOF), paths)          # no F7 refusal
    # a further DATA change, then --skip-selfplay-first on a later invocation:
    # refused, naming the field that opened the empty segment
    rd.append_segment("x" * 64, rd.next_round(), "config_change",
                      fields=["selfplay.play.random_opening_plies"], compatible=False)
    st2 = rd.write_state(st.__class__(**{**st.to_dict(), "config_segment": 2}))
    with pytest.raises(Exception, match="random_opening_plies"):
        configchange.require_shards(rd, st2)


def test_structural_set_refused(tmp_path):
    assert drive(tmp_path, "--cycles", "1")[0] == 0
    rd = RunDir("r", tmp_path)
    before = snapshot(rd)
    n_events = len(events(rd))
    rc, text = drive(tmp_path, "--cycles", "1", "--set", "model.dim=64",
                     "--set", "learner.lr=0.002")
    assert rc == 2
    assert "STRUCTURAL" in text and "model.dim" in text and "--init-from" in text
    assert "learner.lr" not in text.split("STRUCTURAL", 1)[1].split("Start", 1)[0]
    assert snapshot(rd) == before                     # nothing written
    assert len(events(rd)) == n_events                # not even an event
    assert rd.read_config_history() == []


def test_schedule_edited_mid_run_uses_current_clock(tmp_path):
    assert drive(tmp_path, "--cycles", "1")[0] == 0
    rd = RunDir("r", tmp_path)
    fake_checkpoint(rd, 500, 3)
    sched = '{"clock": "step", "at": [0, 1000], "value": [0.001, 0.0]}'
    rc, _ = drive(tmp_path, "--cycles", "1", "--set", f"learner.lr={sched}")
    assert rc == 0
    (ev,) = events(rd, "config_change")
    assert ev["clocks"]["step"] == 500 and ev["classes"] == {"FREE": ["learner.lr"]}
    # the clocks.json the stages read was written before the stages ran
    assert json.loads(rd.clocks_json.read_text()) == {"step": 500, "epoch": 3, "cycle": 1}
    cfg = load_run_config(rd.config_json)
    lr = resolve(cfg.learner.lr, stage_clocks(rd))
    assert lr == pytest.approx(0.0005)                # not 0.001 (restarted at 0)


def test_classify_and_mixable_segments(tmp_path):
    from bgrl.runtime.config import fresh_config
    gm = load_game(GOOF)
    old = fresh_config(gm)
    new = fresh_config(gm, ["learner.lr=0.001", DATA_SET, "model.blocks=2"])
    rows = configchange.classify(old, new, gm)
    assert {r["path"]: r["class"] for r in rows} == {
        "learner.lr": "FREE", "selfplay.play.random_opening_plies": "DATA",
        "model.blocks": "STRUCTURAL"}
    rd = RunDir("m", tmp_path)
    rd.path.mkdir()
    rd.append_segment("a", 0, "initial")
    rd.append_segment("b", 1, "config_change", fields=["f"], compatible=True)
    rd.append_segment("c", 2, "config_change", fields=["g"], compatible=False)
    rd.append_segment("d", 3, "config_change", fields=["h"], compatible=True)
    assert configchange.mixable_segments(rd, 3) == [3, 2]
    assert configchange.mixable_segments(rd, 1) == [1, 0]
    lr_row = [r for r in rows if r["path"] == "learner.lr"]
    assert configchange.format_diff(lr_row) == ["  learner.lr  0.0005 -> 0.001  [FREE]"]

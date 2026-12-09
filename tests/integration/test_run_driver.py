"""The run driver with stage stubs (subprocesses), and once with the
real stages on a tiny CPU config (slow)."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bgrl.core import metrics
from bgrl.core.errors import ConfigError
from bgrl.runtime import run
from bgrl.runtime.gpumon import GpuMonitor
from bgrl.runtime.rundir import RunDir

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
TESTS = str(Path(__file__).resolve().parents[1])
STUBS = {"selfplay": "fixtures.stub_selfplay", "train": "fixtures.stub_train"}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    pp = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", TESTS + (os.pathsep + pp if pp else ""))
    yield
    metrics.configure(None)


def drive(tmp_path, *extra, stubs=True):
    out = io.StringIO()
    rc = run.main(["--game", GOOF, "--run", "r", "--runs-root", str(tmp_path), *extra,
                   "--no-mini-eval"],                  # tested in test_mini_eval.py
                  stage_modules=STUBS if stubs else None, out=out,
                  gpumon=GpuMonitor(enabled=False))      # no PowerShell in tests
    return rc, out.getvalue()


def events(rd):
    return [json.loads(x) for x in rd.metrics_path.read_text().splitlines()]


def test_fresh_moves_aside(tmp_path):
    rc, _ = drive(tmp_path, "--cycles", "1")
    assert rc == 0
    rd = RunDir("r", tmp_path)
    (rd.path / "notes.txt").write_text("keep me")
    old_cfg = rd.config_json.read_text()
    rc, text = drive(tmp_path, "--cycles", "1", "--fresh")
    assert rc == 0 and "previous run moved to" in text
    arch = [p for p in rd.path.iterdir() if p.name.startswith("_archived_")]
    assert len(arch) == 1
    a = arch[0]
    assert (a / "notes.txt").read_text() == "keep me"
    assert (a / "config.json").read_text() == old_cfg
    assert (a / "experience" / "shard_000000.bgrl.gz").exists()
    assert (a / "state.json").exists() and (a / "logs" / "metrics.jsonl").exists()
    # the new run starts over at cycle 0 / round 0
    st = rd.read_state()
    assert (st.cycle, st.round) == (1, 1) and rd.shard_path(0).exists()
    assert [e["name"] for e in events(rd) if e["kind"] == "event"][0] == "fresh"


def test_stage_failure_stops(tmp_path, monkeypatch):
    monkeypatch.setenv("BGRL_STUB_TRAIN_EXIT", "3")
    rc, text = drive(tmp_path, "--cycles", "2")
    assert rc == 3
    assert "STOPPED: train stage exited 3 (infrastructure failure) in cycle 0, round 0" in text
    rd = RunDir("r", tmp_path)
    st = rd.read_state()
    assert (st.cycle, st.round) == (0, 0)              # state not advanced for that cycle
    assert rd.shard_path(0).exists()                   # artifacts left in place
    assert "stub train: round 0 cycle 0 exit 3" in rd.stage_log("train", 0).read_text()
    assert events(rd)[-1]["name"] == "stage_fail" and events(rd)[-1]["exit"] == 3
    assert not rd.stage_log("selfplay", 1).exists()    # the run stopped


def test_driver_torch_free(tmp_path):
    code = ("import sys, io; from bgrl.runtime import run; "
            f"rc = run.main(['--game', {GOOF!r}, '--run', 'r', '--runs-root', "
            f"{str(tmp_path)!r}, '--cycles', '1', '--no-mini-eval'], stage_modules={STUBS!r}, out=io.StringIO()); "
            "print('RC', rc, 'TORCH', 'torch' in sys.modules)")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ}, timeout=120)
    assert "RC 0 TORCH False" in p.stdout, p.stdout + p.stderr


def test_resume_continues_round_index(tmp_path):
    assert drive(tmp_path, "--cycles", "1")[0] == 0
    rc, text = drive(tmp_path, "--cycles", "1", "--set", "learner.lr=0.001",
                     "--set", "selfplay.play.random_opening_plies=1")
    assert rc == 0 and "resumed" in text
    rd = RunDir("r", tmp_path)
    assert rd.shard_path(0).exists() and rd.shard_path(1).exists()
    st = rd.read_state()
    assert (st.cycle, st.round, st.config_segment) == (2, 2, 1)
    names = [e["name"] for e in events(rd) if e["kind"] == "event"]
    assert names == ["fresh", "cycle_time", "config_change", "segment_start", "resume",
                     "cycle_time"]
    hist = rd.read_config_history()
    assert len(hist) == 1 and {d["path"] for d in hist[0]["diff"]} == {
        "learner.lr", "selfplay.play.random_opening_plies"}
    assert {d["class"] for d in hist[0]["diff"]} == {"FREE", "DATA"}
    assert json.loads(rd.config_json.read_text())["learner"]["lr"] == 0.001
    segs = rd.read_segments()
    assert [s["config_segment"] for s in segs] == [0, 1] and segs[1]["started_round"] == 1
    assert rd.clocks_json.exists() and json.loads(rd.clocks_json.read_text())["cycle"] == 1


def test_refusals(tmp_path):
    assert drive(tmp_path, "--cycles", "0")[0] == 0
    rc, text = drive(tmp_path, "--cycles", "1", "--set", "learner.nope=1")
    assert rc == 2 and "unknown config key" in text
    rc, text = drive(tmp_path, "--cycles", "1", "--skip-selfplay-first")
    assert rc == 2 and "no finished shard" in text
    rc, text = drive(tmp_path, "--cycles", "1", "--init-from", "x/1")   # r exists
    assert rc == 2 and "already exists" in text
    rc, text = drive(tmp_path, "--cycles", "1", "--clock", "reset")
    assert rc == 2 and "only with --init-from" in text
    rc, text = run.main(["--game", "bgrl.games.kuhn:KUHN2", "--run", "r", "--runs-root",
                         str(tmp_path), "--cycles", "1", "--no-mini-eval"], stage_modules=STUBS,
                        out=io.StringIO()
                        ), None
    assert rc == 2


def test_unknown_k_shape_stream_refused_before_selfplay(tmp_path):
    from bgrl.runtime import selfplay
    assert drive(tmp_path, "--cycles", "0", "--set", 'learner.k_shape={"nope": 1}')[0] == 0
    rd = RunDir("r", tmp_path)
    with pytest.raises(ConfigError, match="k_shape names unknown streams.*nope"):
        selfplay.run_round(rd, 0)
    assert not rd.partial_path(0).exists()


TINY = ["model.dim=32", "model.blocks=1", "model.heads=4", "train.device=cpu",
        "selfplay.server.device=cpu", "selfplay.actors=2", "selfplay.k=8",
        "selfplay.target_rows=64", "selfplay.min_games=16", "learner.batch_size=16",
        "learner.steps_per_epoch=4", "learner.probe_rows=16", "selfplay.ready_timeout_s=120",
        'selfplay.specs=[{"family": "small", "gen": "small"}]']


@pytest.mark.slow
def test_real_stages_two_cycles(tmp_path):
    """bgrl-run with the real stages: cold start, server + actors on CPU,
    train, resume -> checkpoints 0, 4, 8 and shards 0, 1."""
    sets = [x for s in TINY for x in ("--set", s)]
    rc, text = drive(tmp_path, "--cycles", "2", *sets, stubs=False)
    assert rc == 0, text
    rd = RunDir("r", tmp_path)
    assert rd.latest_step() == 8
    assert sorted(p.name for p in rd.archive_dir.iterdir()) == ["00000000", "00000004",
                                                               "00000008"]
    assert [p.name for p in rd.finished_shards()] == ["shard_000000.bgrl.gz",
                                                      "shard_000001.bgrl.gz"]
    kinds = [e["kind"] for e in events(rd)]
    assert kinds.count("round") == 2 and kinds.count("epoch") == 2
    ep = [e for e in events(rd) if e["kind"] == "epoch"]
    assert ep[0]["counters"]["logged_games"] == ep[0]["counters"]["games_drawn"]
    # cycle table: one row per cycle from the round + epoch events
    assert "CYCLE REPORT (cycles 0-1):" in text
    rows = [ln for ln in text.splitlines() if ln.startswith("   0     0") or
            ln.startswith("   1     1")]
    assert len(rows) >= 2, text
    # goofspiel's margin stream has a value head and no policy weight
    assert "no policy weight: margin" in rd.stage_log("train", 0).read_text()
    assert "note: streams with a value head but no policy weight: margin" in text
    # resume a config.json without cap_unit, then cap per seat
    d = json.loads(rd.config_json.read_text())
    del d["learner"]["cap_unit"]
    rd.config_json.write_text(json.dumps(d))
    rc, text = drive(tmp_path, "--cycles", "1", "--set", "learner.cap_unit=seat",
                     "--set", "learner.cap=2", stubs=False)
    assert rc == 0, text
    assert "learner.cap_unit  game -> seat  [FREE]" in text.replace('"', "")
    assert "epoch draw: " in text and "(cap 2 per seat)" in text
    evs = events(rd)
    plan = [e for e in evs if e["kind"] == "epoch"][-1]["plan"]
    rnd = [e for e in evs if e["kind"] == "round"][-1]
    assert plan["cap_unit"] == "seat" and plan["rung"] == 0
    assert plan["rows"] == rnd["rows_usable"] == 2 * 2 * rnd["games"]     # quota == draw
    assert plan["eligible_rows"] == rnd["rows_eligible"] and plan["discarded_frac"] > 0


class FakeMon:
    """GpuMonitor stand-in: one sample per take(); no PowerShell."""
    def __init__(self):
        self.started = self.stopped = False
        self.n = 0

    def start(self):
        self.started = True
        return self

    def stop(self, timeout=0.5):
        self.stopped = True

    def take(self):
        self.n += 1
        return {"samples": 1, "dedicated_mb": 1000.0, "shared_mb": 150.0 + self.n,
                "dedicated_max_mb": 1000.0, "shared_max_mb": 150.0 + self.n,
                "shared_by_pid": {"1": 2.0}}


def test_report_alarms_and_gpu_events(tmp_path):
    mon = FakeMon()
    out = io.StringIO()
    rc = run.main(["--game", GOOF, "--run", "r", "--runs-root", str(tmp_path), "--cycles", "1",
                   "--set", 'report.alarms={"gpu_shared_mb": [">", 100]}'],
                  stage_modules=STUBS, out=out, gpumon=mon)
    assert rc == 0 and mon.started and mon.stopped
    rd = RunDir("r", tmp_path)
    gpu = [e for e in events(rd) if e["kind"] == "event" and e["name"] == "gpu"]
    assert [(g["stage"], g["cycle"], g["shared_max_mb"]) for g in gpu] == [
        ("selfplay", 0, 151.0), ("train", 0, 152.0)]
    text = out.getvalue()
    assert "CYCLE REPORT (cycles 0-0):" in text
    assert "ALARM gpu_shared_mb: 152 > 100" in text
    assert "gpu_shared_mb (cycles 0): read shared GPU memory" in text
    al = [e for e in events(rd) if e["kind"] == "event" and e["name"] == "alarm"]
    assert len(al) == 1 and al[0]["alarm"] == "gpu_shared_mb"


def test_pause_file_stops_cleanly_and_is_consumed(tmp_path):
    assert drive(tmp_path, "--cycles", "1")[0] == 0
    rd = RunDir("r", tmp_path)
    (rd.path / run.PAUSE_FILE).write_text("")
    rc, text = drive(tmp_path, "--cycles", "3")
    assert rc == 0 and "PAUSED before cycle 1" in text, text
    assert not (rd.path / run.PAUSE_FILE).exists()
    assert rd.read_state().cycle == 1                       # nothing ran
    assert "paused" in [e.get("name") for e in events(rd) if e["kind"] == "event"]
    rc, text = drive(tmp_path, "--cycles", "1")             # same command resumes
    assert rc == 0 and rd.read_state().cycle == 2

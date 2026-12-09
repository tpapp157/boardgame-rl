"""The opt-in bgrl-run 'dash' stage -- off by default, runs the
dashboard's checkpoint jobs for the newest checkpoint when enabled (every N
cycles, --no-dash), non-fatal on failure, skips while the job lock is held,
and its knobs are explained. Stub selfplay / train stages (subprocesses);
the dash stage is the real bgrl.dash.stage."""

import io
import json
import os
from pathlib import Path

import pytest

from bgrl.core import metrics
from bgrl.dash import computed, jobs
from bgrl.dash.meta import run_meta
from bgrl.dash.store import STORE_ENV, Store
from bgrl.runtime import config_cli, run
from bgrl.runtime.gpumon import GpuMonitor
from bgrl.runtime.rundir import RunDir
from support.fixture_copy import copy_fixture

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
TESTS = str(Path(__file__).resolve().parents[2])
STUBS = {"selfplay": "fixtures.stub_selfplay", "train": "fixtures.stub_train"}
WITH_ECHO = {**STUBS, "dash": "fixtures.stub_dash_stage"}
HASH = "ab" * 32


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    pp = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", TESTS + (os.pathsep + pp if pp else ""))
    monkeypatch.setenv(STORE_ENV, str(tmp_path / "dashstore"))
    yield
    metrics.configure(None)


def drive(tmp_path, *extra, modules=STUBS):
    out = io.StringIO()
    rc = run.main(["--game", GOOF, "--run", "r", "--runs-root", str(tmp_path / "runs"),
                   "--no-mini-eval", *extra], stage_modules=modules, out=out,
                  gpumon=GpuMonitor(enabled=False))
    return rc, out.getvalue()


def events(rd, name):
    return [e for e in (json.loads(x) for x in rd.metrics_path.read_text().splitlines())
            if e.get("kind") == "event" and e.get("name") == name]


def _archive(rd, step, wh=HASH):
    d = rd.path / "archive" / f"{step:08d}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({"weights_hash": wh, "clocks": {"cycle": 0,
                                                                              "step": step}}))


def test_stage_skipped_by_default(tmp_path):
    rc, text = drive(tmp_path, "--cycles", "1", modules=WITH_ECHO)
    assert rc == 0, text
    rd = RunDir("r", tmp_path / "runs")
    assert not rd.stage_log("dash", 0).exists() and "dash stage" not in text
    assert events(rd, "stage_fail") == []
    assert run.STAGE_MODULES["dash"] == "bgrl.dash.stage"


def test_stage_runs_when_enabled(tmp_path):
    assert drive(tmp_path, "--cycles", "1")[0] == 0              # create the run
    rd = RunDir("r", tmp_path / "runs")
    _archive(rd, 4)
    _archive(rd, 8, "cd" * 32)                                    # the newest checkpoint
    sets = ["--set", "dash.enabled=true", "--set", 'dash.jobs=["echo"]',
            "--set", "dash.threads=2"]
    rc, text = drive(tmp_path, "--cycles", "1", *sets, modules=WITH_ECHO)
    assert rc == 0, text
    log = rd.stage_log("dash", 1).read_text(encoding="utf-8")
    assert "checkpoint 8, jobs echo, device cpu, 2 threads" in log and "1 computed" in log
    store = Store(rd.path.parent, run_meta(rd.path).pkg)
    rec = _result(store, "cd" * 32)
    assert rec["step"] == 8 and rec["cuda_env"] == "-1" and rec["omp"] == "2"
    assert _result(store, HASH) is None                           # only the newest
    assert events(rd, "stage_fail") == [] and rd.read_state().cycle == 2
    # the next cycle finds the result there (idempotent) ...
    rc, text = drive(tmp_path, "--cycles", "1", *sets, modules=WITH_ECHO)
    assert rc == 0 and "1 already there" in rd.stage_log("dash", 2).read_text(encoding="utf-8")
    # ... --no-dash skips the stage for one invocation ...
    rc, _ = drive(tmp_path, "--cycles", "1", "--no-dash", *sets, modules=WITH_ECHO)
    assert rc == 0 and not rd.stage_log("dash", 3).exists()
    # ... and dash.every runs it on cycles divisible by it only
    rc, _ = drive(tmp_path, "--cycles", "2", *sets, "--set", "dash.every=2",
                  modules=WITH_ECHO)
    assert rc == 0 and rd.stage_log("dash", 4).exists() and not rd.stage_log("dash", 5).exists()


def test_cycle_time_event(tmp_path):
    """One 'cycle_time' event per cycle with the wall seconds of
    the mini-eval and dash stages; null for a stage that did not run."""
    assert drive(tmp_path, "--cycles", "2")[0] == 0               # mini-eval and dash off
    rd = RunDir("r", tmp_path / "runs")
    got = [(e["cycle"], e["eval_s"], e["dash_s"]) for e in events(rd, "cycle_time")]
    assert got == [(0, None, None), (1, None, None)]
    _archive(rd, 8)
    # dash on even cycles only; the mini-eval module does not exist: it fails,
    # the run continues, and the time it took is logged
    out = io.StringIO()
    rc = run.main(["--game", GOOF, "--run", "r", "--runs-root", str(tmp_path / "runs"),
                   "--cycles", "2", "--set", "dash.enabled=true", "--set", 'dash.jobs=["echo"]',
                   "--set", "dash.every=2"], out=out, gpumon=GpuMonitor(enabled=False),
                  stage_modules={**WITH_ECHO, "mini_eval": "fixtures.no_such_stage"})
    assert rc == 0, out.getvalue()
    a, b = events(rd, "cycle_time")[2:]
    assert (a["cycle"], b["cycle"]) == (2, 3)
    assert a["eval_s"] > 0 and a["dash_s"] > 0 and b["eval_s"] > 0 and b["dash_s"] is None
    assert [e["stage"] for e in events(rd, "stage_fail")] == ["mini_eval"] * 2


def _result(store, wh):
    root = computed.ckpt_root(store) / wh[:16]
    files = sorted(root.glob("echo_*.json")) if root.is_dir() else []
    return json.loads(files[0].read_text()) if files else None


def test_stage_failure_non_fatal(tmp_path):
    """The default job is 'probe'; the stub run's shards are empty, so its
    probe set cannot be built: the stage fails (exit 2), the driver warns,
    logs stage_fail and goes on."""
    assert drive(tmp_path, "--cycles", "1")[0] == 0
    rd = RunDir("r", tmp_path / "runs")
    _archive(rd, 4)
    rc, text = drive(tmp_path, "--cycles", "2", "--set", "dash.enabled=true")
    assert rc == 0, text
    assert "WARNING: dash stage exited 2 in cycle 1; the run continues" in text
    fails = events(rd, "stage_fail")
    assert [(e["stage"], e["exit"], e["cycle"]) for e in fails] == [("dash", 2, 1), ("dash", 2, 2)]
    assert rd.read_state().cycle == 3
    assert "cannot build the probe set for r: no rows to draw a probe set from" in \
        rd.stage_log("dash", 1).read_text(encoding="utf-8")


def test_stage_skips_when_lock_held(tmp_path, monkeypatch, capsys):
    from fixtures.stub_dash_stage import EchoJob
    from bgrl.dash import stage
    src = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs" / "hx_v1_3p"
    copy_fixture(src, tmp_path / "runs" / "hx_v1_3p")
    monkeypatch.setitem(jobs.JOBS, "echo", EchoJob())
    rdir = tmp_path / "runs" / "hx_v1_3p"
    store = Store(rdir.parent, "hexrailway").ensure()
    lock = jobs.JobLock(store, "bgrl-dash compute (manual)").acquire()
    try:
        assert stage.main(["--run-dir", str(rdir), "--cycle", "9", "--jobs", "echo"]) == 0
        assert "dash stage: skipped: another checkpoint job runs" in capsys.readouterr().out
    finally:
        lock.release()
    assert stage.main(["--run-dir", str(rdir), "--cycle", "9", "--jobs", "echo"]) == 0
    out = capsys.readouterr().out
    assert "checkpoint 102000" in out and "1 computed" in out
    assert stage.main(["--run-dir", str(tmp_path / "nope"), "--jobs", "echo"]) == 2


def test_explain_lists_dash_fields():
    by = {r["path"]: r for r in config_cli.explain_rows()}
    for k in ("dash.enabled", "dash.jobs", "dash.every", "dash.threads"):
        assert by[k]["class"] == "FREE" and by[k]["doc"].strip(), k
    out = io.StringIO()
    assert config_cli.main(["explain", "dash"], out=out) == 0
    text = out.getvalue()
    assert "dash.enabled = false  [FREE]" in text and "--no-dash" in text
    assert 'dash.jobs = ["probe"]  [FREE]' in text

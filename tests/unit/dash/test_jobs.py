"""Checkpoint jobs: result identity by weights hash (a rollback
never serves a stale result), idempotent skips, the one-job-per-package
lock and stale-lock recovery, the CPU guard, gc, the CLI and the API."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from bgrl.dash import cli, computed, fitworker, jobs
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashCore
from bgrl.dash.store import STORE_ENV, Store
from bgrl.play.httpcore import Ctx, HttpError
from support.fixture_copy import copy_fixture

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
RUN = "hx_v1_3p"
NOW = 1795400000.0


class EchoJob:
    """A torch-free test job: reads the checkpoint's meta.json and stores
    its step, cycle and weights hash plus one array."""
    name = "echo"

    def __init__(self, fail_steps=()):
        self.calls = []
        self.devices = []
        self.fail_steps = set(fail_steps)

    def inputs(self, meta, store=None):
        return jobs.InputsSpec(set_hash="s1", game_source_hash=jobs.game_source_hash(meta.path))

    def run(self, ckpt, inputs, guard):
        self.calls.append(ckpt.step)
        self.devices.append(guard.device)
        if ckpt.step in self.fail_steps:
            raise RuntimeError("boom")
        meta = json.loads((ckpt.path / "meta.json").read_text(encoding="utf-8"))
        return ({"meta_hash": meta["weights_hash"], "cuda_env": os.environ.get(
                    "CUDA_VISIBLE_DEVICES")},
                {"x": np.arange(3) + ckpt.step})


@pytest.fixture()
def root(tmp_path):
    r = tmp_path / "runs"
    copy_fixture(FIX / RUN, r / RUN)
    return r


@pytest.fixture()
def core(root, tmp_path):
    return DashCore(root, resolve_scope("hexrailway"),
                    store=Store(root, "hexrailway", override=tmp_path / "store"),
                    clock=lambda: NOW)


@pytest.fixture()
def echo(monkeypatch):
    """The registry holds only the test job here (these tests are about the
    framework; the probe job has its own tests)."""
    j = EchoJob()
    monkeypatch.setattr(jobs, "JOBS", {"echo": j})
    return j


class _Guard:
    device, threads = "cpu", 4


def _compute(core, **kw):
    kw.setdefault("guard", _Guard())
    kw.setdefault("out", None)
    return jobs.run_compute(core.store, core.metas()[RUN], **kw)


def _rewrite_meta(root, step, new_hash):
    p = root / RUN / "archive" / f"{step:08d}" / "meta.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m["weights_hash"] = new_hash
    p.write_text(json.dumps(m), encoding="utf-8")
    t = time.time() + 5
    os.utime(p, (t, t))                       # a later mtime, as a real rewrite has


# ---------------------------------------------------------------------------
def test_identity_survives_rollback(core, root, echo):
    """A step re-created with new weights gets a new hash: its result is
    computed again, the old one is never served for it, the others stay."""
    st = _compute(core)
    index = computed.ckpt_index(root / RUN)
    assert st["done"] == len(index) == 8 and st["failed"] == 0
    ih = echo.inputs(core.metas()[RUN]).hash
    old = index[8000]["weights_hash"]
    rec, arr = computed.load_result(core.store, old, "echo", ih)
    assert rec["step"] == 8000 and rec["meta_hash"] == old and list(arr["x"]) == [8000, 8001, 8002]
    core.refresh(RUN)
    assert core.collector.state(RUN).ckpts[8000]["weights_hash"] == old
    new = "ab" * 32
    _rewrite_meta(root, 8000, new)                       # rollback: same step, new weights
    echo.calls.clear()
    st = _compute(core)
    assert echo.calls == [8000] and st["done"] == 1 and st["skipped"] == 7
    rec, _ = computed.load_result(core.store, new, "echo", ih)
    assert rec["meta_hash"] == new
    assert computed.has_result(core.store, old, "echo", ih)     # still there, under its hash
    # the dashboard's index follows the rewrite too (meta.json mtime)
    core.refresh(RUN)
    assert core.collector.state(RUN).ckpts[8000]["weights_hash"] == new
    cov = computed.coverage(core.store, core.collector.state(RUN).ckpts, "echo", ih)
    assert all(cov.values())
    # another input set is another result
    assert not computed.has_result(core.store, new, "echo", jobs.InputsSpec(set_hash="s2").hash)


def test_idempotent_skip(core, echo):
    _compute(core)
    n = len(echo.calls)
    st = _compute(core)
    assert len(echo.calls) == n and st["skipped"] == n and st["done"] == 0
    st = _compute(core, steps=[4000, 6000])
    assert st["total"] == 2 and st["skipped"] == 2
    st = _compute(core, steps=[4000], force=True)
    assert st["done"] == 1 and echo.calls[-1] == 4000
    with pytest.raises(jobs.ConfigError):
        _compute(core, steps=[4001])
    with pytest.raises(jobs.ConfigError):
        _compute(core, jobs=["nope"])
    # progress file and a failing checkpoint that does not stop the rest
    bad = EchoJob(fail_steps={6000})
    jobs.JOBS["echo"] = bad
    st = _compute(core, force=True)
    assert st["failed"] == 1 and st["done"] == 7 and st["state"] == "done_with_errors"
    rs = jobs.read_status(core.store, RUN)
    assert rs["state"] == "done_with_errors" and "6000 echo: RuntimeError: boom" in rs["errors"][0]


def test_lock_one_at_a_time(core, echo):
    lock = jobs.JobLock(core.store, "manual").acquire()
    try:
        assert jobs.lock_state(core.store)["cmd"] == "manual"
        with pytest.raises(jobs.LockHeld, match="another checkpoint job runs"):
            _compute(core)
        with pytest.raises(jobs.LockHeld):
            jobs.start_compute(core.store, "hexrailway", RUN, ["echo"], core.runs_root,
                               spawn=lambda *a, **k: 1)
        with pytest.raises(jobs.LockHeld):
            jobs.JobLock(core.store).acquire()
        assert echo.calls == []
    finally:
        lock.release()
    assert not jobs.lock_path(core.store).exists()
    _compute(core)
    assert not jobs.lock_path(core.store).exists()          # released after the run


def _dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_stale_lock_recovered(core, echo):
    dead = _dead_pid()
    assert not fitworker.pid_alive(dead)
    lp = jobs.lock_path(core.store)
    lp.parent.mkdir(parents=True, exist_ok=True)
    lp.write_text(json.dumps({"pid": dead, "started": 0, "cmd": "crashed"}), encoding="utf-8")
    assert jobs.lock_state(core.store) is None                # a dead holder is no holder
    msgs = []
    st = _compute(core, out=msgs.append)
    assert st["done"] == 8 and any("stale job lock" in m and str(dead) in m for m in msgs)
    assert not lp.exists()
    # a 'running' status whose process died reads as failed
    sp = jobs.status_path(core.store, RUN)
    d = json.loads(sp.read_text(encoding="utf-8"))
    sp.write_text(json.dumps({**d, "state": "running", "pid": dead}), encoding="utf-8")
    assert jobs.read_status(core.store)["state"] == "failed"


def test_cpu_guard_asserted(core, echo, tmp_path, monkeypatch):
    """run_compute applies cpu_guard itself (CUDA hidden, threads capped);
    the detached job process is started with CUDA hidden."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    st = jobs.run_compute(core.store, core.metas()[RUN], steps=[4000], out=None, threads=2)
    assert st["done"] == 1 and echo.devices == ["cpu"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    rec, _ = computed.load_result(core.store, computed.ckpt_index(core.metas()[RUN].path)
                                  [4000]["weights_hash"], "echo",
                                  echo.inputs(core.metas()[RUN]).hash)
    assert rec["cuda_env"] == "-1" and rec["device"] == "cpu"
    import torch
    assert not torch.cuda.is_available()
    # the spawned process (what POST /api/compute starts)
    probe = tmp_path / "probe.py"
    probe.write_text("import os\nprint('CVD=' + os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'),"
                     " 'OMP=' + os.environ.get('OMP_NUM_THREADS', 'unset'))\n", encoding="utf-8")
    logp = tmp_path / "spawn.log"
    pid = fitworker.spawn_detached([sys.executable, "-I", str(probe)], logp, threads=3)
    for _ in range(100):
        if not fitworker.pid_alive(pid) and logp.read_text(encoding="utf-8").strip():
            break
        time.sleep(0.1)
    assert logp.read_text(encoding="utf-8").split() == ["CVD=-1", "OMP=3"]
    cmd = jobs.compute_command("hexrailway", RUN, ["echo"], core.runs_root, threads=3)
    assert cmd[1:4] == ["-m", "bgrl.dash.cli", "compute"] and "--missing" in cmd


def test_gc_dry_run(core, root, echo, monkeypatch, capsys):
    """gc keeps results of every hash in a checkpoint index -- pruned steps
    included -- and removes the rest; --dry-run removes nothing."""
    _compute(core)
    ih = echo.inputs(core.metas()[RUN]).hash
    orphan = "cd" * 32
    computed.write_result(core.store, orphan, "echo", ih, {"step": 1})
    core.refresh(RUN)
    pruned_hash = computed.ckpt_index(root / RUN)[6000]["weights_hash"]
    shutil.rmtree(root / RUN / "archive" / f"{6000:08d}")          # pruned after computing
    keep = {c["weights_hash"] for c in computed.ckpt_index(root / RUN).values()}
    core.refresh(RUN)
    keep |= {c["weights_hash"] for c in core.collector.state(RUN).ckpts.values()}
    assert pruned_hash in keep                                     # the index keeps it
    gone = computed.gc(core.store, keep, dry_run=True)
    assert [g["hash"] for g in gone] == [orphan[:16]] and not gone[0]["removed"]
    assert computed.has_result(core.store, orphan, "echo", ih)
    # the CLI (store via BGRL_DASH_STORE)
    monkeypatch.setenv(STORE_ENV, str(Path(core.store.root).parent))
    rc = cli.main(["gc", "--game", "hexrailway", "--runs-root", str(root), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0 and "would remove 1 checkpoint result dirs" in out and orphan[:16] in out
    assert computed.has_result(core.store, orphan, "echo", ih)
    rc = cli.main(["gc", "--game", "hexrailway", "--runs-root", str(root)])
    assert rc == 0 and "removed 1 checkpoint result dirs" in capsys.readouterr().out
    assert not computed.has_result(core.store, orphan, "echo", ih)
    assert computed.has_result(core.store, pruned_hash, "echo", ih)


def test_cli_compute(core, root, echo, monkeypatch, capsys):
    monkeypatch.setenv(STORE_ENV, str(Path(core.store.root).parent))
    argv = ["compute", RUN, "--game", "hexrailway", "--runs-root", str(root), "--jobs", "echo",
            "--steps", "4000,6000", "--threads", "2"]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "device cpu, 2 threads" in out and "[2/2]" in out and "2 computed" in out
    assert cli.main(argv) == 0 and "2 already there" in capsys.readouterr().out
    assert cli.main(["compute", "nope", "--game", "hexrailway", "--runs-root", str(root)]) == 2
    lock = jobs.JobLock(core.store, "other").acquire()
    try:
        assert cli.main(argv) == 3
        assert "another checkpoint job runs" in capsys.readouterr().err
    finally:
        lock.release()
    monkeypatch.setattr(jobs, "JOBS", {})                       # nothing registered
    assert cli.main(argv[:6]) == 2                                # default: every job
    assert "no checkpoint job is available" in capsys.readouterr().err


def _post(core, body):
    fn, groups = core.router.match("POST", "/api/compute")
    return fn(Ctx(core, groups, {}, None, {}), body)


def test_api_compute(core, echo, monkeypatch):
    calls = []
    core.spawn_compute = lambda cmd, log, threads=4, env_extra=None: \
        calls.append((cmd, log, env_extra)) or 4242
    out = _post(core, {"run": RUN, "jobs": ["echo"]})
    assert out == {"state": "started", "pid": 4242, "run": RUN, "jobs": ["echo"]}
    cmd, logp, env = calls[0]
    assert cmd[cmd.index("compute") + 1] == RUN and "--missing" in cmd
    assert Path(logp).name == "jobs.log"
    # the server's explicit store is handed to the child (<base>/<pkg> = store.root)
    assert Path(env[STORE_ENV]) / "hexrailway" == Path(core.store.root)
    # the lock was reserved BEFORE the spawn -- a double click starts
    # nothing and says "running"; the child takes the reservation over
    again = _post(core, {"run": RUN, "jobs": ["echo"]})
    assert again["state"] == "running" and again["already"] and len(calls) == 1
    child = jobs.JobLock(core.store, "child", token=env[jobs.TOKEN_ENV]).acquire()
    rec = json.loads(jobs.lock_path(core.store).read_text(encoding="utf-8"))
    assert rec["pid"] == os.getpid() and "token" not in rec and rec["ctime"]
    child.release()
    assert not jobs.lock_path(core.store).exists()
    for bad in ({"run": RUN, "jobs": ["nope"]}, {"jobs": ["echo"]}, {"run": RUN, "jobs": "echo"}):
        with pytest.raises(HttpError) as e:
            _post(core, bad)
        assert e.value.code == "bad_request"
    with pytest.raises(HttpError) as e:
        _post(core, {"run": "not_a_run"})
    lock = jobs.JobLock(core.store, "manual").acquire()
    try:
        with pytest.raises(HttpError) as e:
            _post(core, {"run": RUN})
        assert e.value.code == "conflict"
        g = core.get("/api/compute")
        assert g["lock"]["cmd"] == "manual" and g["jobs"] == ["echo"]
    finally:
        lock.release()
    assert core.get("/api/compute")["status"]["state"] == "none"

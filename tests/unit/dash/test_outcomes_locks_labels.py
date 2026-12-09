"""Outcome plumbing, no tables.json, activity in memory only, per-core
declaration caches, CLI --game, the compute lock handoff and pid reuse,
IQR / mix labels."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from bgrl.dash import cli, decl as D, fitworker, fmt, jobs
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashCore
from bgrl.dash.store import Store
from bgrl.dash.strength import TEAMS_UNSUPPORTED, n_label
from bgrl.dash.views import runs as RV
from support.fixture_copy import copy_fixture

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
RUN = "hx_v1_3p"
NOW = 1795400000.0


@pytest.fixture()
def root(tmp_path):
    r = tmp_path / "runs"
    copy_fixture(FIX / RUN, r / RUN)
    return r


def _core(root, tmp_path, name="store"):
    return DashCore(root, resolve_scope("hexrailway"),
                    store=Store(root, "hexrailway", override=tmp_path / name),
                    clock=lambda: NOW)


def _pin(game, outcome, primary="win"):
    D.set_decl(game, D.from_hooks(game, SimpleNamespace(dash=None), outcome=outcome,
                                  primary_stream=primary))


# ---- outcome / primary_stream ---------------------------------------------------------------
def test_strength_gets_outcome(root, tmp_path):
    core = _core(root, tmp_path)
    game = core.metas()[RUN].game
    _pin(game, "coop", "win")
    s = core.refresh(RUN).strength
    assert s["outcome"] == "coop" and s["coop_scale"] == "coop_mean:win"
    assert RV.strength_block(s)["kind"] == "coop"
    # teams: no FFA numbers anywhere, one stated reason
    core2 = _core(root, tmp_path, "store2")
    _pin(game, "teams")
    s = core2.refresh(RUN).strength
    assert s["unsupported"] == TEAMS_UNSUPPORTED
    assert not s["anchors"] and s["refit"] is None and not s["asof"]
    b = RV.strength_block(s)
    assert b["kind"] == "unsupported" and b["text"] == TEAMS_UNSUPPORTED
    fig = core2.get(f"/api/figure/strength/anchors?runs={RUN}")
    assert fig["meta"]["empty"]["why"] == TEAMS_UNSUPPORTED
    fig = core2.get(f"/api/figure/strength/elo?runs={RUN}")
    assert fig["meta"]["empty"]["why"] == TEAMS_UNSUPPORTED


def test_ffa_has_no_coop_heuristic(root, tmp_path):
    """An FFA run is never shown as coop, whatever it logged."""
    core = _core(root, tmp_path)
    _pin(core.metas()[RUN].game, "ffa")
    s = core.refresh(RUN).strength
    assert s["outcome"] == "ffa" and RV.strength_block(s)["kind"] == "anchor"


# ---- writes -----------------------------------------------------------------------------------
def test_no_tables_json_written(root, tmp_path):
    core = _core(root, tmp_path)
    v = core.refresh(RUN)
    assert v.tables and v.tables["cycles"]["cycle"]
    assert not list((tmp_path / "store").rglob("tables.json"))


def test_activity_not_persisted(root, tmp_path):
    core = _core(root, tmp_path)
    v = core.refresh(RUN)
    state = core.store.run_derived(RUN) / "head.json"
    before, ver = state.read_bytes(), v.version
    log = root / RUN / "logs" / "train_9999.log"
    log.write_text("x")
    os.utime(log, (NOW + 50, NOW + 50))
    cs = core.collector.collect_run(core.metas()[RUN])
    assert cs.activity and not cs.changed and cs.version == ver
    assert state.read_bytes() == before
    assert core.refresh(RUN).version == ver
    assert "logs_mtime_ns" not in json.loads(before)
    assert core.collector.state(RUN).logs_mtime_ns > 0          # still used for the last activity


# ---- caches -----------------------------------------------------------------------------------
def test_two_cores_isolated_decl_cache(root, tmp_path):
    a, b = _core(root, tmp_path, "sa"), _core(root, tmp_path, "sb")
    game = "nosuchpkg_two_cores.mod:GAME"
    da = a.decls.decl_for(game)
    assert da.error and game in a.decls.decls and game not in b.decls.decls
    a.decls.decls[game] = D.Decl(game)                         # one core's edit
    assert b.decls.decl_for(game).error                        # not seen by the other
    assert a.decl_runner is not b.decl_runner
    a.decls.resolve("os.path:join")
    assert "os.path:join" in a.decls.refs and "os.path:join" not in b.decls.refs


# ---- CLI --------------------------------------------------------------------------------------
def test_cli_game_required(capsys):
    for cmd in cli.COMMANDS:
        with pytest.raises(SystemExit) as ex:
            cli.main([cmd])
        assert ex.value.code == 2
        assert "--game" in capsys.readouterr().err


def test_cli_game_accepts_module_ref(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("BGRL_DASH_STORE", str(tmp_path / "store"))   # never into FIX
    assert cli.main(["status", "--game", "hexrailway.game:GAME", "--runs-root", str(FIX),
                     "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [r["run"] for r in out["table"]["rows"]] == ["hx_v1_3p"]   # narrowed to the module
    assert cli.main(["status", "--game", "hexrailway", "--runs-root", str(FIX),
                     "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["table"]["rows"]) == 2
    assert cli.main(["status", "--game", "bad game", "--runs-root", str(FIX)]) == 2
    assert not (FIX / "_dash").exists()


# ---- compute lock -----------------------------------------------------------------------------
def test_start_compute_double_click(root, tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "JOBS", {"echo": object()})
    core = _core(root, tmp_path)
    calls = []
    spawn = lambda cmd, log, threads=4, env_extra=None: calls.append(env_extra) or 99  # noqa
    first = jobs.start_compute(core.store, "hexrailway", RUN, ["echo"], root, spawn=spawn)
    second = jobs.start_compute(core.store, "hexrailway", RUN, ["echo"], root, spawn=spawn)
    assert first["state"] == "started" and len(calls) == 1
    assert second["state"] == "running" and second["message"] == "already running"
    # another run while the lock is held: a real conflict
    with pytest.raises(jobs.LockHeld):
        jobs.start_compute(core.store, "hexrailway", "other", ["echo"], root, spawn=spawn)
    # a failed spawn frees its reservation
    jobs.lock_path(core.store).unlink()

    def boom(*a, **k):
        raise OSError("no")
    with pytest.raises(OSError):
        jobs.start_compute(core.store, "hexrailway", RUN, ["echo"], root, spawn=boom)
    assert not jobs.lock_path(core.store).exists()


def test_lock_pid_reuse(root, tmp_path):
    core = _core(root, tmp_path)
    me = fitworker.proc_id()
    assert me["ctime"] is not None and fitworker.pid_alive(me["pid"], me["ctime"])
    # same live pid, another creation time: a different process -> stale
    assert not fitworker.pid_alive(me["pid"], me["ctime"] - 3600)
    lp = jobs.lock_path(core.store)
    lp.parent.mkdir(parents=True, exist_ok=True)
    lp.write_text(json.dumps({"pid": me["pid"], "ctime": me["ctime"] - 3600,
                              "started": 0, "cmd": "old"}), encoding="utf-8")
    assert jobs.lock_state(core.store) is None
    lock = jobs.JobLock(core.store, "new").acquire()
    assert lock.recovered["cmd"] == "old"
    lock.release()
    # a record without ctime uses the pid alone
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    assert not fitworker.pid_alive(p.pid) and fitworker.pid_alive(os.getpid())


def test_status_per_run(root, tmp_path):
    core = _core(root, tmp_path)
    a = jobs.Progress(core.store, "run_a", ["echo"], 1, out=None)
    a.end("done")
    b = jobs.Progress(core.store, "run_b", ["echo"], 1, out=None)
    assert jobs.read_status(core.store, "run_a")["state"] == "done"
    assert jobs.read_status(core.store, "run_b")["state"] == "running"     # b did not hide a
    assert jobs.read_status(core.store, "nope") == {"state": "none"}
    b.end("failed", "x")
    assert jobs.read_status(core.store)["run"] == "run_b"                 # the newest
    assert jobs.status_path(core.store, "run_a").parent.name == jobs.STATUS_DIR


# ---- labels -----------------------------------------------------------------------------------
def test_iqr_format_not_ci():
    assert fmt.iqr(487.2, 554.0, fmt.elo) == "IQR +487–+554"
    assert fmt.iqr(None, 3) == ""
    assert "[" not in fmt.iqr(0.1, 0.2)


def test_iqr_on_runs_card(root, tmp_path):
    core = _core(root, tmp_path)
    s = core.refresh(RUN).strength
    e = RV.strength_block(s)["elo"]
    assert e is not None
    assert e["spread"].startswith("IQR ") and "[" not in e["spread"]


def test_mix_label_mentions_mirror():
    assert n_label("mix", "mirror") == "pooled N (normalised by mirror E[1/N])"
    assert n_label("mix", None) == "pooled N (unscaled share)"
    assert n_label(3) == "3p" and n_label("4") == "4p"

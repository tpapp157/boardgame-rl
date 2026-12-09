"""The background-fit cap (a queue in start order), the live debounce of
run-local refits, and `gc` of computed/studies/. Spawning is replaced by a
stub that hands out this process's pid (alive, with its real creation time), so nothing is started."""

import json
import os
import time
from pathlib import Path

import pytest

from bgrl.core.io import atomic_write_json, ensure_dir
from bgrl.dash import cli, computed, fitworker, studies, views
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import STORE_ENV, Store
from bgrl.dash.views import pick
from bgrl.dash.views import studies as SV

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash"
RUNS = FIX / "runs"
NOW = 1795400000.0
RUN = "hx_ts_mixaug"


class _T:
    """A minimal fit target (fitworker needs .id and .to_json())."""

    def __init__(self, tid):
        self.id = tid

    def to_json(self):
        # a spec no PoolSpec accepts: a worker run in-process fails at once
        return {"id": self.id, "label": self.id, "spec": {"no_such_field": 1}, "options": {}}


@pytest.fixture()
def spawned(monkeypatch):
    calls = []

    def fake(job_path, log_path):
        calls.append(Path(job_path).parent.name)
        return os.getpid()
    monkeypatch.setattr(fitworker, "_spawn", fake)
    return calls


def _store(tmp_path):
    return Store(tmp_path / "runs", "hexrailway", override=tmp_path / "store").ensure()


def _finish(store, key, *, target=None, pointer=False, cycle=None, age_s=0.0):
    """Make `key` a completed fit (as run_job leaves it)."""
    d = ensure_dir(fitworker.fit_dir(store, key))
    fin = time.time() - age_s
    if target is not None and not (d / "job.json").exists():
        atomic_write_json(d / "job.json", {"key": key, "target": {"id": target}, "n_sim": 0})
    atomic_write_json(d / "fit.json", {"key": key, "target": target, "finished": fin})
    os.utime(d / "fit.json", (fin, fin))
    try:
        (d / "status.json").unlink()
    except OSError:
        pass
    if pointer:
        p = fitworker._target_file(store, target)
        ensure_dir(p.parent)
        ptr = {"target": target, "key": key, "finished": fin}
        if cycle is not None:
            ptr["cycle"] = cycle
        atomic_write_json(p, ptr)


# ---- the cap ------------------------------------------------------------------
def test_fit_queue_cap(tmp_path, spawned):
    store = _store(tmp_path)
    keys = ["a1" * 8, "b2" * 8, "c3" * 8]
    outs = [fitworker.start(store, _T(f"p:t{i}"), k, max_fits=1) for i, k in enumerate(keys)]
    assert [o["state"] for o in outs] == ["running", "queued", "queued"]
    assert [o.get("ahead") for o in outs[1:]] == [1, 2]
    assert spawned == [keys[0]]
    assert fitworker.queue(store) == keys[1:] and fitworker.live_workers(store) == [keys[0]]
    st = fitworker.state(store, "p:t1", keys[1])
    assert st["state"] == "fitting" and st["queued"] and st["text"] == "queued (1 ahead)"
    # reading a queued state pumps, but the slot is taken: nothing starts
    assert fitworker.job_state(store, keys[2])["state"] == "queued" and spawned == [keys[0]]
    # the worker exits (its status gone, fit.json written): the next one, in order
    _finish(store, keys[0], target="p:t0")
    assert fitworker.pump(store) == [keys[1]]
    assert spawned == keys[:2]
    assert fitworker.job_state(store, keys[1])["state"] == "running"
    assert fitworker.job_state(store, keys[2]) == {
        "state": "queued", "ahead": 1,
        "queued": json.loads((fitworker.fit_dir(store, keys[2]) / "status.json")
                             .read_text())["queued"]}
    # a newer key of the same target replaces its queued one before it runs
    k4 = "d4" * 8
    assert fitworker.start(store, _T("p:t2"), k4, max_fits=1)["state"] == "queued"
    assert not fitworker.fit_dir(store, keys[2]).exists()
    assert fitworker.queue(store) == [k4]
    # a dead worker frees its slot: the queued key's own state read starts it
    sp = fitworker.fit_dir(store, keys[1]) / "status.json"
    atomic_write_json(sp, {**json.loads(sp.read_text()), "pid": 2 ** 30})
    assert fitworker.job_state(store, keys[1])["state"] == "failed"
    assert fitworker.job_state(store, k4)["state"] == "running" and spawned[-1] == k4
    # a cap of 2 runs two at once
    k5, k6 = "e5" * 8, "f6" * 8
    assert fitworker.start(store, _T("p:t5"), k5, max_fits=2)["state"] == "running"
    assert fitworker.start(store, _T("p:t6"), k6, max_fits=2)["state"] == "queued"


def test_worker_exit_pumps_queue(tmp_path, spawned):
    """run_job's last act starts the next queued fit (here: a failing job)."""
    store = _store(tmp_path)
    k1, k2 = "a1" * 8, "b2" * 8
    fitworker.start(store, _T("p:x"), k1)
    fitworker.start(store, _T("p:y"), k2)
    assert spawned == [k1]
    # the 'worker' of k1 runs in this process and fails (its spec is empty)
    assert fitworker.run_job(fitworker.fit_dir(store, k1) / "job.json") == 1
    assert spawned == [k1, k2]
    assert fitworker.job_state(store, k1)["state"] == "failed"


# ---- refit debounce ------------------------------------------------------------
@pytest.fixture()
def app(tmp_path):
    views.load_all()
    a = DashApp(RUNS, resolve_scope("hexrailway"),
                store=Store(RUNS, "hexrailway", override=tmp_path / "store"),
                clock=lambda: NOW)
    a.refresh(RUN)
    return a


def test_refit_debounce(app, spawned, monkeypatch):
    t = SV.targets(app)[1][f"r:{RUN}"]
    key = studies.fit_key(t)
    top = app.collector.state(RUN).top()
    assert isinstance(top, int) and top > 5
    old = "ab" * 8                                     # the shown fit, from cycle top - 2
    _finish(app.store, old, target=t.id, pointer=True, cycle=top - 2)
    st = SV._state(app, t)
    assert st["state"] == "debounced" and st["shown"] == old and st["key"] == key
    assert st["text"] == f"fit from c{top - 2}; refits every 5 cycles"
    assert pick._scale_list(app, [t])[0]["text"] == st["text"]
    # K cycles later it is stale again (the page starts the refit by itself)
    _finish(app.store, old, target=t.id, pointer=True, cycle=top - 5)
    assert SV._state(app, t)["state"] == "stale"
    # a fit older than REFIT_AFTER_S refits whatever the cycle (so a run that
    # has stopped gets its last cycles); dash.json fits.refit_every overrides K
    _finish(app.store, old, target=t.id, pointer=True, cycle=top - 2)
    with monkeypatch.context() as mp:
        mp.setattr(studies, "REFIT_AFTER_S", 0.0)
        assert SV._state(app, t)["state"] == "stale"
    assert SV._state(app, t)["state"] == "debounced"
    app.settings["fits"] = {"refit_every": 2}
    assert SV._state(app, t)["state"] == "stale"
    app.settings["fits"] = {"refit_every": 10}
    assert SV._state(app, t)["text"].endswith("refits every 10 cycles")
    # a fit without a recorded cycle never debounces
    _finish(app.store, old, target=t.id, pointer=True)
    assert SV._state(app, t)["state"] == "stale"
    # "Refit now": a POST starts a fit even while debounced, and records the cycle
    _finish(app.store, old, target=t.id, pointer=True, cycle=top - 1)
    assert SV._state(app, t)["state"] == "debounced"
    out = views.ACTIONS[("studies", "fit")](app, {"id": t.id})
    assert out["state"] == "running" and spawned == [key]
    job = json.loads((fitworker.fit_dir(app.store, key) / "job.json").read_text())
    assert job["cycle"] == top and job["max_fits"] == 1
    assert SV._state(app, t)["state"] == "fitting"
    # other targets (a study) never debounce
    s = next(x for x in SV.targets(app)[1].values() if x.id.startswith("s:"))
    assert SV.run_cycle(app, s) is None


# ---- gc --------------------------------------------------------------------------
def _dir(store, key, *, job=None, status=None, age_s=0.0):
    d = ensure_dir(fitworker.fit_dir(store, key))
    if job is not None:
        atomic_write_json(d / "job.json", job)
    if status is not None:
        atomic_write_json(d / "status.json", status)
    t = time.time() - age_s
    for p in [*d.iterdir(), d]:
        os.utime(p, (t, t))
    return d


def test_gc_prunes_study_fits(tmp_path, capsys, monkeypatch):
    store = _store(tmp_path)
    day = 86400.0
    k = {n: f"{i:02x}" * 8 for i, n in enumerate(
        ["a_old", "a_new", "a_audit_old", "a_audit_new", "b_ptr", "b_newer",
         "failed_old", "failed_new", "orphan_old", "queued_old", "running"], start=1)}
    _finish(store, k["a_old"], target="p:A", age_s=3 * day)
    _finish(store, k["a_new"], target="p:A", pointer=True, age_s=2 * day)
    for name, age in (("a_audit_old", 3 * day), ("a_audit_new", 2.5 * day)):
        _dir(store, k[name], job={"key": k[name], "target": {"id": "p:A"}, "n_sim": 200})
        _finish(store, k[name], target="p:A", age_s=age)
    _finish(store, k["b_ptr"], target="s:B", pointer=True, age_s=2 * day)
    _finish(store, k["b_newer"], target="s:B", age_s=1 * day)        # e.g. an n_sim-less refit
    _dir(store, k["failed_old"], job={"target": {"id": "p:C"}, "n_sim": 0},
         status={"state": "failed", "error": "x"}, age_s=2 * day)
    _dir(store, k["failed_new"], job={"target": {"id": "p:C"}, "n_sim": 0},
         status={"state": "failed", "error": "x"}, age_s=60)
    _dir(store, k["orphan_old"], age_s=2 * day)
    _dir(store, k["queued_old"], job={"target": {"id": "p:D"}, "n_sim": 0},
         status={"state": "queued", "queued": 1.0}, age_s=5 * day)
    _dir(store, k["running"], job={"target": {"id": "p:E"}, "n_sim": 0},
         status={"state": "running", **fitworker.proc_id()}, age_s=5 * day)
    dangling = fitworker._target_file(store, "p:gone")
    atomic_write_json(dangling, {"target": "p:gone", "key": "99" * 8})
    os.utime(dangling, (time.time() - 2 * day,) * 2)

    want = {(k["a_old"], "superseded"), (k["a_audit_old"], "superseded"),
            (k["failed_old"], "failed"), (k["orphan_old"], "orphan"), ("99" * 8, "pointer")}
    dry = computed.gc_studies(store, dry_run=True)
    assert {(g["key"], g["kind"]) for g in dry} == want and not any(g["removed"] for g in dry)
    assert all(fitworker.fit_dir(store, x).exists() for x in k.values())
    # the CLI: --dry-run lists, then gc removes (store via BGRL_DASH_STORE)
    monkeypatch.setenv(STORE_ENV, str(tmp_path / "store"))
    rc = cli.main(["gc", "--game", "hexrailway", "--runs-root", str(RUNS), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0 and "would remove 5 study fits" in out and k["a_old"] in out
    assert fitworker.fit_dir(store, k["a_old"]).exists()
    rc = cli.main(["gc", "--game", "hexrailway", "--runs-root", str(RUNS)])
    assert rc == 0 and "removed 5 study fits" in capsys.readouterr().out
    left = {d.name for d in fitworker.fits_root(store).iterdir() if d.is_dir()} - {"targets"}
    assert left == {k[n] for n in ("a_new", "a_audit_new", "b_ptr", "b_newer", "failed_new",
                                   "queued_old", "running")}
    assert not dangling.exists()
    assert fitworker.last_fit(store, "p:A")[0] == k["a_new"]        # the shown fit is intact
    assert computed.gc_studies(store) == []                          # idempotent

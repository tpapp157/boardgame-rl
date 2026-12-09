"""Run-level failure isolation, the Settings object, colours not persisted
from a GET, and the second-server warning.
Every run dir used here is a COPY of the fixture runs_root in tmp_path, and
every store is in tmp_path."""

import http.client
import json
import os
import threading
from pathlib import Path

import pytest

from bgrl.dash import server as S
from bgrl.dash import settings as DS
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp, DashCore
from bgrl.dash.store import Store
from support.fixture_copy import copy_fixture

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0
BAD, GOOD = "hx_v1_3p", "hx_ts_mixaug"


@pytest.fixture
def runs(tmp_path):
    dst = tmp_path / "runs"
    copy_fixture(RUNS, dst)
    return dst


def _core(runs, store, clock=lambda: NOW):
    return DashCore(runs, resolve_scope("hexrailway"),
                    store=Store(runs, "hexrailway", override=store), clock=clock)


def _app(runs, store, clock=lambda: NOW):
    return DashApp(runs, resolve_scope("hexrailway"),
                   store=Store(runs, "hexrailway", override=store), clock=clock)


def _call(app, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", app.port, timeout=30)
    h = {"Host": f"127.0.0.1:{app.port}", "X-BGRL-Secret": app.secret}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h["Content-Type"] = "application/json"
    c.request("POST" if body is not None else "GET", path, body=data, headers=h)
    r = c.getresponse()
    raw = r.read()
    c.close()
    return r.status, json.loads(raw) if raw else None


def _strength_raises_for(monkeypatch, run):
    orig = S.strength

    def bad(run_id, *a, **k):
        if run_id == run:
            raise RuntimeError("boom")
        return orig(run_id, *a, **k)
    monkeypatch.setattr(S, "strength", bad)
    return orig


def _cards(core):
    return {c["run_id"]: c for c in core.get("/api/runs")["runs"]}


# ---- failure isolation ---------------------------------------------------------------
@pytest.mark.parametrize("how", ["strength", "state_json", "metrics_line"])
def test_one_bad_run_isolated(runs, tmp_path, monkeypatch, how):
    ref = _cards(_core(runs, tmp_path / "ref"))            # the healthy answer
    core = _core(runs, tmp_path / "store")
    if how == "strength":
        _strength_raises_for(monkeypatch, BAD)
    elif how == "state_json":
        core.get("/api/runs")                                # known, then corrupted
        (runs / BAD / "state.json").write_text("{not json", encoding="utf-8")
        core.metas(force=True)
    else:
        with open(runs / BAD / "logs" / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write('{"kind": "round", "step": "x", "cycle": [1]}\n{truncated\n')
    cards = _cards(core)                                     # no exception: all listed
    assert set(cards) == {BAD, GOOD}
    g = dict(cards[GOOD])
    assert g.pop("error") is None
    r = dict(ref[GOOD])
    r.pop("error")
    assert g == r                                            # the others unchanged
    if how == "metrics_line":                                # the collector skips them
        assert cards[BAD]["error"] is None
        return
    err = cards[BAD]["error"]
    if how == "strength":
        assert err["error"] == "collect failed: RuntimeError: boom"
        assert err["last_good_version"] is None              # never read well here
    else:
        assert "cannot read state.json" in err["error"]      # a BgrlError keeps its message
        assert err["last_good_version"] == ref[BAD]["version"]
    # every all-runs payload lists it with the error and keeps the others
    t = core.get("/api/view/runs/table")
    rows = {r["run"]: r for r in t["rows"]}
    assert set(rows) == {BAD, GOOD} and rows[GOOD]["error"] is None
    assert rows[BAD]["error"]["text"] == "collect failed"
    assert rows[BAD]["error"]["message"] == err["error"]
    assert t["rows"][0]["run"] == BAD                        # errored runs sort first
    core.get("/api/view/runs/cards")
    ref_ = core.get("/api/refresh")["runs"]
    assert ref_[BAD]["error"]["error"] == err["error"] and ref_[GOOD]["error"] is None
    assert core.get("/api/status")["errors"] == {BAD: err["error"]}
    page = core.get(f"/api/view/run/page?runs={BAD}")
    assert page["warnings"][0]["code"] == "collect_failed"
    assert err["error"] in page["warnings"][0]["text"]


def test_last_good_kept_after_error(runs, tmp_path, monkeypatch):
    t = [NOW]
    core = _core(runs, tmp_path / "store", clock=lambda: t[0])
    good = _cards(core)[BAD]
    v = core.views[BAD]
    tables, strength, episodes = v.tables, v.strength, v.episodes
    assert tables and strength and good["error"] is None
    orig = _strength_raises_for(monkeypatch, BAD)
    with open(runs / BAD / "logs" / "metrics.jsonl", "a", encoding="utf-8") as f:
        f.write('{"kind": "event", "name": "note", "step": 1}\n')   # new data -> a refresh
    t[0] = NOW + 120
    bad = _cards(core)[BAD]
    assert bad["error"]["error"] == "collect failed: RuntimeError: boom"
    assert bad["error"]["last_good_version"] == good["version"]
    assert bad["error"]["last_good_ts"] == NOW and bad["error"]["since"] == NOW + 120
    assert bad["version"] == good["version"] and bad["cycles"] == good["cycles"]
    v = core.views[BAD]
    assert v.tables is tables and v.strength is strength and v.episodes == episodes
    row = next(r for r in core.get("/api/view/runs/table")["rows"] if r["run"] == BAD)
    assert row["error"]["last_good_text"] == "showing the last good data, read 2 min ago"
    # an unchanged failing run is not re-tried on every request
    calls = []
    monkeypatch.setattr(S, "strength", lambda *a, **k: calls.append(1) or orig(*a, **k))
    _cards(core)
    assert not calls and core.views[BAD].error
    # after RETRY_S it is retried; a success clears the error (full rebuild)
    t[0] = NOW + 120 + S.RETRY_S + 1
    fixed = _cards(core)[BAD]
    assert calls and fixed["error"] is None and fixed["version"] > good["version"]
    assert fixed["cycles"] == good["cycles"]


# ---- Settings ---------------------------------------------------------------------------
def test_settings_concurrent_writers(runs, tmp_path):
    with _app(runs, tmp_path / "store") as app:
        errors, stop = [], threading.Event()
        n = 12

        def colours():
            try:
                for _ in range(n):
                    app.select_colours([GOOD, BAD], persist=True)
                    app.prefs.update(lambda s: s["run_colours"].pop(GOOD, None))
            except Exception as e:                   # noqa: BLE001
                errors.append(e)

        def notes():
            try:
                for i in range(n):
                    st, _ = _call(app, "/api/action/views/save", {"name": f"v{i}", "hash": "#v=runs"})
                    assert st == 200
            except Exception as e:                   # noqa: BLE001
                errors.append(e)

        def runs_():
            try:
                for i in range(n):
                    st, _ = _call(app, "/api/action/runs/pin",
                                  {"run": BAD, "pinned": i % 2 == 0})
                    assert st == 200
                    app.prefs.update(lambda s, i=i: s.setdefault("counter", []).append(i))
            except Exception as e:                   # noqa: BLE001
                errors.append(e)

        def readers():
            try:
                while not stop.is_set():
                    json.dumps(app.settings, sort_keys=True)          # the ETag read
                    app.prefs.snapshot()
                    st, _ = _call(app, "/api/view/notes/views")
                    assert st == 200
            except Exception as e:                   # noqa: BLE001
                errors.append(e)

        rd = [threading.Thread(target=readers) for _ in range(2)]
        ws = [threading.Thread(target=f) for f in (colours, notes, runs_)]
        for th in rd + ws:
            th.start()
        for th in ws:
            th.join()
        stop.set()
        for th in rd:
            th.join()
        assert not errors, errors
        saved = app.store.load_settings()
        assert saved == app.settings                                   # memory == disk
        assert set(saved["saved_views"]) == {f"v{i}" for i in range(n)}  # no lost update
        assert saved["counter"] == list(range(n))
        assert saved["pinned"] == []                                   # last pin: False
        assert saved["run_colours"] == {BAD: 1}
        assert app.prefs.version >= 3 * n


def test_settings_hand_edit_survives(runs, tmp_path):
    with _app(runs, tmp_path / "store") as app:
        st, _ = _call(app, "/api/action/runs/pin", {"run": BAD, "pinned": True})
        assert st == 200
        p = app.store.settings_path
        d = json.loads(p.read_text(encoding="utf-8"))
        d["eval_roots"] = ["_tournaments/x"]                 # edited while the server runs
        d["future_key"] = {"kept": True}
        p.write_text(json.dumps(d) + "\n          ", encoding="utf-8")   # size moves too
        st, _ = _call(app, "/api/action/views/save", {"name": "mine", "hash": "#v=runs"})
        assert st == 200
        saved = app.store.load_settings()
        assert saved["eval_roots"] == ["_tournaments/x"] and saved["future_key"] == {"kept": True}
        assert saved["pinned"] == [BAD] and "mine" in saved["saved_views"]
        assert app.settings["eval_roots"] == ["_tournaments/x"]
        # a broken hand edit keeps the settings in memory; the write still goes through
        p.write_text("{broken", encoding="utf-8")
        st, _ = _call(app, "/api/action/runs/pin", {"run": BAD, "pinned": False})
        assert st == 200
        saved = app.store.load_settings()
        assert saved["pinned"] == [] and saved["eval_roots"] == ["_tournaments/x"]


def test_settings_snapshot_and_copy_on_write(tmp_path):
    s = DS.Settings(Store(tmp_path, "hexrailway", override=tmp_path / "store").ensure())
    before = s.current
    snap = s.snapshot()
    s.update(lambda d: d["pinned"].append("a"))
    assert before["pinned"] == [] and snap["pinned"] == []     # readers never see a write
    assert s.current["pinned"] == ["a"] and s.version == 1
    snap = s.snapshot()
    snap["pinned"].append("b")
    assert s.current["pinned"] == ["a"]
    with pytest.raises(ValueError):                            # fn fails: nothing written
        s.update(lambda d: (d["pinned"].append("z"), int("x")))
    assert s.current["pinned"] == ["a"] and s.version == 1


def test_get_runs_bar_writes_nothing(runs, tmp_path):
    with _app(runs, tmp_path / "store") as app:
        st, _ = _call(app, "/api/action/runs/pin", {"run": BAD, "pinned": True})
        p = app.store.settings_path
        before = p.read_bytes()
        for path in ("/api/view/runs/bar?sel=hx_v1_3p,hx_ts_mixaug",
                     "/api/view/runs/cards?sel=hx_ts_mixaug",
                     "/api/view/runs/table?sel=hx_ts_mixaug,hx_v1_3p", "/api/runs",
                     f"/api/figure/curves/key?runs={GOOD}&key=games&hl={GOOD}",
                     "/api/status", "/api/refresh"):
            st, body = _call(app, path)
            assert st == 200, path
        bar = _call(app, "/api/view/runs/bar?sel=hx_v1_3p,hx_ts_mixaug")[1]
        assert {r["run"]: r["slot"] for r in bar["runs"]} == {BAD: 0, GOOD: 1}
        assert p.read_bytes() == before                        # no GET wrote dash.json
        # the run bar's POST records the slots, and the GET then agrees
        st, out = _call(app, "/api/selection", {"runs": [GOOD, BAD]})
        assert st == 200 and out["slots"] == {GOOD: 0, BAD: 1}
        assert app.store.load_settings()["run_colours"] == {GOOD: 0, BAD: 1}
        bar = _call(app, "/api/view/runs/bar?sel=hx_v1_3p")[1]
        assert {r["run"]: r["slot"] for r in bar["runs"]}[BAD] == 1


# ---- second server -----------------------------------------------------------------------
def test_second_server_warning(runs, tmp_path, caplog):
    store = tmp_path / "store"
    with _app(runs, store) as first:
        pid = DS.read_pid(first.store)
        assert pid["pid"] == os.getpid() and pid["port"] == first.port and "ctime" in pid
        assert first.get("/api/status")["banner"] == ""
        with caplog.at_level("WARNING"):
            with _app(runs, store) as second:
                assert any("another bgrl-dash" in r.getMessage() and str(first.port)
                           in r.getMessage() for r in caplog.records)
                b = second.get("/api/status")
                assert b["other_server"]["port"] == first.port
                assert b["banner"] == (f"another bgrl-dash (port {first.port}) uses this "
                                       "store: settings may be overwritten")
                # the first server sees the newer one too (it owns the file now)
                assert first.get("/api/status")["other_server"]["port"] == second.port
            # the second exits cleanly: its file is removed, nobody is left warned
            assert DS.read_pid(first.store) is None
            assert first.get("/api/status")["banner"] == ""
        # a dead holder (stale file) is no warning
        DS.pid_path(first.store).write_text(json.dumps(
            {"pid": 999999, "ctime": 1.0, "port": 1}), encoding="utf-8")
    with _app(runs, store) as third:
        assert third.get("/api/status")["banner"] == ""
    assert DS.read_pid(Store(runs, "hexrailway", override=store)) is None
    # export / status cores (no socket) never claim the file
    core = _core(runs, store)
    assert core.get("/api/status")["other_server"] is None
    assert DS.read_pid(core.store) is None

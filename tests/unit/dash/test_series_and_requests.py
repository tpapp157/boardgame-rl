"""The series model (dash/series.py) and the cheap request path
(background refresher, pre-handler ETags, answer memo, no minute bucket).
Fixture runs_root (tests/fixtures/dash/runs), store in a tmp dir. CPU only."""

import ast
import http.client
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bgrl.dash import decl as D
from bgrl.dash import panels, series, views
from bgrl.dash.api import AnswerMemo, MemoEntry
from bgrl.dash.figures import base
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp, DashCore, Refresher
from bgrl.dash.store import Store
from bgrl.dash.tables import parse_dims
from bgrl.play.httpcore import Ctx

from fixtures.dash.decl_game import DASH

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
DASH_PKG = Path(__file__).resolve().parents[3] / "bgrl" / "dash"
NOW = 1795400000.0
RUN_SETS = (["hx_ts_mixaug"], ["hx_v1_3p"], ["hx_ts_mixaug", "hx_v1_3p"])
GAMES = ("hexrailway.game3:GAME_V3", "hexrailway.game:GAME")


def _core(tmp_path, clock=lambda: NOW):
    views.load_all()
    return DashCore(RUNS, resolve_scope("hexrailway"),
                    store=Store(RUNS, "hexrailway", override=tmp_path / "store"), clock=clock)


def _route(core, url, headers=None):
    """(Cached, handler) of a GET through the router, as the HTTP server calls it."""
    from urllib.parse import parse_qs, urlsplit
    u = urlsplit(url)
    fn, groups = core.router.match("GET", u.path)
    q = {k: v[-1] for k, v in parse_qs(u.query).items()}
    return fn(Ctx(core, groups, q, None, headers or {}), None)


# ---------------------------------------------------------------------------
# views depend on the model, not on each other's privates
def test_views_do_not_import_views():
    """Inside views/ and panels_check.py: no import of a view module's
    private name, no `Alias._private` use of an imported view module, no
    series / fit-state helper taken from a view module (dash.series and
    dash.studies own them), and panels_check imports no view at all. The
    remaining public cross-view uses are listed here; a new one fails."""
    view_mods = {p.stem for p in (DASH_PKG / "views").glob("*.py") if p.stem != "__init__"}
    moved = {"key_pts", "dim_pts", "family_n", "by_n", "_by_n", "ok", "_ok", "episode_spans",
             "x_range", "_cycle_x", "cycle_x", "SPLIT_DIM", "_state", "_digest", "_audit",
             "_pairwise_fig", "targets", "fit_option", "run_cycle"}
    # the Health cell table; a chart's help id (the Compare matrix rows)
    allowed = {("compare", "health"): {"CELLS", "sub_help_id"},
               ("compare", "runs"): {"rules_of"},
               # Pick's all-composition match generator
               ("compare", "pick"): {"compositions", "arrangements", "context_text",
                                     "match_lines", "SEPARATION"},
               ("health", "game"): {"decl_of", "passive_share", "entry_series", "promoted"},
               # the Health glossary defines terms by the Curves picker label
               ("health", "curves"): {"picker_label"},
               ("run", "runs"): {"summary", "PAYLOADS", "payload"},
               ("runs", "cycling"): {"probe_summary"},
               ("strength", "runs"): {"anchor_cell", "headline_anchor"}}
    files = sorted((DASH_PKG / "views").glob("*.py")) + [DASH_PKG / "panels_check.py"]
    bad = []
    for f in files:
        me = f.stem
        tree = ast.parse(f.read_text(encoding="utf-8"))
        aliases: dict[str, str] = {}                          # local alias -> view module
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "bgrl.dash.views":
                for a in node.names:
                    if a.name in view_mods:
                        aliases[a.asname or a.name] = a.name
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                    "bgrl.dash.views."):
                mod = node.module.rsplit(".", 1)[1]
                for a in node.names:
                    if a.name.startswith("_") or a.name in moved:
                        bad.append(f"{f.name}: from views.{mod} import {a.name}")
                    elif a.name not in allowed.get((me, mod), set()):
                        bad.append(f"{f.name}: views.{mod}.{a.name} is not an allowed "
                                   "cross-view use")
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                    and node.value.id in aliases:
                mod = aliases[node.value.id]
                if node.attr.startswith("_") or node.attr in moved:
                    bad.append(f"{f.name}: {node.value.id}.{node.attr} (views.{mod})")
                elif node.attr not in allowed.get((me, mod), set()):
                    bad.append(f"{f.name}: views.{mod}.{node.attr} is not an allowed "
                               "cross-view use")
        if me == "panels_check" and (aliases or "bgrl.dash.views." in f.read_text("utf-8")):
            bad.append("panels_check.py imports a view module")
    assert not bad, "\n".join(bad)


# ---------------------------------------------------------------------------
# the index equals plain linear scans
class LegacyIndex:
    """key_pts, dim_pts and cycle_x as plain linear scans of the tables: the
    reference the index must match."""

    def __init__(self, v):
        self.t = v.tables or {}

    @staticmethod
    def _ok(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool) and bool(np.isfinite(x))

    def _source(self, key):
        cat = self.t.get("keys") or {}
        for k, s in zip(cat.get("key") or [], cat.get("source") or []):
            if k == key:
                return s
        return "round"

    def key_pts(self, key, x="step"):
        cyc = self.t.get("cycles") or {}
        if key not in cyc:
            return []
        col = "step_epoch" if self._source(key) == "epoch" else "step_round"
        xs = cyc["cycle"] if x == "cycle" else [a if a is not None else b for a, b in
                                                zip(cyc.get(col) or cyc["step"], cyc["step"])]
        return [(c, xv, float(val)) for c, xv, val in zip(cyc["cycle"], xs, cyc[key])
                if self._ok(val) and xv is not None]

    def dim_pts(self, key, dim, x="step"):
        d = self.t.get("dims") or {}
        out = {}
        for k, ds, c, s, val in zip(d.get("key", []), d.get("dims", []), d.get("cycle", []),
                                    d.get("step", []), d.get("value", [])):
            if k != key or not self._ok(val):
                continue
            dd = parse_dims(ds)
            if set(dd) != {dim}:
                continue
            xv = c if x == "cycle" else s
            if xv is not None:
                out.setdefault(dd[dim], []).append((c, xv, float(val)))
        return {lv: sorted(p) for lv, p in sorted(out.items())}

    def cycle_x(self, x):
        cyc = self.t.get("cycles") or {}
        return {c: (c if x == "cycle" else s) for c, s in zip(cyc.get("cycle", []),
                                                             cyc.get("step", [])) if s is not None}


def _hooks(dash):
    return SimpleNamespace(dash=dash, render=None, render_static=None, summarize_round=object(),
                           cycle_report_columns=None, summary_splits=None)


def _strip_seconds(o):
    """game/page reports how long each declared function took: not data."""
    if isinstance(o, dict):
        return {k: _strip_seconds(v) for k, v in o.items() if k != "seconds"}
    if isinstance(o, list):
        return [_strip_seconds(v) for v in o]
    return o


def _answers(core):
    """Every Health / Game / Compare / Strength figure and payload on the
    fixture runs, as JSON text (in-process, no memo)."""
    pids = [p["id"] for p in DASH["panels"]]
    out = {}
    for runs in RUN_SETS:
        vs = {r: core.refresh(r) for r in runs}
        for (view, name), fn in sorted(panels.PANELS.items()):
            if view not in ("health", "game", "strength"):
                continue
            for x in ("step", "cycle"):
                for par in ([{"id": p} for p in pids] if view == "game" else [{}]):
                    params = {"x": x, **par}
                    ctx = panels.PanelCtx(core, runs, vs, params, base.run_styles(runs, runs))
                    try:
                        o = panels.build(view, name, ctx)
                    except Exception as exc:  # noqa: BLE001 -- the error text is compared too
                        o = f"{type(exc).__name__}: {exc}"
                    out[(view, name, tuple(runs), tuple(sorted(params.items())))] = \
                        json.dumps(o, sort_keys=True, default=str)
        for (view, name), fn in sorted(views.PAYLOADS.items()):
            if view not in ("health", "game", "compare", "strength"):
                continue
            for x in ("step", "cycle"):
                ctx = panels.PanelCtx(core, runs, vs, {"x": x}, base.run_styles(runs, runs))
                try:
                    o = _strip_seconds(fn(ctx))
                except Exception as exc:  # noqa: BLE001
                    o = f"{type(exc).__name__}: {exc}"
                out[(view, name, tuple(runs), x)] = json.dumps(o, sort_keys=True, default=str)
    return out


def test_series_index_matches_old(tmp_path, monkeypatch):
    D.clear()
    for g in GAMES:
        D.set_decl(g, D.from_hooks(g, _hooks(DASH)))
    core = _core(tmp_path)
    # 1. every key x every split dimension x both x axes, on every fixture run
    n = 0
    for run in ("hx_ts_mixaug", "hx_v1_3p"):
        v = core.refresh(run)
        old, new = LegacyIndex(v), series.index_of(v)
        assert new is v.series                       # built once per run version
        cat = v.tables["keys"]
        dims = {d for ds in cat["dims"] for d in ds} | {"family", "phase", "nope"}
        for k in cat["key"] + ["no.such.key"]:
            for x in ("step", "cycle"):
                assert new.key_pts(k, x) == old.key_pts(k, x)
                for d in dims:
                    got = new.dim_pts(k, d, x)
                    assert got == old.dim_pts(k, d, x), (run, k, d, x)
                    n += bool(got)
        for x in ("step", "cycle"):
            assert new.cycle_x(x) == old.cycle_x(x)
    assert n > 50                                    # the split keys were exercised
    # 2. every Health / Game / Compare / Strength answer is byte-identical
    #    when the series come from the linear scans
    got_new = _answers(core)
    monkeypatch.setattr(series, "index_of", lambda v: LegacyIndex(v))
    got_old = _answers(core)
    assert got_new.keys() == got_old.keys() and len(got_new) > 100
    diff = [k for k in got_new if got_new[k] != got_old[k]]
    assert not diff, diff[:5]
    assert sum(1 for k in got_new if k[0] == "game" and '"data"' in got_new[k]) >= 6


def test_series_answers_are_private_copies(tmp_path):
    core = _core(tmp_path)
    v = core.refresh("hx_ts_mixaug")
    a = series.dim_pts(v, "entropy_norm", "phase")
    assert a
    lv = next(iter(a))
    a[lv].clear()
    a.pop(lv)
    assert series.dim_pts(v, "entropy_norm", "phase")[lv]       # the memo is untouched
    k = series.key_pts(v, "games")
    k.clear()
    assert series.key_pts(v, "games")


# ---------------------------------------------------------------------------
# pre-handler ETags
def test_304_without_build(tmp_path, monkeypatch):
    core = _core(tmp_path)
    calls = []
    orig_fig = panels.PANELS[("health", "learner")]
    orig_pay = views.PAYLOADS[("health", "grid")]
    monkeypatch.setitem(panels.PANELS, ("health", "learner"),
                        lambda ctx: calls.append("fig") or orig_fig(ctx))
    monkeypatch.setitem(views.PAYLOADS, ("health", "grid"),
                        lambda ctx: calls.append("grid") or orig_pay(ctx))
    for url, what in (("/api/figure/health/learner?runs=hx_ts_mixaug&hl=hx_ts_mixaug", "fig"),
                      ("/api/view/health/grid?runs=hx_ts_mixaug", "grid")):
        first = _route(core, url)
        assert first.body is not None and calls.count(what) == 1
        # a warm 200 is the memoised bytes: no build
        again = _route(core, url)
        assert again.etag == first.etag and again.body == first.body and calls.count(what) == 1
        # If-None-Match = the current tag: 304 (obj None, no body), no build
        nm = _route(core, url, {"If-None-Match": first.etag})
        assert nm.obj is None and nm.body is None and nm.etag == first.etag
        # ... also when the memo lost it (LRU eviction, or the answer was never
        # built by this process): the tag is the key
        core.memo.clear()
        nm = _route(core, url, {"If-None-Match": first.etag})
        assert nm.obj is None and nm.body is None and calls.count(what) == 1
        # a stale tag builds
        assert _route(core, url, {"If-None-Match": '"old"'}).body is not None
        assert calls.count(what) == 2
    # the in-process API decodes a private copy of a memoised answer
    a = core.get("/api/figure/health/learner?runs=hx_ts_mixaug&hl=hx_ts_mixaug")
    a["data"].clear()
    assert core.get("/api/figure/health/learner?runs=hx_ts_mixaug&hl=hx_ts_mixaug")["data"]


def test_304_over_http(tmp_path):
    app = DashApp(RUNS, resolve_scope("hexrailway"),
                  store=Store(RUNS, "hexrailway", override=tmp_path / "store"),
                  clock=lambda: NOW)

    def get(path, etag=None):
        c = http.client.HTTPConnection("127.0.0.1", app.port, timeout=30)
        h = {"Host": f"127.0.0.1:{app.port}", "X-BGRL-Secret": app.secret}
        if etag:
            h["If-None-Match"] = etag
        c.request("GET", path, headers=h)
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, r.getheader("ETag"), body
    with app:
        assert app.serving()
        for path in ("/api/figure/health/data?runs=hx_ts_mixaug", "/api/runs",
                     "/api/view/runs/cards", "/api/keys?runs=hx_v1_3p"):
            st, tag, body = get(path)
            assert st == 200 and tag and json.loads(body)
            st2, tag2, body2 = get(path)
            assert (st2, tag2, body2) == (200, tag, body)
            st3, tag3, body3 = get(path, tag)
            assert (st3, tag3, body3) == (304, tag, b"")


def test_view_etag_stable_across_minutes(tmp_path):
    clock = [NOW]
    core = _core(tmp_path, clock=lambda: clock[0])
    stable = ["/api/figure/health/learner?runs=hx_ts_mixaug&hl=hx_ts_mixaug",
              "/api/view/health/grid?runs=hx_ts_mixaug,hx_v1_3p",
              "/api/view/strength/summary?runs=hx_ts_mixaug",
              "/api/view/curves/keys?runs=hx_ts_mixaug", "/api/keys?runs=hx_v1_3p",
              "/api/events?runs=hx_v1_3p", "/api/ckpts?run=hx_v1_3p"]
    live = ["/api/runs", "/api/view/runs/cards", "/api/view/runs/table",
            "/api/view/run/page?runs=hx_v1_3p"]
    before = {u: _route(core, u).etag for u in stable + live}
    clock[0] += 300.0                                   # +5 minutes, nothing on disk moved
    after = {u: _route(core, u).etag for u in stable + live}
    assert all(after[u] == before[u] for u in stable), [u for u in stable
                                                        if after[u] != before[u]]
    # payloads that show ages take a coarse 'now' (a 60-s bucket) in their own key
    assert all(after[u] != before[u] for u in live)
    # a settings write (a run colour) moves the version in every key
    core.prefs.update(lambda s: s.setdefault("run_colours", {}).update({"hx_ts_mixaug": 3}))
    assert _route(core, stable[0]).etag != after[stable[0]]
    # notes too
    core.notebook.add({"run": "hx_v1_3p", "text": "a note"}, ts=clock[0],
                      runs=core.run_ids())
    assert _route(core, stable[1]).etag != after[stable[1]]


def test_answer_memo_bounds():
    m = AnswerMemo(max_entries=3, max_bytes=100)
    for i in range(5):
        m.put(str(i), MemoEntry(b"x" * 10, f'"{i}"', 0.0))
    assert len(m) == 3 and m.get("0") is None and m.get("4") is not None
    m.get("2")                                          # most recently used now
    m.put("big", MemoEntry(b"y" * 80, '"big"', 0.0))   # 10 + 10 + 80 <= 100: 3 kept
    assert m.get("3") is None and m.get("2") is not None and m.nbytes <= 100
    m.put("huge", MemoEntry(b"z" * 101, '"huge"', 0.0))  # larger than the memo: not kept
    assert m.get("huge") is None


# ---------------------------------------------------------------------------
# the background refresher
def test_refresher_parallel_and_isolated(tmp_path):
    """One slow run does not delay the others' snapshots; collects overlap;
    a run in flight is not submitted again; handlers do not collect."""
    core = _core(tmp_path)
    slow, fast = "hx_v1_3p", "hx_ts_mixaug"
    gate = threading.Event()
    started = threading.Event()
    calls: list[str] = []
    threads: set[str] = set()
    active = [0, 0]                                     # now, max
    lock = threading.Lock()
    orig = core.collector.collect_run

    def collect(meta, *a, **k):
        rid = getattr(meta, "run_id", meta)
        with lock:
            calls.append(rid)
            threads.add(threading.current_thread().name)
            active[0] += 1
            active[1] = max(active[1], active[0])
        try:
            if rid == slow:
                started.set()
                assert gate.wait(30)
            return orig(meta, *a, **k)
        finally:
            with lock:
                active[0] -= 1
    core.collector.collect_run = collect
    ref = core.refresher = Refresher(core, period=0.1, workers=2).start()
    try:
        assert started.wait(20)
        t0 = time.monotonic()
        while fast not in core.views and time.monotonic() - t0 < 30:
            time.sleep(0.02)
        assert fast in core.views and slow not in core.views
        assert active[1] == 2                          # the fast run was read WHILE the slow one
        n_fast = calls.count(fast)
        time.sleep(0.6)                                 # several ticks
        assert calls.count(slow) == 1                   # in flight: not submitted again
        assert calls.count(fast) > n_fast               # the others keep being polled
        # /api/runs answers at once: the slow run is a "collecting" row
        t1 = time.monotonic()
        rows = {c["run_id"]: c for c in core.get("/api/runs")["runs"]}
        assert time.monotonic() - t1 < 5
        assert rows[slow]["collecting"] and rows[slow]["version"] == -1
        assert not rows[fast]["collecting"] and rows[fast]["cycles"] > 0
        # a handler reads snapshots: every collect ran on the refresher's pool
        assert core.get(f"/api/figure/health/data?runs={fast}")["data"]
        assert threads and all(t.startswith("bgrl-dash-collect") for t in threads), threads
        # snapshots are copy-on-write: a reader's RunView never changes under it
        snap = core.views[fast]
        tables, version = snap.tables, snap.version
        time.sleep(0.3)
        assert core.views[fast] is not snap
        assert snap.tables is tables and snap.version == version
    finally:
        gate.set()
    t0 = time.monotonic()
    while (slow not in core.views or core.views[slow].collecting) and \
            time.monotonic() - t0 < 30:
        time.sleep(0.02)
    rows = {c["run_id"]: c for c in core.get("/api/runs")["runs"]}
    assert not rows[slow]["collecting"] and rows[slow]["cycles"] > 0
    ref.stop()


def test_views_for_waits_then_unavailable(tmp_path, monkeypatch):
    from bgrl.dash import server as S
    from bgrl.play.httpcore import HttpError
    core = _core(tmp_path)
    gate = threading.Event()
    orig = core.collector.collect_run
    core.collector.collect_run = lambda meta, *a, **k: (gate.wait(30), orig(meta, *a, **k))[1]
    core.refresher = Refresher(core, period=5.0, workers=2).start()
    monkeypatch.setattr(S, "WAIT_S", 0.3)
    try:
        with pytest.raises(HttpError) as ex:
            core.views_for(["hx_v1_3p"])
        assert ex.value.code == "unavailable" and "still being read" in str(ex.value)
    finally:
        gate.set()
    monkeypatch.setattr(S, "WAIT_S", 60.0)
    assert core.views_for(["hx_v1_3p"])["hx_v1_3p"].tables      # waits for the first read
    core.refresher.stop()

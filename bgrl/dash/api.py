"""bgrl-dash HTTP routes. Every /api call needs the launch-secret cookie
(play.httpcore); ids are looked up in the scope's run set; JSON answers
carry an ETag computed before the handler from the answer's cache key
(CACHE KEYS below; 304 when unchanged). Handlers read the runs' current
snapshots and never collect.

  GET  /api/status                      scope, store, versions, notes
  GET  /api/help                        the info-icon texts (dash.helptext):
                                        {ui, metrics, prefixes}
  GET  /api/runs                        run cards (meta, activity, light,
                                        episodes, strength summary, warnings)
  GET  /api/keys?runs=a,b               key catalogue (union over the runs)
  GET  /api/events?runs=a,b             lifecycle events per run
  GET  /api/ckpts?run=a                 checkpoint index
  GET  /api/figure/<view>/<panel>?runs=a,b&hl=a&x=step&key=...&split=&value=
  GET  /api/view/<view>/<name>?runs=a,b view payloads (cards, tables, trees;
                                        dash.views; all runs when no ?runs=)
  GET  /api/refresh?since=a:3,b:7      the refresher's tick now (waited for),
                                        then {run: {new_cycles, new_ckpts,
                                        new_episodes, version}} (delta toast)
  POST /api/action/<view>/<name>        user actions writing user/dash.json
                                        (dash.views.action; e.g. runs/seen, runs/pin)
  POST /api/selection {runs}            the run bar's selection: records first-
                                        selected runs' colours (no GET writes)
  POST /api/compute {run, jobs?, stride?}  spawn `bgrl-dash compute RUN --missing
                                        [--stride K]`
                                        detached (409 while the job lock is held)
  GET  /api/compute                     job progress, lock holder, job names
  GET  /api/gallery/board?run=&set=&name=&step=[&b_run=&b_step=]
                                        a Gallery board (SVG) with the policy
                                        overlay or an A-B difference
  POST /api/notes {run, text, ...}      append a note (dash.views.notes.post_note;
                                        user/notes.jsonl)

/api/status also carries the view registry (dash.views.VIEWS: id, label,
built) that the page's nav is built from, the header's display name, the
runs whose last refresh failed (errors) and the second-server banner.
A run whose refresh fails is still listed everywhere, with `error`.
GETs never write dash.json.

CACHE KEYS. Every cached route declares the inputs
its answer is a function of: (route, sorted query, the versions of the
runs it reads (+ error, + collecting), settings version (Settings.version),
notes version, the scope's run-list version, the process boot id, and a
route extra). The ETag is computed from them BEFORE the handler: a
matching If-None-Match is a 304 without building anything, and built
answers are memoised (AnswerMemo: LRU, 256 entries / 64 MB of JSON) on
the same key, so a warm 200 only sends bytes. Time is an input only where
the answer shows last activity / data age: /api/runs and the runs / run view
payloads take a 60-s bucket of the clock (LIVE_BUCKET_S); nothing else
moves with the clock. Views that also read background state (study fits,
probe / value / gallery jobs, notes files: VOLATILE_VIEWS), and any answer
that names such state in '_etag', are built on every request (that state
joins the tag; a matching If-None-Match is a 304 after the build) and never
memoised.
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

from bgrl import __version__
from bgrl.dash import decl, facets, panels
from bgrl.dash import settings as dash_settings
from bgrl.dash import views as dash_views
from bgrl.dash.figures import base
from bgrl.dash.quality import single_seed_note
from bgrl.dash.scope import display_name as scope_display_name
from bgrl.play.httpcore import (Cached, Ctx, HttpError, Raw, Router, check_id, etag_matches,
                                etag_of)

MAX_RUNS = 12                     # runs per figure request
FIRST_WAIT_S = 0.5                # /api/runs waits this long for runs not read yet
MEMO_ENTRIES = 256                # AnswerMemo bounds
MEMO_BYTES = 64 << 20
LIVE_BUCKET_S = 60                # the coarse "now" of payloads that show ages
LIVE_VIEWS = frozenset({"runs", "run"})
VOLATILE_VIEWS = frozenset({"studies", "pick", "compare", "cycling", "gallery", "notes"})


@dataclass(frozen=True)
class MemoEntry:
    body: bytes                   # the JSON answer
    etag: str                     # its ETag (the key's tag, + the answer's '_etag')
    built: float                  # time.monotonic() when built


class AnswerMemo:
    """A thread-safe LRU of built answers by pre-handler ETag, bounded by
    entries and by JSON bytes."""

    def __init__(self, max_entries: int = MEMO_ENTRIES, max_bytes: int = MEMO_BYTES):
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self._d: "OrderedDict[str, MemoEntry]" = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = self.builds = self.not_modified = 0

    def get(self, key: str) -> MemoEntry | None:
        with self._lock:
            e = self._d.get(key)
            if e is not None:
                self._d.move_to_end(key)
            return e

    def put(self, key: str, e: MemoEntry) -> None:
        with self._lock:
            old = self._d.pop(key, None)
            if old is not None:
                self._bytes -= len(old.body)
            if len(e.body) > self.max_bytes:
                return
            self._d[key] = e
            self._bytes += len(e.body)
            while self._d and (len(self._d) > self.max_entries or self._bytes > self.max_bytes):
                _k, gone = self._d.popitem(last=False)
                self._bytes -= len(gone.body)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self._bytes = 0

    def __len__(self) -> int:
        return len(self._d)

    @property
    def nbytes(self) -> int:
        return self._bytes


def cache_key(app: Any, ctx: Ctx, route: str, views: dict, *extra: Any) -> list:
    """The inputs a cached answer is a function of (module doc)."""
    vers = sorted((r, v.version, (getattr(v, "error", None) or {}).get("error"),
                   bool(getattr(v, "collecting", False))) for r, v in views.items())
    nb = getattr(app, "notebook", None)
    prefs = getattr(app, "prefs", None)
    return [__version__, getattr(app, "boot", ""), app.scope.label, route,
            sorted(ctx.query.items()), vers, prefs.version if prefs is not None else 0,
            nb.current_version() if nb else 0, getattr(app, "list_version", 0),
            decl.generation(), *extra]


def _live_bucket(app: Any) -> int:
    return int(app.clock() // LIVE_BUCKET_S)


def answer(app: Any, ctx: Ctx, key: list, build: Callable[[], tuple[Any, Any]], *,
           volatile: bool = False) -> Cached:
    """The pre-handler ETag path. key: cache_key(...); build() ->
    (answer, extra) where extra (the answer's own '_etag') joins the tag. A
    client that holds the current tag gets a 304 without a build; a
    memoised answer is sent as stored bytes. volatile (or an answer with
    extra): built every time, never memoised."""
    pre = etag_of(*key)
    inm = (ctx.headers or {}).get("If-None-Match")
    memo = getattr(app, "memo", None) if not volatile else None
    e = memo.get(pre) if memo is not None else None
    if e is not None:
        if etag_matches(inm, e.etag):
            memo.not_modified += 1
            return Cached(None, e.etag)
        memo.hits += 1
        return Cached(None, e.etag, body=e.body)
    if not volatile and etag_matches(inm, pre):
        # the tag of a non-volatile answer IS its key: the client's copy is current
        if memo is not None:
            memo.not_modified += 1
        return Cached(None, pre)
    obj, extra = build()
    tag = pre if extra is None else etag_of(pre, extra)
    body = json.dumps(obj, separators=(",", ":"), default=str).encode("utf-8")
    if memo is not None and extra is None:
        memo.builds += 1
        memo.put(pre, MemoEntry(body, tag, time.monotonic()))
    if etag_matches(inm, tag):
        return Cached(None, tag)                 # volatile: a 304 after the build
    return Cached(obj, tag, body=body)


def _runs_param(ctx: Ctx, name: str = "runs", *, required: bool = True) -> list[str]:
    raw = ctx.q(name, "") or ""
    ids = [r for r in raw.split(",") if r]
    if not ids:
        if required:
            raise HttpError("bad_request", f"?{name}= needs at least one run id",
                            {"field": name})
        return []
    if len(ids) > MAX_RUNS:
        raise HttpError("bad_request", f"at most {MAX_RUNS} runs per request",
                        {"field": name})
    return ctx.server.check_runs(list(dict.fromkeys(ids)))


def _views(app: Any, ids: list[str]) -> dict:
    """The runs' current snapshots (DashCore.views_for: a handler never
    collects while the refresher runs)."""
    return app.views_for(ids)


def run_error(v: Any) -> dict | None:
    """The page's view of RunView.error: message, since, last good
    version and time; None for a healthy run."""
    e = getattr(v, "error", None)
    if not e:
        return None
    return {k: e.get(k) for k in ("error", "since", "last_good_version", "last_good_ts")}


def _card(v: Any) -> dict:
    m = v.meta
    t = v.tables or {}
    cyc = (t.get("cycles") or {})
    s = v.strength or {}
    last = (s.get("asof") or [None])[-1]
    return {**m.to_json(), "version": v.version,
            # not read yet: the row fills in on the next poll
            "collecting": bool(getattr(v, "collecting", False)),
            "cycles": len(cyc.get("cycle", [])),
            "last_cycle": (cyc.get("cycle") or [None])[-1],
            "last_step": (cyc.get("step") or [None])[-1],
            "ckpts": v.n_ckpts, "activity": v.activity, "light": v.light,
            "error": run_error(v),
            "episodes": [e.to_json() for e in v.episodes],
            "warnings": v.warnings,
            "strength": {"pooled_over_n": s.get("pooled_over_n"), "ns": s.get("ns"),
                         "latest_elo": last, "n_evals": len(s.get("asof") or []),
                         "anchors": {sid: {"last": (a["points"] or [{}])[-1],
                                           "trend": a["trend"]["verdict"],
                                           "instability": a.get("instability"),
                                           "saturated": a.get("saturated")}
                                     for sid, a in (s.get("anchors") or {}).items()}}}


def _styles(app: Any, ctx: Ctx, ids: list[str]) -> dict:
    """Run styles of a request: ?hl= is the page's SELECTION in order (it may
    name runs the request does not draw: Cycling's focus run); default: the
    requested runs. Colours come from the selection."""
    known = app.run_ids()
    hl = [h for h in (ctx.q("hl", "") or "").split(",") if h in known] or ids
    return base.run_styles(ids, hl, slots=app.settings.get("run_colours"))


def build_router() -> Router:
    dash_views.load_all()                 # registers view payloads and view panels
    r = Router()

    @r.get("/api/status")
    def status(ctx: Ctx, body: Any) -> Any:
        app = ctx.server
        metas = app.metas()
        # one note when no configuration has a seed replicate
        groups = facets.seed_groups(metas, app.scope.pkg)
        per_config = {g.label: len(g.runs) for g in groups} or {r: 1 for r in metas}
        other = app.other_server() if hasattr(app, "other_server") else None
        # the header name: GameHooks.dash display_name, else the GameModule's
        # name, else the package as written
        decls = getattr(app, "decls", None)
        disp = scope_display_name(app.scope, [m.game for m in metas.values()],
                                  decls.decl_for) if decls is not None else app.scope.display
        return {"game": app.scope.label, "pkg": app.scope.pkg, "display": disp,
                "scope_detail": app.scope.label if app.scope.module else "",
                "views": dash_views.nav(), "nav_groups": dash_views.groups(),
                "version": __version__,
                "runs_root": str(app.runs_root), "store": str(app.store.root),
                "store_overridden": app.store.overridden, "runs": sorted(metas),
                "now": app.clock(),
                "notes": [n for n in [single_seed_note(per_config)] if n],
                # runs whose last refresh failed (only runs already read)
                "errors": {r: v.error["error"] for r, v in sorted(list(app.views.items()))
                           if getattr(v, "error", None)},
                # another live server on this store -> the header banner
                "other_server": other, "banner": dash_settings.banner_text(other)}

    @r.get("/api/help")
    def help_texts(ctx: Ctx, body: Any) -> Any:
        from bgrl.dash import helptext
        return helptext.client()

    @r.get("/api/runs")
    def runs(ctx: Ctx, body: Any) -> Any:
        app = ctx.server
        # first load: answer as soon as the run list is known; a run
        # not read yet is a "collecting" row that fills in on the next poll
        views = app.snapshots(sorted(app.metas()), wait=FIRST_WAIT_S) \
            if hasattr(app, "snapshots") else app.refresh_many(sorted(app.metas()))
        def build() -> tuple[Any, Any]:
            return {"runs": [_card(v) for v in views.values()], "now": app.clock()}, None
        return answer(app, ctx, cache_key(app, ctx, "runs", views, _live_bucket(app)), build)

    @r.get("/api/keys")
    def keys(ctx: Ctx, body: Any) -> Any:
        app = ctx.server
        views = _views(app, _runs_param(ctx))

        def build() -> tuple[Any, Any]:
            out: dict[str, dict] = {}
            for run, v in views.items():
                cat = (v.tables or {}).get("keys") or {}
                for i, k in enumerate(cat.get("key", [])):
                    e = out.setdefault(k, {"key": k, "source": cat["source"][i],
                                           "dims": cat["dims"][i], "group": cat["group"][i],
                                           "scale": cat["scale"][i], "help": cat["help"][i],
                                           "runs": []})
                    e["runs"].append(run)
            return {"keys": sorted(out.values(), key=lambda e: (e["group"], e["key"]))}, None
        return answer(app, ctx, cache_key(app, ctx, "keys", views), build)

    @r.get("/api/events")
    def events(ctx: Ctx, body: Any) -> Any:
        app = ctx.server
        views = _views(app, _runs_param(ctx))
        return answer(app, ctx, cache_key(app, ctx, "events", views),
                      lambda: ({run: (v.tables or {}).get("events")
                                for run, v in views.items()}, None))

    @r.get("/api/ckpts")
    def ckpts(ctx: Ctx, body: Any) -> Any:
        app = ctx.server
        run = check_id(ctx.q("run", ""), app.run_ids(), "run")
        views = _views(app, [run])

        def build() -> tuple[Any, Any]:
            idx = app.collector.state(run).ckpts
            return {"run": run, "ckpts": {str(k): idx[k] for k in sorted(idx)}}, None
        return answer(app, ctx, cache_key(app, ctx, "ckpts", views), build)

    @r.get("/api/figure/{view}/{panel}")
    def figure(ctx: Ctx, body: Any) -> Any:
        app = ctx.server
        view, name = ctx.groups["view"], ctx.groups["panel"]
        if (view, name) not in panels.PANELS:
            raise HttpError("not_found", f"no panel {view}/{name}", {"what": "panel"})
        ids = _runs_param(ctx)
        views = _views(app, ids)

        def build() -> tuple[Any, Any]:
            pctx = panels.PanelCtx(app, ids, views, ctx.query, _styles(app, ctx, ids))
            fig = panels.build(view, name, pctx)
            # a panel drawn from more than the runs (probe records computed in
            # the background) names that state in meta._etag, as payloads do
            extra = (fig.get("meta") or {}).pop("_etag", None) if isinstance(fig, dict) \
                else None
            return fig, extra
        # run colours come from the settings: their version is in the key
        return answer(app, ctx, cache_key(app, ctx, f"figure/{view}/{name}", views), build,
                      volatile=view in VOLATILE_VIEWS)

    @r.get("/api/view/{view}/{name}")
    def view_payload(ctx: Ctx, body: Any) -> Any:
        app = ctx.server
        key = (ctx.groups["view"], ctx.groups["name"])
        fn = dash_views.PAYLOADS.get(key)
        if fn is None:
            raise HttpError("not_found", f"no view payload {key[0]}/{key[1]}",
                            {"what": "view"})
        ids = _runs_param(ctx, required=False) or sorted(app.metas())
        # the Runs page lists a run before it is read (a "collecting" row);
        # every other view waits for its runs' first snapshot
        if key[0] in LIVE_VIEWS and hasattr(app, "snapshots"):
            views = app.snapshots(ids, wait=FIRST_WAIT_S)
        else:
            views = _views(app, ids)

        def build() -> tuple[Any, Any]:
            pctx = panels.PanelCtx(app, ids, views, ctx.query, _styles(app, ctx, ids))
            with panels.narrowed(pctx):         # grids built inside a payload
                out = fn(pctx)
            # a payload whose answer depends on more than the runs (study fits
            # in the background) names that state in '_etag'
            extra = out.pop("_etag", None) if isinstance(out, dict) else None
            return out, extra
        # user settings (last_seen, pinned, colours) change payloads too: the
        # settings version is in the key; only payloads that show ages see the clock
        live = (_live_bucket(app),) if key[0] in LIVE_VIEWS else ()
        return answer(app, ctx, cache_key(app, ctx, f"view/{key[0]}/{key[1]}", views, *live),
                      build, volatile=key[0] in VOLATILE_VIEWS)

    @r.post("/api/action/{view}/{name}")
    def view_action(ctx: Ctx, body: Any) -> Any:
        key = (ctx.groups["view"], ctx.groups["name"])
        fn = dash_views.ACTIONS.get(key)
        if fn is None:
            raise HttpError("not_found", f"no view action {key[0]}/{key[1]}",
                            {"what": "action"})
        return fn(ctx.server, body)

    @r.get("/api/refresh")
    def refresh(ctx: Ctx, body: Any) -> Any:
        app = ctx.server
        since: dict[str, int] = {}
        for part in (ctx.q("since", "") or "").split(","):
            if ":" in part:
                run, _, ver = part.rpartition(":")
                try:
                    since[run] = int(ver)
                except ValueError:
                    raise HttpError("bad_request", f"bad version in {part!r}",
                                    {"field": "since"}) from None
        ids = app.check_runs(sorted(since)) if since else sorted(app.metas())
        # run the refresher's tick now (it collects; this only waits for it)
        app.refresh_now(None if not since else ids)
        snaps = app.snapshots(ids, wait=0.0)
        out = {}
        for run in ids:
            v = snaps[run]
            now = v.counts()
            then = v.history.get(since.get(run, -1))
            if then is None:
                out[run] = {"version": v.version, "known": False}
            else:
                out[run] = {"version": v.version, "known": True,
                            "new_cycles": now["cycles"] - then["cycles"],
                            "new_ckpts": now["ckpts"] - then["ckpts"],
                            "new_episodes": max(0, now["new_episodes"] - then["new_episodes"])}
            out[run]["error"] = run_error(v)
        return {"runs": out, "now": time.time()}

    @r.post("/api/selection")
    def selection(ctx: Ctx, body: Any) -> Any:
        """{runs: [ids, in order]}: the run bar's selection changed. Records a
        first-selected run's colour slot as its preference in dash.json
        (a GET never writes) -> {slots}."""
        app = ctx.server
        runs = body.get("runs") if isinstance(body, dict) else None
        if not isinstance(runs, list) or not all(isinstance(x, str) for x in runs):
            raise HttpError("bad_request", "POST /api/selection needs {runs: [run ids]}",
                            {"field": "runs"})
        if len(runs) > MAX_RUNS:
            raise HttpError("bad_request", f"at most {MAX_RUNS} runs", {"field": "runs"})
        ids = app.check_runs(list(dict.fromkeys(runs)))
        return {"slots": app.select_colours(ids, persist=True)}

    @r.post("/api/notes")
    def notes(ctx: Ctx, body: Any) -> Any:
        from bgrl.dash.views import notes as NV
        return NV.post_note(ctx.server, body)

    @r.post("/api/compute")
    def compute(ctx: Ctx, body: Any) -> Any:
        """{run, jobs?: [names], stride?: K} -> spawn `bgrl-dash compute RUN
        --missing [--stride K]` (K: every K-th checkpoint)
        detached (CPU, BELOW_NORMAL); 409 while a job process holds the lock."""
        from bgrl.core.errors import ConfigError
        from bgrl.dash import jobs
        app = ctx.server
        if not isinstance(body, dict) or not isinstance(body.get("run"), str):
            raise HttpError("bad_request", "POST /api/compute needs {run, jobs?}",
                            {"field": "run"})
        (run,) = app.check_runs([body["run"]])
        names = body.get("jobs") or []
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise HttpError("bad_request", "jobs must be a list of job names", {"field": "jobs"})
        try:
            names = jobs.check_jobs(names)
        except ConfigError as exc:
            raise HttpError("bad_request", str(exc), {"field": "jobs"}) from None
        stride = body.get("stride")
        if stride is not None and (not isinstance(stride, int) or isinstance(stride, bool)
                                   or stride < 1):
            raise HttpError("bad_request", "stride must be a positive integer",
                            {"field": "stride"})
        try:
            return jobs.start_compute(app.store, app.scope.pkg, run, names, app.runs_root,
                                      spawn=getattr(app, "spawn_compute", None),
                                      stride=stride)
        except jobs.LockHeld as exc:
            raise HttpError("conflict", exc.args[0], {"lock": exc.context}) from None

    @r.get("/api/compute")
    def compute_status(ctx: Ctx, body: Any) -> Any:
        """Progress of the last / current job process, the lock holder and
        the registered jobs (the page polls this while a job runs)."""
        from bgrl.dash import jobs
        app = ctx.server
        return {"status": jobs.read_status(app.store), "lock": jobs.lock_state(app.store),
                "jobs": sorted(jobs.JOBS)}

    @r.get("/api/gallery/board")
    def gallery_board(ctx: Ctx, body: Any) -> Any:
        """The Gallery's cached board with the policy overlay (or an A-B
        difference): views.gallery.board_response."""
        from bgrl.dash.views import gallery
        dash_views.load_all()
        data, ctype = gallery.board_response(ctx.server, ctx.query)
        return Raw(data, ctype, {"Cache-Control": "no-cache"})

    return r


__all__ = ["build_router", "MAX_RUNS"]

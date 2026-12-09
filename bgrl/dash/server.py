"""The bgrl-dash server.

DashApp is a play.httpcore.HttpApp: 127.0.0.1 only, launch-secret cookie,
Host / Origin / Content-Type checks, static files from bgrl/dash/static
and /theme.css generated from dash.theme. Routes live in dash.api.

Per run the app keeps a RunView:
  collector (incremental read)  ->  TableBuilder (changed cycles only)
  -> StrengthCache (changed mini ledgers only) -> episodes, activity,
  quality warnings -> the run's SeriesIndex (dash.series).
refresh(run) holds the run's lock and PUBLISHES a new RunView snapshot
(copy-on-write: a reader that holds a RunView never sees it change). Each
run has a version (the collector's); answers are keyed on the versions of
the runs they read (dash.api). Run ids are always looked up in the scope's
discovered set, never used as paths. Torch-free; no GPU.

REFRESH vs SERVE. A served DashApp runs a Refresher: one
daemon thread that every REFRESH_S (2 s), or at once on /api/refresh,
submits every run of the scope to a small pool (REFRESH_WORKERS = 2
threads; the collector's per-run locks allow parallel collects). A run already in
flight is not queued again, so one slow run never delays the others'
snapshots. The tick also starts queued study fits (fitworker.pump). Request
handlers never collect: views_for() reads the current snapshots and waits
(up to WAIT_S) only for a run never read yet. /api/runs and the runs / run
payloads do not wait past api.FIRST_WAIT_S: a run not yet read is a
"collecting" row (a placeholder RunView with collecting=True)
that fills in on the next poll. Without a running refresher (DashCore for
`status` / `export`, most tests) views_for() refreshes synchronously.

Failure isolation: refresh() catches any exception of one run,
logs it with the traceback, keeps that run's last good tables / strength /
episodes and records RunView.error; every other run is served as usual.
Settings (user/dash.json) are written only through dash.settings.Settings
(core.prefs); core.settings is its current, read-only dict. DashApp
records itself in user/server.pid and warns about a second server.

DashCore holds all of that without a socket: `bgrl-dash status` and
`bgrl-dash export` use it, and DashCore.get(url) answers an /api GET
in-process through the same router, so the CLI and the page see the same
payloads. DashApp = DashCore + the HTTP transport.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import secrets
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qs, urlsplit

from bgrl.core.errors import BgrlError, ConfigError
from bgrl.core.io import read_json
from bgrl.dash import episodes as E
from bgrl.dash import colours, decl, notes, quality, theme, vendor
from bgrl.dash import settings as dash_settings
from bgrl.dash.activity import activity
from bgrl.dash.collect import Collector
from bgrl.dash.meta import RunMeta, list_runs
from bgrl.dash.scope import Scope
from bgrl.dash.series import SeriesIndex
from bgrl.dash.settings import Settings
from bgrl.dash.store import Store
from bgrl.dash.strength import CACHE_FILE, StrengthCache, strength
from bgrl.dash.tables import TableBuilder
from bgrl.play.httpcore import Cached, Ctx, HttpApp, HttpError, KeyedLock, Raw

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
RELIST_S = 5.0                    # re-list run dirs at most this often
HISTORY = 64                      # version snapshots kept per run (refresh deltas)
RETRY_S = 30.0                    # an errored run with unchanged data is retried this often
REFRESH_S = 2.0                   # the refresher's poll period
REFRESH_WORKERS = 2               # collect threads (see Refresher.__init__)
WAIT_S = 60.0                     # a request waits this long for a run's FIRST snapshot
REFRESH_WAIT_S = 30.0             # /api/refresh waits this long for its tick


def _unreadable(p: Path) -> str | None:
    """Why an existing state.json cannot be read; None when it reads or is gone."""
    if not p.is_file():
        return None
    try:
        read_json(p)
    except (OSError, ValueError) as exc:
        return f"cannot read {p.name}: {exc}"
    return None


@dataclass
class RunView:
    meta: RunMeta
    version: int = -1
    builder: TableBuilder = field(default_factory=TableBuilder)
    strength_cache: StrengthCache | None = None
    tables: dict | None = None
    strength: dict | None = None
    episodes: list = field(default_factory=list)
    light: dict = field(default_factory=dict)
    activity: dict = field(default_factory=dict)      # dash.activity {age_s, cadence_s}
    warnings: list = field(default_factory=list)
    history: dict[int, dict[str, int]] = field(default_factory=dict)
    n_ckpts: int = 0
    decl: Any = None                 # dash.decl.Decl of the run's game
    # the last refresh failed: {error, since, last_good_version,
    # last_good_ts, tried_version, tried_ts}; None when the run is fine
    error: dict | None = None
    good_ts: float | None = None     # clock() of the last good refresh
    tried: tuple | None = None       # (collector version, clock) of the current try
    series: Any = None               # dash.series.SeriesIndex of `tables`
    collecting: bool = False         # a placeholder: the run was never read yet

    def counts(self) -> dict[str, int]:
        t = self.tables or {}
        return {"cycles": len((t.get("cycles") or {}).get("cycle", [])),
                "ckpts": self.n_ckpts,
                "new_episodes": sum(1 for e in self.episodes if e.state == "NEW")}


class DashCore:
    """The dashboard's run state and API without HTTP (status, export, tests)."""

    def __init__(self, runs_root: str | Path, scope: Scope, *, store: Store | None = None,
                 rebuild: bool = False, clock: Any = time.time):
        from bgrl.dash.api import AnswerMemo, build_router
        self.router = build_router()
        # built answers keyed by their pre-handler ETag; boot
        # makes every tag of this process new (versions restart per process)
        self.memo = AnswerMemo()
        self.boot = secrets.token_hex(4)
        self.list_version = 0                       # bumps when the scope's run set changes
        self.refresher: Refresher | None = None
        self._published = threading.Condition()
        self.runs_root = Path(runs_root)
        self.scope = scope
        self.store = (store or Store(self.runs_root, scope.pkg)).ensure()
        if rebuild:
            self.store.rebuild()
        self.collector = Collector(self.store)
        self.locks = KeyedLock()
        self.clock = clock
        self.views: dict[str, RunView] = {}
        self._metas: dict[str, RunMeta] = {}
        self._listed = 0.0
        self._meta_errors: dict[str, str] = {}
        self._list_lock = threading.Lock()
        # per-core caches: declarations and their callables, and the declared
        # metrics / figures calls with their results, run off the request thread
        self.decls = decl.DeclCache()
        self.decl_runner = decl.DeclRunner()
        # user/dash.json: the one writer; read app.settings
        self.prefs = Settings(self.store)
        self.notebook = notes.NoteBook(self.store)          # user/notes.jsonl
        self.pid_me: dict | None = None                     # user/server.pid (DashApp)
        self.pid_seen: dict | None = None

    @property
    def settings(self) -> dict[str, Any]:
        """The current dash.json settings (read-only; write with
        self.prefs.update(fn))."""
        return self.prefs.current

    def other_server(self) -> dict | None:
        """A live bgrl-dash other than this one on the same store."""
        if self.pid_me is None:
            return None
        return dash_settings.other_server(self.store, self.pid_me, self.pid_seen)

    # ---- in-process API ---------------------------------------------------------
    def get(self, url: str) -> Any:
        """The JSON answer of GET <url> (an /api path with its query), through
        the same router and handlers as the HTTP server; HttpError on failure."""
        u = urlsplit(url)
        query = {k: v[-1] for k, v in parse_qs(u.query).items()}
        hit = self.router.match("GET", u.path)
        if hit is None:
            raise HttpError("not_found", f"no endpoint {u.path}", {"what": "endpoint"})
        fn, groups = hit
        out = fn(Ctx(self, groups, query, None, {}), None)
        if isinstance(out, Cached):
            # a memoised answer is shared bytes: decode a private copy
            return json.loads(out.body) if out.body is not None else out.obj
        if isinstance(out, Raw):
            raise HttpError("bad_request", f"{u.path} is not a JSON endpoint", {})
        return out

    # ---- runs -------------------------------------------------------------------
    def metas(self, *, force: bool = False) -> dict[str, RunMeta]:
        with self._list_lock:
            now = time.monotonic()
            if force or not self._metas or now - self._listed > RELIST_S:
                new = {m.run_id: m for m in list_runs(self.runs_root, self.scope)}
                self._meta_errors = {}
                for rid, old in self._metas.items():
                    # a known run whose state.json became unreadable stays
                    # listed, with an error; a readable one that
                    # left the scope, or a deleted run, is dropped
                    if rid not in new:
                        why = _unreadable(old.path / "state.json")
                        if why:
                            new[rid] = old
                            self._meta_errors[rid] = why
                if set(new) != set(self._metas):
                    self.list_version += 1
                self._metas = dict(sorted(new.items()))
                self._listed = now
            return self._metas

    def select_colours(self, selection: list[str], *, persist: bool = False) -> dict[str, int]:
        """Colour slots of a selection (dash.colours.assign). A GET computes
        them without writing; persist=True (POST /api/selection) records the
        slot a run got on its first selection as its preference in
        dash.json."""
        known = self.run_ids()
        sel = [r for r in selection if r in known]
        n = len(theme.tokens()["runs"])
        slots, new = colours.assign(sel, self.settings.get("run_colours"), n)
        if new and persist:
            def record(s: dict) -> dict[str, int]:
                rc = s.setdefault("run_colours", {})
                got, fresh = colours.assign(sel, rc, n)     # against the latest prefs
                rc.update(fresh)
                return got
            try:
                slots = self.prefs.update(record)
            except (OSError, BgrlError) as exc:          # settings are a convenience
                log.warning("could not save dash.json: %s", exc)
        return slots

    def run_ids(self) -> set[str]:
        return set(self.metas())

    def check_runs(self, ids: list[str]) -> list[str]:
        known = self.run_ids()
        if any(r not in known for r in ids):
            known = set(self.metas(force=True))          # a run created a moment ago
        bad = [r for r in ids if r not in known]
        if bad:
            raise HttpError("not_found", f"no run {bad[0]!r} in scope {self.scope.label}",
                            {"what": "run"})
        return ids

    # ---- refresh ------------------------------------------------------------------
    def refresh(self, run_id: str) -> RunView:
        """Bring one run's view up to date (under its lock) and publish it
        as a NEW RunView snapshot (copy-on-write). This collects:
        the refresher, the CLI and views_for() without a refresher call it,
        request handlers do not."""
        meta = self.metas()[run_id]
        with self.locks.hold(run_id):
            old = self.views.get(run_id)
            if old is None:
                v = RunView(meta, strength_cache=StrengthCache(self.store.run_derived(run_id)
                                                               / CACHE_FILE))
            else:
                v = dataclasses.replace(old, history=dict(old.history))
            try:
                return self._refresh(v, meta, run_id)
            finally:
                self.views[run_id] = v
                with self._published:
                    self._published.notify_all()

    def _refresh(self, v: RunView, meta: RunMeta, run_id: str) -> RunView:
        """refresh() on the run's next snapshot `v` (lock held)."""
        v.meta = meta
        v.tried = None
        try:
            if self._update(v, meta):
                v.error = None
        except Exception as exc:                         # noqa: BLE001 -- per-run isolation
            # one bad run must not take the page down: keep
            # the last good tables / strength / episodes and say what failed
            log.warning("bgrl-dash: run %s: collect failed", run_id, exc_info=True)
            msg = str(exc) if isinstance(exc, BgrlError) else \
                f"collect failed: {type(exc).__name__}: {exc}"
            old = v.error or {}
            tried = v.tried or (None, self.clock())
            v.error = {"error": msg, "since": old.get("since", self.clock()),
                       "last_good_version": v.version if v.tables is not None else None,
                       "last_good_ts": v.good_ts,
                       "tried_version": tried[0], "tried_ts": tried[1]}
            v.builder = TableBuilder()                   # the next try rebuilds from the fold
            try:
                self._activity(v)
            except Exception:                            # noqa: BLE001
                log.debug("activity of %s failed too", run_id, exc_info=True)
        return v

    def _update(self, v: RunView, meta: RunMeta) -> bool:
        """One refresh step of a run (refresh() holds its lock and isolates
        failures). Results are assigned only once all of them are computed,
        so a failure leaves the last good ones in place. False: an errored
        run whose data has not changed since it failed (retried after
        RETRY_S)."""
        run_id = meta.run_id
        why = self._meta_errors.get(run_id)
        if why:
            raise ConfigError(why)
        v.decl = self.decls.decl_for(meta.game)   # cached; errors kept, never raised
        cs = self.collector.collect_run(meta)
        st = self.collector.state(run_id)
        retry = v.error is not None
        if retry and not cs.changed and cs.version == v.error.get("tried_version") \
                and self.clock() - (v.error.get("tried_ts") or 0.0) < RETRY_S:
            self._activity(v)
            return False                             # failed on this data a moment ago
        v.tried = (cs.version, self.clock())
        if cs.version == v.version and v.tables is not None and not cs.changed and not retry:
            self._activity(v)
            return True
        fold = st.fold
        # the game's declared fan-out / allow (GameHooks.dash): a builder made
        # for another declaration starts over
        dd = v.decl.dash
        fresh = v.builder.declared != TableBuilder(dd.allow, dd.fanout).declared
        if fresh:
            v.builder = TableBuilder(dd.allow, dd.fanout)
        v.builder.update(fold, None if (cs.reset or v.tables is None or retry or fresh)
                         else cs.cycles)
        tables = v.builder.tables(fold, labels=v.decl.labels or None)
        # the game's own outcome and primary stream; a game that does not load
        # falls back to the FFA defaults
        outcome = v.decl.outcome or "ffa"
        primary = v.decl.primary_stream or "win"
        sc = v.strength_cache
        # the game's roles (GameModule.role_of, called torch-free on the ledger
        # rows' specs): results cached without / with roles are re-read
        roles = v.decl.roles if v.decl.roles_declared else None
        if sc.use_roles(roles):
            sc.update(meta.path, run_id, list(st.ledgers), primary=primary)
        if retry:
            # an earlier try may have consumed the collector's ledger changes
            sc.update(meta.path, run_id, list(st.ledgers),
                      gone=[s for s in sc.studies if s not in st.ledgers], primary=primary)
        else:
            if v.strength is None and not cs.ledgers:
                # first view in this process: studies already read by an earlier
                # process are in the cache; read only those missing
                missing = [s for s in st.ledgers if s not in sc.studies]
                sc.update(meta.path, run_id, missing, primary=primary)
            if cs.ledgers or cs.ledger_reset:
                sc.update(meta.path, run_id, set(cs.ledgers) | cs.ledger_reset,
                          gone=[s for s in cs.ledger_reset if s not in st.ledgers],
                          primary=primary)
        strength_ = strength(run_id, fold, config=meta.config, studies=sc.studies,
                             outcome=outcome, primary=primary, roles=roles)
        acks = {k.split("|", 1)[1]: val for k, val in
                (self.settings.get("acks") or {}).items() if k.startswith(run_id + "|")}
        episodes = self._episodes(meta, fold, acks)
        light = E.status_light(episodes)
        warnings = quality.warnings(tables, meta.config)
        n_ckpts = sum(1 for c in st.ckpts.values() if c.get("present"))
        v.tables, v.strength, v.episodes, v.light = tables, strength_, episodes, light
        v.warnings, v.n_ckpts = warnings, n_ckpts
        v.series = SeriesIndex(tables)                   # once per run version
        v.version = cs.version
        v.good_ts = self.clock()
        v.history[v.version] = v.counts()
        for old in sorted(v.history)[:-HISTORY]:
            del v.history[old]
        self._activity(v)
        return True

    def _episodes(self, meta: RunMeta, fold: Any, acks: dict) -> list:
        """The run's alarm episodes; a fork's history starts with its
        parent's cycles up to the fork step. The parent's
        fold is the collector's in-memory one: a parent not read yet (not in
        scope, or later in the first load) seeds nothing until the fork's
        next refresh with new data."""
        parent, fork_step = getattr(meta, "parent_run", None), getattr(meta, "fork_step", None)
        pfold = None
        if parent and fork_step is not None and parent != meta.run_id:
            try:
                pf = self.collector.state(parent).fold
                pfold = pf if pf.cycles() else None
            except Exception:                         # noqa: BLE001 - ancestry is optional
                log.warning("episodes: parent %s of %s not readable", parent, meta.run_id)
        base = E.gpu_baseline(fold)
        try:
            by, inh, starts = E.with_ancestry(fold, pfold, fork_step, gpu_baseline_mb=base)
        except RuntimeError:                          # the parent's fold moved under us
            by, inh, starts = E.with_ancestry(fold, None, None, gpu_baseline_mb=base)
        return E.episodes(meta.run_id, by, acks=acks, kl_stop_off=E.kl_stop_is_off(fold),
                          inherited=inh, parent=parent if inh else None, segments=starts)

    def _activity(self, v: RunView) -> None:
        st = self.collector.state(v.meta.run_id)
        mpath = v.meta.path / "logs" / "metrics.jsonl"
        try:
            mt = mpath.stat().st_mtime
        except OSError:
            mt = None
        v.activity = activity(st.fold, now=self.clock(), metrics_mtime=mt,
                              logs_mtime=st.logs_mtime_ns / 1e9
                              if st.logs_mtime_ns > 0 else None)

    def refresh_many(self, ids: list[str]) -> dict[str, RunView]:
        """Every run refreshed; a run that fails carries RunView.error and
        keeps its last good data (refresh never raises for one run)."""
        return {r: self.refresh(r) for r in ids}

    # ---- snapshots (the request path) -------------------------------------
    def serving(self) -> bool:
        """True while a refresher keeps the snapshots current."""
        r = self.refresher
        return r is not None and r.running

    def snapshots(self, ids: Iterable[str], *, wait: float | None = None) -> dict[str, RunView]:
        """The current snapshot of each run. Without a running refresher the
        runs are refreshed here, synchronously. With one, a run never read yet
        is asked for and waited on up to `wait` seconds (default WAIT_S); a run still missing after that is a placeholder
        RunView with collecting=True (no tables, version -1)."""
        ids = list(ids)
        if not self.serving():
            return self.refresh_many(ids)
        missing = [r for r in ids if r not in self.views]
        if missing:
            for r in missing:
                self.refresher.submit(r)
            deadline = time.monotonic() + max(0.0, WAIT_S if wait is None else wait)
            with self._published:
                while any(r not in self.views for r in missing):
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    self._published.wait(min(left, 0.25))
        metas = self.metas()
        out = {}
        for r in ids:
            v = self.views.get(r)
            if v is None:
                v = RunView(metas[r], collecting=True)
            else:
                # a declaration set since the snapshot (decl.set_decl: tests,
                # fixture pins) is seen at once
                d = self.decls.decl_for(v.meta.game)
                if d is not v.decl:
                    v = dataclasses.replace(v, decl=d)
            out[r] = v
        return out

    def views_for(self, ids: Iterable[str]) -> dict[str, RunView]:
        """Snapshots for a request that needs every run's data: 503
        'unavailable' when a run is still being read after WAIT_S."""
        out = self.snapshots(ids)
        slow = [r for r, v in out.items() if v.collecting]
        if slow:
            raise HttpError("unavailable", f"run {slow[0]!r} is still being read; try again "
                            "in a moment", {"what": "run", "runs": slow})
        return out

    def view(self, run_id: str) -> RunView:
        """One run's snapshot (views_for)."""
        return self.views_for([run_id])[run_id]

    def refresh_now(self, ids: list[str] | None = None) -> None:
        """/api/refresh: with a refresher, run its tick now and wait for it
        (up to REFRESH_WAIT_S); without one, refresh synchronously."""
        if self.serving():
            self.refresher.refresh_now(ids, timeout=REFRESH_WAIT_S)
        else:
            self.refresh_many(ids if ids is not None else sorted(self.metas()))


class Refresher:
    """The background refresher: a daemon thread that
    every `period` seconds (or at once on refresh_now) submits each run of
    the scope to a small thread pool. A run already in flight is not
    submitted again, and no tick waits for a run, so one slow run never
    delays the others' snapshots."""

    def __init__(self, core: DashCore, *, period: float = REFRESH_S,
                 workers: int | None = None):
        self.core = core
        self.period = period
        # at most 2: collects are CPU-bound Python under the GIL, so more
        # threads make the first load slower. Two keep one slow run from
        # holding up the others.
        self.workers = workers or max(1, min(REFRESH_WORKERS, (os.cpu_count() or 2) // 2))
        self.pool = ThreadPoolExecutor(max_workers=self.workers,
                                       thread_name_prefix="bgrl-dash-collect")
        self._inflight: dict[str, Future] = {}
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.ticks = 0

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def start(self) -> "Refresher":
        self._thread = threading.Thread(target=self._loop, name="bgrl-dash-refresher",
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)
        self.pool.shutdown(wait=False, cancel_futures=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:                            # noqa: BLE001 -- the loop never dies
                log.warning("bgrl-dash: refresher tick failed", exc_info=True)
            self._wake.wait(self.period)
            self._wake.clear()

    def tick(self, *, relist: bool = False) -> list[Future]:
        """Submit every run of the scope; start queued study fits."""
        futs = [self.submit(r) for r in sorted(self.core.metas(force=relist))]
        self.ticks += 1
        try:
            from bgrl.dash import fitworker
            if fitworker.queue(self.core.store):         # a directory listing; no lock file
                fitworker.pump(self.core.store)          # the next queued fit
        except Exception:                                # noqa: BLE001
            log.debug("fit pump failed", exc_info=True)
        return futs

    def submit(self, run_id: str) -> Future:
        """Refresh one run on the pool (the run's future when already in flight)."""
        with self._lock:
            f = self._inflight.get(run_id)
            if f is not None and not f.done():
                return f
            f = self.pool.submit(self._one, run_id)
            self._inflight[run_id] = f
            return f

    def _one(self, run_id: str) -> None:
        try:
            self.core.refresh(run_id)
        except KeyError:
            pass                                         # the run left the scope

    def refresh_now(self, ids: list[str] | None = None, *, timeout: float = REFRESH_WAIT_S
                    ) -> None:
        """One tick now (or just these runs) and wait for it, at most `timeout`."""
        futs = self.tick(relist=True) if ids is None else [self.submit(r) for r in ids]
        wait_futures(futs, timeout=timeout)


class DashApp(DashCore, HttpApp):
    name = "bgrl-dash"
    error_cls = HttpError

    def __init__(self, runs_root: str | Path, scope: Scope, *, store: Store | None = None,
                 port: int = 0, secret: str | None = None, rebuild: bool = False,
                 clock: Any = time.time, refresher: bool = True,
                 refresh_s: float = REFRESH_S, ready_s: float = 30.0):
        DashCore.__init__(self, runs_root, scope, store=store, rebuild=rebuild, clock=clock)
        # start() runs a Refresher and waits up to ready_s for its
        # first tick; `bgrl-dash serve` passes 0 (the page lists the runs at
        # once, as "collecting" rows until each is read)
        self.use_refresher = refresher
        self.refresh_s = refresh_s
        self.ready_s = ready_s
        HttpApp.__init__(self, self.router, port=port, secret=secret, index_dir=STATIC_DIR,
                         static=[("/static/views/", STATIC_DIR / "views"),
                                 ("/static/", STATIC_DIR)])
        self.generated["/theme.css"] = lambda: (theme.css().encode("utf-8"),
                                                "text/css; charset=utf-8")
        # plotly.js comes from the pinned plotly package (dash.vendor), not a copy
        vendor.plotly_js_path()                          # fail at start, not on first page
        self.generated["/static/vendor/plotly.min.js"] = lambda: (
            vendor.plotly_js(), "text/javascript; charset=utf-8")

    def start(self) -> "DashApp":
        # record this server in user/server.pid; a live other server on
        # this store is reported (WARNING + page banner), never stopped
        self.pid_me, self.pid_seen = dash_settings.claim_pid(self.store, self.port)
        if self.use_refresher and self.refresher is None:
            # the first tick starts at once: /api/runs lists the runs right
            # away and the snapshots fill in as each run is read
            self.refresher = Refresher(self, period=self.refresh_s).start()
            if self.ready_s > 0:
                self.refresher.refresh_now(timeout=self.ready_s)
        return HttpApp.start(self)

    def on_shutdown(self) -> None:
        if self.refresher is not None:
            self.refresher.stop()
        dash_settings.release_pid(self.store, self.pid_me)

    def map_exception(self, e: Exception) -> Exception | None:
        if isinstance(e, BgrlError):
            return HttpError("bad_request", f"{type(e).__name__}: {e}", {})
        return None


__all__ = ["DashCore", "DashApp", "RunView", "Refresher", "STATIC_DIR", "REFRESH_S"]

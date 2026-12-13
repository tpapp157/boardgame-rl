"""Game declarations in the dashboard.

LOADING   DeclCache.decl_for(game_ref) -> Decl: the game's GameHooks.dash
          validated by bgrl.core.dashdecl.DashDecl, plus the GameModule's
          outcome and primary_stream, cached per game ref on the DeclCache of
          one DashCore (core.decls; module-level decl_for / resolve use a
          default cache for callers without a core). Loading imports
          the game module (games are torch-free at import, like the render
          hook); an import or validation error is KEPT in Decl.error and
          shown by the views, never raised: a broken declaration must not
          take the dashboard down. Decl.hooks lists which optional hooks
          exist (the Game tab's integration checklist).
CALLABLES resolve(ref) imports a 'module:attr' string on first use (metrics,
          figures, states). call_isolated(fn, ctx) runs one and turns any
          exception into an error record shown in its panel.
CONTEXT   DeclCtx (api_version 2): what a declared metrics / figures
          function receives, built from one immutable RunView snapshot. Plain
          data only: ctx.series(key, split) -> [{step, cycle, value, <dim>}],
          ctx.keys(glob), ctx.config, ctx.spec_families, ctx.shards(cycle),
          ctx.run_dir / run / game / params. ctx.tables raises a ConfigError
          that names the replacements: the internal tables are not an API.
OFF-THREAD DeclRunner (one per DashCore): WORKERS (2) daemon threads run the
          declared calls; each call runs in its own daemon thread that the
          worker waits on for the declaration's timeout_s (default 20 s).
          Past it the job is "timed_out" and the worker moves on: the call's
          thread is ABANDONED, not killed (Python cannot kill a thread); a
          late finish is discarded and logged once, and the same function of
          the same run is not started again while it still runs. Jobs are
          keyed by the caller (views.game: run, kind, name, ref, cycle count,
          generation()), so a new run version without a new cycle re-uses
          the result.
MATCHING  match(globs, keys) -> {glob: [keys]} over a key catalogue;
          suggest(glob, keys) -> close keys (difflib) for a glob matching
          nothing ("did you mean game_diag.premium_*?").
label_for(key, decl) -> the LabelDecl of the first glob matching the key.
split_label(dim, value, decl) -> a split value's name ('<dim>=<value>' label
globs, else '<value> · <dim>').
Torch-free.
"""

from __future__ import annotations

import copy
import difflib
import importlib
import logging
import queue
import re
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from bgrl.core.dashdecl import CTX_API_VERSION, DEFAULT_TIMEOUT_S, DashDecl, LabelDecl
from bgrl.core.errors import ConfigError

log = logging.getLogger(__name__)

HOOK_NAMES = ("render", "render_static", "summarize_round", "cycle_report_columns",
              "summary_splits")


@dataclass
class Decl:
    game: str
    dash: DashDecl = field(default_factory=DashDecl)
    error: str | None = None                 # import / validation error (shown, not raised)
    hooks: dict[str, bool] = field(default_factory=dict)
    declared: bool = False                   # the game set GameHooks.dash
    outcome: str | None = None               # GameModule.outcome (None: not loaded)
    primary_stream: str | None = None        # GameModule.primary_stream
    # GameModule.role_of (asymmetric games) and GameModule.name
    role_of: Callable[[dict, int], str] | None = None
    name: str | None = None

    @property
    def labels(self) -> Mapping[str, LabelDecl]:
        return self.dash.labels

    @property
    def roles_declared(self) -> bool:
        return self.role_of is not None

    @property
    def display_name(self) -> str | None:
        """The header name: GameHooks.dash display_name, else the GameModule's
        name (None: the caller falls back to the package as written)."""
        return self.dash.display_name or self.name or None

    def roles(self, spec: Mapping[str, Any] | None, n: int | None = None) -> list[str] | None:
        """[role of seat 0..n-1] for a spec via GameModule.role_of (torch-free:
        a plain function of the spec), None without role_of or when it fails
        (a dashboard never raises for a game's hook). n defaults to
        spec['num_players']."""
        if self.role_of is None:
            return None
        spec = dict(spec or {})
        n = n if n is not None else spec.get("num_players")
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            return None
        try:
            out = [self.role_of(dict(spec), s) for s in range(n)]
        except Exception as exc:                  # noqa: BLE001 -- shown as "no roles"
            log.warning("role_of(%s) failed for %s: %s", self.game, spec, exc)
            return None
        return [str(r) for r in out] if all(isinstance(r, str) and r for r in out) else None

    @property
    def rules(self) -> Any:
        return self.dash.rules

    def checklist(self) -> list[dict[str, Any]]:
        """The Game tab's integration checklist: what is declared."""
        d = self.dash
        items = [
            ("render", self.hooks.get("render", False), "board render (replays, gallery)"),
            ("summarize_round", self.hooks.get("summarize_round", False),
             "game diagnostics per round (game_diag.* keys)"),
            ("labels", bool(d.labels), "labels, units and kinds for metric keys"),
            ("rules", d.rules is not None, "which config keys are rules (Compare)"),
            ("panels", bool(d.panels), "extra charts (this tab / Health)"),
            ("passive", bool(d.passive), "moves meaning 'do nothing' (Health: Policy)"),
            ("states", d.states is not None, "labelled states for the gallery"),
            ("metrics", bool(d.metrics), "computed tables"),
            ("figures", bool(d.figures), "custom figures"),
        ]
        return [{"id": i, "ok": bool(ok), "what": w} for i, ok, w in items]


def from_hooks(game: str, hooks: Any, *, outcome: str | None = None,
               primary_stream: str | None = None, role_of: Callable | None = None,
               name: str | None = None) -> Decl:
    """A Decl from a GameHooks-like object (tests and decl_for)."""
    out = Decl(game, hooks={n: getattr(hooks, n, None) is not None for n in HOOK_NAMES},
               outcome=outcome, primary_stream=primary_stream,
               role_of=role_of if callable(role_of) else None, name=name)
    raw = getattr(hooks, "dash", None)
    out.declared = raw is not None
    try:
        out.dash = DashDecl.from_value(raw)
    except Exception as exc:                       # ConfigError naming the field
        out.error = f"GameHooks.dash is invalid: {exc}"
    return out


def load_decl(game: str | None) -> Decl:
    """Import a game ref ('pkg.mod:ATTR') and validate its declaration (no
    cache; errors kept in Decl.error)."""
    key = str(game or "")
    if not key:
        return Decl(key)
    try:
        from bgrl.core.game import load_game
        gm = load_game(key)
    except Exception as exc:
        return Decl(key, error=f"could not load {key}: {type(exc).__name__}: {exc}")
    return from_hooks(key, getattr(gm, "hooks", None), outcome=getattr(gm, "outcome", None),
                      primary_stream=getattr(gm, "primary_stream", None),
                      role_of=getattr(gm, "role_of", None), name=getattr(gm, "name", None))


# Declarations set explicitly (tests, fixture games): seen by EVERY cache,
# like the static PANELS registry. Everything loaded lives on a DeclCache.
_OVERRIDES: dict[str, Decl] = {}


class DeclCache:
    """Loaded declarations and resolved callables of ONE DashCore (no
    process-global state, so two cores in one process do not share them).
    Python's own module cache still holds the imported game code: after
    editing GameHooks.dash, restart the server."""

    def __init__(self) -> None:
        self.decls: dict[str, Decl] = {}
        self.refs: dict[str, Any] = {}

    def decl_for(self, game: str | None) -> Decl:
        """The validated declaration of a game ref, cached."""
        key = str(game or "")
        hit = _OVERRIDES.get(key) or self.decls.get(key)
        if hit is not None:
            return hit
        out = self.decls[key] = load_decl(key)
        return out

    def resolve(self, ref: Any) -> Callable:
        """A callable, or 'module:attr' imported on first use."""
        if callable(ref):
            return ref
        if ref in self.refs:
            return self.refs[ref]
        mod, _, attr = str(ref).partition(":")
        fn = getattr(importlib.import_module(mod), attr)
        if not callable(fn):
            raise TypeError(f"{ref} is not callable")
        self.refs[ref] = fn
        return fn

    def call_isolated(self, ref: Any, ctx: Any) -> tuple[Any, str | None]:
        """(result, None) or (None, error text): a declared function never
        breaks the page; its error is shown where its result would be."""
        try:
            return self.resolve(ref)(ctx), None
        except Exception as exc:
            log.warning("declared function %s failed: %s", ref, exc)
            tb = traceback.format_exception_only(type(exc), exc)[-1].strip()
            return None, f"{fn_label(ref)}: {tb}"

    def clear(self) -> None:
        self.decls.clear()
        self.refs.clear()


# The cache of callers that hold no DashCore (one-shot CLI paths, states).
_DEFAULT = DeclCache()


def cache_of(app: Any) -> DeclCache:
    """The DeclCache of a DashCore-like object, else the module default."""
    c = getattr(app, "decls", None)
    return c if isinstance(c, DeclCache) else _DEFAULT


def decl_for(game: str | None) -> Decl:
    return _DEFAULT.decl_for(game)


_GEN = [0]                       # bumps on set_decl / clear (answer cache keys)


def generation() -> int:
    """Moves whenever an override is set or the caches are cleared (tests,
    fixture pins): the server's answer cache keys include it."""
    return _GEN[0]


def set_decl(game: str, decl: Decl | None) -> None:
    """Set (or with None drop) the declaration of a game ref for every cache."""
    _GEN[0] += 1
    if decl is None:
        _OVERRIDES.pop(game, None)
        _DEFAULT.decls.pop(game, None)
    else:
        _OVERRIDES[game] = decl


def clear() -> None:
    _GEN[0] += 1
    _OVERRIDES.clear()
    _DEFAULT.clear()


def resolve(ref: Any) -> Callable:
    return _DEFAULT.resolve(ref)


def call_isolated(ref: Any, ctx: Any) -> tuple[Any, str | None]:
    return _DEFAULT.call_isolated(ref, ctx)


def fn_label(ref: Any) -> str:
    """A declared function's name for messages: 'module:attr' or __name__."""
    return ref if isinstance(ref, str) else getattr(ref, "__name__", str(ref))


# ---- DeclCtx (api_version 2) -------------------------------------------------------------------
_V1_GONE = ("ctx.tables was removed in DeclCtx v2 (ctx.api_version == 2): the dashboard's "
            "internal tables are not an API. Use ctx.series(key, split=None) -> [{step, "
            "cycle, value, <dim>}], ctx.keys(glob), ctx.config, ctx.spec_families, "
            "ctx.shards(cycle=None) or ctx.run_dir (docs/reference/dashboard.md, 'DeclCtx v2')")
_SPEC_KEY = re.compile(r"^selfplay\.specs\.(\d+)\.(family|params\.(.+))$")


class DeclCtx:
    """What a declared metrics / figures function receives (api_version 2).

    Built from ONE immutable RunView snapshot (DeclCtx.of), so a call that
    runs off the request thread sees the run as it was when it started.
    Everything returned is plain lists / dicts / str / numbers / Paths, a
    fresh copy per call: the game never sees the dashboard's tables or
    their TABLES_VERSION.

      run, game        the run id and its game ref ('pkg.mod:ATTR')
      run_dir          Path of the run directory (read only)
      config           the run's flattened config {dotted key: value} (a copy)
      params           request parameters (today always {})
      api_version      2
      series(key, split=None)
                       [{step, cycle, value}] of a dimensionless key; with
                       split (a logged dimension: family, phase, role (the
                       game's role), row_role (learner / other rows), entry,
                       move, a declared fanout dim ...; 'seating_entry' means
                       entry) [{step, cycle, value, <split>: level}] over the
                       rows logged with exactly that dimension. Sorted by
                       cycle, then level. The values equal what Health draws.
      keys(glob='*')   the run's metric keys matching the glob, sorted
      spec_families    {family: {param: value}} of the self-play specs (the
                       first spec of a family wins)
      shards(cycle=None)
                       finished experience shard paths, oldest first; with
                       cycle, that cycle's shard ([] when gone or not written)
    """

    api_version = CTX_API_VERSION

    def __init__(self, run: str, game: str, run_dir: Any, config: Mapping[str, Any],
                 view: Any = None, params: Mapping[str, str] | None = None):
        self.run = run
        self.game = game
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.config = copy.deepcopy(dict(config or {}))
        self.params = dict(params or {})
        self._view = view

    @classmethod
    def of(cls, run: str, v: Any, params: Mapping[str, str] | None = None) -> "DeclCtx":
        """The context of one RunView snapshot."""
        m = v.meta
        return cls(run, m.game, m.path, m.config or {}, view=v, params=params)

    @property
    def tables(self) -> Any:
        raise ConfigError(_V1_GONE, context={"field": "ctx.tables",
                                             "api_version": CTX_API_VERSION})

    def series(self, key: str, split: str | None = None) -> list[dict[str, Any]]:
        from bgrl.dash import series as S
        if self._view is None:
            return []
        if split in (None, "", "none"):
            return [{"step": s, "cycle": c, "value": val} for c, s, val in
                    S.key_pts(self._view, key, "step")]
        dim = S.SPLIT_DIM.get(split, split)
        rows = [{"step": s, "cycle": c, "value": val, dim: lv}
                for lv, pts in S.dim_pts(self._view, key, dim, "step").items()
                for c, s, val in pts]
        rows.sort(key=lambda r: (r["cycle"], str(r[dim])))
        return rows

    def keys(self, glob: str = "*") -> list[str]:
        cat = ((getattr(self._view, "tables", None) or {}).get("keys") or {}).get("key") or []
        return sorted({k for k in cat if fnmatchcase(k, glob)})

    @property
    def spec_families(self) -> dict[str, dict[str, Any]]:
        specs: dict[int, dict[str, Any]] = {}
        for k, val in self.config.items():
            m = _SPEC_KEY.match(k)
            if m:
                s = specs.setdefault(int(m.group(1)), {"params": {}})
                if m.group(2) == "family":
                    s["family"] = val
                else:
                    s["params"][m.group(3)] = copy.deepcopy(val)
        out: dict[str, dict[str, Any]] = {}
        for _i, s in sorted(specs.items()):
            fam = s.get("family")
            if isinstance(fam, str) and fam not in out:
                out[fam] = s["params"]
        return out

    def shards(self, cycle: int | None = None) -> list[Path]:
        from bgrl.core.records import list_shards, shard_path
        if self.run_dir is None:
            return []
        exp = self.run_dir / "experience"
        if cycle is None:
            return list_shards(exp) if exp.is_dir() else []
        p = shard_path(exp, int(cycle))
        return [p] if p.is_file() else []

    def __repr__(self) -> str:
        return f"DeclCtx(run={self.run!r}, game={self.game!r}, api_version={self.api_version})"


# ---- running declared functions off the request thread -----------------------------
WORKERS = 2                       # concurrent declared calls per DashCore
MAX_JOBS = 128                    # finished jobs kept (results by key)
QUEUED, COMPUTING, DONE, TIMED_OUT = "queued", "computing", "done", "timed_out"


@dataclass
class DeclJob:
    """One declared call. state: queued | computing | done | timed_out.
    result: the caller's shaped answer (done); error: text (done with an
    error, or timed out)."""
    key: tuple
    label: str
    timeout_s: float
    state: str = QUEUED
    result: Any = None
    error: str | None = None
    seconds: float | None = None
    started: float | None = None
    done: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def finished(self) -> bool:
        return self.state in (DONE, TIMED_OUT)


def timeout_text(seconds: float) -> str:
    return f"timed out after {seconds:g} s"


class DeclRunner:
    """Declared metrics / figures calls on WORKERS daemon threads with a
    time-out (module doc, OFF-THREAD). submit() never blocks on the call."""

    def __init__(self, workers: int = WORKERS, max_jobs: int = MAX_JOBS):
        self.workers, self.max_jobs = workers, max_jobs
        self._lock = threading.Lock()
        self._q: "queue.Queue[tuple]" = queue.Queue()
        self._threads: list[threading.Thread] = []
        self.jobs: "OrderedDict[tuple, DeclJob]" = OrderedDict()
        # (owner) -> the job whose call outlived its time-out and still runs
        self.abandoned: dict[Any, DeclJob] = {}
        self.calls = 0                              # calls started (tests)

    def submit(self, key: tuple, fn: Callable[[], Any], *, timeout_s: float = DEFAULT_TIMEOUT_S,
               label: str = "", owner: Any = None,
               post: Callable[[Any], Any] | None = None) -> DeclJob:
        """The job of `key`: the cached one, else a new one queued. fn() is
        the call; post(result) shapes it (on the call's thread); an
        exception in either is the job's error. owner names the function
        across keys (a run's declared function): while an earlier call of
        the same owner still runs past its time-out, no new call starts."""
        with self._lock:
            job = self.jobs.get(key)
            if job is not None:
                self.jobs.move_to_end(key)
                return job
            old = self.abandoned.get(owner) if owner is not None else None
            if old is not None:
                # not cached: the next request checks again
                return DeclJob(key, label, timeout_s, state=TIMED_OUT,
                               error=f"{label}: an earlier call {timeout_text(old.timeout_s)} "
                                     f"and is still running; not started again until it ends")
            job = self.jobs[key] = DeclJob(key, label, timeout_s)
            self._trim()
            self._ensure_workers()
        self._q.put((job, fn, post, owner))
        return job

    def wait(self, job: DeclJob, seconds: float) -> DeclJob:
        """Wait up to `seconds` for the job to finish (or time out)."""
        if seconds > 0 and not job.finished:
            job.done.wait(seconds)
        return job

    def _trim(self) -> None:
        if len(self.jobs) <= self.max_jobs:
            return
        for k in [k for k, j in self.jobs.items() if j.finished][:len(self.jobs) - self.max_jobs]:
            del self.jobs[k]

    def _ensure_workers(self) -> None:
        self._threads = [t for t in self._threads if t.is_alive()]
        while len(self._threads) < self.workers:
            t = threading.Thread(target=self._work, name=f"bgrl-dash-decl-{len(self._threads)}",
                                 daemon=True)
            t.start()
            self._threads.append(t)

    def _work(self) -> None:
        while True:
            job, fn, post, owner = self._q.get()
            try:
                self._run(job, fn, post, owner)
            except Exception:                       # never lose a worker
                log.exception("declared-call worker")

    def _run(self, job: DeclJob, fn: Callable[[], Any], post: Callable[[Any], Any] | None,
             owner: Any) -> None:
        finished = threading.Event()

        def call() -> None:
            t0 = time.monotonic()
            try:
                res, err = fn(), None
                if post is not None:
                    res = post(res)
            except Exception as exc:
                log.warning("declared function %s failed: %s", job.label, exc)
                res = None
                err = f"{job.label}: " + traceback.format_exception_only(
                    type(exc), exc)[-1].strip()
            with self._lock:
                if job.state == TIMED_OUT:
                    # abandoned: the result is discarded, logged once (per call)
                    log.warning("declared function %s finished after %.1f s, past its "
                                "time-out of %g s: result discarded", job.label,
                                time.monotonic() - t0, job.timeout_s)
                    if self.abandoned.get(owner) is job:
                        del self.abandoned[owner]
                    return
                job.result, job.error = res, err
                job.seconds = round(time.monotonic() - t0, 3)
                job.state = DONE
                finished.set()
            job.done.set()

        with self._lock:
            job.state, job.started = COMPUTING, time.monotonic()
            self.calls += 1
        threading.Thread(target=call, name=f"bgrl-dash-call {job.label}", daemon=True).start()
        if finished.wait(job.timeout_s):
            return
        with self._lock:
            if finished.is_set():
                return
            job.state = TIMED_OUT
            job.error = f"{job.label}: {timeout_text(job.timeout_s)}"
            job.seconds = job.timeout_s
            if owner is not None:
                self.abandoned[owner] = job
        log.warning("declared function %s %s; its thread is abandoned", job.label,
                    timeout_text(job.timeout_s))
        job.done.set()

    def clear(self) -> None:
        with self._lock:
            self.jobs.clear()


_DEFAULT_RUNNER = DeclRunner()


def runner_of(app: Any) -> DeclRunner:
    """The DeclRunner of a DashCore-like object, else the module default."""
    r = getattr(app, "decl_runner", None)
    return r if isinstance(r, DeclRunner) else _DEFAULT_RUNNER


# ---- matching ------------------------------------------------------------------------------
def match(globs: Sequence[str], keys: Iterable[str]) -> dict[str, list[str]]:
    ks = sorted(set(keys))
    return {g: [k for k in ks if fnmatchcase(k, g)] for g in globs}


def suggest(glob: str, keys: Iterable[str], n: int = 3) -> list[str]:
    """Close keys for a glob that matched nothing: difflib on the glob with
    its wildcards removed, then the glob's prefix family as a pattern."""
    ks = sorted(set(keys))
    probe = glob.replace("*", "").replace("?", "")
    close = difflib.get_close_matches(probe, ks, n=n, cutoff=0.5)
    if close:
        return close
    head = probe.split(".")[0]
    fam = sorted({k.rsplit(".", 1)[0] + ".*" for k in ks if k.startswith(head + ".")})
    return fam[:n]


def label_for(key: str, decl: Decl | None) -> LabelDecl | None:
    for g, lab in ((decl.labels if decl else {}) or {}).items():
        if fnmatchcase(key, g):
            return lab
    return None


def split_label(dim: str, value: Any, decl: Decl | None = None) -> str:
    """A reader's name for one value of a split dimension: the declaration's
    label for '<dim>=<value>' when GameHooks.dash labels has a glob
    containing '=' that matches it (labels={'family=big_*': 'big board'}),
    else '<value> · <dim>' ('big_v2 · family': the varying part first, as
    every facet title). Never the raw 'family=big_v2'. A metric key never contains '=', so such a glob cannot
    label a key."""
    text = f"{dim}={value}"
    for g, lab in ((decl.labels if decl else {}) or {}).items():
        if "=" in g and fnmatchcase(text, g) and getattr(lab, "label", ""):
            return lab.label
    return f"{value} · {dim}"


def split_namer(views: Mapping[str, Any], runs: Sequence[str]) -> Callable[[str, Any], str]:
    """(dim, value) -> split_label through the first of `runs` whose game
    declaration resolves (a view's .decl, else decl_for(meta.game)); a
    declaration that fails to load never breaks a chart."""
    d = None
    for r in runs:
        v = views.get(r)
        try:
            d = getattr(v, "decl", None) or decl_for(getattr(getattr(v, "meta", None), "game", None))
        except Exception:
            d = None
        if d is not None:
            break
    return lambda dim, value: split_label(dim, value, d)


def passive_match(move: str, globs: Sequence[str]) -> bool:
    """A 'phase/move' action-mix level against passive globs, which may name
    the move alone ('pass', 'stop') or with its phase ('build/stop')."""
    act = move.split("/", 1)[-1]
    return any(fnmatchcase(move, g) or fnmatchcase(act, g) for g in globs)


__all__ = ["Decl", "DeclCtx", "DeclCache", "DeclRunner", "DeclJob", "cache_of", "runner_of",
           "decl_for", "load_decl", "from_hooks", "set_decl", "clear", "resolve",
           "call_isolated", "fn_label", "timeout_text", "match", "suggest", "label_for",
           "passive_match", "split_label", "split_namer"]

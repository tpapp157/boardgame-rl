"""Checkpoint jobs.

A JOB loads one checkpoint, runs forwards on FIXED inputs and stores
per-checkpoint primitives only; every relation between checkpoints is
computed at read time. The protocol:

    name                        a short id ("probe", "value", "gallery")
    inputs(meta, store) -> InputsSpec
                                what the job reads besides the weights:
                                the set's content hash, the game source hash
                                (code.json), the viewer. Its .hash keys the
                                result together with the weights_hash
                                (dash.computed).
    run(ckpt, inputs, guard) -> (record, arrays)
                                ckpt = CkptRef (run, step, path,
                                weights_hash); guard = the analysis.cpu
                                Guard (device, threads; guard.local_inference())

    inputs_list(meta, store) -> [InputsSpec]   (optional)
                                a job with SEVERAL inputs (the gallery: one
                                per state set) lists them all; [] means
                                nothing to compute (job.empty_reason).

JOBS is a plain dict {name: job}, filled at the end of this module:
'probe' (dash.jobs_probe), 'value' (dash.jobs_value) and 'gallery'
(dash.jobs_gallery). Job modules import torch / bgrl.nn
lazily inside run(): this module is torch-free.

run_compute() is `bgrl-dash compute`: cpu_guard FIRST (CUDA hidden and
asserted unless gpu=True, threads capped), then BELOW_NORMAL priority, then
the package's job LOCK (<store>/jobs.lock with pid + process creation time
and command: one job process per game package; a lock whose process is
gone is stale and taken over; start_compute reserves it before spawning),
then every (checkpoint, job) whose result is missing (an existing result is
skipped: idempotent), with progress in derived/jobs_status/<run>.json.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from bgrl.core.errors import ConfigError, InfraError
from bgrl.core.io import atomic_write_json, ensure_dir, read_json
from bgrl.dash import computed

log = logging.getLogger(__name__)

LOCK_FILE = "jobs.lock"
STATUS_DIR = "jobs_status"
LOG_FILE = "jobs.log"


# ---- protocol ---------------------------------------------------------------------------
@dataclass(frozen=True)
class InputsSpec:
    """What a job reads besides the weights. Two results with equal
    weights_hash and equal InputsSpec.hash are the same result."""
    set_hash: str = ""              # content hash of the job's input set ("" = none)
    game_source_hash: str = ""      # code.json game.source_hash
    viewer: str | None = None       # seat the inputs are seen from (None = omniscient)
    extra: dict = field(default_factory=dict)   # any other option the result depends on

    @property
    def hash(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CkptRef:
    run: str
    step: int
    path: Path                      # archive/<step>/
    weights_hash: str
    cycle: int | None = None

    @property
    def id(self) -> str:
        return f"{self.run}/{self.step}"


class Job(Protocol):
    name: str

    def inputs(self, meta: Any, store: Any) -> InputsSpec: ...

    def run(self, ckpt: CkptRef, inputs: InputsSpec, guard: Any
            ) -> tuple[Mapping[str, Any], Mapping[str, Any] | None]: ...


JOBS: dict[str, Job] = {}      # filled by _register() at the end of this module


def game_source_hash(run_path: str | os.PathLike) -> str:
    """code.json game.source_hash of a run ('' when the run has none)."""
    try:
        d = read_json(Path(run_path) / "code.json")
    except (OSError, ValueError):
        return ""
    g = d.get("game") if isinstance(d, Mapping) else None
    return str(g.get("source_hash") or "") if isinstance(g, Mapping) else ""


def check_jobs(names: Sequence[str] | None) -> list[str]:
    """Validated job names (None / empty: every registered job)."""
    if not JOBS:
        raise ConfigError("no checkpoint job is available in this version")
    want = list(dict.fromkeys(names or JOBS))
    bad = [n for n in want if n not in JOBS]
    if bad:
        raise ConfigError(f"unknown job(s) {', '.join(bad)}; known: {', '.join(sorted(JOBS))}")
    return want


# ---- the lock -----------------------------------------------------------------------------
class LockHeld(InfraError):
    """Another job process holds the package's job lock."""


def _holder_alive(rec: Mapping[str, Any]) -> bool:
    """The process named by a lock / status record (pid AND creation time:
    a reused pid is not the holder) is alive. A handoff
    reservation (start_compute, below) expires after HANDOFF_S."""
    from bgrl.dash.fitworker import pid_alive
    if rec.get("token") and time.time() - float(rec.get("started") or 0) > HANDOFF_S:
        return False
    return pid_alive(rec.get("pid"), rec.get("ctime"))


def _proc_id() -> dict[str, Any]:
    from bgrl.dash.fitworker import proc_id
    return proc_id()


def lock_path(store: Any) -> Path:
    return Path(store.root) / LOCK_FILE


def _read_lock(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8") or "{}")
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def lock_state(store: Any) -> dict[str, Any] | None:
    """The lock's record when a LIVE process holds it, else None."""
    d = _read_lock(lock_path(store))
    return d if d and _holder_alive(d) else None


HANDOFF_S = 60.0            # a reservation not taken over by its child by then is stale
TOKEN_ENV = "BGRL_DASH_LOCK_TOKEN"


class JobLock:
    """One job process per game package: <store>/jobs.lock, created
    exclusively with {pid, ctime, started, cmd, run}. A lock whose holder is
    gone (or whose pid now names another process) is stale and is taken
    over. Never waits: LockHeld when held.

    HANDOFF: start_compute RESERVES the lock (reserve=True: the
    record carries a random token) before it spawns the job process, so a
    second click finds the lock held. The child, started with the token in
    $BGRL_DASH_LOCK_TOKEN, takes the reservation over."""

    def __init__(self, store: Any, cmd: str = "", *, run: str | None = None,
                 token: str | None = None):
        self.path = lock_path(store)
        self.cmd = cmd
        self.run = run
        self.token = token if token is not None else os.environ.get(TOKEN_ENV) or None
        self.held = False
        self.recovered: dict | None = None

    def _record(self, reserve: bool) -> dict:
        rec = {**_proc_id(), "started": time.time(), "cmd": self.cmd, "run": self.run}
        if reserve:
            rec["token"] = self.token
        return rec

    def acquire(self, *, reserve: bool = False) -> "JobLock":
        ensure_dir(self.path.parent)
        if reserve and not self.token:
            import secrets
            self.token = secrets.token_hex(8)
        for _ in range(3):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                cur = _read_lock(self.path)
                if not reserve and self.token and cur.get("token") == self.token:
                    # our parent's reservation: take it over in place
                    atomic_write_json(self.path, self._record(False), indent=None)
                    self.held = True
                    return self
                if cur and _holder_alive(cur):
                    raise LockHeld(f"another checkpoint job runs (pid {cur.get('pid')}: "
                                   f"{cur.get('cmd') or '?'}); try again when it ends",
                                   context={"lock": str(self.path), **cur}) from None
                if cur.get("pid") is None and time.time() - _mtime(self.path) < 5.0:
                    time.sleep(0.2)                  # being written by its creator
                    continue
                self.recovered = cur                 # stale: the process is gone
                try:
                    self.path.unlink()
                except OSError:
                    pass
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._record(reserve), f)
            self.held = True
            return self
        raise LockHeld(f"could not take the job lock {self.path}")

    def release(self) -> None:
        if not self.held:
            return
        cur = _read_lock(self.path)
        try:
            mine = cur.get("pid") == os.getpid() and (
                not cur.get("token") or cur.get("token") == self.token)
            if mine:
                self.path.unlink()
        except OSError:
            pass
        self.held = False

    def __enter__(self) -> "JobLock":
        return self.acquire()

    def __exit__(self, *exc: Any) -> None:
        self.release()


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


# ---- priority and progress ------------------------------------------------------------------
def lower_priority() -> bool:
    """This process to BELOW_NORMAL (Windows) / nice 10. True when changed."""
    try:
        if os.name == "nt":
            import ctypes
            k32 = ctypes.windll.kernel32
            return bool(k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000))
        os.nice(10)
        return True
    except (OSError, AttributeError):
        return False


def status_path(store: Any, run: str) -> Path:
    """derived/jobs_status/<run>.json: one progress file PER RUN, so a job on
    one run never hides another run's last result. The run
    id comes from the scope's discovered set, never from a request path."""
    return Path(store.derived) / STATUS_DIR / f"{run}.json"


def _status_of(p: Path) -> dict[str, Any] | None:
    try:
        st = read_json(p)
    except (OSError, ValueError):
        return None
    if not isinstance(st, dict):
        return None
    if st.get("state") == "running" and not _holder_alive(st):
        st = {**st, "state": "failed", "error": st.get("error") or
              "the job process ended without finishing (see derived/jobs.log)"}
    return st


def read_status(store: Any, run: str | None = None) -> dict[str, Any]:
    """A run's job status (the newest of all runs without `run`), with a
    'running' state whose process is gone read as 'failed' (the process died
    without writing its end). {'state': 'none'} when there is none."""
    if run is not None:
        return _status_of(status_path(store, run)) or {"state": "none"}
    try:
        files = list((Path(store.derived) / STATUS_DIR).glob("*.json"))
    except OSError:
        files = []
    sts = [s for s in (_status_of(p) for p in files) if s]
    return max(sts, key=lambda s: float(s.get("updated") or 0)) if sts else {"state": "none"}


class Progress:
    """derived/jobs_status/<run>.json + one stdout line per item."""

    def __init__(self, store: Any, run: str, jobs: Sequence[str], total: int,
                 out: Callable[[str], None] | None = print):
        self.path = status_path(store, run)
        self.out = out
        self.st: dict[str, Any] = {"state": "running", **_proc_id(), "run": run,
                                   "jobs": list(jobs), "total": total, "done": 0,
                                   "skipped": 0, "failed": 0, "current": None,
                                   "errors": [], "started": time.time()}
        self._write()

    def _write(self) -> None:
        self.st["updated"] = time.time()
        ensure_dir(self.path.parent)
        atomic_write_json(self.path, self.st, indent=None)

    def item(self, ckpt: CkptRef, job: str, outcome: str, seconds: float = 0.0,
             error: str | None = None) -> None:
        key = {"done": "done", "skipped": "skipped", "failed": "failed"}[outcome]
        self.st[key] += 1
        self.st["current"] = {"step": ckpt.step, "job": job}
        if error:
            self.st["errors"] = (self.st["errors"] + [f"{ckpt.id} {job}: {error}"])[-20:]
        self._write()
        if self.out:
            n = self.st["done"] + self.st["skipped"] + self.st["failed"]
            extra = f" in {seconds:.1f} s" if outcome == "done" else (
                f": {error}" if error else "")
            self.out(f"[{n}/{self.st['total']}] {ckpt.id} {job}: {outcome}{extra}")

    def end(self, state: str, error: str | None = None) -> None:
        self.st["state"] = state
        self.st["current"] = None
        if error:
            self.st["error"] = error
        self._write()


# ---- compute --------------------------------------------------------------------------------
def job_inputs(job: Any, meta: Any, store: Any) -> list[InputsSpec]:
    """Every InputsSpec a job runs on: job.inputs_list(meta, store) when the
    job has several inputs (the gallery: one per state set; an empty list
    means nothing to compute, job.empty_reason says why), else [inputs()]."""
    many = getattr(job, "inputs_list", None)
    if many is not None:
        return list(many(meta, store))
    return [job.inputs(meta, store)]


def stride_steps(index: Mapping[int, Any], stride: int) -> list[int]:
    """Every `stride`-th archived checkpoint, counted from the OLDEST (the
    archive's 1st, (1+stride)th, ...): a later stride run over a longer
    archive picks the same steps again plus the new ones, so results are
    reused."""
    if not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
        raise ConfigError(f"stride must be a positive integer, got {stride!r}")
    return sorted(index)[::stride]


def select_steps(index: Mapping[int, Any], steps: Sequence[int] | None,
                 stride: int | None = None) -> list[int]:
    if steps is not None and stride is not None:
        raise ConfigError("pass steps or stride, not both")
    if stride is not None:
        return stride_steps(index, stride)
    if steps is None:
        return sorted(index)
    bad = [s for s in steps if s not in index]
    if bad:
        raise ConfigError(f"no archived checkpoint at step(s) {', '.join(map(str, bad))}",
                          context={"present": sorted(index)[-10:]})
    return sorted(dict.fromkeys(steps))


def run_compute(store: Any, meta: Any, *, jobs: Sequence[str] | None = None,
                steps: Sequence[int] | None = None, force: bool = False,
                threads: int = 4, gpu: bool = False,
                out: Callable[[str], None] | None = print, guard: Any = None,
                stride: int | None = None) -> dict:
    """`bgrl-dash compute` for one run (module docstring). Returns the final
    status record. guard: an existing analysis Guard (tests); default
    cpu_guard(gpu=gpu, threads=threads) before anything else. stride: only
    every stride-th archived checkpoint (stride_steps; still skipping
    existing results unless force)."""
    if stride is not None:
        stride_steps({}, stride)                   # validate before the guard / lock
    if guard is None:
        from bgrl.analysis.cpu import cpu_guard
        guard = cpu_guard(gpu=gpu, threads=threads)
    names = check_jobs(jobs)
    lower_priority()
    cmd = f"compute {meta.run_id} --jobs {','.join(names)}" + (
        f" --stride {stride}" if stride else "")
    with JobLock(store, cmd, run=meta.run_id) as lock:
        if lock.recovered and out:
            out(f"took over a stale job lock (pid {lock.recovered.get('pid')} is gone)")
        index = computed.ckpt_index(meta.path)
        chosen = select_steps(index, steps, stride)
        specs = {n: job_inputs(JOBS[n], meta, store) for n in names}
        for n in names:
            if not specs[n] and out:
                why = getattr(JOBS[n], "empty_reason", "") or "no inputs"
                out(f"{n}: nothing to compute ({why})")
        todo = [(s, n, sp) for s in chosen for n in names for sp in specs[n]]
        prog = Progress(store, meta.run_id, names, len(todo), out)
        try:
            for step, name, spec in todo:
                c = index[step]
                ref = CkptRef(meta.run_id, step, Path(c["path"]), c["weights_hash"],
                              c.get("cycle"))
                ih = spec.hash
                if not force and computed.has_result(store, ref.weights_hash, name, ih):
                    prog.item(ref, name, "skipped")
                    continue
                t0 = time.time()
                try:
                    rec, arrays = JOBS[name].run(ref, spec, guard)
                except Exception as exc:              # one checkpoint; the rest go on
                    log.debug("job %s on %s failed:\n%s", name, ref.id, traceback.format_exc())
                    prog.item(ref, name, "failed", error=f"{type(exc).__name__}: {exc}")
                    continue
                computed.write_result(store, ref.weights_hash, name, ih,
                                      {**dict(rec), "run": ref.run, "step": ref.step,
                                       "cycle": ref.cycle, "inputs": asdict(spec),
                                       "device": getattr(guard, "device", "cpu"),
                                       "seconds": round(time.time() - t0, 3)}, arrays)
                prog.item(ref, name, "done", time.time() - t0)
        except BaseException as exc:
            prog.end("failed", f"{type(exc).__name__}: {exc}")
            raise
        prog.end("done" if not prog.st["failed"] else "done_with_errors")
        return dict(prog.st)


STRIDE_DEFAULT = 4          # "compute every 4th checkpoint" (Cycling, Gallery)


def compute_command(pkg: str, run: str, jobs: Sequence[str], runs_root: str | os.PathLike,
                    *, threads: int = 4, stride: int | None = None) -> list[str]:
    """The CLI line POST /api/compute spawns (missing results only; with
    stride, of every stride-th checkpoint)."""
    return [sys.executable, "-m", "bgrl.dash.cli", "compute", run, "--game", pkg,
            "--runs-root", str(runs_root), "--jobs", ",".join(jobs), "--missing",
            *(["--stride", str(int(stride))] if stride else []),
            "--threads", str(threads)]


def shell_command(pkg: str, run: str, jobs: Sequence[str], *, stride: int | None = None) -> str:
    """The same job as a line to paste into a shell (empty states, hints)."""
    return (f"bgrl-dash compute {run} --game {pkg} --jobs {','.join(jobs)} --missing"
            + (f" --stride {int(stride)}" if stride else ""))


def start_compute(store: Any, pkg: str, run: str, jobs: Sequence[str],
                  runs_root: str | os.PathLike, *, threads: int = 4,
                  spawn: Callable[..., int] | None = None,
                  stride: int | None = None) -> dict:
    """Spawn `bgrl-dash compute` detached (CPU, BELOW_NORMAL, threads capped).
    The lock is RESERVED before the spawn and handed to the child (JobLock
    HANDOFF), so a double click starts one process: the second call gets
    {'state': 'running'} when the holder computes the same run, LockHeld
    when another job holds the lock. stride: every stride-th checkpoint
    only (the same job, `--stride`)."""
    from bgrl.dash.fitworker import spawn_detached
    from bgrl.dash.store import STORE_ENV
    if stride is not None:
        stride_steps({}, stride)
    cmd = compute_command(pkg, run, jobs, runs_root, threads=threads, stride=stride)
    lock = JobLock(store, f"compute {run} --jobs {','.join(jobs)}" +
                   (f" --stride {stride}" if stride else ""), run=run)
    try:
        lock.acquire(reserve=True)
    except LockHeld as exc:
        cur = dict(exc.context or {})
        if cur.get("run") == run:
            return {"state": "running", "already": True, "pid": cur.get("pid"), "run": run,
                    "jobs": list(jobs), "message": "already running"}
        raise
    ensure_dir(Path(store.derived))
    # the child must write into THIS store, also when the server was given an
    # explicit store (not through $BGRL_DASH_STORE): <base>/<pkg> = store.root
    env = {STORE_ENV: str(Path(store.root).parent)} if getattr(store, "overridden", False) \
        else {}
    env[TOKEN_ENV] = lock.token
    try:
        pid = (spawn or spawn_detached)(cmd, Path(store.derived) / LOG_FILE, threads=threads,
                                        env_extra=env)
    except BaseException:
        lock.release()                               # nothing started: free the lock
        raise
    return {"state": "started", "pid": pid, "run": run, "jobs": list(jobs),
            **({"stride": int(stride)} if stride else {})}


def stride_missing(index: Mapping[int, Any], done: Sequence[int],
                   stride: int = STRIDE_DEFAULT) -> int:
    """How many of the stride-picked checkpoints have no result yet (the
    count on the "compute every 4th" button)."""
    have = set(done)
    return sum(1 for s in stride_steps(index, stride) if s not in have)


__all__ = ["InputsSpec", "CkptRef", "Job", "JOBS", "JobLock", "LockHeld", "lock_state",
           "game_source_hash", "check_jobs", "lower_priority", "read_status", "status_path",
           "Progress", "job_inputs", "select_steps", "stride_steps", "stride_missing",
           "run_compute", "compute_command", "shell_command", "start_compute",
           "TOKEN_ENV", "STATUS_DIR", "STRIDE_DEFAULT"]


# ---- the registry -------------------------------------------------------------------------
# Filled at the end of the module: a job module may import this one (InputsSpec,
# game_source_hash) lazily. Job modules are torch-free at import.
def _register() -> None:
    from bgrl.dash.jobs_gallery import GalleryJob
    from bgrl.dash.jobs_probe import ProbeJob
    from bgrl.dash.jobs_value import ValueJob
    JOBS.setdefault("probe", ProbeJob())
    JOBS.setdefault("value", ValueJob())
    JOBS.setdefault("gallery", GalleryJob())


_register()

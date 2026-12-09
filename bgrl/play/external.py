"""Subprocess protocol v1: external programs as framework agents.

WIRE. UTF-8 NDJSON, one object per line, '\\n' newline, flushed. The
framework sends hello / new_game / decide / observe / rewind / sync / end /
quit; the agent answers hello, then move | resign | error per decide (the
reference agent, bgrl/play/reference_agent.py, is the worked example).

PIECES
  ProgramConfig, load_registry   the server-side registry
                                 {name: {cmd, cwd?, env?, multi_game?}};
                                 never accepted over HTTP
  AgentProcess                   one subprocess: writer lock, a reader
                                 thread routing replies to futures, a
                                 stderr drainer (agent_logs/<name>.log), a
                                 deadline watchdog (deadline + grace ->
                                 AgentError 'timeout'), noise counting, and
                                 on Windows a Job Object (kill-on-close) so
                                 the agent's process tree dies with us
  ProgramPool                    one program: the shared process
                                 (multi_game) or one per game, restarts with
                                 backoff (1, 2, 4 s; at most 3 per hour)
  ExternalDispatcher             all programs of one game; new_game(),
                                 submit(ExternalRequest) -> Future
  ExternalGame                   one game on one process (game_id, req ids)
  ExternalAgent                  core Agent for eval / actors: act() YIELDS
                                 an ExternalRequest; drive_multiplexed()
                                 hands it to the dispatcher and keeps
                                 stepping the other games
  ProgramController              the session-side driver of an
                                 'external:<registered program>' slot: an
                                 Agent the Session drives like a bot (its CAS
                                 commit and on_failure policy apply)
External agents report no behaviour probability (sampled=False) and are
never a training path. They see viewer payloads only: the decide
observation is built for their seat, and ExternalAgent forwards opponents'
moves to wants_observe agents only for games without hidden information
(a redacted stub otherwise; in sessions the Session already redacts).
"""

from __future__ import annotations

import collections
import io
import itertools
import json
import logging
import math
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures import wait as futures_wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from bgrl import __version__ as FRAMEWORK_VERSION
from bgrl.core.agents import ActInfo, AgentBase, ExternalRequest, InferRequest
from bgrl.core.errors import AgentError, BgrlError, ConfigError, InfraError
from bgrl.core.io import ensure_dir, read_json
from bgrl.core.records import move_to_json
from bgrl.core.resolve import runs_root as resolve_runs_root
from bgrl.play.hooks import Hooks
from bgrl.play.textview import json_diff, render_board
from bgrl.play.types import LegalMoveView, PlayError

log = logging.getLogger(__name__)

PROTOCOL = 1
GRACE_S = 0.5
NOISE_LIMIT = 100
STARTUP_S = 10.0
DECIDE_S = 30.0
BACKOFF_S = (1.0, 2.0, 4.0)
MAX_RESTARTS = 3
RESTART_WINDOW_S = 3600.0
OFFERED_FORMS = ("json", "text", "text_delta")
ON_FAILURE = ("forfeit", "random_move", "abandon")
IS_WINDOWS = sys.platform == "win32"


# =============================================================================
# registry
# =============================================================================
@dataclass(frozen=True)
class ProgramConfig:
    """One registered program. cmd: argv list (no shell)."""
    name: str
    cmd: tuple[str, ...]
    cwd: str | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    multi_game: bool = True
    restart: bool = True

    @classmethod
    def from_json(cls, name: str, d: Any) -> ProgramConfig:
        if not isinstance(d, Mapping):
            raise ConfigError(f"program {name!r}: expected an object, got {type(d).__name__}")
        cmd = d.get("cmd")
        if not isinstance(cmd, (list, tuple)) or not cmd or \
                not all(isinstance(c, str) and c for c in cmd):
            raise ConfigError(f"program {name!r}: 'cmd' must be a non-empty list of strings")
        unknown = set(d) - {"cmd", "cwd", "env", "multi_game", "restart"}
        if unknown:
            raise ConfigError(f"program {name!r}: unknown keys {sorted(unknown)}")
        env = d.get("env") or {}
        if not isinstance(env, Mapping) or not all(isinstance(k, str) and isinstance(v, str)
                                                   for k, v in env.items()):
            raise ConfigError(f"program {name!r}: 'env' must map strings to strings")
        return cls(name=str(name), cmd=tuple(cmd), cwd=d.get("cwd"), env=dict(env),
                   multi_game=bool(d.get("multi_game", True)),
                   restart=bool(d.get("restart", True)))


def registry_from(obj: Mapping[str, Any]) -> dict[str, ProgramConfig]:
    """{name: ProgramConfig} from {name: ProgramConfig | dict}."""
    if not isinstance(obj, Mapping):
        raise ConfigError("program registry must be an object {name: {cmd, ...}}")
    out = {}
    for k, v in obj.items():
        out[str(k)] = v if isinstance(v, ProgramConfig) else ProgramConfig.from_json(str(k), v)
    return out


def load_registry(path: str | os.PathLike | None = None,
                  runs_root: str | os.PathLike | None = None) -> dict[str, ProgramConfig]:
    """The registry from `path`, else runs_root/agents.json if present,
    else {} (server side only)."""
    if path is None:
        p = resolve_runs_root(runs_root) / "agents.json"
        if not p.exists():
            return {}
        path = p
    return registry_from(read_json(path))


# =============================================================================
# Windows Job Object (ctypes; no pywin32 dependency)
# =============================================================================
class _JobObject:
    """A job with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: when its last handle
    closes (our process exits, however it dies) every process in it is
    killed, including grandchildren the agent spawned after assignment."""

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                        ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                                wintypes.LPVOID, wintypes.DWORD]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        self._k32, self._ct = k32, ctypes
        h = k32.CreateJobObjectW(None, None)
        if not h:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
        self.handle = h
        info = EXTENDED()
        info.BasicLimitInformation.LimitFlags = 0x2000     # KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(h, 9, ctypes.byref(info), ctypes.sizeof(info)):
            err = ctypes.get_last_error()
            self.close()
            raise OSError(err, "SetInformationJobObject failed")

    def assign(self, proc: subprocess.Popen) -> None:
        if not self._k32.AssignProcessToJobObject(self.handle, int(proc._handle)):  # type: ignore[attr-defined]
            raise OSError(self._ct.get_last_error(), "AssignProcessToJobObject failed")

    def terminate(self) -> None:
        if self.handle:
            self._k32.TerminateJobObject(self.handle, 1)

    def close(self) -> None:
        if self.handle:
            self._k32.CloseHandle(self.handle)
            self.handle = None


# =============================================================================
# one subprocess
# =============================================================================
@dataclass
class _Pending:
    future: Future
    deadline: float          # monotonic; math.inf for no deadline
    game_id: Any


def _dump(msg: Mapping[str, Any]) -> str:
    return json.dumps(msg, separators=(",", ":"), ensure_ascii=False)


class AgentProcess:
    """One running agent program."""

    def __init__(self, cfg: ProgramConfig, hello: Mapping[str, Any], *,
                 log_dir: str | os.PathLike | None = None, startup_s: float = STARTUP_S,
                 grace_s: float = GRACE_S, noise_limit: int = NOISE_LIMIT):
        self.cfg = cfg
        self.name = cfg.name
        self._hello = dict(hello)
        self.log_dir = None if log_dir is None else Path(log_dir)
        self.startup_s = float(startup_s)
        self.grace_s = float(grace_s)
        self.noise_limit = int(noise_limit)
        self.info: dict[str, Any] = {}
        self.hello_reply: dict[str, Any] = {}
        self.counts = collections.Counter()
        self._lock = threading.Condition()
        self._wlock = threading.Lock()
        self._pending: dict[tuple[Any, Any], _Pending] = {}
        self._noise: dict[Any, int] = {}
        self._failed_games: dict[Any, str] = {}
        self._active: set[Any] = set()
        self._alive = False
        self._stopping = False
        self.exit_reason: str | None = None
        self.proc: subprocess.Popen | None = None
        self._job: _JobObject | None = None
        self._threads: list[threading.Thread] = []

    # ---- lifecycle ----------------------------------------------------------
    @property
    def alive(self) -> bool:
        return self._alive

    @property
    def pid(self) -> int | None:
        return None if self.proc is None else self.proc.pid

    def start(self) -> AgentProcess:
        """Spawn, attach the job object, start the threads and complete the
        hello handshake within startup_s (AgentError otherwise)."""
        env = dict(os.environ)
        env.update(self.cfg.env or {})
        kw: dict[str, Any] = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, cwd=self.cfg.cwd, env=env, bufsize=0)
        if IS_WINDOWS:
            kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kw["start_new_session"] = True
        try:
            self.proc = subprocess.Popen(list(self.cfg.cmd), **kw)
        except OSError as exc:
            raise AgentError(f"agent {self.name}: cannot start {list(self.cfg.cmd)}: {exc}",
                             context={"agent": self.name, "failure": "startup"}) from exc
        if IS_WINDOWS:
            try:
                self._job = _JobObject()
                self._job.assign(self.proc)
            except OSError as exc:            # nested-job refusals on old systems
                log.warning("agent %s: no job object (%s); the tree may outlive us",
                            self.name, exc)
                if self._job is not None:
                    self._job.close()
                self._job = None
        # binary pipes wrapped by hand: Popen(text=True) would translate '\n'
        # to '\r\n' on Windows; the protocol fixes newline='\n'
        self._w = io.TextIOWrapper(self.proc.stdin, encoding="utf-8", newline="\n",
                                   write_through=True)
        self._r = io.TextIOWrapper(self.proc.stdout, encoding="utf-8", errors="replace",
                                   newline=None)
        self._alive = True
        for target, nm in ((self._read_loop, "reader"), (self._drain_stderr, "stderr"),
                           (self._watchdog, "deadlines")):
            t = threading.Thread(target=target, name=f"agent-{self.name}-{nm}", daemon=True)
            t.start()
            self._threads.append(t)
        fut = self._register(("__hello__", None), self.startup_s, None)
        self.send(self._hello)
        try:
            reply = fut.result(timeout=self.startup_s + self.grace_s + 1.0)
        except (AgentError, FutureTimeout) as exc:
            self.kill()
            raise AgentError(f"agent {self.name}: no hello within {self.startup_s:g} s "
                             f"({exc})", context={"agent": self.name,
                                                  "failure": "startup"}) from None
        if reply.get("protocol") != PROTOCOL:
            self.kill()
            raise AgentError(f"agent {self.name}: protocol {reply.get('protocol')!r}, "
                             f"framework speaks {PROTOCOL}",
                             context={"agent": self.name, "failure": "startup"})
        forms = reply.get("forms") or ["json"]
        self.hello_reply = dict(reply)
        self.info = {"name": str(reply.get("name", self.name)),
                     "version": str(reply.get("version", "")),
                     "forms": [str(f) for f in forms if isinstance(f, str)],
                     "multi_game": bool(reply.get("multi_game", True)),
                     "wants_observe": bool(reply.get("wants_observe", False))}
        log.info("agent %s started (pid %s): %s", self.name, self.pid, self.info)
        return self

    def close(self, timeout_s: float = 2.0) -> None:
        """quit, wait up to timeout_s, then kill the tree."""
        if self.proc is None:
            return
        self._stopping = True
        if self._alive:
            try:
                self.send({"type": "quit"})
            except AgentError:
                pass
            try:
                self.proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                pass
        self.kill()

    def kill(self) -> None:
        """Kill the process tree now (job object / process group)."""
        self._stopping = True
        p = self.proc
        if p is None:
            return
        if self._job is not None:
            self._job.terminate()
            self._job.close()
            self._job = None
        if p.poll() is None:
            if not IS_WINDOWS:
                import signal
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
            try:
                p.kill()
            except OSError:
                pass
        try:
            p.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            log.error("agent %s (pid %s) did not die", self.name, p.pid)
        for s in (getattr(self, "_w", None), p.stdin):
            try:
                if s is not None:
                    s.close()
            except (OSError, ValueError):
                pass
        self._mark_dead(f"killed (exit {p.returncode})")

    # ---- writing --------------------------------------------------------------
    def send(self, msg: Mapping[str, Any]) -> None:
        if not self._alive:
            raise AgentError(f"agent {self.name} is not running ({self.exit_reason})",
                             context={"agent": self.name, "failure": "crash"})
        line = _dump(msg) + "\n"
        try:
            with self._wlock:
                self._w.write(line)
                self._w.flush()
        except (OSError, ValueError) as exc:
            self._mark_dead(f"stdin closed: {exc}")
            raise AgentError(f"agent {self.name}: write failed ({exc})",
                             context={"agent": self.name, "failure": "crash"}) from None

    # ---- futures ----------------------------------------------------------------
    def _register(self, key: tuple[Any, Any], deadline_s: float | None, game_id: Any) -> Future:
        fut: Future = Future()
        dl = math.inf if deadline_s is None else time.monotonic() + float(deadline_s) + \
            self.grace_s
        with self._lock:
            if not self._alive:
                fut.set_exception(AgentError(f"agent {self.name} is not running "
                                             f"({self.exit_reason})",
                                             context={"agent": self.name, "failure": "crash"}))
                return fut
            why = self._failed_games.get(game_id)
            if why is not None:
                fut.set_exception(AgentError(f"agent {self.name}: game {game_id} failed: {why}",
                                             context={"agent": self.name, "failure": "noise"}))
                return fut
            self._pending[key] = _Pending(fut, dl, game_id)
            self._lock.notify_all()
        return fut

    def request(self, msg: Mapping[str, Any], deadline_s: float | None) -> Future:
        """Send a decide and return the Future of its reply dict (move /
        resign / error). Timeouts and crashes complete it with AgentError
        (context failure='timeout' | 'crash' | 'noise')."""
        key = (msg.get("game_id"), msg.get("req_id"))
        fut = self._register(key, deadline_s, msg.get("game_id"))
        if fut.done():
            return fut
        try:
            self.send(msg)
        except AgentError as exc:
            self._fail(key, exc)
        return fut

    def cancel(self, game_id: Any, req_id: Any) -> bool:
        """Forget a pending request: its reply, if it comes, is stale."""
        with self._lock:
            p = self._pending.pop((game_id, req_id), None)
        if p is not None and not p.future.done():
            p.future.cancel()
        return p is not None

    def _fail(self, key: tuple[Any, Any], exc: BaseException) -> None:
        with self._lock:
            p = self._pending.pop(key, None)
        if p is not None and not p.future.done():
            p.future.set_exception(exc)

    def game_started(self, game_id: Any) -> None:
        with self._lock:
            self._active.add(game_id)
            self._noise[game_id] = 0

    def game_ended(self, game_id: Any) -> None:
        with self._lock:
            self._active.discard(game_id)
            self._noise.pop(game_id, None)
            self._failed_games.pop(game_id, None)

    # ---- threads -------------------------------------------------------------------
    def _read_loop(self) -> None:
        try:
            for raw in self._r:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                    if not isinstance(msg, dict):
                        raise ValueError("not an object")
                except ValueError:
                    self._on_noise(line)
                    continue
                self._route(msg)
        except (OSError, ValueError) as exc:
            log.debug("agent %s: reader stopped: %s", self.name, exc)
        rc = None
        if self.proc is not None:
            try:
                rc = self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                rc = None
        self._mark_dead(f"stdout closed (exit {rc})")

    def _route(self, msg: dict) -> None:
        t = msg.get("type")
        if t == "hello":
            key = ("__hello__", None)
        elif t in ("move", "resign", "error"):
            key = (msg.get("game_id"), msg.get("req_id"))
        else:
            self.counts["unknown"] += 1
            log.info("agent %s: ignoring message of type %r", self.name, t)
            return
        with self._lock:
            p = self._pending.pop(key, None)
        if p is None:
            if t == "error":
                self.counts["errors"] += 1
                log.warning("agent %s reported: %s", self.name, msg.get("message"))
            else:
                self.counts["stale"] += 1
                log.info("agent %s: dropped a stale / unknown reply %s", self.name,
                         {k: msg.get(k) for k in ("type", "game_id", "req_id")})
            return
        if not p.future.done():
            p.future.set_result(msg)

    def _on_noise(self, line: str) -> None:
        self.counts["noise"] += 1
        log.info("agent %s stdout noise: %.200s", self.name, line)
        over: list[Any] = []
        with self._lock:
            for g in self._active:
                self._noise[g] = self._noise.get(g, 0) + 1
                if self._noise[g] > self.noise_limit and g not in self._failed_games:
                    self._failed_games[g] = f"more than {self.noise_limit} non-JSON lines"
                    over.append(g)
            failed = [(k, p) for k, p in self._pending.items() if p.game_id in over]
            for k, _ in failed:
                self._pending.pop(k, None)
        for g in over:
            log.warning("agent %s: game %s failed: too much stdout noise", self.name, g)
        for _, p in failed:
            if not p.future.done():
                p.future.set_exception(AgentError(
                    f"agent {self.name}: more than {self.noise_limit} non-JSON stdout lines",
                    context={"agent": self.name, "failure": "noise"}))

    def _drain_stderr(self) -> None:
        p = self.proc
        if p is None or p.stderr is None:
            return
        f = None
        try:
            if self.log_dir is not None:
                f = open(ensure_dir(self.log_dir) / f"{self.name}.log", "ab")   # noqa: SIM115
                f.write(f"--- start pid {p.pid} {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                        .encode())
            for chunk in iter(p.stderr.readline, b""):
                if f is not None:
                    f.write(chunk)
                    f.flush()
        except (OSError, ValueError) as exc:
            log.debug("agent %s: stderr drain stopped: %s", self.name, exc)
        finally:
            if f is not None:
                f.close()

    def _watchdog(self) -> None:
        while True:
            expired: list[_Pending] = []
            with self._lock:
                if not self._alive:
                    return
                now = time.monotonic()
                for k, p in list(self._pending.items()):
                    if p.deadline <= now:
                        expired.append(self._pending.pop(k))
                nxt = min((p.deadline for p in self._pending.values()), default=math.inf)
                if not expired:
                    self._lock.wait(None if nxt == math.inf else max(0.0, nxt - now))
            for p in expired:
                self.counts["timeouts"] += 1
                if not p.future.done():
                    p.future.set_exception(AgentError(
                        f"agent {self.name}: decision timed out", context={
                            "agent": self.name, "failure": "timeout", "game_id": p.game_id}))

    def _mark_dead(self, reason: str) -> None:
        with self._lock:
            if not self._alive and self.exit_reason is not None:
                return
            self._alive = False
            self.exit_reason = reason
            pend = list(self._pending.values())
            self._pending.clear()
            self._lock.notify_all()
        if not self._stopping:
            log.warning("agent %s (pid %s) died: %s", self.name, self.pid, reason)
        for p in pend:
            if not p.future.done():
                p.future.set_exception(AgentError(
                    f"agent {self.name} crashed: {reason}",
                    context={"agent": self.name, "failure": "crash"}))


# =============================================================================
# one program: shared / per-game processes, restart with backoff
# =============================================================================
class ProgramPool:
    """Processes of one program: multi_game=false -> one process per game;
    crash -> AgentError for the current game, then a restart with backoff
    1 s, 2 s, 4 s, at most 3 per hour."""

    def __init__(self, cfg: ProgramConfig, hello: Mapping[str, Any], *,
                 log_dir: Path | None, startup_s: float = STARTUP_S, grace_s: float = GRACE_S,
                 noise_limit: int = NOISE_LIMIT, backoff_s: Sequence[float] = BACKOFF_S,
                 max_restarts: int = MAX_RESTARTS, restart_window_s: float = RESTART_WINDOW_S,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.cfg = cfg
        self._hello = dict(hello)
        self._kw = dict(log_dir=log_dir, startup_s=startup_s, grace_s=grace_s,
                        noise_limit=noise_limit)
        self.backoff_s = tuple(float(x) for x in backoff_s) or (0.0,)
        self.max_restarts = int(max_restarts)
        self.restart_window_s = float(restart_window_s)
        self.clock, self.sleep = clock, sleep
        self._lock = threading.Lock()
        self._shared: AgentProcess | None = None
        self._ever_started = False
        self._restarts: list[float] = []
        self._procs: list[AgentProcess] = []
        self.multi_game = cfg.multi_game

    def _spawn(self) -> AgentProcess:
        p = AgentProcess(self.cfg, self._hello, **self._kw).start()
        self._procs = [q for q in self._procs if q.alive] + [p]
        if not p.info.get("multi_game", True):
            self.multi_game = False          # the agent's hello can only narrow it
        return p

    def _restart_gate(self) -> None:
        if not self.cfg.restart:
            raise AgentError(f"agent {self.cfg.name} died and restart is disabled",
                             context={"agent": self.cfg.name, "failure": "crash"})
        now = self.clock()
        self._restarts = [t for t in self._restarts if now - t < self.restart_window_s]
        if len(self._restarts) >= self.max_restarts:
            raise AgentError(f"agent {self.cfg.name}: restart budget exhausted "
                             f"({self.max_restarts} per {self.restart_window_s:g} s)",
                             context={"agent": self.cfg.name, "failure": "crash"})
        delay = self.backoff_s[min(len(self._restarts), len(self.backoff_s) - 1)]
        log.warning("agent %s: restarting in %g s", self.cfg.name, delay)
        self.sleep(delay)
        self._restarts.append(self.clock())

    def acquire(self) -> AgentProcess:
        with self._lock:
            if self.multi_game:
                if self._shared is not None and self._shared.alive:
                    return self._shared
                if self._ever_started:
                    self._restart_gate()
                self._ever_started = True
                self._shared = self._spawn()
                if self.multi_game:
                    return self._shared
                p, self._shared = self._shared, None   # hello said multi_game=false
                return p
            self._ever_started = True
            return self._spawn()

    def release(self, proc: AgentProcess) -> None:
        if proc is not self._shared:
            proc.close()

    @property
    def processes(self) -> list[AgentProcess]:
        return [p for p in self._procs if p.alive]

    def close(self) -> None:
        with self._lock:
            procs, self._procs, self._shared = list(self._procs), [], None
        for p in procs:
            p.close()


# =============================================================================
# observations and replies
# =============================================================================
def legal_dicts(views: Iterable[LegalMoveView]) -> list[dict[str, Any]]:
    return [{"id": v.id, "notation": v.notation, "label": v.label, "group": v.group,
             "move": v.move} for v in views]


def observation_forms(hooks: Hooks, state: Any, seat: int, forms: Iterable[str], *,
                      ply: int, views: Sequence[LegalMoveView],
                      text_delta: Callable[[], Any] | None = None) -> dict[str, Any]:
    """The decide 'obs' for `seat` (its information set only): 'json' =
    {ply, turn, phase, prompt, acting_seat, num_players, view}; 'text' =
    the board text + the compact legal list; 'text_delta' via the caller."""
    forms = set(forms)
    out: dict[str, Any] = {}
    view = hooks.view_json(state, seat)
    if "json" in forms or not forms:
        out["json"] = {"ply": int(ply), "turn": int(state.turn), "phase": str(state.phase),
                       "prompt": hooks.prompt(state, seat), "acting_seat": int(seat),
                       "num_players": int(state.num_players), "view": view}
    if "text" in forms:
        board = hooks.text_view(state, seat, None)
        body = board if board is not None else "\n".join(render_board(view))
        out["text"] = (f"ply {ply}  phase {state.phase}  you are P{seat}\n"
                       f"{hooks.prompt(state, seat)}\n{body}\nlegal:\n"
                       f"{hooks.compact_legal(state, seat, views)}\n")
    if "text_delta" in forms and text_delta is not None:
        out["text_delta"] = text_delta()
    return out


def resolve_reply(hooks: Hooks, state: Any, views: Sequence[LegalMoveView],
                  reply: Mapping[str, Any], *, agent: str = "?") -> Any:
    """The engine move a 'move' reply names (id, notation or move JSON, in
    that order of preference). resign -> ProgramResigned; error / anything
    else / an illegal ref -> AgentError (context failure='illegal' |
    'error')."""
    t = reply.get("type")
    if t == "resign":
        raise ProgramResigned(f"agent {agent} resigned", context={"agent": agent,
                                                                  "failure": "resign"})
    if t != "move":
        raise AgentError(f"agent {agent} answered {t!r}: {reply.get('message', '')}",
                         context={"agent": agent, "failure": "error"})
    if "id" in reply:
        ref = reply["id"]
        hit = [v for v in views if v.id == ref]
        if not hit:
            raise AgentError(f"agent {agent}: unknown move id {ref!r}",
                             context={"agent": agent, "failure": "illegal", "move": ref})
        v = hit[0]
    else:
        ref = reply.get("notation", reply.get("move"))
        if ref is None:
            raise AgentError(f"agent {agent}: move reply without id / notation / move",
                             context={"agent": agent, "failure": "illegal"})
        try:
            v = hooks.resolve_move_ref(state, views, ref)
        except PlayError as exc:
            raise AgentError(f"agent {agent}: {exc}", context={
                "agent": agent, "failure": "illegal"}) from None
    legal = list(state.legal_moves())
    return legal[int(v.id[1:])]


class ProgramResigned(AgentError):
    """The program resigned (scored as a loss; never replaced by a random
    move under on_failure='random_move')."""
    resigned = True


def failure_of(exc: BaseException) -> str:
    """'timeout' | 'crash' | 'noise' | 'illegal' | 'error' | 'resign' | ..."""
    ctx = getattr(exc, "context", None) or {}
    return str(ctx.get("failure", "error"))


# =============================================================================
# dispatcher and games
# =============================================================================
class ExternalDispatcher:
    """All registered programs of one game: per-program pools, game ids,
    and the outbound side of ExternalRequests (submit -> Future). One per
    server / tournament; close() kills every process."""

    def __init__(self, gm: Any, programs: Mapping[str, Any], *, game: str | None = None,
                 spec: Mapping[str, Any] | None = None,
                 log_dir: str | os.PathLike | None = None,
                 runs_root: str | os.PathLike | None = None,
                 startup_s: float = STARTUP_S, decide_s: float = DECIDE_S,
                 grace_s: float = GRACE_S, noise_limit: int = NOISE_LIMIT,
                 pool_kw: Mapping[str, Any] | None = None):
        self.gm = gm
        self.hooks = gm if isinstance(gm, Hooks) else Hooks(gm)
        self.registry = registry_from(programs)
        self.game = game or str(self.hooks.gm.name)
        self.decide_s = float(decide_s)
        self.grace_s = float(grace_s)
        if log_dir is None:
            log_dir = resolve_runs_root(runs_root) / "agent_logs"
        self.log_dir = Path(log_dir)
        hello: dict[str, Any] = {"type": "hello", "protocol": PROTOCOL, "game": self.game,
                                 "framework_version": FRAMEWORK_VERSION,
                                 "forms": list(OFFERED_FORMS)}
        try:
            rt = self.hooks.rules_text(dict(spec or {}))
        except Exception as exc:  # noqa: BLE001 -- a game hook; the handshake goes on
            log.warning("rules_text hook failed: %s", exc)
            rt = None
        if rt:
            hello["rules_text"] = rt
        self.hello = hello
        self._pool_kw = dict(log_dir=self.log_dir, startup_s=startup_s, grace_s=grace_s,
                             noise_limit=noise_limit, **dict(pool_kw or {}))
        self._pools: dict[str, ProgramPool] = {}
        self._games: dict[str, ExternalGame] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._closed = False

    def has(self, program: str) -> bool:
        return program in self.registry

    @property
    def names(self) -> list[str]:
        return sorted(self.registry)

    def pool(self, program: str) -> ProgramPool:
        with self._lock:
            if self._closed:
                raise InfraError("ExternalDispatcher is closed")
            if program not in self.registry:
                raise ConfigError(f"unknown program {program!r}; registered: {self.names}")
            p = self._pools.get(program)
            if p is None:
                p = self._pools[program] = ProgramPool(self.registry[program], self.hello,
                                                       **self._pool_kw)
            return p

    def new_game(self, program: str, seat: int, spec: Mapping[str, Any] | None = None, *,
                 start: bool = True) -> ExternalGame:
        """A game on the program (its process started / restarted as
        needed); sends new_game unless start=False."""
        pool = self.pool(program)
        proc = pool.acquire()
        gid = f"g{next(self._ids)}"
        g = ExternalGame(self, pool, proc, gid, int(seat), dict(spec or {}))
        with self._lock:
            self._games[gid] = g
        if start:
            g.start()
        return g

    def _forget(self, game_id: str) -> None:
        with self._lock:
            self._games.pop(game_id, None)

    def submit(self, req: ExternalRequest) -> Future:
        """Send the decide carried by an ExternalRequest (observation = the
        decide message, with game_id) and return the Future of the reply."""
        msg = req.observation
        gid = msg.get("game_id") if isinstance(msg, Mapping) else None
        with self._lock:
            g = self._games.get(gid)
        if g is None:
            fut: Future = Future()
            fut.set_exception(AgentError(f"no external game {gid!r} (ended or never "
                                         f"started)", context={"failure": "error"}))
            return fut
        return g.send_decide(msg)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            pools, self._pools = list(self._pools.values()), {}
            self._games.clear()
        for p in pools:
            p.close()

    def __enter__(self) -> ExternalDispatcher:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ---- drivers -------------------------------------------------------------
    def agent(self, program: str, **kw: Any) -> ExternalAgent:
        """A fresh ExternalAgent (one per concurrent game)."""
        return ExternalAgent(self, program, **kw)

    def controller(self, program: str, **kw: Any) -> ProgramController:
        """The session-side controller of an 'external:<program>' slot."""
        return ProgramController(self, program, **kw)


class ExternalGame:
    """One game on one agent process (game_id, req ids, the per-game
    protocol messages)."""

    def __init__(self, dispatcher: ExternalDispatcher, pool: ProgramPool, proc: AgentProcess,
                 game_id: str, seat: int, spec: dict[str, Any]):
        self.dispatcher = dispatcher
        self.pool = pool
        self.proc = proc
        self.game_id = game_id
        self.seat = seat
        self.spec = spec
        self._req = itertools.count(1)
        self.ended = False
        self.last_req_id: int | None = None
        self._events: list[dict[str, Any]] = []      # since the last decide (text_delta)
        self._last_private: Any = None

    @property
    def info(self) -> dict[str, Any]:
        return self.proc.info

    @property
    def forms(self) -> list[str]:
        wanted = self.proc.info.get("forms") or ["json"]
        return [f for f in wanted if f in OFFERED_FORMS] or ["json"]

    @property
    def wants_observe(self) -> bool:
        return bool(self.proc.info.get("wants_observe"))

    def _send(self, msg: dict[str, Any]) -> None:
        self.proc.send(msg)

    def start(self) -> None:
        self.proc.game_started(self.game_id)
        self._send({"type": "new_game", "game_id": self.game_id, "seat": self.seat,
                    "spec_summary": self.spec})

    def prepare(self, state: Any, seat: int, *, ply: int, version: int | None = None,
                deadline_s: float | None = None,
                text_delta: Callable[[], Any] | None = None
                ) -> tuple[dict[str, Any], tuple[LegalMoveView, ...]]:
        """(decide message, the legal views it lists) for `seat`."""
        hooks = self.dispatcher.hooks
        views, _ = hooks.legal_views(state, seat)
        if text_delta is None and "text_delta" in self.forms:
            text_delta = lambda: self._text_delta(state, seat, ply, views)  # noqa: E731
        rid = next(self._req)
        self.last_req_id = rid
        dl = self.dispatcher.decide_s if deadline_s is None else float(deadline_s)
        msg = {"type": "decide", "game_id": self.game_id, "req_id": rid, "ply": int(ply),
               "version": int(ply if version is None else version),
               "obs": observation_forms(hooks, state, seat, self.forms, ply=ply, views=views,
                                        text_delta=text_delta),
               "legal": legal_dicts(views), "deadline_ms": max(1, int(round(dl * 1000)))}
        return msg, views

    def note_event(self, ev: dict[str, Any]) -> None:
        """An (already viewer-filtered) observe event for text_delta."""
        self._events.append(ev)

    def _text_delta(self, state: Any, seat: int, ply: int,
                    views: Sequence[LegalMoveView]) -> dict[str, Any]:
        """text_delta for programs: the observe events since this game's
        last decide, the diff of view.private since then, compact legal."""
        hooks = self.dispatcher.hooks
        cur = hooks.view_json(state, seat).get("private")
        out = {"ply": int(ply), "prompt": hooks.prompt(state, seat),
               "events": list(self._events),
               "private_diff": json_diff(self._last_private or {}, cur or {}),
               "legal": hooks.compact_legal(state, seat, views)}
        self._events, self._last_private = [], cur
        return out

    def send_decide(self, msg: Mapping[str, Any]) -> Future:
        return self.proc.request(msg, int(msg.get("deadline_ms", 0)) / 1000.0)

    def decide(self, state: Any, seat: int, *, ply: int, version: int | None = None,
               deadline_s: float | None = None) -> tuple[Future, tuple[LegalMoveView, ...], int]:
        msg, views = self.prepare(state, seat, ply=ply, version=version, deadline_s=deadline_s)
        return self.send_decide(msg), views, msg["req_id"]

    def observe(self, events: list[Any]) -> None:
        self._send({"type": "observe", "game_id": self.game_id, "events": events})

    def rewind(self, to_ply: int) -> None:
        self._send({"type": "rewind", "game_id": self.game_id, "to_ply": int(to_ply)})

    def sync(self, history: list[dict[str, Any]]) -> None:
        self._events, self._last_private = [], None      # text_delta restarts in full
        self._send({"type": "sync", "game_id": self.game_id, "history": history})

    def end(self, result: Mapping[str, Any] | None) -> None:
        """'end' once; releases a per-game process. Send errors are logged
        (the game is over either way)."""
        if self.ended:
            return
        self.ended = True
        try:
            if self.proc.alive:
                self._send({"type": "end", "game_id": self.game_id, "result": dict(result or {})})
        except AgentError as exc:
            log.info("agent %s: end not delivered: %s", self.proc.name, exc)
        self.proc.game_ended(self.game_id)
        self.dispatcher._forget(self.game_id)
        self.pool.release(self.proc)


def _move_json(move: Any) -> Any:
    try:
        return move_to_json(move)
    except (TypeError, ValueError, BgrlError):
        return repr(move)


def _returns_json(returns: Any) -> dict[str, list[float]]:
    out = {}
    for k, v in dict(returns or {}).items():
        out[str(k)] = [float(x) for x in np.asarray(v, dtype=np.float64).reshape(-1)]
    return out


# =============================================================================
# ExternalAgent (eval / actors)
# =============================================================================
class ExternalAgent(AgentBase):
    """A registered program as a core Agent. act() yields
    [ExternalRequest(seat, decide message)] and does not block: the driver
    (drive_multiplexed) submits it to the dispatcher and keeps stepping
    other games. One instance per concurrent game. No behaviour probability
    (sampled=False; never a training row).

    on_failure: 'random_move' plays a uniform legal move (warning logged);
    'forfeit' / 'abandon' raise AgentError (context failure, on_failure,
    seat) -- the play loop then abandons the game and the caller scores it
    (a forfeit is a loss for this seat, reported separately)."""

    stateless = False

    def __init__(self, dispatcher: ExternalDispatcher, program: str, *,
                 on_failure: str = "forfeit", decide_s: float | None = None,
                 agent_id: str | None = None):
        if on_failure not in ON_FAILURE:
            raise ConfigError(f"on_failure {on_failure!r}; expected one of {ON_FAILURE}")
        if not dispatcher.has(program):
            raise ConfigError(f"unknown program {program!r}; registered: {dispatcher.names}")
        self.dispatcher = dispatcher
        self.program = program
        self.on_failure = on_failure
        self.decide_s = decide_s
        self.id = agent_id or f"external:{program}"
        self.game: ExternalGame | None = None
        self.failures = collections.Counter()
        self._ply = 0

    def on_game_start(self, spec: dict, seat: int) -> None:
        if self.game is not None and not self.game.ended:
            self.game.end({"reason": "abandoned"})
        self.game = self.dispatcher.new_game(self.program, seat, spec)
        self._ply = 0

    def observe(self, move: Any) -> None:
        g = self.game
        ply = self._ply
        self._ply += 1
        if g is None or g.ended:
            return
        hidden = bool(getattr(self.dispatcher.hooks.gm, "hidden_info", False))
        ev = {"ply": ply, "kind": "move"}
        if hidden:
            ev["redacted"] = True       # the play loop passes raw moves (viewer rule)
        else:
            ev["move"] = _move_json(move)
        g.note_event(ev)
        if not g.wants_observe:
            return
        try:
            g.observe([ev])
        except AgentError as exc:       # surfaces at the next decide
            log.info("observe not delivered: %s", exc)

    def act(self, state: Any, player: int, rng: np.random.Generator):
        if self.game is None or self.game.ended:
            self.on_game_start({}, player)
        msg, views = self.game.prepare(state, player, ply=self._ply, deadline_s=self.decide_s)
        replies = yield [ExternalRequest(player, msg)]
        reply = replies[0] if replies else None
        try:
            if isinstance(reply, BaseException):
                raise reply
            if not isinstance(reply, Mapping):
                raise AgentError(f"agent {self.id}: no reply", context={"failure": "error"})
            move = resolve_reply(self.dispatcher.hooks, state, views, reply, agent=self.id)
        except AgentError as exc:
            kind = failure_of(exc)
            self.failures[kind] += 1
            if self.on_failure == "random_move" and kind != "resign":
                log.warning("%s failed (%s); playing a random move", self.id, exc)
                legal = list(state.legal_moves())
                return legal[int(rng.integers(len(legal)))], ActInfo(sampled=False)
            raise AgentError(str(exc), context={"agent": self.id, "failure": kind,
                                                "on_failure": self.on_failure,
                                                "player": int(player)}) from exc
        return move, ActInfo(sampled=False)

    def on_game_end(self, record: Any) -> None:
        g = self.game
        if g is None:
            return
        m = (record or {}).get("meta", {}) if isinstance(record, Mapping) else {}
        result = {"returns": _returns_json((record or {}).get("returns")
                                           if isinstance(record, Mapping) else None),
                  "raw_outcome": (record or {}).get("raw_outcome")
                  if isinstance(record, Mapping) else None,
                  "reason": "abandoned" if m.get("abandoned") else
                  ("truncated" if m.get("truncated") else "terminal")}
        try:
            json.dumps(result)
        except (TypeError, ValueError):
            result["raw_outcome"] = None
        g.end(result)

    def close(self) -> None:
        if self.game is not None and not self.game.ended:
            self.game.end({"reason": "closed"})


def drive_multiplexed(mux: Any, forward: Callable[[str, list], list] | None,
                      dispatcher: ExternalDispatcher | None, *, poll_s: float = 0.05,
                      should_stop: Callable[[], bool] | None = None) -> list[dict]:
    """Drive a core.play.Multiplexer to completion where some agents are
    external.

    InferRequests are served in-process through forward; ExternalRequests
    go to the dispatcher and their games PARK until the reply future
    completes, while every other game keeps stepping. A failed future
    (timeout / crash) is delivered as the exception so the agent applies
    its on_failure policy."""
    from bgrl.core.play import _serve

    out: list[dict] = []
    inflight: dict[int, tuple[list, dict[int, Future]]] = {}
    while not mux.done:
        if should_stop is not None and should_stop():
            break
        ready: dict[int, list] = {}
        pend = mux.pending_by_slot()
        infer: list[tuple[int, list]] = []
        infer_idx: dict[int, list[int]] = {}
        for slot, reqs in pend:
            if slot in inflight:
                continue
            entry: list = [None] * len(reqs)
            futs: dict[int, Future] = {}
            mine = []
            for j, r in enumerate(reqs):
                if isinstance(r, ExternalRequest):
                    if dispatcher is None:
                        raise InfraError("an ExternalRequest needs an ExternalDispatcher")
                    futs[j] = dispatcher.submit(r)
                elif isinstance(r, InferRequest):
                    mine.append(j)
                else:
                    raise InfraError(f"unknown request type {type(r).__name__}")
            if mine:
                if forward is None:
                    raise InfraError("an InferRequest needs a forward function")
                infer.append((slot, [reqs[j] for j in mine]))
                infer_idx[slot] = mine
            inflight[slot] = (entry, futs)
        if infer:
            # one forward per model over every newly pending game
            for slot, reps in _serve(infer, forward).items():
                entry = inflight[slot][0]
                for j, rep in zip(infer_idx[slot], reps):
                    entry[j] = rep
        for slot, (entry, futs) in list(inflight.items()):
            if all(f.done() for f in futs.values()):
                for j, f in futs.items():
                    exc = f.exception() if not f.cancelled() else AgentError("cancelled")
                    entry[j] = exc if exc is not None else f.result()
                ready[slot] = entry
                del inflight[slot]
        if ready:
            mux.deliver(ready)
            out += mux.finished()
            continue
        waiting = [f for _, futs in inflight.values() for f in futs.values()]
        if waiting:
            futures_wait(waiting, timeout=poll_s, return_when=FIRST_COMPLETED)
        elif not pend:
            break                       # nothing pending and nothing in flight
    return out + mux.finished()


# =============================================================================
# ProgramController (sessions)
# =============================================================================
class ProgramController(AgentBase):
    """Drives an 'external:<registered program>' session slot. The Session
    treats it as an agent: its decisions use the CAS commit, playback and
    on_failure policy (timeout / crash -> AgentError -> forfeit |
    random_move | abandon). act() blocks the session's runner thread on the
    reply (deadline + grace enforced by the process watchdog). Undo /
    branch / load arrive as on_game_start + observe replay and are sent as
    one 'sync' before the next decide."""

    stateless = False

    def __init__(self, dispatcher: ExternalDispatcher, program: str, *,
                 decide_s: float | None = None):
        if not dispatcher.has(program):
            raise ConfigError(f"unknown program {program!r}")
        self.dispatcher = dispatcher
        self.program = program
        self.decide_s = decide_s
        self.id = f"external:{program}"
        self.game: ExternalGame | None = None
        self._history: list[dict[str, Any]] = []
        self._resync = False
        self._spec: dict[str, Any] = {}
        self._seat = 0

    def on_game_start(self, spec: dict, seat: int) -> None:
        self._spec, self._seat = dict(spec), int(seat)
        if self.game is not None and not self.game.ended:
            self._resync = True         # undo / branch / load: replay follows
        else:
            self.game = None            # started lazily at the first decide
            self._resync = False
        self._history = []

    def observe(self, move: Any) -> None:
        ply = len(self._history)
        ev: dict[str, Any] = {"ply": ply, "kind": "move"}
        if isinstance(move, Mapping) and move.get("redacted"):
            ev.update(redacted=True, label=str(move.get("label", "")))
        else:
            ev["move"] = _move_json(move)
        self._history.append(ev)
        g = self.game
        if g is not None and not g.ended and not self._resync:
            g.note_event(ev)
        if g is not None and not g.ended and not self._resync and g.wants_observe:
            try:
                g.observe([ev])
            except AgentError as exc:
                log.info("observe not delivered: %s", exc)

    def _ensure_game(self) -> ExternalGame:
        if self.game is None or self.game.ended:
            self.game = self.dispatcher.new_game(self.program, self._seat, self._spec)
            if self._history:
                self.game.sync(list(self._history))
            self._resync = False
        elif self._resync:
            self.game.sync(list(self._history))
            self._resync = False
        return self.game

    def act(self, state: Any, player: int, rng: np.random.Generator):
        g = self._ensure_game()
        dl = self.dispatcher.decide_s if self.decide_s is None else float(self.decide_s)
        fut, views, _ = g.decide(state, player, ply=len(self._history), deadline_s=dl)
        try:
            # the watchdog completes the future at deadline + grace; this
            # outer bound only guards against a stuck watchdog
            reply = fut.result(timeout=dl + g.proc.grace_s + 5.0)
        except FutureTimeout:
            g.proc.cancel(g.game_id, g.last_req_id)
            raise AgentError(f"{self.id}: decision timed out",
                             context={"agent": self.id, "failure": "timeout"}) from None
        move = resolve_reply(self.dispatcher.hooks, state, views, reply, agent=self.id)
        return move, ActInfo(sampled=False)
        yield  # pragma: no cover  (act is a generator)

    def game_over(self, result: Mapping[str, Any] | None) -> None:
        if self.game is not None and not self.game.ended:
            self.game.end(result)

    def close(self) -> None:
        self.game_over({"reason": "closed"})


__all__ = ["PROTOCOL", "GRACE_S", "NOISE_LIMIT", "OFFERED_FORMS", "ProgramConfig",
           "registry_from", "load_registry", "AgentProcess", "ProgramPool",
           "ExternalDispatcher", "ExternalGame", "ExternalAgent", "ProgramController",
           "ProgramResigned", "drive_multiplexed", "observation_forms", "legal_dicts",
           "resolve_reply", "failure_of"]

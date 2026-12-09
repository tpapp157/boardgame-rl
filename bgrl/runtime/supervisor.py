"""Supervisor: spawn the server and P actors, route work and events, apply
the error policy, run THE one shutdown sequence. Used by the
self-play and eval stages.

  sup = Supervisor(cfg, game_ref, server_spec, groups, run_dir)
  sup.start()                    # refusals BEFORE any spawn; server 'ready'
  sup.submit(tokens)             # least-loaded actor of the group
  for ev in sup.poll(0.25): ...  # Record | Crash | Perf | Idle | Bye
  report = sup.stop("done")      # kill, drain, join, classify

poll() RAISES InfraError when the server dies, or an actor dies before
kill (unless cfg.tolerate_actor_loss); the stage then calls stop() and
exits with exit_code(...). Crash dumps are written by the ACTORS through
core.gamelog into run_dir/crash_logs; the supervisor counts them.
Torch-free (the server's torch lives in its own process).

NO BLOCKING SENDS FROM THE HUB. Every message to an actor goes through
that connection's _Outbox thread, so the parent's loop always keeps
reading. On Windows a pipe send larger than the pipe buffer blocks until
the peer reads; a parent blocked in send(work) while the actor is blocked
in send(records) is a deadlock.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import logging
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from multiprocessing.connection import wait
from typing import Any, Iterator, Mapping, Sequence

from bgrl.core import wire_ipc as w
from bgrl.core.errors import ConfigError, InfraError, Killed, SchemaError
from bgrl.core.game import load_game
from bgrl.core.schema import schema_hash
from bgrl.runtime.actor import ActorConfig, actor_env, actor_process_main

log = logging.getLogger(__name__)

EXIT_OK, EXIT_CONFIG, EXIT_INFRA, EXIT_ABANDONED = 0, 2, 3, 4


@dataclass(frozen=True)
class SupervisorConfig:
    max_abandoned: int = 0
    tolerate_actor_loss: bool = False
    ready_timeout_s: float = 120.0
    drain_timeout_s: float = 10.0
    actor_join_s: float = 5.0
    server_join_s: float = 10.0


@dataclass(frozen=True)
class ActorGroup:
    """P actors sharing one ActorConfig. Groups are named by the dict key
    given to the Supervisor; submit(tokens, group) routes to one group
    ('default' + one 'slow:<bot>' group per routed bot)."""
    n: int = 1
    cfg: ActorConfig = field(default_factory=ActorConfig)


# ---- events -------------------------------------------------------------------
@dataclass
class Record:
    actor: int
    record: dict


@dataclass
class Crash:
    actor: int
    dump: dict


@dataclass
class Perf:
    actor: int | str
    data: dict


@dataclass
class Idle:
    actor: int


@dataclass
class Bye:
    actor: int | str
    reason: str


@dataclass
class ShutdownReport:
    reason: str
    exits: dict[str, int | None]
    terminated: list[str]
    failures: list[str]
    surplus: int
    abandoned: int
    crashes: int
    records: int

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def import_entry(entry: str) -> Any:
    mod, _, attr = entry.partition(":")
    if not mod or not attr:
        raise ConfigError(f"server entry must be 'module:fn', got {entry!r}")
    try:
        obj: Any = importlib.import_module(mod)
        for part in attr.split("."):
            obj = getattr(obj, part)
    except (ImportError, AttributeError) as exc:
        raise ConfigError(f"cannot import server entry {entry!r}: {exc}") from exc
    return obj


def server_process_main(entry: str, cfg: Any, conns: dict, ctrl_conn: Any, kill: Any) -> None:
    """Spawn target for the server: entry(cfg, conns, ctrl_conn, kill)."""
    try:
        import_entry(entry)(cfg, conns, ctrl_conn, kill)
    except Killed:
        pass
    except BaseException as exc:  # noqa: BLE001 -- report and exit non-zero
        try:
            ctrl_conn.send(w.bye("server", f"infra: {type(exc).__name__}: {exc}"))
        except Exception:  # noqa: BLE001
            pass
        sys.exit(EXIT_INFRA)


@contextlib.contextmanager
def _env(extra: Mapping[str, str]) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in extra}
    os.environ.update(extra)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def exit_code(report: ShutdownReport | None, error: BaseException | None = None,
              max_abandoned: int = 0) -> int:
    """Stage exit code: 2 Schema/Config, 3 Infra (or failed children),
    4 abandoned over the limit, else 0."""
    if isinstance(error, (SchemaError, ConfigError)):
        return EXIT_CONFIG
    if isinstance(error, InfraError) or (report is not None and report.failures):
        return EXIT_INFRA
    if report is not None and report.abandoned > max_abandoned:
        return EXIT_ABANDONED
    return EXIT_OK


class _Outbox:
    """One sender thread per actor connection: put() never blocks the
    caller; messages keep their order; the first send error is kept and
    the thread stops (the next put() raises it)."""

    _CLOSE = object()

    def __init__(self, conn: Any, kill: Any, name: str):
        self.conn, self.kill = conn, kill
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            msg = self.q.get()
            if msg is self._CLOSE:
                return
            try:
                w.safe_send(self.conn, msg, self.kill)
            except BaseException as exc:  # noqa: BLE001 -- surfaced by put()
                self.error = exc
                return

    def put(self, msg: Any) -> None:
        if self.error is not None:
            raise self.error
        self.q.put(msg)

    def close(self, timeout: float) -> None:
        self.q.put(self._CLOSE)
        self.thread.join(timeout)


class Supervisor:
    def __init__(self, cfg: SupervisorConfig, game_ref: str, server_spec: Mapping[str, Any],
                 groups: Mapping[str, ActorGroup], run_dir: Any = None, *,
                 expect_schema_hash: str | None = None):
        """server_spec: {'entry': 'module:fn', 'cfg': picklable}. run_dir: a
        RunDir (crash dumps go to run_dir.crash_dir) or None."""
        self.cfg = cfg
        self.game_ref = game_ref
        self.server_spec = dict(server_spec)
        self.groups = dict(groups)
        self.run_dir = run_dir
        self.expect_schema_hash = expect_schema_hash
        self.ctx = mp.get_context("spawn")
        self.kill = self.ctx.Event()
        self.server: Any = None
        self.ctrl: Any = None
        self.actors: dict[int, Any] = {}           # actor_id -> Process
        self.sup_conns: dict[int, Any] = {}        # actor_id -> Connection
        self.outboxes: dict[int, _Outbox] = {}     # actor_id -> sender thread
        self.group_of: dict[int, str] = {}
        self.outstanding: dict[int, int] = {}
        self.byes: dict[str, str] = {}
        self.server_info: dict = {}
        self.counts = {"records": 0, "crashes": 0, "surplus": 0}
        self.perf_last: dict[str, dict] = {}     # 'actor-<id>' | 'server' -> last 'perf'
        self.started = False
        self.stopped = False

    # ---- start ------------------------------------------------------------------
    def _validate(self) -> Any:
        if not self.groups or any(g.n < 1 for g in self.groups.values()):
            raise ConfigError("supervisor needs >= 1 actor group with n >= 1")
        if "entry" not in self.server_spec:
            raise ConfigError("server_spec needs 'entry' ('module:fn')")
        import_entry(self.server_spec["entry"])          # ConfigError before spawn
        gm = load_game(self.game_ref)
        if self.expect_schema_hash is not None:
            enc = gm.encoder
            got = schema_hash(enc.schema, enc.actions, getattr(enc, "encoder_version", ""))
            want = self.expect_schema_hash
            if not (got == want or (len(want) < len(got) and got.startswith(want))):
                raise SchemaError(f"game {self.game_ref} schema_hash {got[:16]} != run's "
                                  f"{want[:16]}", context={"game": got, "run": want})
        return gm

    def _actor_cfg(self, cfg: ActorConfig) -> ActorConfig:
        if cfg.crash_dir is None and self.run_dir is not None:
            return dataclasses.replace(cfg, crash_dir=str(self.run_dir.crash_dir))
        return cfg

    def start(self) -> None:
        """Validate (no child exists on refusal), spawn the server, wait for
        its 'ready', spawn the actors; the parent closes every child end
        (a dead peer is then seen as EOF)."""
        if self.started:
            raise InfraError("supervisor already started")
        self._validate()
        if self.run_dir is not None:
            os.makedirs(self.run_dir.crash_dir, exist_ok=True)
        self.started = True
        ids = []
        for name, g in self.groups.items():
            for _ in range(g.n):
                aid = len(ids)
                ids.append(aid)
                self.group_of[aid] = name
        srv_pairs = {aid: self.ctx.Pipe(duplex=True) for aid in ids}   # (actor end, server end)
        ctrl_parent, ctrl_child = self.ctx.Pipe(duplex=True)
        self.ctrl = ctrl_parent
        self.server = self.ctx.Process(
            target=server_process_main, name="bgrl-server", daemon=True,
            args=(self.server_spec["entry"], self.server_spec.get("cfg"),
                  {aid: p[1] for aid, p in srv_pairs.items()}, ctrl_child, self.kill))
        self.server.start()
        ctrl_child.close()
        for p in srv_pairs.values():
            p[1].close()
        try:
            self._wait_ready()
            for aid in ids:
                gname = self.group_of[aid]
                cfg = self._actor_cfg(self.groups[gname].cfg)
                if cfg.group != gname:
                    cfg = dataclasses.replace(cfg, group=gname)
                sup_parent, sup_child = self.ctx.Pipe(duplex=True)
                proc = self.ctx.Process(
                    target=actor_process_main, name=f"bgrl-actor-{aid}", daemon=True,
                    args=(aid, self.game_ref, srv_pairs[aid][0], sup_child, self.kill, cfg))
                with _env(actor_env()):
                    proc.start()
                sup_child.close()
                srv_pairs[aid][0].close()
                self.actors[aid] = proc
                self.sup_conns[aid] = sup_parent
                self.outboxes[aid] = _Outbox(sup_parent, self.kill, f"bgrl-send-{aid}")
                self.outstanding[aid] = 0
        except BaseException:
            for p in srv_pairs.values():
                with contextlib.suppress(OSError):
                    p[0].close()
            self.stop("start failed")
            raise

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.cfg.ready_timeout_s
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise InfraError("server did not send 'ready'",
                                 context={"timeout_s": self.cfg.ready_timeout_s})
            ready = wait([self.ctrl, self.server.sentinel], timeout=min(left, w.POLL_S))
            if self.ctrl in ready:
                try:
                    msg = self.ctrl.recv()
                except w.PEER_GONE:
                    msg = None
                if msg is not None and msg[0] == w.READY:
                    self.server_info = dict(msg[1])
                    return
                if msg is not None and msg[0] == w.BYE:
                    raise InfraError(f"server failed to start: {msg[2]}")
                if msg is None:
                    self.server.join(1.0)
                    raise InfraError("server died before 'ready'",
                                     context={"exitcode": self.server.exitcode})
            elif self.server.sentinel in ready:
                raise InfraError("server died before 'ready'",
                                 context={"exitcode": self.server.exitcode})

    # ---- work -------------------------------------------------------------------
    def submit(self, tokens: Sequence[dict], group: str = "default") -> None:
        """Give each token to the least-loaded live actor of `group`."""
        members = [a for a, g in self.group_of.items() if g == group and a in self.sup_conns]
        if not members:
            raise ConfigError(f"no live actors in group {group!r}")
        batches: dict[int, list] = {a: [] for a in members}
        for tok in tokens:
            a = min(members, key=lambda m: (self.outstanding[m] + len(batches[m]), m))
            batches[a].append(tok)
        for a, toks in batches.items():
            if toks:
                self.outboxes[a].put(w.work(toks))
                self.outstanding[a] += len(toks)

    def stop_intake(self) -> None:
        """('stop',) to every actor: finish in-flight games, then 'bye'."""
        for a in self.sup_conns:
            with contextlib.suppress(InfraError, Killed):
                self.outboxes[a].put(w.stop())

    @property
    def in_flight(self) -> int:
        return sum(self.outstanding.values())

    def group_in_flight(self, group: str) -> int:
        """Tokens outstanding on the actors of one group."""
        return sum(n for a, n in self.outstanding.items() if self.group_of.get(a) == group)

    def group_size(self, group: str) -> int:
        """Live actors of one group."""
        return sum(1 for a, g in self.group_of.items() if g == group and a in self.sup_conns)

    def perf_by_group(self) -> dict[str, list[dict]]:
        """{group: [last perf snapshot of each of its actors]} (per-bot timing)."""
        out: dict[str, list[dict]] = {}
        for aid, g in self.group_of.items():
            snap = self.perf_last.get(f"actor-{aid}")
            if isinstance(snap, dict):
                out.setdefault(g, []).append(snap)
        return out

    # ---- events -----------------------------------------------------------------
    def _event(self, aid: int, msg: Any) -> list:
        tag = w.validate(msg)
        if tag == w.REC:
            self.outstanding[aid] = max(0, self.outstanding[aid] - len(msg[1]))
            self.counts["records"] += len(msg[1])
            return [Record(aid, r) for r in msg[1]]
        if tag == w.CRASH:
            self.outstanding[aid] = max(0, self.outstanding[aid] - 1)
            self.counts["crashes"] += 1
            return [Crash(aid, msg[1])]
        if tag == w.PERF:
            self.perf_last[f"actor-{aid}"] = msg[1]
            return [Perf(aid, msg[1])]
        if tag == w.IDLE:
            return [Idle(aid)]
        if tag == w.BYE:
            self.byes[f"actor-{aid}"] = msg[2]
            return [Bye(aid, msg[2])]
        raise InfraError(f"unexpected {tag!r} from actor {aid}")

    def _ctrl_event(self, msg: Any) -> list:
        if msg[0] == w.PERF:
            self.perf_last["server"] = msg[1]
            return [Perf("server", msg[1])]
        if msg[0] == w.BYE:
            self.byes["server"] = msg[2]
            return [Bye("server", msg[2])]
        return []

    def poll(self, timeout: float) -> list:
        """Events from every actor and the server within `timeout` seconds.
        Messages are read before deaths are judged, so a child's last words
        are never lost. Server death, or an actor dying before kill (exit
        != 0, or 0 without 'bye'), -> InfraError."""
        if not self.started or self.stopped:
            raise InfraError("supervisor is not running")
        conn_of = {c: a for a, c in self.sup_conns.items()}
        handles: list = list(conn_of) + [self.server.sentinel]
        if self.ctrl is not None:
            handles.append(self.ctrl)
        handles += [p.sentinel for a, p in self.actors.items() if a in self.sup_conns]
        events: list = []
        ready = wait(handles, timeout=timeout)
        for h in ready:
            if h in conn_of:
                aid = conn_of[h]
                while True:
                    try:
                        if not h.poll(0):
                            break
                        events += self._event(aid, h.recv())
                    except w.PEER_GONE:
                        self._actor_gone(aid)
                        break
            elif h is self.ctrl:
                try:
                    while self.ctrl.poll(0):
                        events += self._ctrl_event(self.ctrl.recv())
                except w.PEER_GONE:
                    self.ctrl.close()
                    self.ctrl = None
        if not self.server.is_alive() and not self.kill.is_set():
            self.server.join(1.0)
            raise InfraError("server died", context={"exitcode": self.server.exitcode,
                                                     "bye": self.byes.get("server")})
        for aid, p in list(self.actors.items()):
            if aid in self.sup_conns and not p.is_alive():
                # drain what it sent before dying, then judge it
                c = self.sup_conns[aid]
                with contextlib.suppress(*w.PEER_GONE):
                    while c.poll(0):
                        events += self._event(aid, c.recv())
                self._actor_gone(aid)
        for aid, p in self.actors.items():
            if aid not in self.sup_conns and p.exitcode is not None and not self.kill.is_set():
                bye = self.byes.get(f"actor-{aid}")
                if (p.exitcode != 0 or bye is None) and not self.cfg.tolerate_actor_loss:
                    raise InfraError(f"actor {aid} died (exit {p.exitcode})",
                                     context={"actor": aid, "exitcode": p.exitcode,
                                              "bye": bye})
        return events

    def _actor_gone(self, aid: int) -> None:
        c = self.sup_conns.pop(aid, None)
        ob = self.outboxes.pop(aid, None)
        if ob is not None:
            ob.close(0.0)                     # a pending send fails once c is closed
        if c is not None:
            c.close()
        p = self.actors[aid]
        p.join(1.0)
        if p.exitcode not in (0, None) or f"actor-{aid}" not in self.byes:
            log.warning("actor %d gone (exit %s, bye %r)", aid, p.exitcode,
                        self.byes.get(f"actor-{aid}"))

    # ---- shutdown -----------------------------------------------------------------
    def stop(self, reason: str) -> ShutdownReport:
        """THE shutdown sequence: 1 kill; 2 drain sup_conns to EOF
        (records after kill count as surplus); 3 join actors, terminate
        stragglers; 4 join server, terminate; 5 classify exits; 6 report."""
        if self.stopped:
            raise InfraError("supervisor already stopped")
        self.stopped = True
        self.kill.set()
        conn_of = {c: a for a, c in self.sup_conns.items()}

        def late(c: Any, msg: Any) -> None:
            if isinstance(msg, tuple) and msg and msg[0] == w.REC:
                self.counts["surplus"] += len(msg[1])
            elif isinstance(msg, tuple) and msg and msg[0] == w.CRASH:
                self.counts["crashes"] += 1
            elif isinstance(msg, tuple) and msg and msg[0] == w.BYE:
                key = "server" if c is self.ctrl else f"actor-{conn_of.get(c)}"
                self.byes[key] = msg[2]
            elif isinstance(msg, tuple) and len(msg) > 1 and msg[0] == w.PERF:
                key = "server" if c is self.ctrl else f"actor-{conn_of.get(c)}"
                self.perf_last[key] = msg[1]      # the final counters, sent before 'bye'

        conns = list(self.sup_conns.values()) + ([self.ctrl] if self.ctrl is not None else [])
        w.drain(conns, self.cfg.drain_timeout_s, on_message=late)
        exits: dict[str, int | None] = {}
        terminated: list[str] = []
        for aid, p in self.actors.items():
            p.join(self.cfg.actor_join_s)
            if p.is_alive():
                p.terminate()
                p.join(5.0)
                terminated.append(p.name)
            exits[p.name] = p.exitcode
        if self.server is not None:
            self.server.join(self.cfg.server_join_s)
            if self.server.is_alive():
                self.server.terminate()
                self.server.join(5.0)
                terminated.append(self.server.name)
            exits[self.server.name] = self.server.exitcode
        for ob in self.outboxes.values():
            ob.close(0.0)
        for c in conns:
            with contextlib.suppress(OSError):
                c.close()
        for ob in self.outboxes.values():
            ob.thread.join(1.0)               # unblocked by the close (daemon anyway)
        self.outboxes.clear()
        self.sup_conns.clear()
        self.ctrl = None
        # a child that exited 0 is fine (Killed after kill is never a failure);
        # non-zero or terminated is a failure
        failures = sorted(n for n, code in exits.items() if code != 0 or n in terminated)
        rep = ShutdownReport(reason=reason, exits=exits, terminated=terminated,
                             failures=failures, surplus=self.counts["surplus"],
                             abandoned=self.counts["crashes"], crashes=self.crash_files(),
                             records=self.counts["records"])
        log.info("shutdown (%s): exits %s, surplus %d, abandoned %d", reason, exits,
                 rep.surplus, rep.abandoned)
        return rep

    def crash_files(self) -> int:
        if self.run_dir is None:
            return 0
        try:
            return sum(1 for n in os.listdir(self.run_dir.crash_dir) if n.endswith(".json"))
        except OSError:
            return 0

    def __enter__(self) -> Supervisor:
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.started and not self.stopped:
            self.stop("context exit")


__all__ = ["SupervisorConfig", "ActorGroup", "Supervisor", "ShutdownReport", "Record", "Crash",
           "Perf", "Idle", "Bye", "exit_code", "server_process_main",
           "import_entry", "EXIT_OK", "EXIT_CONFIG", "EXIT_INFRA",
           "EXIT_ABANDONED"]

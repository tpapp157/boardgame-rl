"""The inference server process loop: one duplex Pipe per actor, messages
via bgrl.core.wire_ipc.

serve(cfg, conns, ctrl_conn, kill_event, ...) multiplexes every actor
connection with multiprocessing.connection.wait. Requests are queued per
model; a model is READY when it holds >= max_batch requests or its oldest
request waited >= flush_ms, and the ready model with the OLDEST waiting
request is served first, at most max_batch per forward (Forwarder.run:
collate -> forward on a baked copy -> slice). Each actor 'req' gets exactly
ONE 'rep' covering every req_id, even across model ids; the reply's req_id
set is checked against the request before sending (always-on routing
assert, InfraError('routing')). Bad requests / unknown models get one
('err', batch_id, kind, message). On kill the server stops, closes its
connections and returns: the shutdown SEQUENCE is the supervisor's; a peer
blocked in send() then sees a broken pipe after kill, i.e. Killed.

ctrl_conn (supervisor <-> server), plain tuples:
  server -> sup   ('ready', {models, device, pid}) after the initial loads;
                  ('perf', stats) every stats_every_s and on ('stats',);
                  ('loaded', model_id) | ('unloaded', model_id) |
                  ('ctrl_err', kind, message)
  sup -> server   ('load', model_id, ckpt_dir, pinned) | ('unload', model_id)
                  | ('stats',) | ('stop',)
"""

from __future__ import annotations

import gc
import logging
import os
import sys
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from multiprocessing.connection import Connection, wait
from typing import Any

from bgrl.core import wire_ipc as w
from bgrl.core.agents import InferRequest
from bgrl.core.errors import BgrlError, ConfigError, InfraError, Killed, SchemaError
from bgrl.core.metrics import PERF
from bgrl.nn.gpu import CachePolicy, setup_process
from bgrl.nn.local import LocalInference
from bgrl.nn.server_config import ServerConfig

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# per-model queues and the flush rule (pure; tested with an injected clock)
# ----------------------------------------------------------------------------
class Batcher:
    """Per-model FIFO of (arrival_ns, item). ready(now) names the model to
    serve: among models with >= max_batch waiting or an oldest item older
    than flush_ns, the one whose oldest item arrived first."""

    def __init__(self, max_batch: int, flush_ns: int):
        self.max_batch = int(max_batch)
        self.flush_ns = int(flush_ns)
        self.q: dict[str, deque] = {}

    def add(self, model_id: str, item: Any, now_ns: int) -> None:
        self.q.setdefault(model_id, deque()).append((int(now_ns), item))

    def __len__(self) -> int:
        return sum(len(d) for d in self.q.values())

    def ready(self, now_ns: int) -> str | None:
        best, best_t = None, None
        for mid, d in self.q.items():
            if not d:
                continue
            t0 = d[0][0]
            if len(d) >= self.max_batch or now_ns - t0 >= self.flush_ns:
                if best_t is None or t0 < best_t:
                    best, best_t = mid, t0
        return best

    def next_deadline(self) -> int | None:
        heads = [d[0][0] for d in self.q.values() if d]
        return min(heads) + self.flush_ns if heads else None

    def take(self, model_id: str) -> list[tuple[int, Any]]:
        d = self.q.get(model_id)
        out = []
        while d and len(out) < self.max_batch:
            out.append(d.popleft())
        if d is not None and not d:
            del self.q[model_id]
        return out

    def drop(self, pred: Callable[[Any], bool]) -> int:
        """Remove queued items with pred(item) true (a dead actor's)."""
        n = 0
        for mid in list(self.q):
            keep = deque(x for x in self.q[mid] if not pred(x[1]))
            n += len(self.q[mid]) - len(keep)
            if keep:
                self.q[mid] = keep
            else:
                del self.q[mid]
        return n


def check_routing(batch_id: int, expected: Sequence[int], outs: Mapping[int, Any]) -> None:
    """The always-on server-side routing assert: the reply about to be sent
    covers exactly the request's req_ids (w.check_reply semantics)."""
    w.check_reply(w.rep(batch_id, list(outs.items())), batch_id, expected)


# ----------------------------------------------------------------------------
class _Pending:
    __slots__ = ("key", "conn", "batch_id", "expected", "outs")

    def __init__(self, key: int, conn: Connection, batch_id: int, expected: list[int]):
        self.key, self.conn, self.batch_id = key, conn, batch_id
        self.expected = expected
        self.outs: dict[int, dict] = {}


class InferenceServer:
    """The loop state; serve() is the process entry. Usable in a thread for
    tests (kill_event may be a threading.Event)."""

    def __init__(self, cfg: ServerConfig, conns: Mapping[int, Connection],
                 ctrl_conn: Connection | None, kill_event: Any, *,
                 inference: LocalInference, clock: Callable[[], int] = time.monotonic_ns):
        self.cfg = cfg
        self.conns = dict(conns)
        self.ctrl = ctrl_conn
        self.kill = kill_event
        self.li = inference
        self.clock = clock
        self.batcher = Batcher(cfg.max_batch, int(cfg.flush_ms * 1e6))
        self.pending: dict[tuple[int, int], _Pending] = {}
        self.stats: dict[str, Any] = {"reqs": 0, "items": 0, "reps": 0, "errs": 0,
                                      "forwards": 0, "passes": 0, "fill": {},
                                      "dropped": 0, "actors_gone": 0}
        self._stop = False
        self._last_stats = time.monotonic()

    # ------------------------------------------------------------------
    def _send(self, conn: Connection, msg: Any) -> bool:
        try:
            w.safe_send(conn, msg, self.kill)
            return True
        except Killed:
            self._stop = True
            return False
        except InfraError as e:                      # actor gone before kill
            log.warning("server: send failed: %s", e)
            return False

    def _error(self, p: _Pending | None, conn: Connection, batch_id: int,
               exc: BaseException | str, kind: str | None = None) -> None:
        self.stats["errs"] += 1
        kind = kind or type(exc).__name__
        self._send(conn, w.err(batch_id, kind, str(exc)))
        if p is not None:
            self.pending.pop((p.key, p.batch_id), None)

    def _known(self, model_id: str) -> bool:
        return self.li.knows(model_id)

    def _on_req(self, key: int, conn: Connection, msg: Any) -> None:
        bid = msg[2] if isinstance(msg, tuple) and len(msg) > 2 else -1
        try:
            tag = w.validate(msg)
            if tag != w.REQ:
                raise SchemaError(f"server expects 'req' on an actor connection, got {tag!r}")
            _, actor_id, bid, items = msg
            ids = [int(r) for r, _, _ in items]
            if len(set(ids)) != len(ids):
                raise SchemaError("duplicate req_id in one 'req'")
            if (key, bid) in self.pending:
                raise SchemaError(f"batch_id {bid} already outstanding")
            unknown = sorted({m for _, m, _ in items if not self._known(m)})
            if unknown:
                raise SchemaError(f"unknown model id(s) {unknown}")
        except SchemaError as e:
            self._error(None, conn, int(bid) if isinstance(bid, int) else -1, e)
            return
        self.stats["reqs"] += 1
        p = _Pending(key, conn, bid, ids)
        if not items:
            self._finish(p)
            return
        self.pending[(key, bid)] = p
        now = self.clock()
        for req_id, model_id, packed in items:
            enc, legal, count = w.unpack_enc(packed)
            want = "policy+value" if legal else "value"
            self.batcher.add(model_id, (key, bid, int(req_id),
                                        InferRequest(model_id, enc, legal, want=want,
                                                     player_count=count)), now)
            self.stats["items"] += 1

    def _finish(self, p: _Pending) -> None:
        check_routing(p.batch_id, p.expected, p.outs)       # InfraError('routing')
        self.pending.pop((p.key, p.batch_id), None)
        if self._send(p.conn, w.rep(p.batch_id, list(p.outs.items()))):
            self.stats["reps"] += 1

    def _flush(self) -> None:
        while not self._stop:
            mid = self.batcher.ready(self.clock())
            if mid is None:
                return
            taken = [it for _, it in self.batcher.take(mid)
                     if (it[0], it[1]) in self.pending]
            if not taken:
                continue
            fill = self.stats["fill"]
            b = 1 << (len(taken) - 1).bit_length()
            fill[b] = fill.get(b, 0) + 1
            try:
                replies = self.li.forward(mid, [it[3] for it in taken])
            except BgrlError as e:
                for key, bid in {(it[0], it[1]) for it in taken}:
                    p = self.pending.get((key, bid))
                    if p is not None:
                        self._error(p, p.conn, bid, e)
                continue
            self.stats["forwards"] += 1
            for (key, bid, req_id, _), r in zip(taken, replies):
                p = self.pending.get((key, bid))
                if p is None:
                    continue
                p.outs[req_id] = w.make_out(r["priors"] or {}, r["values"], r.get("seat"))
                if len(p.outs) == len(p.expected):
                    self._finish(p)

    def _drop_actor(self, key: int) -> None:
        self.conns.pop(key, None)
        self.stats["actors_gone"] += 1
        self.stats["dropped"] += self.batcher.drop(lambda it: it[0] == key)
        for k in [k for k in self.pending if k[0] == key]:
            del self.pending[k]

    # ------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        s = dict(self.stats)
        s["fill"] = {str(k): v for k, v in sorted(self.stats["fill"].items())}
        s.update(loaded=self.li.loaded, queued=len(self.batcher),
                 pending=len(self.pending), timers=PERF.snapshot(), pid=os.getpid())
        return s

    def _on_ctrl(self, msg: Any) -> None:
        tag = msg[0] if isinstance(msg, tuple) and msg else None
        try:
            if tag == "load":
                _, mid, src, pinned = msg
                self.li.add_model(mid, src, pinned=bool(pinned))
                self._send(self.ctrl, ("loaded", mid))
            elif tag == "unload":
                self.li.remove_model(msg[1])
                self._send(self.ctrl, ("unloaded", msg[1]))
            elif tag == "stats":
                self._send(self.ctrl, w.perf(self.snapshot()))
            elif tag == "stop":
                self._stop = True
            else:
                raise SchemaError(f"unknown ctrl message {tag!r}")
        except BgrlError as e:
            self._send(self.ctrl, ("ctrl_err", type(e).__name__, str(e)))

    def run(self) -> dict[str, Any]:
        poll_s = w.POLL_S
        while not self._stop and not self.kill.is_set():
            self.stats["passes"] += 1
            dl = self.batcher.next_deadline()
            timeout = poll_s if dl is None else max(0.0, min(poll_s, (dl - self.clock()) / 1e9))
            watch = list(self.conns.values()) + ([self.ctrl] if self.ctrl is not None else [])
            if not watch:
                return self.snapshot()
            by_conn = {id(c): k for k, c in self.conns.items()}
            for c in wait(watch, timeout=timeout):
                if self.kill.is_set():
                    break
                try:
                    msg = c.recv()
                except w.PEER_GONE:
                    if c is self.ctrl:
                        self._stop = True               # supervisor gone
                        self.ctrl = None
                    else:
                        self._drop_actor(by_conn[id(c)])
                    continue
                if c is self.ctrl:
                    self._on_ctrl(msg)
                else:
                    self._on_req(by_conn[id(c)], c, msg)
            if self.kill.is_set():
                break
            self._flush()
            if self.stats["passes"] % self.cfg.gc_every == 0:
                gc.collect()
            if (self.cfg.stats_every_s and self.ctrl is not None
                    and time.monotonic() - self._last_stats >= self.cfg.stats_every_s):
                self._last_stats = time.monotonic()
                self._send(self.ctrl, w.perf(self.snapshot()))
        return self.snapshot()

    def close(self) -> None:
        """On kill: drain actor connections until EOF or cfg.drain_s (the
        supervisor expects it), then close whatever is still open."""
        if self.kill.is_set() and self.conns:
            self.stats["drained"] = w.drain(list(self.conns.values()), self.cfg.drain_s)
        for c in self.conns.values():
            try:
                c.close()
            except OSError:
                pass
        self.conns.clear()


# ----------------------------------------------------------------------------
def serve(cfg: ServerConfig, conns: Mapping[int, Connection], ctrl_conn: Connection | None,
          kill_event: Any, *, game: Any = None,
          models: Mapping[str, Any] | None = None, pinned: Sequence[str] = (),
          resolver: Callable[[str], Any] | None = None, schema: Any = None,
          clock: Callable[[], int] = time.monotonic_ns, setup: bool = True,
          providers: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Process entry ((cfg, conns, ctrl_conn, kill_event) + keyword extras). game: a GameModule or
    'module:attr' (collate schema; checkpoint builds); models: {model_id:
    ckpt_dir | PolicyValue} loaded before ('ready', ...) is sent; pinned:
    ids never evicted (the learner); providers: {id prefix: provider |
    'module:attr'} serving non-torch models in-process (nn.local PROVIDERS).
    Returns the final stats."""
    if isinstance(game, str):
        from bgrl.core.game import load_game
        game = load_game(game)
    device = (setup_process(cfg.device, memory_fraction=cfg.memory_fraction,
                            threads=cfg.threads) if setup else cfg.device)
    li = LocalInference(device, max_models=cfg.max_resident_models,
                        cache_policy=CachePolicy(cfg.cache_policy), bake=cfg.bake,
                        gm=game, schema=schema, resolver=resolver, providers=providers)
    for mid, src in (models or {}).items():
        li.add_model(mid, src, pinned=mid in set(pinned))
    gc.collect()
    gc.freeze()                                  # loaded weights leave the gc's view
    srv = InferenceServer(cfg, conns, ctrl_conn, kill_event, inference=li, clock=clock)
    try:
        if ctrl_conn is not None:
            srv._send(ctrl_conn, w.ready({"models": li.loaded, "device": str(device),
                                          "pid": os.getpid()}))
        stats = srv.run()
        if ctrl_conn is not None and srv.ctrl is not None:
            # final counters: the supervisor keeps the last 'perf' (the
            # throughput report reads them; stats_every_s alone leaves them stale)
            srv._send(ctrl_conn, w.perf(srv.snapshot()))     # errors handled inside
        return stats
    finally:
        srv.close()
        gc.unfreeze()


def serve_entry(spec: Any, conns: Mapping[int, Connection], ctrl_conn: Connection,
                kill_event: Any) -> dict[str, Any]:
    """The 4-argument entry the runtime Supervisor spawns ('bgrl.nn.server:
    serve_entry', server_spec['cfg'] = spec): spec is a ServerConfig, or a
    dict {server: ServerConfig | dict, game: 'module:attr', models: {id:
    ckpt_dir}, pinned: [ids], providers: {prefix: provider | ref}}."""
    if isinstance(spec, ServerConfig):
        return serve(spec, conns, ctrl_conn, kill_event)
    if not isinstance(spec, Mapping):
        raise ConfigError(f"serve_entry: spec must be a ServerConfig or dict, got {spec!r}")
    scfg = spec.get("server") or ServerConfig()
    if isinstance(scfg, Mapping):
        from bgrl.core.config import from_dict
        scfg = from_dict(ServerConfig, dict(scfg))
    return serve(scfg, conns, ctrl_conn, kill_event, game=spec.get("game"),
                 models=spec.get("models"), pinned=spec.get("pinned", ()),
                 providers=spec.get("providers"))


def server_process_main(cfg: ServerConfig, conns: Mapping[int, Connection],
                        ctrl_conn: Connection, kill_event: Any,
                        spec: Mapping[str, Any] | None = None) -> None:
    """multiprocessing spawn target: spec = {game: 'module:attr', models:
    {id: ckpt_dir}, pinned: [ids], providers: {prefix: ...}}. Exit 0 on kill / stop, 2 config error,
    3 infra error."""
    spec = dict(spec or {})
    code = 0
    try:
        serve(cfg, conns, ctrl_conn, kill_event, game=spec.get("game"),
              models=spec.get("models"), pinned=spec.get("pinned", ()),
              providers=spec.get("providers"))
    except Killed:
        code = 0
    except (ConfigError, SchemaError) as e:
        log.error("server config error: %s", e)
        code = 2
    except BgrlError as e:
        log.error("server infra error: %s", e)
        code = 3
    sys.exit(code)


__all__ = ["serve", "serve_entry", "server_process_main", "InferenceServer", "Batcher", "check_routing",
           "ServerConfig"]

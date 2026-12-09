"""Actor <-> server <-> supervisor wire protocol and kill primitives.

Transport: one duplex multiprocessing Pipe per actor for the server
(srv_conn) and one for the supervisor (sup_conn); no Queues. A Connection
has no feeder thread, so send() is synchronous and a shutdown never has to
choose between flushing a queue and cancelling it. Two rules keep it clean:
  - after spawning, the parent closes its copies of the child ends, so a
    dead peer surfaces as EOFError / BrokenPipeError, never a silent hang;
  - the reader of a connection keeps reading until the peer's EOF during
    shutdown (drain), so a peer blocked in send() can always finish.
One shared Event `kill` asks every process to stop. A broken pipe AFTER kill
is an orderly stop (Killed, never a failure); before kill it is InfraError.

Messages are plain tuples of builtins + ndarrays:
  actor -> server     ('req', actor_id, batch_id, [(req_id, model_id, enc), ...])
  server -> actor     ('rep', batch_id, [(req_id, out), ...])
                      ('err', batch_id, kind, message)
      out = {'priors': {head: ndarray}, 'values': {stream: float},
             'seat': {stream: ndarray (max_seats,)} | None, 'aux': dict | None}
      'seat': per-seat values of seat_vector streams, relative seat
      order (slot 0 = the encoded seat); None for models without them.
  supervisor -> actor ('work', [WorkToken, ...]) | ('stop',)
  actor -> supervisor ('rec', [wire_record, ...]) | ('crash', dump)
                      | ('perf', {counter: value}) | ('idle', actor_id)
                      | ('bye', actor_id, exit_reason)
  server -> supervisor (ctrl_conn) ('ready', info) | ('perf', ...) | ('bye', ...)
Numpy + stdlib only.
"""

from __future__ import annotations

import time
from multiprocessing.connection import Connection, wait
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

import numpy as np

from bgrl.core.errors import BgrlError, InfraError, Killed, SchemaError

POLL_S = 0.25

REQ, REP, ERR = "req", "rep", "err"
WORK, STOP = "work", "stop"
REC, CRASH, PERF, IDLE, BYE = "rec", "crash", "perf", "idle", "bye"
READY = "ready"
TAGS = (REQ, REP, ERR, WORK, STOP, REC, CRASH, PERF, IDLE, BYE, READY)

TOKEN_KEYS = ("game_idx", "round", "family", "gen", "gen_params", "spec", "seating",
              "pair_id", "pair_pos", "seeds_key", "limits", "opening_plies", "temperature")
SEATING_KEYS = ("entry", "agents", "learner_seats", "log_seats", "roles")
OUT_KEYS = ("priors", "values", "seat", "aux")

# Exceptions a dead peer produces on a Connection (Windows adds OSError
# variants such as WinError 232 "pipe is being closed").
_PEER_GONE = (EOFError, BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError)


class KillFlag(Protocol):
    def is_set(self) -> bool: ...


# ---- constructors -----------------------------------------------------------

def req(actor_id: int, batch_id: int,
        items: Sequence[tuple[int, str, Mapping[str, np.ndarray]]]) -> tuple:
    return (REQ, int(actor_id), int(batch_id),
            [(int(r), str(m), dict(e)) for r, m, e in items])


LEGAL_PREFIX = "legal:"
PLAYER_COUNT_KEY = "meta:player_count"      # 'meta:' so no game tensor can clash


def pack_enc(enc: Mapping[str, np.ndarray], legal: Mapping[str, np.ndarray] | None,
             player_count: int | None = None) -> dict:
    """The 'enc' of a req item: the observation tensors plus 'legal:<head>'
    masks and, when given, the player count ('meta:player_count', 0-d int8).
    No legal keys = a value-only request (truncation bootstrap); the server
    may then return priors {}."""
    d = dict(enc)
    for h, m in (legal or {}).items():
        d[LEGAL_PREFIX + h] = np.asarray(m, dtype=bool)
    if player_count is not None:
        d[PLAYER_COUNT_KEY] = np.array(player_count, dtype=np.int8)
    return d


def unpack_enc(d: Mapping[str, np.ndarray]) -> tuple[dict, dict, int | None]:
    """Server side: (enc, legal, player_count) from a req item's packed enc."""
    enc, legal, count = {}, {}, None
    for k, v in d.items():
        if k.startswith(LEGAL_PREFIX):
            legal[k[len(LEGAL_PREFIX):]] = v
        elif k == PLAYER_COUNT_KEY:
            count = int(v)
        else:
            enc[k] = v
    return enc, legal, count


def make_out(priors: Mapping[str, np.ndarray], values: Mapping[str, float],
             seat: Mapping[str, np.ndarray] | None = None,
             aux: Mapping[str, Any] | None = None) -> dict:
    """One reply item: per-head priors sliced to the item, per-stream
    scalar values, optional per-seat values {stream: (max_seats,)} of
    seat_vector streams (relative order) and aux outputs."""
    return {"priors": dict(priors), "values": {k: float(v) for k, v in values.items()},
            "seat": None if seat is None else {k: np.asarray(v, np.float32)
                                               for k, v in seat.items()},
            "aux": None if aux is None else dict(aux)}


def rep(batch_id: int, items: Sequence[tuple[int, dict]]) -> tuple:
    return (REP, int(batch_id), [(int(r), o) for r, o in items])


def err(batch_id: int, kind: str, message: str) -> tuple:
    return (ERR, int(batch_id), str(kind), str(message))


def work(tokens: Sequence[dict]) -> tuple:
    return (WORK, list(tokens))


def stop() -> tuple:
    return (STOP,)


def rec(records: Sequence[Any]) -> tuple:
    return (REC, list(records))


def crash(dump: dict) -> tuple:
    return (CRASH, dict(dump))


def perf(counters: Mapping[str, Any]) -> tuple:
    return (PERF, dict(counters))


def idle(actor_id: int) -> tuple:
    return (IDLE, int(actor_id))


def bye(actor_id: int | str, exit_reason: str) -> tuple:
    return (BYE, actor_id, str(exit_reason))


def ready(info: Mapping[str, Any] | None = None) -> tuple:
    """Server -> supervisor handshake on ctrl_conn after models load."""
    return (READY, dict(info or {}))


def make_token(*, game_idx: int, round: int, seating: Mapping[str, Any],
               seeds_key: Sequence[int], family: str = "default", gen: str = "default",
               gen_params: Mapping[str, Any] | None = None, spec: dict | None = None,
               pair_id: int | None = None, pair_pos: int | None = None,
               limits: Mapping[str, Any] | None = None, opening_plies: int = 0,
               temperature: Mapping[str, Any] | None = None) -> dict:
    """A WorkToken: one game for an actor to play. spec None = the actor draws it via gen."""
    tok = {"game_idx": int(game_idx), "round": int(round), "family": family, "gen": gen,
           "gen_params": dict(gen_params or {}), "spec": spec, "seating": dict(seating),
           "pair_id": pair_id, "pair_pos": pair_pos,
           "seeds_key": [int(x) for x in seeds_key],
           "limits": dict(limits or {"turn_cap": None, "max_decisions": 0}),
           "opening_plies": int(opening_plies), "temperature": dict(temperature or {})}
    validate_token(tok)
    return tok


# ---- validators -------------------------------------------------------------

def _bad(msg: str, **ctx: Any) -> SchemaError:
    return SchemaError(f"wire: {msg}", context=ctx)


def _is_int(x: Any) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def validate_token(tok: Any) -> None:
    if not isinstance(tok, dict):
        raise _bad("WorkToken must be a dict", got=type(tok).__name__)
    missing = [k for k in TOKEN_KEYS if k not in tok]
    if missing:
        raise _bad(f"WorkToken lacks {missing}", missing=missing)
    for k in ("game_idx", "round", "opening_plies"):
        if not _is_int(tok[k]):
            raise _bad(f"WorkToken.{k} must be int", field=k)
    if tok["spec"] is not None and not isinstance(tok["spec"], dict):
        raise _bad("WorkToken.spec must be a dict or None", field="spec")
    s = tok["seating"]
    if not isinstance(s, dict) or any(k not in s for k in SEATING_KEYS):
        raise _bad(f"WorkToken.seating needs {list(SEATING_KEYS)}", field="seating")
    if not isinstance(tok["seeds_key"], (list, tuple)) or not all(
            _is_int(x) for x in tok["seeds_key"]):
        raise _bad("WorkToken.seeds_key must be a list of ints", field="seeds_key")


def validate_out(out: Any) -> None:
    if not isinstance(out, dict) or any(k not in out for k in OUT_KEYS):
        raise _bad(f"reply item needs keys {list(OUT_KEYS)}")
    if not isinstance(out["priors"], dict) or not all(
            isinstance(v, np.ndarray) for v in out["priors"].values()):
        raise _bad("out['priors'] must be {head: ndarray}")
    if not isinstance(out["values"], dict):
        raise _bad("out['values'] must be {stream: float}")


def validate(msg: Any, *, deep: bool = False) -> str:
    """Check a message's shape; returns its tag. Malformed -> SchemaError.
    deep=True also checks enc arrays, reply items and tokens."""
    if not isinstance(msg, tuple) or not msg or msg[0] not in TAGS:
        raise _bad("unknown message", got=repr(msg)[:80])
    tag, n = msg[0], len(msg)
    want = {REQ: 4, REP: 3, ERR: 4, WORK: 2, STOP: 1, REC: 2, CRASH: 2, PERF: 2,
            IDLE: 2, BYE: 3, READY: 2}[tag]
    if n != want:
        raise _bad(f"{tag!r} has {n} fields, expected {want}", tag=tag)
    if tag == REQ:
        if not (_is_int(msg[1]) and _is_int(msg[2]) and isinstance(msg[3], list)):
            raise _bad("'req' needs (actor_id:int, batch_id:int, list)", tag=tag)
        for it in msg[3]:
            if not (isinstance(it, tuple) and len(it) == 3 and _is_int(it[0])
                    and isinstance(it[1], str) and isinstance(it[2], dict)):
                raise _bad("'req' item must be (req_id, model_id, enc)", tag=tag)
            if deep and not all(isinstance(v, np.ndarray) for v in it[2].values()):
                raise _bad("'req' enc values must be ndarrays", tag=tag, req_id=int(it[0]))
    elif tag == REP:
        if not (_is_int(msg[1]) and isinstance(msg[2], list)):
            raise _bad("'rep' needs (batch_id:int, list)", tag=tag)
        for it in msg[2]:
            if not (isinstance(it, tuple) and len(it) == 2 and _is_int(it[0])):
                raise _bad("'rep' item must be (req_id, out)", tag=tag)
            if deep:
                validate_out(it[1])
    elif tag == ERR:
        if not (_is_int(msg[1]) and isinstance(msg[2], str) and isinstance(msg[3], str)):
            raise _bad("'err' needs (batch_id, kind, message)", tag=tag)
    elif tag == WORK:
        if not isinstance(msg[1], list):
            raise _bad("'work' needs a list of tokens", tag=tag)
        if deep:
            for t in msg[1]:
                validate_token(t)
    elif tag == REC and not isinstance(msg[1], list):
        raise _bad("'rec' needs a list of records", tag=tag)
    elif tag in (CRASH, PERF, READY) and not isinstance(msg[1], dict):
        raise _bad(f"{tag!r} needs a dict", tag=tag)
    elif tag == IDLE and not _is_int(msg[1]):
        raise _bad("'idle' needs actor_id:int", tag=tag)
    elif tag == BYE and not isinstance(msg[2], str):
        raise _bad("'bye' needs (actor_id, exit_reason:str)", tag=tag)
    return tag


# ---- kill-aware primitives --------------------------------------------------

def _gone(kill: KillFlag | None, what: str, exc: BaseException) -> BgrlError:
    if kill is not None and kill.is_set():
        return Killed(f"{what}: peer gone after kill")
    return InfraError(f"{what}: peer gone ({type(exc).__name__}: {exc})",
                      context={"what": what})


PEER_GONE = _PEER_GONE


def gone_error(kill: KillFlag | None, what: str, exc: BaseException) -> BgrlError:
    """The error for a dead peer: Killed after kill, else InfraError."""
    return _gone(kill, what, exc)


def safe_send(conn: Connection, msg: Any, kill: KillFlag | None = None) -> None:
    """send(); a broken pipe after kill -> Killed, before kill -> InfraError."""
    try:
        conn.send(msg)
    except _PEER_GONE as exc:
        raise _gone(kill, "send", exc) from exc


def recv(conn: Connection, kill: KillFlag | None = None, *, poll_s: float = POLL_S,
         timeout: float | None = None) -> Any:
    """Wait for one message, checking `kill` every poll_s. Kill set ->
    Killed; peer EOF -> Killed after kill, else InfraError; timeout (if
    given) -> InfraError('timeout')."""
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        if kill is not None and kill.is_set():
            raise Killed("kill set while waiting")
        try:
            if conn.poll(poll_s):
                return conn.recv()
        except _PEER_GONE as exc:
            raise _gone(kill, "recv", exc) from exc
        if deadline is not None and time.monotonic() >= deadline:
            raise InfraError("timeout", context={"what": "recv", "timeout_s": timeout})


def check_reply(msg: Any, batch_id: int, req_ids: Iterable[int]) -> dict[int, dict]:
    """The always-on routing assert: msg must be a
    'rep' for the outstanding batch_id carrying exactly the requested
    req_ids. 'err' -> InfraError(kind: message). Returns {req_id: out}."""
    if isinstance(msg, tuple) and msg and msg[0] == ERR and len(msg) == 4:
        raise InfraError(f"server error {msg[2]}: {msg[3]}",
                         context={"kind": msg[2], "batch_id": msg[1]})
    if not (isinstance(msg, tuple) and len(msg) == 3 and msg[0] == REP):
        raise InfraError("routing", context={"reason": "not a reply",
                                             "got": repr(msg)[:80]})
    if msg[1] != batch_id:
        raise InfraError("routing", context={"reason": "batch_id", "expected": int(batch_id),
                                             "got": msg[1]})
    out = {int(r): o for r, o in msg[2]}
    want = {int(r) for r in req_ids}
    if len(out) != len(msg[2]) or set(out) != want:
        raise InfraError("routing", context={
            "reason": "req_ids", "batch_id": int(batch_id),
            "missing": sorted(want - set(out)), "extra": sorted(set(out) - want),
            "duplicates": len(msg[2]) - len(out)})
    return out


def recv_reply(conn: Connection, batch_id: int, req_ids: Iterable[int],
               kill: KillFlag | None = None, poll_s: float = POLL_S) -> dict[int, dict]:
    """Actor side: wait for the reply to batch_id (kill-aware, see recv)
    and apply the routing assert. Returns {req_id: out}."""
    return check_reply(recv(conn, kill, poll_s=poll_s), batch_id, req_ids)


def drain(conns: Iterable[Connection], timeout: float,
          on_message: Callable[[Connection, Any], None] | None = None) -> dict[str, int]:
    """Shutdown: read and discard (or hand to on_message) until
    every connection reaches EOF or `timeout` seconds pass, so peers
    blocked in send() can finish and exit. Closes the connections that hit
    EOF. Returns {'messages': n, 'open': connections still open}."""
    live = list(conns)
    n = 0
    deadline = time.monotonic() + timeout
    while live:
        left = deadline - time.monotonic()
        if left <= 0:
            break
        for c in wait(live, timeout=min(left, POLL_S)):
            try:
                msg = c.recv()
            except _PEER_GONE:
                live.remove(c)
                c.close()
                continue
            n += 1
            if on_message is not None:
                on_message(c, msg)
    return {"messages": n, "open": len(live)}


__all__ = ["POLL_S", "TAGS", "REQ", "REP", "ERR", "WORK", "STOP", "REC", "CRASH", "PERF",
           "IDLE", "BYE", "READY", "TOKEN_KEYS", "SEATING_KEYS", "OUT_KEYS",
           "LEGAL_PREFIX", "PLAYER_COUNT_KEY", "pack_enc", "unpack_enc", "req", "make_out", "rep", "err", "work", "stop", "rec", "crash", "perf", "idle",
           "bye", "ready", "make_token", "validate", "validate_token", "validate_out",
           "PEER_GONE", "gone_error", "safe_send", "recv", "check_reply", "recv_reply", "drain"]

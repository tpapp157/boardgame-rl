"""The base GameLog and crash dumps.

ONE format, ONE writer. A GameLog is the replayable JSON form of one game
(spec + seed + moves, plus presentation fields the interactive layer
fills). A crash dump ("bgrl.crash/1") embeds a GameLog block, so
`bgrl-play --load crash.json` opens the failing position and
records.replay(spec, seed, moves) reproduces it. The ACTOR writes dumps
(it holds spec / seed / moves); the supervisor only counts them.

This module also holds the per-ply digests, record_to_gamelog,
verify_replay -> LoadReport and the JSON Schema (GAMELOG_SCHEMA);
play/gamelog.py owns the redacted viewer logs.

PLY DIGESTS: plies[i]['digest'] is the digest of the state AFTER ply i's
move. digest_kind 'default' = default_digest (engine-only, encoder
independent); 'state_digest' = the game's state.state_digest().

CHANCE_LOG: optional [{ply, seq, kind, data}] copied from chance events
(play.gamelog.chance_log_of). Forcing the recorded outcomes on a diverged
seeded replay is not implemented (it needs apply_chance); verify_replay only
reports that a chance_log is available.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import traceback as _tb
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from bgrl import framework_version as FRAMEWORK_VERSION
from bgrl.core.errors import AgentError, BgrlError, EngineError, SchemaError
from bgrl.core.game import CHANCE_PLAYER
from bgrl.core.io import atomic_write_json, ensure_dir, read_json
from bgrl.core.records import decode_moves, move_from_json, move_key, move_to_json

GAMELOG_FORMAT_VERSION = 1
CRASH_FORMAT = "bgrl.crash/1"
SEED_SCHEME = "SeedSequence-v1"
CRASH_KINDS = ("engine", "agent")
DIGEST_VERSION = 1
"""Version of default_digest's field set (GameLog digest_version)."""


# ---------------------------------------------------------------------------
# digests
# ---------------------------------------------------------------------------
def canonical_json(obj: Any) -> str:
    """Stable text form (sorted keys, no spaces) used for hashing and for
    comparing values after normalisation."""
    return _CANONICAL.encode(obj)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (tuple, set, frozenset)):
        return list(o)
    # deterministic but lossy; a move must be JSON-encodable, so a move that
    # reaches this line already breaks the game contract
    return f"<{type(o).__name__}>"


# one encoder: json.dumps with options builds a new one per call
_CANONICAL = json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                              allow_nan=False, default=_json_default)


def move_to_json_lossy(move: Any) -> Any:
    """move_to_json, or a type tag for non-encodable moves (digest only)."""
    try:
        return move_to_json(move)
    except TypeError:
        return f"<{type(move).__name__}>"


def default_digest(state: Any) -> dict[str, Any]:
    """The engine-only, encoder-independent digest:
    {legal_hash, current_player, phase, turn, terminal, returns}.
    legal_hash is the sha1 of the canonical JSON of legal_moves() ([] at a
    terminal, where engines need not answer)."""
    terminal = bool(state.is_terminal())
    legal = [] if terminal else [move_to_json_lossy(m) for m in state.legal_moves()]
    rets = state.returns() if terminal else None
    if rets is not None:
        rets = {str(k): [float(x) for x in np.asarray(v, dtype=np.float64).ravel()]
                for k, v in sorted(rets.items())}
    return {"legal_hash": hashlib.sha1(canonical_json(legal).encode("ascii")).hexdigest(),
            "current_player": int(state.current_player),
            "phase": str(state.phase),
            "turn": int(state.turn),
            "terminal": terminal,
            "returns": rets}


def digest_kind(state: Any) -> str:
    """'state_digest' when the state provides state_digest(), else
    'default' (GameLog digest_kind)."""
    return "state_digest" if callable(getattr(state, "state_digest", None)) else "default"


def digest(state: Any, kind: str | None = None) -> dict[str, Any]:
    """state.state_digest() (JSON-normalised) if `kind` is 'state_digest'
    (default: whenever the game provides it), else default_digest."""
    kind = digest_kind(state) if kind is None else kind
    if kind == "state_digest":
        fn = getattr(state, "state_digest", None)
        if not callable(fn):
            raise EngineError("digest_kind 'state_digest' but the state has no state_digest()")
        d = fn()
        if not isinstance(d, Mapping):
            raise EngineError(f"state_digest() must return a dict, got {type(d).__name__}")
        return json.loads(canonical_json(dict(d)))
    if kind != "default":
        raise SchemaError(f"unknown digest_kind {kind!r}")
    return default_digest(state)


def diff_digests(expected: Mapping[str, Any], got: Mapping[str, Any]
                 ) -> dict[str, tuple[Any, Any]]:
    """{field: (expected, got)} for every differing field (LoadReport)."""
    return {k: (expected.get(k), got.get(k))
            for k in sorted(set(expected) | set(got)) if expected.get(k) != got.get(k)}


def seed_fingerprint(seed: int | None) -> str | None:
    """sha256(str(seed))[:12]: shown instead of the seed in hidden-info
    games and viewer logs."""
    if seed is None:
        return None
    return hashlib.sha256(str(int(seed)).encode("ascii")).hexdigest()[:12]


def to_jsonable(obj: Any) -> Any:
    """Best-effort plain-JSON copy for debug payloads (crash_context):
    numpy -> Python, tuples / sets -> lists, non-finite floats -> None,
    non-str keys -> str, anything else -> repr."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj))
    return repr(obj)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def controller_kind_of(agent_id: str) -> str:
    return "bot" if str(agent_id).startswith("bot:") else "agent"


# ---------------------------------------------------------------------------
# GameLog
# ---------------------------------------------------------------------------
_OPTIONAL = ("chance_log", "error")


@dataclass
class GameLog:
    """One game as replayable JSON; the field names are the file format
    (GAMELOG_SCHEMA). `plies` entries are dicts {ply, seat, controller_kind,
    move (JSON), notation, label, digest?, events?, agent_info?,
    variations?}. `extra` round-trips unknown keys, so a log written with
    more fields survives a read and write."""

    game: str
    spec: dict
    seed: int
    plies: list[dict] = field(default_factory=list)
    format_version: int = GAMELOG_FORMAT_VERSION
    framework_version: str = FRAMEWORK_VERSION
    game_module_version: str | None = None
    encoder_version: str | None = None
    seed_scheme: str = SEED_SCHEME
    slots: list[dict] = field(default_factory=list)
    play_mode: str = "normal"
    spoiled_by: list = field(default_factory=list)
    created: str = field(default_factory=_now)
    digest_kind: str = "default"
    digest_version: int = 1
    result: dict | None = None
    chance_log: list | None = None
    error: dict | None = None
    extra: dict = field(default_factory=dict)

    # ---- construction ------------------------------------------------------
    @classmethod
    def from_moves(cls, *, game: str, spec: Mapping[str, Any], seed: int,
                   moves: str | Sequence[Any], seat_agents: Sequence[str] = (),
                   slots: Sequence[int] | None = None, **kw: Any) -> GameLog:
        """A GameLog from a [[seat, move], ...] list (the core record's
        `moves`). Seats map to slots via `slots` (identity by default)."""
        seat_agents = list(seat_agents)
        slot_of = list(slots) if slots is not None else list(range(len(seat_agents)))
        kinds = [controller_kind_of(a) for a in seat_agents]
        plies = [{"ply": i, "seat": s,
                  "controller_kind": kinds[s] if s < len(kinds) else "agent",
                  "move": move_to_json(m), "notation": None, "label": None}
                 for i, (s, m) in enumerate(decode_moves(moves))]
        slot_list = [{"slot": int(slot_of[i]) if i < len(slot_of) else i,
                      "controller": kinds[i], "agent_id": a, "settings": {}}
                     for i, a in enumerate(seat_agents)]
        return cls(game=game, spec=to_jsonable(dict(spec)), seed=int(seed), plies=plies,
                   slots=slot_list, **kw)

    def moves(self) -> list[tuple[int, Any]]:
        """[(seat, move)] with tuples restored, for records.replay."""
        return decode_moves([[p["seat"], p["move"]] for p in self.plies])

    # ---- JSON --------------------------------------------------------------
    def to_json(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
             if f.name != "extra"}
        for k in _OPTIONAL:
            if d[k] is None:
                del d[k]
        d.update(self.extra)
        return to_jsonable(d)

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> GameLog:
        if not isinstance(d, Mapping):
            raise SchemaError("a GameLog must be a JSON object")
        if d.get("format_version") != GAMELOG_FORMAT_VERSION:
            raise SchemaError(f"GameLog format_version {d.get('format_version')!r}, this "
                              f"build reads {GAMELOG_FORMAT_VERSION}")
        missing = [k for k in ("game", "spec", "seed", "plies") if k not in d]
        if missing:
            raise SchemaError(f"GameLog lacks {missing}")
        names = {f.name for f in dataclasses.fields(cls)} - {"extra"}
        kw = {k: v for k, v in d.items() if k in names}
        extra = {k: v for k, v in d.items() if k not in names}
        for i, p in enumerate(kw["plies"]):
            if not isinstance(p, Mapping) or "seat" not in p or "move" not in p:
                raise SchemaError(f"GameLog plies[{i}] lacks seat / move")
        return cls(**kw, extra=extra)

    def write(self, path: str | os.PathLike) -> Path:
        p = Path(path)
        atomic_write_json(p, self.to_json())
        return p


def read(path: str | os.PathLike) -> GameLog:
    """Read a GameLog file, or the GameLog block of a crash dump."""
    d = read_json(path)
    if isinstance(d, Mapping) and d.get("format") == CRASH_FORMAT:
        return from_crash_dump(d)
    return GameLog.from_json(d)


# ---------------------------------------------------------------------------
# JSON Schema (published via tools/make_play_schemas.py; validated on load
# by play.gamelog.load). Unknown top-level / ply keys are allowed (supersets).
# ---------------------------------------------------------------------------
_JSON_ANY: dict = {}
_PLY_SCHEMA = {
    "type": "object",
    "properties": {
        "ply": {"type": "integer"},
        "seat": {"type": "integer"},
        "controller_kind": {"type": ["string", "null"]},
        "move": _JSON_ANY,
        "notation": {"type": ["string", "null"]},
        "label": {"type": ["string", "null"]},
        "digest": {"type": ["object", "null"]},
        "events": {"type": "array", "items": {"type": "object"}},
        "agent_info": {"type": ["object", "null"]},
        "variations": {"type": "array", "items": {"type": "array"}},
    },
    "required": ["ply", "seat", "move"],
}
GAMELOG_SCHEMA: dict = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "GameLog",
    "type": "object",
    "properties": {
        "format_version": {"type": "integer", "enum": [GAMELOG_FORMAT_VERSION]},
        "framework_version": {"type": "string"},
        "game": {"type": "string"},
        "game_module_version": {"type": ["string", "null"]},
        "encoder_version": {"type": ["string", "null"]},
        "seed_scheme": {"type": "string"},
        "spec": {"type": "object"},
        "seed": {"type": "integer"},
        "slots": {"type": "array", "items": {"type": "object"}},
        "play_mode": {"type": "string", "enum": ["normal", "diagnostic"]},
        "spoiled_by": {"type": "array", "items": {"type": "string"}},
        "created": {"type": "string"},
        "digest_kind": {"type": "string", "enum": ["default", "state_digest"]},
        "digest_version": {"type": "integer"},
        "result": {"anyOf": [{"type": "null"}, {
            "type": "object",
            "properties": {"returns": {"type": "object"},
                           "raw_outcome": _JSON_ANY,
                           "truncated": {"type": "boolean"},
                           "reason": {"type": ["string", "null"]}}}]},
        "plies": {"type": "array", "items": _PLY_SCHEMA},
        "chance_log": {"type": "array", "items": {"type": "object"}},
        "error": {"type": "object",
                  "properties": {"kind": {"type": "string"},
                                 "message": {"type": "string"},
                                 "ply": {"type": "integer"}},
                  "required": ["kind", "message", "ply"]},
    },
    "required": ["format_version", "game", "spec", "seed", "plies"],
}


# ---------------------------------------------------------------------------
# GameRecord -> GameLog
# ---------------------------------------------------------------------------
def _hook(gm: Any, name: str) -> Any:
    fn = getattr(getattr(gm, "hooks", None), name, None)
    return fn if callable(fn) else None


def record_to_gamelog(record: Mapping[str, Any], gm: Any = None, *,
                      game: str | None = None, digests: bool = True,
                      labels: bool = True, game_cfg: Any = None) -> GameLog:
    """A GameLog from a core GameRecord (replays, analysis, bgrl-replay).

    Seats map to slots through meta['slots']; controller kinds come from
    meta['seat_agents']. result = {returns, raw_outcome, truncated, reason}
    (reason = meta.truncation_reason, 'terminal' when finished). An
    abandoned record keeps meta.error as GameLog.error at its last ply.
    Given `gm`, the game is replayed once to fill per-ply digests (after
    each move) and the FULL labels / notations (describe_move with viewer
    None; a full log is omniscient anyway)."""
    meta = dict(record.get("meta") or {})
    game = game or meta.get("game")
    if not game:
        raise SchemaError("record_to_gamelog: no game path (meta.game or game=)")
    moves = decode_moves(record["moves"])
    rets = record.get("returns") or {}
    raw = record.get("raw_outcome") or {}
    abandoned = bool(meta.get("abandoned"))
    result = None
    if not abandoned:
        result = {"returns": {k: to_jsonable(np.asarray(v, dtype=np.float64))
                              for k, v in rets.items()},
                  "raw_outcome": to_jsonable({k: np.asarray(v) for k, v in raw.items()}),
                  "truncated": bool(meta.get("truncated", False)),
                  "reason": meta.get("truncation_reason") or
                  ("terminal" if meta.get("finished", True) else None)}
    error = None
    if abandoned:
        e = dict(meta.get("error") or {})
        error = {"kind": str(e.get("kind", "engine")), "message": str(e.get("message", "")),
                 "ply": max(len(moves) - 1, 0)}
    log = GameLog.from_moves(game=game, spec=meta.get("spec", {}), seed=int(meta["seed"]),
                             moves=moves, seat_agents=meta.get("seat_agents", ()),
                             slots=meta.get("slots"), result=result, error=error,
                             encoder_version=meta.get("encoder_version"))
    if gm is not None and (digests or labels):
        _annotate(log, gm, game_cfg, digests=digests, labels=labels)
    return log


def _annotate(log: GameLog, gm: Any, game_cfg: Any, *, digests: bool, labels: bool) -> None:
    """Replay `log` once, filling ply digests and full labels in place. A
    failing replay (e.g. the crash ply of an abandoned record) stops the
    annotation there; verify_replay is the checker, not this."""
    describe, notation = _hook(gm, "describe_move"), _hook(gm, "notation")
    try:
        state = _new_state(gm, log.spec, log.seed, game_cfg)
    except Exception:  # noqa: BLE001
        return
    log.digest_kind = digest_kind(state)
    log.digest_version = DIGEST_VERSION
    for p in log.plies:
        move = move_from_json(p["move"])
        try:
            if labels and describe is not None and p["seat"] != CHANCE_PLAYER:
                p["label"] = str(describe(state, move, None, "long"))
                if notation is not None:
                    n = notation(state, move)
                    p["notation"] = None if n is None else str(n)
            _apply_logged(state, p["seat"], move)
            if digests:
                p["digest"] = digest(state, log.digest_kind)
        except Exception:  # noqa: BLE001
            return


def _new_state(gm: Any, spec: Mapping[str, Any], seed: int, game_cfg: Any) -> Any:
    if game_cfg is None:
        cls = getattr(gm, "config_cls", None)
        game_cfg = cls() if cls is not None else None
    return gm.new_state(dict(spec), int(seed), game_cfg)


def _apply_logged(state: Any, seat: int, move: Any) -> None:
    """Apply a logged ply: the engine's own legal move matched by move_key,
    or apply_chance for an explicit chance ply (seat CHANCE_PLAYER).
    _Mismatch for a wrong seat / illegal move; engine exceptions pass."""
    cp = int(state.current_player)
    if int(seat) != cp:
        raise _Mismatch("diverged", {"current_player": (int(seat), cp)},
                        f"recorded seat {seat}, engine says {cp}")
    if cp == CHANCE_PLAYER:
        state.apply_chance(move)
        return
    key = move_key(move)
    legal = [m for m in state.legal_moves() if move_key(m) == key]
    if not legal:
        raise _Mismatch("illegal_move", {"move": (move_to_json(move), None)},
                        f"recorded move {move_to_json(move)!r} is not legal")
    state.apply(legal[0])


class _Mismatch(Exception):
    def __init__(self, kind: str, fields: dict, message: str):
        super().__init__(message)
        self.kind, self.fields, self.message = kind, fields, message


# ---------------------------------------------------------------------------
# verify_replay
# ---------------------------------------------------------------------------
LOAD_ERRORS = ("diverged", "illegal_move", "engine_error", "error_not_reproduced",
               "no_error_recorded", "returns_mismatch", "setup_failed")


@dataclass
class LoadReport:
    """Result of verify_replay. ok: every checked ply matched (and, with
    expect_error, the recorded error was reproduced at its ply).
    ply: the first failing ply (index into plies) or None; error: one of
    LOAD_ERRORS or None; fields: {name: (expected, got)}; plies_checked:
    plies applied successfully; error_reproduced (expect_error mode);
    chance_log_available: a diverged log carries a chance_log.
    `state` is the replayed state where verification stopped (not JSON)."""

    ok: bool
    ply: int | None = None
    error: str | None = None
    fields: dict = field(default_factory=dict)
    message: str = ""
    plies_checked: int = 0
    error_reproduced: bool = False
    chance_log_available: bool = False
    warnings: list = field(default_factory=list)
    state: Any = field(default=None, repr=False, compare=False)

    def to_json(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
             if f.name != "state"}
        d["fields"] = {k: list(v) for k, v in self.fields.items()}
        return to_jsonable(d)


def _returns_equal(want: Mapping[str, Any], got: Mapping[str, Any] | None,
                   atol: float = 1e-6) -> dict[str, tuple[Any, Any]]:
    got = dict(got or {})
    out = {}
    for k in sorted(set(want) | set(got)):
        a = want.get(k)
        b = None if got.get(k) is None else \
            [float(x) for x in np.asarray(got[k], dtype=np.float64).ravel()]
        if a is None or b is None or len(a) != len(b) or \
                not np.allclose(np.asarray(a, dtype=np.float64), b, atol=atol):
            out[f"returns.{k}"] = (a, b)
    return out


def verify_replay(gm: Any, gamelog: GameLog, upto: int | None = None, *,
                  expect_error: bool = False, game_cfg: Any = None,
                  check_result: bool = True) -> LoadReport:
    """new_state(spec, seed) + apply the logged moves in order, checking
    each ply's digest (when recorded) and, at the end, result.returns.
    Stops at the first mismatch (error 'diverged' with ply and fields).
    upto: replay only the first `upto` plies.

    expect_error=True (crash-reproduction fixtures): ok only when applying
    ply gamelog.error['ply'] raises; the report's state is the state
    before that ply."""
    plies = list(gamelog.plies)
    n = len(plies) if upto is None else int(upto)
    if not 0 <= n <= len(plies):
        raise ValueError(f"upto={upto} out of [0, {len(plies)}]")
    rep = LoadReport(ok=True)
    kind = gamelog.digest_kind
    compare = True
    if kind == "default" and int(gamelog.digest_version) != DIGEST_VERSION:
        compare = False
        rep.warnings.append(f"digest_version {gamelog.digest_version} != {DIGEST_VERSION}: "
                            f"per-ply digests not compared")
    err_ply = None
    if expect_error:
        if not gamelog.error:
            return LoadReport(ok=False, error="no_error_recorded",
                              message="expect_error=True but the GameLog has no error")
        err_ply = int(gamelog.error["ply"])

    def fail(ply: int | None, err: str, fields: dict, msg: str, state: Any) -> LoadReport:
        rep.ok, rep.ply, rep.error, rep.fields, rep.message, rep.state = \
            False, ply, err, fields, msg, state
        rep.chance_log_available = bool(gamelog.chance_log) and err != "setup_failed"
        if rep.chance_log_available:
            rep.message += " (a chance_log is present; replaying it is not implemented)"
        return rep

    try:
        state = _new_state(gm, gamelog.spec, gamelog.seed, game_cfg)
    except Exception as exc:  # noqa: BLE001 - engine code is untrusted
        return fail(None, "setup_failed", {}, f"new_state raised {type(exc).__name__}: "
                    f"{exc}", None)
    if compare and kind == "state_digest" and digest_kind(state) != "state_digest":
        compare = False
        rep.warnings.append("log digest_kind 'state_digest' but the state has no "
                            "state_digest(): per-ply digests not compared")
    for i in range(n):
        p = plies[i]
        if state.is_terminal():
            return fail(i, "diverged", {"terminal": (False, True)},
                        f"ply {i}: the replayed game is already over", state)
        move = move_from_json(p["move"])
        before = state.clone() if (err_ply == i) else None
        try:
            _apply_logged(state, p["seat"], move)
        except _Mismatch as m:
            return fail(i, m.kind, m.fields, f"ply {i}: {m.message}", state)
        except Exception as exc:  # noqa: BLE001
            if err_ply == i:
                rep.error_reproduced = True
                rep.plies_checked = i
                rep.message = f"ply {i}: reproduced {type(exc).__name__}: {exc}"
                rep.state = before
                return rep
            return fail(i, "engine_error", {}, f"ply {i}: apply raised "
                        f"{type(exc).__name__}: {exc}", state)
        if compare and p.get("digest") is not None:
            try:
                got = digest(state, kind)
            except Exception as exc:  # noqa: BLE001
                return fail(i, "engine_error", {}, f"ply {i}: digest raised "
                            f"{type(exc).__name__}: {exc}", state)
            diff = diff_digests(p["digest"], got)
            if diff:
                return fail(i, "diverged", diff, f"ply {i}: digest differs in "
                            f"{sorted(diff)}", state)
        rep.plies_checked = i + 1
    rep.state = state
    if expect_error:
        if err_ply is not None and err_ply < n:
            return fail(err_ply, "error_not_reproduced", {},
                        f"ply {err_ply}: the recorded {gamelog.error.get('kind')} error "
                        f"did not happen", state)
        return fail(None, "error_not_reproduced", {},
                    f"the recorded error at ply {err_ply} lies beyond upto={n}", state)
    res = gamelog.result
    if check_result and upto is None and res and not gamelog.error:
        if not res.get("truncated") and not state.is_terminal():
            return fail(n, "diverged", {"terminal": (True, False)},
                        "the log's game ended, the replayed game did not", state)
        if state.is_terminal() and res.get("returns") is not None:
            diff = _returns_equal(res["returns"], state.returns())
            if diff:
                return fail(n, "returns_mismatch", diff, "final returns differ", state)
    return rep


# ---------------------------------------------------------------------------
# crash dumps
# ---------------------------------------------------------------------------
def from_crash_dump(dump: Mapping[str, Any]) -> GameLog:
    if dump.get("format") != CRASH_FORMAT:
        raise SchemaError(f"not a crash dump (format {dump.get('format')!r})")
    return GameLog.from_json(dump["gamelog"])


def read_crash_dump(path: str | os.PathLike) -> dict:
    d = read_json(path)
    if not isinstance(d, Mapping) or d.get("format") != CRASH_FORMAT:
        raise SchemaError(f"{path} is not a {CRASH_FORMAT} crash dump")
    return dict(d)


def crash_dump_name(context: int, game_idx: int, when: datetime | None = None) -> str:
    when = when or datetime.now()
    return f"crash_{int(context)}_{int(game_idx)}_{when:%Y%m%d_%H%M%S_%f}.json"


def _safe(fn: Any, *args: Any) -> Any:
    """Call a debug hook; a hook failure must never mask the original error."""
    try:
        return to_jsonable(fn(*args))
    except Exception as exc:  # noqa: BLE001
        return {"hook_error": f"{type(exc).__name__}: {exc}"}


def write_crash_dump(crash_dir: str | os.PathLike, *, game: str, spec: Mapping[str, Any],
                     seed: int, moves: str | Sequence[Any], error: BaseException,
                     gm: Any = None, state: Any = None, kind: str | None = None,
                     phase: str | None = None, player: int | None = None,
                     turn: int | None = None, decision_idx: int | None = None,
                     seat_agents: Sequence[str] = (), slots: Sequence[int] | None = None,
                     context: int = 0, game_idx: int = 0,
                     crash_context: Any = None) -> Path:
    """Write a replayable "bgrl.crash/1" dump; returns its path.

    `game` is the "module:attr" path; `moves` the [[seat, move], ...] list
    INCLUDING the failing move, whose index is `decision_idx` (default: the
    last move). Given `state`, phase / current_player / turn default to its
    values, gm.hooks.crash_context(state) fills crash_context (may be
    omniscient: a debug artifact) and state.state_digest() the digest.
    kind: 'agent' for AgentError, else 'engine'.
    """
    decoded = decode_moves(moves)
    if decision_idx is None:
        decision_idx = max(len(decoded) - 1, 0)
    if kind is None:
        kind = "agent" if isinstance(error, AgentError) else "engine"
    if kind not in CRASH_KINDS:
        raise SchemaError(f"crash kind must be one of {CRASH_KINDS}, got {kind!r}")
    if state is not None:
        phase = phase if phase is not None else getattr(state, "phase", None)
        player = player if player is not None else getattr(state, "current_player", None)
        turn = turn if turn is not None else getattr(state, "turn", None)
    hook = getattr(getattr(gm, "hooks", None), "crash_context", None)
    if crash_context is None and hook is not None and state is not None:
        crash_context = _safe(hook, state)
    digest_fn = getattr(state, "state_digest", None)
    state_digest = _safe(digest_fn) if callable(digest_fn) else None
    message = str(error)
    log = GameLog.from_moves(
        game=game, spec=spec, seed=seed, moves=decoded, seat_agents=seat_agents, slots=slots,
        encoder_version=getattr(getattr(gm, "encoder", None), "encoder_version", None),
        digest_kind="state_digest" if callable(digest_fn) else "default",
        error={"kind": kind, "message": message, "ply": int(decision_idx)})
    err = {"type": type(error).__name__, "message": message,
           "traceback": "".join(_tb.format_exception(type(error), error,
                                                     error.__traceback__))}
    if isinstance(error, BgrlError) and error.context:
        err["context"] = to_jsonable(error.context)
    dump = {
        "format": CRASH_FORMAT, "kind": kind, "gamelog": log.to_json(), "error": err,
        "phase": None if phase is None else str(phase),
        "current_player": None if player is None else int(player),
        "turn": None if turn is None else int(turn),
        "decision_idx": int(decision_idx), "context": int(context),
        "game_idx": int(game_idx), "seat_agents": list(seat_agents),
        "crash_context": to_jsonable(crash_context) if crash_context is not None else {},
        "state_digest": state_digest,
    }
    d = ensure_dir(crash_dir)
    path = d / crash_dump_name(context, game_idx)
    n = 1
    while path.exists():                       # same microsecond, same game
        path = d / crash_dump_name(context, game_idx).replace(".json", f"_{n}.json")
        n += 1
    atomic_write_json(path, dump)
    return path


__all__ = ["GAMELOG_FORMAT_VERSION", "CRASH_FORMAT", "SEED_SCHEME", "DIGEST_VERSION",
           "GAMELOG_SCHEMA", "GameLog", "read", "from_crash_dump", "read_crash_dump",
           "write_crash_dump", "crash_dump_name", "to_jsonable", "controller_kind_of",
           "canonical_json", "move_to_json_lossy", "default_digest", "digest",
           "digest_kind", "diff_digests", "seed_fingerprint", "record_to_gamelog",
           "LOAD_ERRORS", "LoadReport", "verify_replay"]

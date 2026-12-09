"""GameLog on the play side: schema-validated load, redacted viewer logs,
chance logs.

The format, the writer, record_to_gamelog and verify_replay live in
bgrl.core.gamelog (one format, one writer); they are re-exported here.

A FULL GameLog is omniscient (seed, every move, full labels): host only,
or anyone after the game ends (the Session enforces that). Seat
principals get viewer_log(): visible moves only, hidden ones as stubs, no
seed (a fingerprint instead), no digests / chance_log / other seats'
agent_info. A viewer log has format 'viewer' and is NOT loadable.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from bgrl.core import gamelog as core_gamelog
from bgrl.core.errors import SchemaError
from bgrl.core.game import CHANCE_PLAYER, GameModule
from bgrl.core.gamelog import (CRASH_FORMAT, GAMELOG_FORMAT_VERSION,  # noqa: F401 re-exports
                               GAMELOG_SCHEMA, LOAD_ERRORS, GameLog, LoadReport,
                               record_to_gamelog, seed_fingerprint, to_jsonable,
                               verify_replay)
from bgrl.core.io import read_json
from bgrl.core.records import move_from_json, move_key
from bgrl.play import jsonschema as _js
from bgrl.play.events import EventLog, EventRecord, move_view, trace_len, trace_since
from bgrl.play.hooks import Hooks
from bgrl.play.types import PlayError, Principal

VIEWER_FORMAT = "viewer"


# ---------------------------------------------------------------- loading

def validate_gamelog(d: Any) -> list[str]:
    """Schema errors of a GameLog JSON object ([] = valid)."""
    return _js.validate(d, GAMELOG_SCHEMA)


def load(src: GameLog | Mapping[str, Any] | str | os.PathLike) -> GameLog:
    """A GameLog from a GameLog, a JSON dict, a GameLog file or a crash
    dump, validated against the published schema. Viewer logs and invalid
    payloads -> PlayError('bad_request')."""
    if isinstance(src, GameLog):
        return src
    if isinstance(src, (str, os.PathLike)):
        try:
            d = read_json(src)
        except (OSError, ValueError) as e:
            raise PlayError("not_found" if isinstance(e, FileNotFoundError) else "bad_request",
                            f"cannot read GameLog {src}: {e}",
                            {"what": str(src)} if isinstance(e, FileNotFoundError) else {}
                            ) from None
    else:
        d = src
    if isinstance(d, Mapping) and d.get("format") == CRASH_FORMAT:
        d = d.get("gamelog")
    if isinstance(d, Mapping) and d.get("format") == VIEWER_FORMAT:
        raise PlayError("bad_request", "a viewer log is redacted and cannot be loaded",
                        {"field": "$.format"})
    errs = validate_gamelog(d)
    if errs:
        raise PlayError("bad_request", "invalid GameLog: " + "; ".join(errs[:3]),
                        {"field": errs[0].split(":", 1)[0]})
    try:
        return GameLog.from_json(d)
    except SchemaError as e:
        raise PlayError("bad_request", f"invalid GameLog: {e}", {}) from None


# -------------------------------------------------------------- chance log

def chance_log_of(records: Sequence[EventRecord]) -> list[dict[str, Any]]:
    """[{ply, seq, kind, data}] of the chance events (GameLog chance_log)."""
    return [{"ply": r.ply, "seq": r.seq, "kind": r.kind, "data": to_jsonable(r.data)}
            for r in records if r.chance]


# ------------------------------------------------------------ replay helper

def _hooks(gm_or_hooks: GameModule | Hooks) -> Hooks:
    return gm_or_hooks if isinstance(gm_or_hooks, Hooks) else Hooks(gm_or_hooks)


def trace_on(state: Any) -> None:
    """Turn the opt-in engine trace on (state.trace None -> [])."""
    if hasattr(state, "trace") and getattr(state, "trace") is None:
        try:
            state.trace = []
        except AttributeError:
            pass


def replay_events(hooks: Hooks, gamelog: GameLog, *, game_cfg: Any = None,
                  event_log: EventLog | None = None) -> tuple[EventLog, list[Any], int]:
    """Replay a GameLog with the trace ON, collecting its events.
    Returns (event_log, [state BEFORE each replayed ply (clones)], n_ok):
    n_ok < len(plies) when a ply could not be replayed (crash logs)."""
    gm = hooks.gm
    ev = event_log if event_log is not None else EventLog(hooks)
    cfg = gm.config_cls() if game_cfg is None else game_cfg
    state = gm.new_state(dict(gamelog.spec), int(gamelog.seed), cfg)
    trace_on(state)
    befores: list[Any] = []
    for i, p in enumerate(gamelog.plies):
        seat = int(p["seat"])
        if state.is_terminal() or int(state.current_player) != seat:
            return ev, befores, i
        move = move_from_json(p["move"])
        if seat != CHANCE_PLAYER:
            key = move_key(move)
            legal = [m for m in state.legal_moves() if move_key(m) == key]
            if not legal:
                return ev, befores, i
            move = legal[0]
        prev = state.clone()
        mark = trace_len(state)
        try:
            if seat == CHANCE_PLAYER:
                state.apply_chance(move)
            else:
                state.apply(move)
        except Exception:  # noqa: BLE001 - a crash ply ends the replay
            return ev, befores, i
        befores.append(prev)
        ev.record_ply(i, prev, move, state, trace_since(state, mark), mover=seat)
    return ev, befores, len(gamelog.plies)


# --------------------------------------------------------------- viewer log

def viewer_log(gm_or_hooks: GameModule | Hooks, gamelog: GameLog, principal: Principal, *,
               reveal: bool = False, game_cfg: Any = None,
               events: bool = True) -> dict[str, Any]:
    """The redacted log `principal` may keep: every ply is kept
    (same count and order) but a move hidden from the principal is the stub
    {kind: 'move', redacted: True, label}; labels are recomputed for the
    principal (never copied from the full log); no seed (seed_fingerprint),
    no digests, no chance_log, agent_info only for the principal's seats;
    events filtered per principal. format 'viewer', not loadable.
    reveal=True (a revealing host) shows everything."""
    hooks = _hooks(gm_or_hooks)
    if reveal and not principal.may_reveal:
        raise PlayError("unauthorized", f"principal {principal.id!r} may not reveal", {})
    ev, befores, n_ok = replay_events(hooks, gamelog, game_cfg=game_cfg)
    by_ply: dict[int, list[dict[str, Any]]] = {}
    if events:
        for e in ev.filter(principal, reveal=reveal):
            by_ply.setdefault(e.ply, []).append(e.to_json())
    plies = []
    for i, p in enumerate(gamelog.plies[:n_ok]):
        seat = int(p["seat"])
        mv = move_view(hooks, befores[i], move_from_json(p["move"]), principal, mover=seat,
                       visibility=ev.move_vis[i], revealed=ev.move_revealed(i),
                       reveal=reveal)
        entry: dict[str, Any] = {"ply": i, "seat": None if seat == CHANCE_PLAYER else seat,
                                 "controller_kind": p.get("controller_kind"), **mv}
        if p.get("agent_info") is not None and (reveal or seat in principal.seats):
            entry["agent_info"] = to_jsonable(p["agent_info"])
        if events:
            entry["events"] = by_ply.get(i, [])
        plies.append(entry)
    over = gamelog.result is not None and n_ok == len(gamelog.plies)
    out = {
        "format": VIEWER_FORMAT,
        "format_version": GAMELOG_FORMAT_VERSION,
        "loadable": False,
        "framework_version": gamelog.framework_version,
        "game": gamelog.game,
        "game_module_version": gamelog.game_module_version,
        "spec": to_jsonable(gamelog.spec),
        "seed_fingerprint": seed_fingerprint(gamelog.seed),
        "slots": [{k: s.get(k) for k in ("slot", "controller", "agent_id")}
                  for s in gamelog.slots],
        "play_mode": gamelog.play_mode,
        "spoiled": principal.id in set(gamelog.spoiled_by),
        "created": gamelog.created,
        "principal": {"id": principal.id, "kind": principal.kind,
                      "seats": sorted(principal.seats)},
        "result": to_jsonable(gamelog.result) if over else None,
        "plies": plies,
    }
    if n_ok < len(gamelog.plies):
        out["replay_stopped_at"] = n_ok
    return out


__all__ = ["VIEWER_FORMAT", "GameLog", "LoadReport", "LOAD_ERRORS", "GAMELOG_SCHEMA",
           "record_to_gamelog", "verify_replay", "seed_fingerprint", "validate_gamelog",
           "load", "chance_log_of", "trace_on", "replay_events", "viewer_log",
           "core_gamelog"]

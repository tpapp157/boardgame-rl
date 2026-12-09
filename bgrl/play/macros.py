"""Macros (multi-ply gestures) and set-selection expansion.

MACROS. Macro = {id, label, cost, steps: [{move, anchors, label}]}.
auto_macros(hooks, state, seat, anchor, depth) expands CLONES of the head:
from the state, every chain of plies by the same seat (depth <= `depth`)
whose LAST step lists `anchor` among its anchors. A chain never continues
past a ply the engine flags (last_ply_blocks_undo), a chance node, a
terminal or another seat's turn, so a macro only bundles decisions whose
outcome the player already knows. The game's `macros` hook, when given,
replaces it: macros(state, seat, anchor, auto) -> list of macro dicts
(auto = the auto_macros result, to prune or extend). Macros are computed
lazily per request, never per snapshot. A macro id is a hash of its move
sequence, so it is stable for one head and needs no server memory.

SELECTION. A legal move whose hints.select is {group,
key, min?, max?, multiset?} adds member `key` to the selection `group`; a
move with hints.select {group, done: true} confirms it. expand_selection
turns {group, members} into the canonical ply sequence: members in
ascending key order (one ply each, so undo stays per ply), then the DONE
move if the game has one. Validated on a clone before anything commits.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

from bgrl.core.game import CHANCE_PLAYER
from bgrl.core.records import move_key, move_to_json
from bgrl.play.types import PlayError

DEFAULT_DEPTH = 3
MAX_MACROS = 64
MAX_NODES = 4000
STOP_REASONS = ("complete", "blocks_undo", "chance", "illegal", "not_awaited", "over")


def macro_id(moves: Sequence[Any]) -> str:
    key = "|".join(move_key(m) for m in moves)
    return "x" + hashlib.sha1(key.encode()).hexdigest()[:12]


def _step(hooks: Any, state: Any, seat: int, move: Any) -> dict[str, Any]:
    ui = hooks.move_ui(state, seat, [move])[0]
    anchors: list[str] = []
    for p in ui["anchor_paths"]:
        for a in p:
            if a not in anchors:
                anchors.append(a)
    return {"move": move_to_json(move), "anchors": anchors,
            "label": hooks.describe_move(state, move, seat, "short")}


def _continues(state: Any, seat: int, hooks: Any) -> bool:
    return (not state.is_terminal() and int(state.current_player) == int(seat)
            and int(state.current_player) != CHANCE_PLAYER
            and not hooks.last_ply_blocks_undo(state))


def auto_macros(hooks: Any, state: Any, seat: int, anchor: str,
                depth: int = DEFAULT_DEPTH) -> list[dict[str, Any]]:
    """Every same-seat chain (1..depth plies) ending on a step that lists
    `anchor`; sorted by cost, then label. Consumes no randomness (applies
    moves to clones; chance stops the expansion)."""
    if state.is_terminal() or int(state.current_player) != int(seat):
        return []
    out: list[dict[str, Any]] = []
    nodes = 0

    def walk(st: Any, steps: list[dict], moves: list[Any]) -> None:
        nonlocal nodes
        for m in list(st.legal_moves()):
            nodes += 1
            if nodes > MAX_NODES or len(out) >= MAX_MACROS:
                return
            stp = _step(hooks, st, seat, m)
            chain, mv = steps + [stp], moves + [m]
            if anchor in stp["anchors"]:
                out.append({"id": macro_id(mv), "label": " > ".join(s["label"] for s in chain),
                            "cost": len(chain), "steps": chain})
            if len(chain) < depth:
                nxt = st.clone()
                nxt.apply(m)
                if _continues(nxt, seat, hooks):
                    walk(nxt, chain, mv)

    walk(state, [], [])
    out.sort(key=lambda d: (d["cost"], d["label"]))
    return out


def macros_for(hooks: Any, state: Any, seat: int, anchor: str,
               depth: int = DEFAULT_DEPTH) -> list[dict[str, Any]]:
    """auto_macros, or the game's macros hook given the auto result."""
    auto = auto_macros(hooks, state, seat, anchor, depth)
    fn = hooks.macros
    if fn is None or not callable(fn):
        return auto
    got = fn(state, seat, anchor, auto)
    out = []
    for d in got or ():
        steps = [dict(s) for s in d.get("steps", ())]
        if not steps:
            continue
        from bgrl.core.records import move_from_json
        moves = [move_from_json(s["move"]) for s in steps]
        out.append({"id": d.get("id") or macro_id(moves),
                    "label": d.get("label") or " > ".join(str(s.get("label", "")) for s in steps),
                    "cost": int(d.get("cost", len(steps))), "steps": steps})
    return out


# ---------------------------------------------------------------- selection
def _select_hint(v: Any) -> dict[str, Any] | None:
    sel = (v.hints or {}).get("select")
    return dict(sel) if isinstance(sel, dict) else None


def _key_order(k: Any) -> tuple:
    return (0, k, "") if isinstance(k, (int, float)) and not isinstance(k, bool) else (1, 0, str(k))


def expand_selection(hooks: Any, state: Any, seat: int, group: str,
                     members: Sequence[Any]) -> list[Any]:
    """The engine moves of {group, members} in canonical order (+ DONE).
    PlayError bad_request when a member is unavailable, the count is out of
    [min, max], a non-multiset repeats a member, or the group is unknown."""
    if not isinstance(group, str) or not group:
        raise PlayError("bad_request", "selection group must be a non-empty str",
                        {"field": "group"})
    if not isinstance(members, (list, tuple)):
        raise PlayError("bad_request", "members must be a list", {"field": "members"})
    views, _ = hooks.legal_views(state, seat)
    hints = [h for h in (_select_hint(v) for v in views) if h and h.get("group") == group]
    if not hints:
        raise PlayError("bad_request", f"no selection {group!r} is open now", {"field": "group"})
    first = next((h for h in hints if not h.get("done")), hints[0])
    lo, hi = int(first.get("min", 0)), first.get("max")
    multiset = bool(first.get("multiset", False))
    n = len(members)
    if n < lo or (hi is not None and n > int(hi)):
        raise PlayError("bad_request", f"selection {group!r} needs {lo}..{hi} members, got {n}",
                        {"field": "members", "min": lo, "max": hi})
    if not multiset and len({move_key(m) for m in members}) != n:
        raise PlayError("bad_request", f"selection {group!r} is not a multiset; members "
                        f"repeat", {"field": "members"})
    order = sorted(members, key=_key_order)
    st = state.clone()
    moves: list[Any] = []
    for k in order:
        if st.is_terminal() or int(st.current_player) != int(seat):
            raise PlayError("bad_request", f"selection {group!r} ended before member {k!r}",
                            {"field": "members"})
        views, _ = hooks.legal_views(st, seat)
        hit = [v for v in views if (_select_hint(v) or {}).get("group") == group
               and not (_select_hint(v) or {}).get("done")
               and move_key((_select_hint(v) or {}).get("key")) == move_key(k)]
        if not hit:
            raise PlayError("bad_request", f"member {k!r} is not available in selection "
                            f"{group!r}", {"field": "members", "member": move_to_json(k)})
        move = list(st.legal_moves())[int(hit[0].id[1:])]
        moves.append(move)
        st.apply(move)
    if not st.is_terminal() and int(st.current_player) == int(seat):
        views, _ = hooks.legal_views(st, seat)
        done = [v for v in views if (_select_hint(v) or {}).get("group") == group
                and (_select_hint(v) or {}).get("done")]
        if done:
            moves.append(list(st.legal_moves())[int(done[0].id[1:])])
    return moves


__all__ = ["DEFAULT_DEPTH", "MAX_MACROS", "STOP_REASONS", "macro_id", "auto_macros",
           "macros_for", "expand_selection"]

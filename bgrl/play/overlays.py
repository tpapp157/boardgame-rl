"""Derived overlays.

Pure functions of (history, principal, legal views); they consume no
randomness. A past move contributes anchors only if the principal may see
it (move_visible), so 'last_move' / 'recent' never point at a hidden
choice.

  legal      next anchors of the live click paths after `prefix`
  selected   the prefix (or a set selection's members)
  last_move  the first anchor path of the newest visible ply ('accent')
  recent     every visible ply since the principal's last decision, styled
             'seat:N' by mover; the newest wins on shared anchors
  mass       policy heat on PRIMARY anchors (the mass rule of
             play.analyzer); computed by Session.render from the Analyzer,
             not by derived(); render's `seat` picks whose, under the
             diagnostics rules
  saliency   occlusion saliency of the principal's value on entity anchors
             (diverging); Session.render via the Analyzer
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from bgrl.core.game import CHANCE_PLAYER
from bgrl.play.events import hook_viewer, move_visible
from bgrl.play.types import LegalMoveView, Principal
from bgrl.render.overlay import Overlay

DERIVED = ("legal", "selected", "last_move", "recent", "mass", "saliency")
# mass and saliency are computed by Session.render from the Analyzer;
# saliency wins when both are asked


def check_names(names: Iterable[str]) -> tuple[str, ...]:
    out = tuple(str(n) for n in names if str(n))
    bad = [n for n in out if n not in DERIVED]
    if bad:
        from bgrl.play.types import PlayError
        raise PlayError("bad_request", f"unknown overlays {bad}; have {DERIVED}",
                        {"field": "overlays"})
    return out


def live_paths(legal: Sequence[LegalMoveView], prefix: Sequence[str] = ()
               ) -> list[tuple[LegalMoveView, tuple[str, ...]]]:
    """(move, path) for every path that continues `prefix`."""
    k = len(prefix)
    pre = tuple(prefix)
    return [(v, tuple(p)) for v in legal for p in v.anchor_paths if tuple(p[:k]) == pre]


def legal_overlay(legal: Sequence[LegalMoveView], prefix: Sequence[str] = ()) -> Overlay:
    k = len(prefix)
    nxt = {p[k]: "legal" for _, p in live_paths(legal, prefix) if len(p) > k}
    return Overlay(highlight=nxt)


def selected_overlay(prefix: Sequence[str]) -> Overlay:
    return Overlay(highlight={a: "selected" for a in prefix})


def _ply_path(hooks: Any, history: Any, ply: int, principal: Principal) -> tuple[str, ...]:
    """First anchor path of ply `ply`'s move as `principal` would draw it on
    the pre-move state; () if hidden from the principal or unmapped."""
    rec = history.plies[ply]
    mover = None if rec.seat == CHANCE_PLAYER else rec.seat
    ev = history.events
    if not move_visible(ev.move_vis[ply], mover, principal, revealed=ev.move_revealed(ply)):
        return ()
    prev = history.state_at(ply)
    if prev.is_terminal():
        return ()
    try:
        ui = hooks.move_ui(prev, hook_viewer(principal, mover), [history.engine_move(ply)])
    except Exception:   # noqa: BLE001 - a hook failing on one past move draws nothing
        return ()
    paths = ui[0]["anchor_paths"] if ui else ()
    return tuple(paths[0]) if paths else ()


def last_move_overlay(hooks: Any, history: Any, principal: Principal, upto: int | None = None
                      ) -> Overlay:
    end = history.head_ply if upto is None else int(upto)
    for ply in range(end - 1, -1, -1):
        path = _ply_path(hooks, history, ply, principal)
        if path:
            return Overlay(highlight={a: "accent" for a in path})
    return Overlay()


def recent_overlay(hooks: Any, history: Any, principal: Principal, upto: int | None = None
                   ) -> Overlay:
    end = history.head_ply if upto is None else int(upto)
    seats = principal.seats
    start = 0
    for ply in range(end - 1, -1, -1):
        s = history.plies[ply].seat
        if s != CHANCE_PLAYER and s in seats:
            start = ply + 1
            break
    hl: dict[str, str] = {}
    for ply in range(start, end):
        s = history.plies[ply].seat
        if s == CHANCE_PLAYER:
            continue
        for a in _ply_path(hooks, history, ply, principal):
            hl[a] = f"seat:{int(s)}"
    return Overlay(highlight=hl)


def derived(names: Sequence[str], *, hooks: Any, history: Any, principal: Principal,
            legal: Sequence[LegalMoveView], upto: int | None = None,
            prefix: Sequence[str] = ()) -> Overlay:
    """The named derived overlays merged in DERIVED order (later on top)."""
    out = Overlay()
    want = set(check_names(names))
    if "recent" in want:
        out = out.merged(recent_overlay(hooks, history, principal, upto))
    if "last_move" in want:
        out = out.merged(last_move_overlay(hooks, history, principal, upto))
    if "legal" in want:
        out = out.merged(legal_overlay(legal, prefix))
    if "selected" in want and prefix:
        out = out.merged(selected_overlay(prefix))
    return out


__all__ = ["DERIVED", "check_names", "live_paths", "legal_overlay", "selected_overlay",
           "last_move_overlay", "recent_overlay", "derived"]

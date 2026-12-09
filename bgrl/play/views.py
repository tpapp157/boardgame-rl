"""Snapshot assembly per principal.

build_snapshot() is a PURE function of (history, session-level inputs,
principal, at_ply): it never mutates the history or consumes randomness.
Every payload in the snapshot is computed for the principal's information
set only:
  * view = view_json(state, viewer) with viewer = the principal's seat (for
    a union view: the acting seat if held, else its lowest seat); a
    revealing host also gets '_revealed' {seat: private section};
  * legal = LegalMoveViews only for a principal holding the awaited seat of
    an 'external' decision at the head (read-only principals and past
    views get []);
  * since_my_turn = the principal's filtered events (redacted stubs for
    hidden ones).
CURTAIN (hotseat, handoff='curtain', a principal holding several seats): the
payload is computed for the seat confirmed last (SessionView.curtain_seat);
while the curtain is up (nothing confirmed yet, or a different held seat is
now awaited) the snapshot has curtain=True and only public payloads: the
public view (viewer None, no 'private'), no legal moves, no events.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bgrl.core.game import CHANCE_PLAYER
from bgrl.core.gamelog import seed_fingerprint, to_jsonable
from bgrl.core.policy import observe
from bgrl.core.ranking import rank_keys, tie_blocks
from bgrl.play.events import hook_viewer
from bgrl.play.history import History
from bgrl.play.hooks import Hooks
from bgrl.play.types import (Awaiting, Capabilities, Event, LegalMoveView, Over, Playback,
                             Principal, SlotView, Snapshot, Submission)

log = logging.getLogger(__name__)

TEXT_FORMAT_VERSION = 1


@dataclass
class SessionView:
    """The session-level inputs of a snapshot; the Session fills one under
    its lock (tests build one directly)."""
    game: str
    spec: dict[str, Any]
    seed: int | None
    version: int = 0
    history_epoch: int = 0
    play_mode: str = "normal"
    playback: Playback = field(default_factory=Playback)
    device: str = "cpu"
    slots: tuple[SlotView, ...] = ()
    awaiting: Awaiting = field(default_factory=lambda: Awaiting("external"))
    over: Over | None = None
    spoiled_by: frozenset[str] = frozenset()
    handoff: str = "none"
    curtain_seat: int | None = None
    capabilities: Capabilities = field(default_factory=Capabilities)
    warnings: tuple[str, ...] = ()
    # buffered simultaneous-phase submissions {seat: chosen view};
    # build_snapshot passes each principal only its own seats' entries
    submissions: Mapping[int, LegalMoveView] = field(default_factory=dict)


def sim_seat(aw: Awaiting, seats: frozenset[int]) -> int | None:
    """The seat of `seats` a simultaneous-phase submit / snapshot is for:
    the first held open seat still to submit, else the first held one that
    has submitted (it may replace its move); None outside such a phase."""
    held = [s for s in aw.simultaneous if s in seats]
    if not held:
        return None
    return sorted(held, key=lambda s: (s in aw.submitted, s))[0]


def spec_summary(spec: Mapping[str, Any]) -> str:
    """'k=v, ...' sorted by key; 'default' for an empty spec."""
    if not spec:
        return "default"
    return ", ".join(f"{k}={spec[k]}" for k in sorted(spec))


def curtain_state(sv: SessionView, principal: Principal) -> tuple[bool, Principal]:
    """(curtain raised, the principal whose information the payload uses).

    Only a principal holding several seats under handoff='curtain' is
    affected: its payload is limited to the confirmed seat, and the curtain
    is up until the awaited held seat has been confirmed."""
    if sv.handoff != "curtain" or len(principal.seats) <= 1:
        return False, principal
    awaited = [s for s in sv.awaiting.seats if s in principal.seats] \
        if sv.awaiting.kind == "external" else []
    up = sv.curtain_seat is None or sv.curtain_seat not in principal.seats or \
        bool(awaited and awaited[0] != sv.curtain_seat)
    if up:
        return True, Principal(principal.id, principal.kind, frozenset(), principal.may_reveal)
    return False, Principal(principal.id, principal.kind, frozenset({sv.curtain_seat}),
                            principal.may_reveal)


def revealing(sv: SessionView, principal: Principal) -> bool:
    """A host that revealed sees omniscient payloads (diagnostic mode alone
    does not reveal)."""
    return principal.may_reveal and principal.id in sv.spoiled_by


def undo_depth_for(history: History, sv: SessionView, principal: Principal) -> int:
    """undo_depth for a principal: 0 for read-only
    principals; head_ply in diagnostic mode; in normal mode 0 once the game
    is over or crashed or when normal undo is disabled by the capability
    check, else History.undo_depth over the principal's seats."""
    if principal.read_only:
        return 0
    if sv.play_mode == "diagnostic":
        return history.head_ply
    if sv.awaiting.kind in ("over", "crashed") or not sv.capabilities.normal_undo:
        return 0
    return history.undo_depth(principal.seats, diagnostic=False)


def acting_seat(state: Any) -> int | None:
    if state.is_terminal():
        return None
    cp = int(state.current_player)
    return None if cp == CHANCE_PLAYER else cp


def ranking(primary: Any, rank_key: Any = None) -> tuple[int, ...]:
    """Rank per seat by the primary stream, ties broken by rank_key (per
    seat, lexicographic; core.ranking, as the eval ledger does), 0 = best;
    tied seats share a rank (competition ranking: the number of strictly
    better seats)."""
    out = [0] * len(primary)
    better = 0
    for block in tie_blocks(primary, rank_key):
        for s in block:
            out[s] = better
        better += len(block)
    return tuple(out)


_rank_key_failed: set[tuple[str, str]] = set()      # (game, error) already logged


def _final_ranking(gm: Any, state: Any, primary: Any) -> tuple[int, ...]:
    """ranking() with the game's rank_key; a failing or malformed hook falls
    back to the primary stream (logged once per error: snapshots re-rank)."""
    try:
        return ranking(primary, rank_keys(gm, state))
    except Exception as e:   # noqa: BLE001 - a hook bug must not hide the result
        k = (str(gm.name), f"{type(e).__name__}: {e}")
        if k not in _rank_key_failed:
            _rank_key_failed.add(k)
            log.warning("%s: hooks.rank_key failed (%s); ranking by the primary stream only", *k)
        return ranking(primary)


def over_of(gm: Any, state: Any, reason: str = "terminal") -> Over:
    """Over for a terminal state: returns per stream, raw_outcome, ranking
    (primary stream, then hooks.rank_key)."""
    rets = state.returns() or {}
    returns = {str(k): tuple(float(x) for x in v) for k, v in rets.items()}
    ro = getattr(state, "raw_outcome", None)
    raw = to_jsonable(ro() if callable(ro) else ro)
    rank = _final_ranking(gm, state, returns[gm.primary_stream]) \
        if gm.primary_stream in returns else ()
    return Over(returns=returns, raw_outcome=raw, ranking=rank, reason=reason)


def build_snapshot(hooks: Hooks, history: History, sv: SessionView, principal: Principal,
                   at_ply: int | None = None) -> Snapshot:
    """The principal's Snapshot of the head (or of main-line ply at_ply)."""
    head = history.head_ply
    ply = head if at_ply is None else history.check_ply(at_ply)
    past = ply != head
    state = history.state if not past else history.state_at(ply)
    curtain, eff = curtain_state(sv, principal)
    reveal = revealing(sv, principal) and not curtain
    actor = acting_seat(state)
    viewer = hook_viewer(eff, actor)

    view = hooks.view_json(state, viewer)
    if curtain:
        view.pop("private", None)
    elif reveal:
        view["_revealed"] = {str(s): hooks.view_json(state, s).get("private")
                             for s in range(int(state.num_players))}

    legal: tuple[LegalMoveView, ...] = ()
    legal_seat: int | None = None
    submitted: tuple[Submission, ...] = ()
    warnings = list(sv.warnings)
    live = not past and not curtain and not principal.read_only
    if sv.awaiting.simultaneous:
        # every held open seat of the round may (re)submit; the
        # buffered moves are shown to their owners only
        seat = sim_seat(sv.awaiting, eff.seats) if live else None
        if seat is not None:
            legal, w = hooks.legal_views(state, seat, moves=hooks.legal_for(state, seat))
            legal_seat = seat
            warnings.extend(w)
        if not past and not curtain:
            submitted = tuple(Submission(s, v.id, v.label, v.move)
                              for s, v in sorted(sv.submissions.items()) if s in eff.seats)
    else:
        held = [s for s in sv.awaiting.seats if s in eff.seats]
        if live and held and sv.awaiting.kind == "external":
            legal, w = hooks.legal_views(state, held[0])
            legal_seat = held[0]
            warnings.extend(w)

    at = ply if past else None
    since: tuple[Event, ...] = ()
    if not curtain:
        since = tuple(history.events.since_my_turn(eff, reveal=reveal, at_ply=at))

    return Snapshot(
        version=int(sv.version), history_epoch=int(sv.history_epoch), ply=ply, head_ply=head,
        play_mode=sv.play_mode, spoiled=principal.id in sv.spoiled_by, curtain=curtain,
        game=sv.game, spec_summary=spec_summary(sv.spec),
        seed_fingerprint=seed_fingerprint(sv.seed), turn=int(state.turn),
        turn_unit=str(hooks.gm.turn_unit), phase=str(state.phase),
        prompt=hooks.prompt(state, viewer), acting_seat=actor, awaiting=sv.awaiting,
        slots=tuple(sv.slots), playback=sv.playback, device=sv.device, view=view,
        legal=legal, since_my_turn=since,
        undo_depth=undo_depth_for(history, sv, principal), over=sv.over,
        text_format_version=TEXT_FORMAT_VERSION, viewing_past=past,
        union_view=principal.union_view and not curtain and len(eff.seats) > 1,
        capabilities=sv.capabilities, warnings=tuple(warnings), legal_seat=legal_seat,
        submitted=submitted)


def events_for(history: History, sv: SessionView, principal: Principal,
               at_ply: int | None = None) -> list[Event]:
    """The principal's whole filtered event log (the session 'log' read and
    the text view's recent events); [] while its curtain is up."""
    curtain, eff = curtain_state(sv, principal)
    if curtain:
        return []
    at = None if at_ply is None or at_ply == history.head_ply else history.check_ply(at_ply)
    return history.events.filter(eff, reveal=revealing(sv, principal), at_ply=at)


def board_text(hooks: Hooks, history: History, sv: SessionView, principal: Principal,
               at_ply: int | None = None) -> str | None:
    """The game's text_view board section for the principal, or None (the
    framework fallback renders view_json)."""
    if hooks.raw.text_view is None:
        return None
    curtain, eff = curtain_state(sv, principal)
    ply = history.head_ply if at_ply is None else history.check_ply(at_ply)
    state = history.state if ply == history.head_ply else history.state_at(ply)
    viewer = None if curtain else hook_viewer(eff, acting_seat(state))
    # third argument: the ViewSpec; a session's text form has none
    return hooks.text_view(state, viewer, None)


def tensor_form(gm: Any, state: Any, seat: int) -> dict[str, Any]:
    """The 'tensor' form for the seat that is to move:
    {enc: encoder output as lists, sizes, heads: [head names], legal_masks:
    {head: nested bool lists}, cells: [[head index, flat] per legal move]}
    -- cells[k] belongs to LegalMoveView 'm<k>' (both follow legal_moves()
    order; core.policy.observe is the one assembly site). Callers give it
    only to a principal holding the awaited seat, never to spectators."""
    obs = observe(gm, state, int(seat))
    heads = [h.name for h in gm.encoder.actions.heads]
    return {"seat": int(seat),
            "enc": {k: np.asarray(v).tolist() for k, v in obs.enc.items()},
            "sizes": {k: int(v) for k, v in obs.sizes.items()},
            "heads": heads,
            "legal_masks": {k: np.asarray(v, dtype=bool).tolist() for k, v in obs.legal.items()},
            "cells": [[int(h), int(f)] for h, f in zip(obs.cell_head, obs.cell_flat)]}


__all__ = ["TEXT_FORMAT_VERSION", "SessionView", "sim_seat", "spec_summary", "curtain_state",
           "tensor_form",
           "revealing", "undo_depth_for", "acting_seat", "ranking", "over_of",
           "build_snapshot", "events_for",
           "board_text"]

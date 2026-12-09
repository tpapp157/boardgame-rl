"""Events, move visibility and redaction.

EventRecord is the UNFILTERED internal form of one log event; Event
(play.types) is what one principal sees. Per committed ply the events come
from the first source that yields any:
  1 the engine trace (state.trace entries appended during apply), mapped by
    a trace_to_events(prev, move, cur, entries) hook if given, else one
    generic event per entry;
  2 Hooks.diff_events(prev, move, cur) -> EventRecord-like dicts;
  3 fallback: one 'move' event "<seat label>: <describe_move>", shown as
    "<seat label> acts in <phase>" to principals the move is hidden from.
A trace replaces the fallback, so an engine trace should record the move
itself (e.g. a kind 'move' entry) as well as its consequences.

SAFE BY CONSTRUCTION: an event-like dict without 'visibility' inherits the
move's visibility (private to the mover in hidden_info games); for a
non-public event a plain 'text' is the FULL text (shown only to readers)
and the redacted stub is the generic "<seat label> acts", unless the game
gives an explicit 'text_public' stub. Redacted events keep seq, ply, seat,
kind, visibility, auto, chance and pause_ms (kinds are public) and lose
text and data; they are never dropped, except 'omniscient' events, which
reach only a revealing principal (may_reveal and reveal=True).

'reveal_later' events are visible to the mover at once and to everyone
from the reveal ply on: the ply for which reveal_ply(prev, move, cur) is
True, default the ply that ends the game.

trace_to_events, reveal_ply and omniscient_kinds come from gm.hooks;
EventLog also takes them as keyword arguments, which win.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from bgrl.core.errors import EngineError
from bgrl.core.game import CHANCE_PLAYER
from bgrl.play.hooks import Hooks, move_to_json, viewer_seats
from bgrl.play.types import Event, Json, PlayError, Principal, _JsonType

DEFAULT_CHANCE_PAUSE_MS = 400
"""Extra playback delay for chance events (dice, draws)."""

VISIBILITIES = ("public", "reveal_later", "omniscient")
"""String visibilities; the fourth form is {'seats': [..]}."""

_LIKE_KEYS = frozenset({"kind", "text", "text_public", "text_by_seat", "text_full",
                        "seat", "visibility", "auto", "chance", "data", "chips",
                        "pause_ms"})


# ------------------------------------------------------------ EventRecord

@dataclass(frozen=True)
class EventRecord(_JsonType):
    """One event, unfiltered.

    ply: index of the committed move it belongs to (0-based; the state
    after k plies has the events of plies 0..k-1). text_public: the text
    for everyone if the event is public, else the redacted stub.
    text_by_seat: per-seat texts (a reader holding several seats gets its
    lowest listed seat). text_full: the text for other readers of a hidden
    event (revealed reveal_later, revealing host); None -> text_public.
    revealed_at: the ply that revealed a 'reveal_later' event, else None."""
    seq: int
    ply: int
    seat: int | None
    kind: str
    visibility: str | dict[str, Any]
    text_public: str
    text_by_seat: dict[int, str] = field(default_factory=dict)
    text_full: str | None = None
    auto: bool = False
    chance: bool = False
    data: dict[str, Any] = field(default_factory=dict)
    pause_ms: int = 0
    revealed_at: int | None = None

    @classmethod
    def from_json(cls, d: Any) -> EventRecord:
        rec = super().from_json(d)
        try:
            by_seat = {int(k): v for k, v in rec.text_by_seat.items()}
        except ValueError:
            raise PlayError("bad_request", "EventRecord.text_by_seat keys must be seats",
                            {"field": "$.text_by_seat"}) from None
        return dataclasses.replace(rec, text_by_seat=by_seat,
                                   visibility=normalize_visibility(rec.visibility))


def normalize_visibility(vis: Any) -> str | dict[str, Any]:
    """'public' | 'reveal_later' | 'omniscient' | {'seats': sorted ints};
    EngineError for anything else."""
    if isinstance(vis, str):
        if vis in VISIBILITIES:
            return vis
    elif isinstance(vis, Mapping) and set(vis) == {"seats"}:
        try:
            return {"seats": sorted({int(s) for s in vis["seats"]})}
        except (TypeError, ValueError):
            pass
    raise EngineError(f"event visibility {vis!r}: expected 'public', 'reveal_later', "
                      f"'omniscient' or {{'seats': [...]}}")


def default_seat_label(seat: int | None) -> str:
    """'P<seat>' (0-based), 'chance' for chance plies."""
    return "chance" if seat is None or seat == CHANCE_PLAYER else f"P{seat}"


# --------------------------------------------------------- trace helpers

def trace_len(state: Any) -> int | None:
    """len(state.trace) if the trace is on, else None (mark before apply)."""
    tr = getattr(state, "trace", None)
    return len(tr) if isinstance(tr, list) else None


def trace_since(state: Any, mark: int | None) -> list[Any] | None:
    """The trace entries appended since trace_len() returned `mark`, or
    None if the trace is off."""
    tr = getattr(state, "trace", None)
    if mark is None or not isinstance(tr, list):
        return None
    return list(tr[mark:])


# ------------------------------------------------------------- collection

def collect_events(hooks: Hooks, prev: Any, move: Any, cur: Any,
                   trace: Sequence[Any] | None = None, *, ply: int, seq0: int = 0,
                   mover: int | None = None, visibility: Any = None,
                   trace_to_events: Callable[..., Any] | None = None,
                   omniscient_kinds: Iterable[str] = (),
                   chance_pause_ms: int = DEFAULT_CHANCE_PAUSE_MS,
                   seat_label: Callable[[int | None], str] = default_seat_label,
                   ) -> list[EventRecord]:
    """EventRecords of one committed ply, numbered seq0, seq0 + 1, ...

    prev must be a snapshot (clone) of the state before `move`, never the
    live object; cur is the state after it. trace: the entries the engine
    appended during this apply (trace_since), None/[] if none. mover
    defaults to prev.current_player; visibility to
    hooks.move_visibility(prev, move)."""
    if mover is None:
        mover = int(prev.current_player)
    seat = None if mover == CHANCE_PLAYER else int(mover)
    move_vis = normalize_visibility(hooks.move_visibility(prev, move)
                                    if visibility is None else visibility)
    omni = frozenset(omniscient_kinds)
    ctx = _Ctx(seat, move_vis, omni, int(chance_pause_ms), seat_label,
               chance=mover == CHANCE_PLAYER)

    likes: list[Mapping[str, Any]] = []
    if trace:
        if trace_to_events is not None:
            likes = [dict(e) for e in trace_to_events(prev, move, cur, list(trace))]
        else:
            likes = [_generic_trace_like(e) for e in trace]
    if not likes:
        likes = hooks.diff_events(prev, move, cur)
    if likes:
        recs = [_from_like(d, ctx, ply, seq0 + i) for i, d in enumerate(likes)]
    else:
        recs = [_fallback(hooks, prev, move, ctx, ply, seq0)]
    return recs


@dataclass(frozen=True)
class _Ctx:
    seat: int | None
    move_vis: str | dict[str, Any]
    omniscient_kinds: frozenset[str]
    chance_pause_ms: int
    seat_label: Callable[[int | None], str]
    chance: bool


def _generic_trace_like(entry: Any) -> dict[str, Any]:
    """{kind: entry['kind'], text: entry['text'] or str(entry), ...} for a
    dict entry (known keys kept, the rest ignored); kind 'trace' and
    text str(entry) for anything else."""
    if not isinstance(entry, Mapping):
        return {"kind": "trace", "text": str(entry)}
    d = {k: entry[k] for k in _LIKE_KEYS if k in entry}
    d.setdefault("kind", "trace")
    if "text" not in d and "text_public" not in d:
        d["text"] = str(dict(entry))
    return d


def _from_like(d: Mapping[str, Any], ctx: _Ctx, ply: int, seq: int) -> EventRecord:
    extra = set(d) - _LIKE_KEYS
    if extra:
        raise EngineError(f"event dict has unknown keys {sorted(extra)} "
                          f"(allowed: {sorted(_LIKE_KEYS)})")
    seat = d.get("seat", ctx.seat)
    seat = None if seat is None or int(seat) == CHANCE_PLAYER else int(seat)
    kind = str(d.get("kind", "event"))
    vis = normalize_visibility(d.get("visibility", ctx.move_vis))
    if kind in ctx.omniscient_kinds:
        vis = "omniscient"
    chance = bool(d.get("chance", ctx.chance))
    by_seat = {int(k): str(v) for k, v in dict(d.get("text_by_seat") or {}).items()}
    text = d.get("text")
    full = d.get("text_full")
    if "text_public" in d:
        public = str(d["text_public"])
        if full is None and text is not None:
            full = text
    elif vis == "public":
        public = str(text if text is not None else kind)
    else:
        # a plain 'text' on a hidden event is the FULL text, never the stub
        public = f"{ctx.seat_label(seat)} acts"
        full = text if full is None else full
    try:
        data = move_to_json(dict(d.get("data") or {}))
        if "chips" in d:
            data["chips"] = move_to_json(d["chips"])
    except TypeError as e:
        raise EngineError(f"event data is not JSON-encodable: {e}") from None
    pause = d.get("pause_ms")
    pause = (ctx.chance_pause_ms if chance else 0) if pause is None else int(pause)
    return EventRecord(seq=seq, ply=int(ply), seat=seat, kind=kind, visibility=vis,
                       text_public=public, text_by_seat=by_seat,
                       text_full=None if full is None else str(full),
                       auto=bool(d.get("auto", False)), chance=chance, data=data,
                       pause_ms=pause)


def _fallback(hooks: Hooks, prev: Any, move: Any, ctx: _Ctx, ply: int,
              seq: int) -> EventRecord:
    lab = ctx.seat_label(ctx.seat)
    vis = ctx.move_vis
    pause = ctx.chance_pause_ms if ctx.chance else 0
    common = dict(seq=seq, ply=int(ply), seat=ctx.seat, kind="move", visibility=vis,
                  chance=ctx.chance, pause_ms=pause)
    n = int(getattr(prev, "num_players", 0))
    if vis == "public":
        public = f"{lab}: {hooks.describe_move(prev, move, None)}"
        by_seat = {}
        for s in range(n):
            t = f"{lab}: {hooks.describe_move(prev, move, s)}"
            if t != public:
                by_seat[s] = t
        return EventRecord(text_public=public, text_by_seat=by_seat, **common)
    stub = f"{lab} acts in {prev.phase}"
    if vis == "reveal_later":
        readers = [] if ctx.seat is None else [ctx.seat]
        full = f"{lab}: {hooks.describe_move(prev, move, None)}"
    else:
        readers = [s for s in vis["seats"] if s >= 0] if isinstance(vis, dict) else []
        full = f"{lab}: {hooks.describe_move(prev, move, ctx.seat)}"
    by_seat = {s: f"{lab}: {hooks.describe_move(prev, move, s)}" for s in readers}
    return EventRecord(text_public=stub, text_by_seat=by_seat, text_full=full, **common)


# --------------------------------------------------------------- filtering

def _check_reveal(principal: Principal, reveal: bool) -> bool:
    if reveal and not principal.may_reveal:
        raise PlayError("unauthorized", f"principal {principal.id!r} may not reveal", {})
    return bool(reveal)


def event_visible(rec: EventRecord, principal: Principal, *, reveal: bool = False,
                  at_ply: int | None = None) -> bool | None:
    """True visible, False redacted, None dropped (omniscient). at_ply: the
    principal views the state after at_ply plies (reveals after it do not
    count)."""
    if _check_reveal(principal, reveal):
        return True
    vis = rec.visibility
    if vis == "omniscient":
        return None
    if vis == "public":
        return True
    seats = principal.seats
    if vis == "reveal_later":
        if rec.seat is not None and rec.seat in seats:
            return True
        return rec.revealed_at is not None and (at_ply is None or rec.revealed_at < at_ply)
    return bool(seats & set(vis["seats"]))


def principal_text(rec: EventRecord, principal: Principal) -> str:
    """The text of a VISIBLE event for this principal."""
    for s in sorted(principal.seats):
        if s in rec.text_by_seat:
            return rec.text_by_seat[s]
    if rec.visibility == "public":
        return rec.text_public
    return rec.text_full if rec.text_full is not None else rec.text_public


def view_event(rec: EventRecord, principal: Principal, *, reveal: bool = False,
               at_ply: int | None = None) -> Event | None:
    """The Event this principal sees, or None if it is dropped."""
    vis = event_visible(rec, principal, reveal=reveal, at_ply=at_ply)
    if vis is None:
        return None
    if vis:
        return Event(seq=rec.seq, ply=rec.ply, seat=rec.seat, kind=rec.kind,
                     visibility=rec.visibility, text=principal_text(rec, principal),
                     auto=rec.auto, chance=rec.chance, data=dict(rec.data),
                     pause_ms=rec.pause_ms, redacted=False)
    return Event(seq=rec.seq, ply=rec.ply, seat=rec.seat, kind=rec.kind,
                 visibility=rec.visibility, text=rec.text_public, auto=rec.auto,
                 chance=rec.chance, data={}, pause_ms=rec.pause_ms, redacted=True)


def filter_events(records: Iterable[EventRecord], principal: Principal, *,
                  reveal: bool = False, at_ply: int | None = None) -> list[Event]:
    """Every record as `principal` sees it, in seq order: hidden ones become
    REDACTED stubs at the same seq; omniscient ones are dropped unless the
    principal reveals. at_ply: only plies < at_ply, reveal state as of
    then (viewing the past)."""
    _check_reveal(principal, reveal)
    out = []
    for rec in records:
        if at_ply is not None and rec.ply >= at_ply:
            continue
        ev = view_event(rec, principal, reveal=reveal, at_ply=at_ply)
        if ev is not None:
            out.append(ev)
    return out


def since_my_turn(records: Iterable[EventRecord], movers: Mapping[int, int | None],
                  principal: Principal, *, reveal: bool = False,
                  at_ply: int | None = None) -> list[Event]:
    """Filtered events after the principal's last committed ply.
    movers: {ply: seat that moved}. No such ply yet -> every event; a
    principal without seats (spectator) gets the last ply's events."""
    recs = [r for r in records if at_ply is None or r.ply < at_ply]
    plies = [p for p in movers if at_ply is None or p < at_ply]
    seats = principal.seats
    if seats:
        mine = [p for p in plies if movers[p] is not None and movers[p] in seats]
        start = max(mine) + 1 if mine else 0
    else:
        start = max(plies) if plies else 0
    return filter_events([r for r in recs if r.ply >= start], principal,
                         reveal=reveal, at_ply=at_ply)


# ------------------------------------------------------------- move views

def hook_viewer(principal: Principal, mover: int | None = None) -> int | None:
    """The viewer passed to game hooks for a principal: None (no seats),
    its seat, or for a union view the mover's seat if held, else its
    lowest seat (never a seat it does not hold)."""
    seats = viewer_seats(principal)
    if not seats:
        return None
    if mover is not None and mover in seats:
        return int(mover)
    return min(seats)


def move_visible(visibility: Any, mover: int | None, principal: Principal, *,
                 revealed: bool = False, reveal: bool = False) -> bool:
    """Whether the principal sees a move of this visibility. revealed: a 'reveal_later' move whose reveal ply has passed."""
    if _check_reveal(principal, reveal):
        return True
    vis = normalize_visibility(visibility)
    if vis == "public":
        return True
    if vis == "reveal_later":
        return revealed or (mover is not None and mover in principal.seats)
    if vis == "omniscient":
        return False
    return bool(principal.seats & set(vis["seats"]))


def move_view(hooks: Hooks, state: Any, move: Any, principal: Principal, *,
              mover: int | None = None, visibility: Any = None, revealed: bool = False,
              reveal: bool = False, form: str = "long",
              seat_label: Callable[[int | None], str] = default_seat_label
              ) -> dict[str, Json]:
    """Every outward copy of a move (history, log, last_move, policy panel,
    program observe messages): {move, notation, label} if visible to the
    principal, else the stub {kind: 'move', redacted: True, label}.
    state is the state BEFORE the move; mover defaults to its
    current_player and visibility to hooks.move_visibility(state, move)."""
    if mover is None:
        mover = int(state.current_player)
    seat = None if mover == CHANCE_PLAYER else int(mover)
    vis = hooks.move_visibility(state, move) if visibility is None else visibility
    if not move_visible(vis, seat, principal, revealed=revealed, reveal=reveal):
        return {"kind": "move", "redacted": True,
                "label": f"{seat_label(seat)} acts in {state.phase}"}
    viewer = hook_viewer(principal, seat)
    label = hooks.describe_move(state, move, viewer, form)
    notation = hooks.notation(state, move, viewer)
    try:
        mj = move_to_json(move)
    except TypeError as e:
        raise EngineError(f"move {move!r} is not JSON-encodable: {e}") from None
    return {"move": mj, "notation": label if notation is None else notation,
            "label": label}


# ----------------------------------------------------------------- EventLog

class EventLog:
    """The session's event store: collects each committed ply, applies
    reveals, truncates on undo, filters per principal.

    seqs are dense and deterministic (replaying the same plies yields the
    same records), so truncate() rewinds the counter."""

    def __init__(self, hooks: Hooks, *, trace_to_events: Callable[..., Any] | None = None,
                 reveal_ply: Callable[[Any, Any, Any], bool] | None = None,
                 omniscient_kinds: Iterable[str] | None = None,
                 chance_pause_ms: int = DEFAULT_CHANCE_PAUSE_MS,
                 seat_label: Callable[[int | None], str] = default_seat_label):
        raw = hooks.raw
        self.hooks = hooks
        self.trace_to_events = trace_to_events or getattr(raw, "trace_to_events", None)
        self.reveal_ply = reveal_ply or getattr(raw, "reveal_ply", None)
        kinds = omniscient_kinds if omniscient_kinds is not None else \
            getattr(raw, "omniscient_kinds", None)
        self.omniscient_kinds = frozenset(kinds or ())
        self.chance_pause_ms = int(chance_pause_ms)
        self.seat_label = seat_label
        self.records: list[EventRecord] = []
        self.movers: dict[int, int | None] = {}
        self.move_vis: dict[int, str | dict[str, Any]] = {}
        self.revealed_at: dict[int, int] = {}       # reveal_later move ply -> reveal ply

    @property
    def next_seq(self) -> int:
        return self.records[-1].seq + 1 if self.records else 0

    def record_ply(self, ply: int, prev: Any, move: Any, cur: Any,
                   trace: Sequence[Any] | None = None, *, mover: int | None = None,
                   visibility: Any = None) -> list[EventRecord]:
        """Collect ply `ply` (must be the next ply), append, apply reveals;
        returns the new records (as stored after any reveal)."""
        ply = int(ply)
        if self.movers and ply != max(self.movers) + 1:
            raise EngineError(f"EventLog.record_ply({ply}): expected ply "
                              f"{max(self.movers) + 1} (truncate first)")
        if mover is None:
            mover = int(prev.current_player)
        vis = normalize_visibility(self.hooks.move_visibility(prev, move)
                                   if visibility is None else visibility)
        new = collect_events(self.hooks, prev, move, cur, trace, ply=ply,
                             seq0=self.next_seq, mover=mover, visibility=vis,
                             trace_to_events=self.trace_to_events,
                             omniscient_kinds=self.omniscient_kinds,
                             chance_pause_ms=self.chance_pause_ms,
                             seat_label=self.seat_label)
        n0 = len(self.records)
        self.records.extend(new)
        self.movers[ply] = None if mover == CHANCE_PLAYER else int(mover)
        self.move_vis[ply] = vis
        if self._reveals(prev, move, cur):
            self._reveal(ply)
        return self.records[n0:]

    def _reveals(self, prev: Any, move: Any, cur: Any) -> bool:
        if self.reveal_ply is not None and self.reveal_ply(prev, move, cur):
            return True
        return bool(cur.is_terminal())

    def _reveal(self, ply: int) -> None:
        for p, v in self.move_vis.items():
            if v == "reveal_later" and p <= ply and p not in self.revealed_at:
                self.revealed_at[p] = ply
        for i, r in enumerate(self.records):
            if r.visibility == "reveal_later" and r.revealed_at is None and r.ply <= ply:
                self.records[i] = dataclasses.replace(r, revealed_at=ply)

    def truncate(self, ply: int) -> None:
        """Forget plies >= ply (undo / branch) and the reveals they made."""
        ply = int(ply)
        self.records = [r if r.revealed_at is None or r.revealed_at < ply
                        else dataclasses.replace(r, revealed_at=None)
                        for r in self.records if r.ply < ply]
        self.movers = {p: s for p, s in self.movers.items() if p < ply}
        self.move_vis = {p: v for p, v in self.move_vis.items() if p < ply}
        self.revealed_at = {p: r for p, r in self.revealed_at.items() if r < ply}

    def move_revealed(self, ply: int, at_ply: int | None = None) -> bool:
        """Whether the 'reveal_later' move of `ply` is revealed (as of the
        state after at_ply plies)."""
        r = self.revealed_at.get(int(ply))
        return r is not None and (at_ply is None or r < at_ply)

    def filter(self, principal: Principal, *, reveal: bool = False,
               at_ply: int | None = None) -> list[Event]:
        return filter_events(self.records, principal, reveal=reveal, at_ply=at_ply)

    def since_my_turn(self, principal: Principal, *, reveal: bool = False,
                      at_ply: int | None = None) -> list[Event]:
        return since_my_turn(self.records, self.movers, principal, reveal=reveal,
                             at_ply=at_ply)

    def events_of(self, ply: int) -> list[EventRecord]:
        return [r for r in self.records if r.ply == int(ply)]


__all__ = ["DEFAULT_CHANCE_PAUSE_MS", "VISIBILITIES", "EventRecord",
           "normalize_visibility", "default_seat_label", "trace_len", "trace_since",
           "collect_events", "event_visible", "principal_text", "view_event",
           "filter_events", "since_my_turn", "hook_viewer", "move_visible",
           "move_view", "EventLog"]

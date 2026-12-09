"""Interactive core types and the error model.

Every type is a frozen dataclass with to_json() -> dict (JSON primitives
only) and from_json(d), which validates `d` against the type's schema and
raises PlayError('bad_request') on mismatch. JSON exists only at the edge
(HTTP, CLI --json, subprocess, saves); inside, these objects are passed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

from bgrl.core.errors import BgrlError
from bgrl.play import jsonschema as _js

Json = Any
"""A JSON-compatible value (a move, a view_json section, ...)."""


# ---------------------------------------------------------------- errors

CODES: dict[str, tuple[int, int]] = {
    # code             (HTTP, CLI exit)       details
    "bad_request":     (400, 3),            # {field?}
    "unauthorized":    (403, 5),            # {}
    "not_found":       (404, 4),            # {what}
    "stale_version":   (409, 2),            # {snapshot}: current, for caller
    "not_awaited":     (409, 2),            # {awaiting}
    "illegal_move":    (422, 3),            # {move_ref}
    "ambiguous_move":  (422, 3),            # {candidates: [LegalMoveView.id]}
    "engine_error":    (500, 6),            # {crash_log}; session 'crashed'
}
"""One table for Python, HTTP and CLI."""

CLI_USAGE_EXIT = 1
"""CLI usage errors exit 1, not argparse's 2 (which collides with
stale_version / not_awaited)."""


class PlayError(BgrlError):
    """The one interactive error type; `code` is a key of CODES.

    A BgrlError whose context is `details`.
    """

    def __init__(self, code: str, message: str = "",
                 details: dict[str, Any] | None = None):
        if code not in CODES:
            raise ValueError(f"unknown PlayError code {code!r}")
        super().__init__(message or code, context=details)
        self.code = code
        self.message = message or code
        self.details: dict[str, Any] = self.context

    @property
    def http_status(self) -> int:
        return CODES[self.code][0]

    @property
    def cli_exit(self) -> int:
        return CODES[self.code][1]

    def to_json(self) -> dict[str, Any]:
        """The envelope {"error": {"code", "message", "details"}}."""
        return {"error": {"code": self.code, "message": self.message,
                          "details": _js.encode(self.details)}}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> PlayError:
        errs = _js.validate(d, ERROR_SCHEMA)
        if errs:
            raise PlayError("bad_request", "malformed error envelope: "
                            + "; ".join(errs[:3]))
        e = d["error"]
        return cls(e["code"], e["message"], e["details"])

    def __repr__(self) -> str:
        return f"PlayError({self.code!r}, {self.message!r}, {self.details!r})"


ERROR_SCHEMA: dict[str, Any] = {
    "$schema": _js.DIALECT,
    "title": "ErrorEnvelope",
    "type": "object",
    "properties": {"error": {
        "type": "object",
        "properties": {"code": {"type": "string", "enum": list(CODES)},
                       "message": {"type": "string"},
                       "details": {"type": "object"}},
        "required": ["code", "message", "details"],
        "additionalProperties": False}},
    "required": ["error"],
    "additionalProperties": False,
}


# ------------------------------------------------------------ JSON mixin

class _JsonType:
    """to_json / from_json / schema derived from the dataclass fields."""

    __slots__ = ()
    _schema_cache: ClassVar[dict[type, dict[str, Any]]] = {}

    def to_json(self) -> dict[str, Any]:
        return _js.encode(self)

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        s = _JsonType._schema_cache.get(cls)
        if s is None:
            s = _JsonType._schema_cache[cls] = _js.schema_for(cls)
        return s

    @classmethod
    def from_json(cls, d: Any):
        errs = _js.validate(d, cls.json_schema())
        if errs:
            first = errs[0].split(":", 1)[0]
            raise PlayError("bad_request",
                            f"invalid {cls.__name__}: " + "; ".join(errs[:3]),
                            {"field": first})
        return _js.decode(d, cls)


# ----------------------------------------------------------------- types

PrincipalKind = Literal["seat", "spectator", "spectator_seat", "host"]


@dataclass(frozen=True)
class Principal(_JsonType):
    """Who is asking. seat: its slot's seats; spectator: no seats (public
    view); spectator_seat: one seat, read-only; host: the seats of the
    slots it controls, may_reveal=True."""
    id: str
    kind: PrincipalKind
    seats: frozenset[int] = frozenset()
    may_reveal: bool = False

    @property
    def union_view(self) -> bool:
        """Several seats' private information merged (flagged in the
        snapshot)."""
        return len(self.seats) > 1

    @property
    def read_only(self) -> bool:
        return self.kind in ("spectator", "spectator_seat")


@dataclass(frozen=True)
class Playback(_JsonType):
    mode: Literal["manual", "auto"] = "manual"
    delay_ms: int = 600


@dataclass(frozen=True)
class Timeouts(_JsonType):
    startup_s: float = 10.0
    decide_s: float = 30.0
    game_s: float = 3600.0


@dataclass(frozen=True)
class SessionSettings(_JsonType):
    """Session creation settings (slots: controller strings, see
    play.controllers).

    keyframe_every None -> 1 with history on, 32 for API sessions.
    play_mode 'diagnostic' does not imply reveal.
    """
    spec: dict[str, Any] | None = None
    preset: str | None = None
    seed: int | None = None
    slots: tuple[str, ...] = ()
    temperatures: tuple[float | None, ...] = ()     # per slot, 0 = greedy
    play_mode: Literal["normal", "diagnostic"] = "normal"
    playback: Playback = field(default_factory=Playback)
    handoff: Literal["none", "curtain"] = "none"
    history: Literal["on", "off"] = "on"
    keyframe_every: int | None = None
    on_failure: tuple[Literal["forfeit", "random_move", "abandon"], ...] = ()
    timeouts: Timeouts = field(default_factory=Timeouts)


@dataclass(frozen=True)
class Awaiting(_JsonType):
    """Who the session waits for. In a SIMULTANEOUS phase `simultaneous` lists the external seats of the open round (each may
    submit, replace or withdraw until the round commits), `submitted` the
    ones holding a buffered submission (a public fact; the move is private)
    and, for kind 'external', `seats` the ones still to submit."""
    kind: Literal["external", "agent", "over", "crashed"]
    seats: tuple[int, ...] = ()
    thinking: bool = False
    simultaneous: tuple[int, ...] = ()
    submitted: tuple[int, ...] = ()


@dataclass(frozen=True)
class LegalMoveView(_JsonType):
    """One legal move as a principal sees it.

    id = 'm<k>', k = index in state.legal_moves() order; valid only with
    the snapshot version (mutators require it). anchor_paths: ordered
    click paths, () = action bar. hints: blocks_undo, select, widget,
    arrow, badge, detail.
    """
    id: str
    move: Json
    notation: str
    label: str
    group: str = ""
    anchor_paths: tuple[tuple[str, ...], ...] = ()
    hints: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Submission(_JsonType):
    """A buffered simultaneous-phase submission as its owner sees it:
    the seat and the chosen LegalMoveView's id / label / move.
    Only principals holding `seat` ever receive it."""
    seat: int
    id: str
    label: str
    move: Json = None


@dataclass(frozen=True)
class Event(_JsonType):
    """An event as a principal sees it: `text` is ALREADY that
    principal's text (public / by_seat / stub). visibility is 'public',
    'reveal_later', 'omniscient' or {'seats': [..]}. The unfiltered
    internal form is EventRecord (events.py)."""
    seq: int
    ply: int
    seat: int | None
    kind: str
    visibility: str | dict[str, Any]
    text: str
    auto: bool = False
    chance: bool = False
    data: dict[str, Any] = field(default_factory=dict)
    pause_ms: int | None = None
    redacted: bool = False


@dataclass(frozen=True)
class SlotView(_JsonType):
    slot: int
    seats: tuple[int, ...]
    controller_kind: str           # external | agent | bot | py
    label: str
    thinking: bool = False
    forfeited: bool = False


@dataclass(frozen=True)
class Over(_JsonType):
    """returns: {stream: [per seat]}; ranking: rank per seat (0 = best);
    reason e.g. 'terminal', 'truncated', 'resign:<slot>',
    'forfeit:<slot>'."""
    returns: dict[str, tuple[float, ...]]
    raw_outcome: Json = None
    ranking: tuple[int, ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class Capabilities(_JsonType):
    """Result of hooks.check_capabilities; a disabled
    capability carries a visible reason."""
    save_load: bool = True
    branch: bool = True
    normal_undo: bool = True
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Snapshot(_JsonType):
    """The session as one principal sees it (built by views.build_snapshot)."""
    version: int
    history_epoch: int
    ply: int
    head_ply: int
    play_mode: Literal["normal", "diagnostic"]
    spoiled: bool
    curtain: bool
    game: str
    spec_summary: str
    seed_fingerprint: str | None
    turn: int
    turn_unit: str
    phase: str | None
    prompt: str
    acting_seat: int | None
    awaiting: Awaiting
    slots: tuple[SlotView, ...]
    playback: Playback
    device: str
    view: dict[str, Any]
    legal: tuple[LegalMoveView, ...]
    since_my_turn: tuple[Event, ...]
    undo_depth: int
    over: Over | None
    text_format_version: int
    viewing_past: bool = False
    union_view: bool = False
    capabilities: Capabilities = field(default_factory=Capabilities)
    warnings: tuple[str, ...] = ()
    legal_seat: int | None = None                # the seat `legal` is for
    submitted: tuple[Submission, ...] = ()       # own buffered submissions


@dataclass(frozen=True)
class Observation(_JsonType):
    """A snapshot plus requested extra forms ('text', 'text_delta',
    'tensor')."""
    snapshot: Snapshot
    forms: dict[str, Any] = field(default_factory=dict)


SCHEMA_TYPES: tuple[type, ...] = (Principal, SessionSettings, Awaiting,
                                  LegalMoveView, Event, Snapshot,
                                  Observation)
"""Types whose schemas are committed under bgrl/play/schemas/."""


def all_schemas() -> dict[str, dict[str, Any]]:
    """{file stem: schema} for every committed schema file."""
    from bgrl.core.gamelog import GAMELOG_SCHEMA   # the format lives in core
    out = {cls.__name__: cls.json_schema() for cls in SCHEMA_TYPES}
    out["ErrorEnvelope"] = ERROR_SCHEMA
    out["GameLog"] = GAMELOG_SCHEMA
    return out


__all__ = ["Json", "CODES", "CLI_USAGE_EXIT", "PlayError", "ERROR_SCHEMA",
           "Principal", "PrincipalKind", "Playback", "Timeouts",
           "SessionSettings", "Awaiting", "LegalMoveView", "Submission", "Event",
           "SlotView", "Over", "Capabilities", "Snapshot", "Observation",
           "SCHEMA_TYPES", "all_schemas"]

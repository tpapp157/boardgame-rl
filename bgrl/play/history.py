"""Session history: plies, keyframes, variations, state_at.

History owns the HEAD state of a session and everything needed to rebuild
any earlier position of the main line:
  * plies: one PlyRecord per committed move (full, omniscient labels; the
    per-principal views are built from it by views.py / events.py);
  * keyframes: exact clones every `keyframe_every` plies (1 for interactive
    sessions, 32 for API sessions); state_at(k) = clone(nearest keyframe
    <= k) + replay of the logged engine moves with the trace ON, so the
    events of a replayed ply are the ones originally collected (T14);
  * variations: branch(k) moves the plies after k into a variation node (a
    PGN-like tree keyed by the absolute ply index where it diverges) and
    play continues from k. truncate(k) (undo) discards plies without
    keeping them, together with the variations hanging off them.
  * the EventLog of the main line, truncated with it.

Cursors are per client: state_at() is a pure read and History stores no
cursor. History does no locking; the Session's lock guards it.

MEMORY: a keyframe is a full clone (engine state + rng streams + trace), so
an interactive session holds head_ply + 1 clones. Clones of toy and card
games are a few KB; for a large engine raise keyframe_every (state_at then
replays up to keyframe_every - 1 plies). Variation plies keep their records
only (no keyframes).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from bgrl.core.errors import BgrlError, EngineError
from bgrl.core.game import CHANCE_PLAYER
from bgrl.core.gamelog import DIGEST_VERSION, digest, digest_kind, to_jsonable
from bgrl.core.play import commit
from bgrl.core.records import move_from_json, move_key, move_to_json
from bgrl.play.events import EventLog, EventRecord, trace_len, trace_since
from bgrl.play.hooks import Hooks
from bgrl.play.types import Json, PlayError

KEYFRAME_INTERACTIVE = 1
KEYFRAME_API = 32


# ----------------------------------------------------------------- records

@dataclass(frozen=True)
class PlyRecord:
    """One committed ply. seat is CHANCE_PLAYER (-1) for an explicit chance
    ply. move is the JSON form (core.records move_to_json); notation / label
    are the FULL forms (describe_move with viewer None) for the GameLog;
    phase is the phase BEFORE the move (redacted stubs name it).
    blocks_undo = state.last_ply_blocks_undo after the move. digest = the
    digest of the state AFTER the move. events: as collected at commit
    (the EventLog holds the current reveal state)."""
    ply: int
    seat: int
    slot: int | None
    controller_kind: str
    move: Json
    notation: str
    label: str
    phase: str = ""
    blocks_undo: bool = False
    events: tuple[EventRecord, ...] = ()
    agent_info: dict[str, Any] | None = None
    digest: dict[str, Any] | None = None

    def to_gamelog_ply(self) -> dict[str, Any]:
        """The GameLog plies[] entry (events are not stored: a load replays
        them)."""
        d: dict[str, Any] = {"ply": self.ply, "seat": self.seat, "slot": self.slot,
                             "controller_kind": self.controller_kind, "move": self.move,
                             "notation": self.notation, "label": self.label,
                             "phase": self.phase, "blocks_undo": self.blocks_undo}
        if self.digest is not None:
            d["digest"] = self.digest
        if self.agent_info is not None:
            d["agent_info"] = to_jsonable(self.agent_info)
        return d

    @classmethod
    def from_gamelog_ply(cls, p: Mapping[str, Any]) -> PlyRecord:
        """A record from a GameLog ply dict (variation plies on load)."""
        slot = p.get("slot")
        return cls(ply=int(p["ply"]), seat=int(p["seat"]),
                   slot=None if slot is None else int(slot),
                   controller_kind=str(p.get("controller_kind") or "external"),
                   move=p["move"], notation=str(p.get("notation") or ""),
                   label=str(p.get("label") or ""), phase=str(p.get("phase") or ""),
                   blocks_undo=bool(p.get("blocks_undo", False)),
                   agent_info=p.get("agent_info"), digest=p.get("digest"))


@dataclass
class Variation:
    """An abandoned line kept by branch(): its first ply has absolute index
    `start` (an alternative to main-line ply `start`); `variations` holds
    deeper alternatives keyed by absolute ply index, like the root."""
    start: int
    plies: list[PlyRecord]
    variations: dict[int, list[Variation]] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.plies)


def _variations_json(variations: Mapping[int, list[Variation]], k: int
                     ) -> list[list[dict[str, Any]]] | None:
    nodes = variations.get(k)
    if not nodes:
        return None
    return [_node_plies_json(n) for n in nodes]


def _node_plies_json(node: Variation) -> list[dict[str, Any]]:
    out = []
    for rec in node.plies:
        d = rec.to_gamelog_ply()
        v = _variations_json(node.variations, rec.ply)
        if v:
            d["variations"] = v
        out.append(d)
    return out


def _node_from_json(plies: Sequence[Mapping[str, Any]]) -> Variation:
    if not plies:
        raise PlayError("bad_request", "empty variation in GameLog", {"field": "variations"})
    recs = [PlyRecord.from_gamelog_ply(p) for p in plies]
    node = Variation(start=recs[0].ply, plies=recs)
    for p in plies:
        for sub in p.get("variations") or ():
            node.variations.setdefault(int(p["ply"]), []).append(_node_from_json(sub))
    return node


# ----------------------------------------------------------------- History

class History:
    """Main line + keyframes + variations + EventLog of one game.

    `state` is the live head state (trace ON); mutate it only through
    apply() / truncate() / branch()."""

    def __init__(self, hooks: Hooks, spec: Mapping[str, Any], seed: int, *,
                 game_cfg: Any = None, keyframe_every: int = KEYFRAME_INTERACTIVE,
                 event_log: EventLog | None = None):
        if int(keyframe_every) < 1:
            raise PlayError("bad_request", f"keyframe_every must be >= 1, got {keyframe_every}",
                            {"field": "keyframe_every"})
        self.hooks = hooks
        self.gm = hooks.gm
        self.spec = dict(spec)
        self.seed = int(seed)
        self.game_cfg = self.gm.config_cls() if game_cfg is None else game_cfg
        self.keyframe_every = int(keyframe_every)
        state = self.gm.new_state(dict(self.spec), self.seed, self.game_cfg)
        _trace_on(state)
        self.state = state
        self.digest_kind = digest_kind(state)
        self.digest_version = DIGEST_VERSION
        self.events = event_log if event_log is not None else EventLog(hooks)
        self.plies: list[PlyRecord] = []
        self._moves: list[Any] = []                  # engine moves of the main line
        self.variations: dict[int, list[Variation]] = {}
        self._keyframes: dict[int, Any] = {0: state.clone()}

    # ---- reading -----------------------------------------------------------
    @property
    def head_ply(self) -> int:
        return len(self.plies)

    def __len__(self) -> int:
        return len(self.plies)

    def __iter__(self) -> Iterator[PlyRecord]:
        return iter(self.plies)

    @property
    def keyframe_plies(self) -> list[int]:
        return sorted(self._keyframes)

    def engine_move(self, ply: int) -> Any:
        """The engine's own move object of main-line ply `ply`."""
        return self._moves[int(ply)]

    def check_ply(self, ply: int) -> int:
        ply = int(ply)
        if not 0 <= ply <= self.head_ply:
            raise PlayError("bad_request", f"ply {ply} out of [0, {self.head_ply}]",
                            {"field": "ply"})
        return ply

    def state_at(self, ply: int) -> Any:
        """A fresh state after `ply` main-line plies (pure read): a clone of
        the nearest keyframe <= ply plus a replay of the logged moves."""
        ply = self.check_ply(ply)
        if ply == self.head_ply:
            return self.state.clone()
        k = max(kf for kf in self._keyframes if kf <= ply)
        s = self._keyframes[k].clone()
        for i in range(k, ply):
            _apply(s, self.plies[i].seat, self._moves[i])
        return s

    def undo_depth(self, seats: frozenset[int] | set[int], *, diagnostic: bool) -> int:
        """Plies the holder of `seats` may undo: diagnostic -> head_ply; normal -> the trailing main-line plies that
        are all its own external plies without blocks_undo."""
        if diagnostic:
            return self.head_ply
        n = 0
        for rec in reversed(self.plies):
            if rec.seat in seats and rec.controller_kind == "external" and not rec.blocks_undo:
                n += 1
            else:
                break
        return n

    # ---- writing -----------------------------------------------------------
    def apply(self, move: Any, *, seat: int | None = None, slot: int | None = None,
              controller_kind: str = "external", agent_info: Mapping[str, Any] | None = None
              ) -> PlyRecord:
        """Commit `move` (the engine's own legal move) at the head; returns
        its PlyRecord. On any engine / hook failure the head state is
        restored to the position before the move and EngineError raised."""
        st = self.state
        mover = int(st.current_player) if seat is None else int(seat)
        ply = self.head_ply
        prev = st.clone()
        try:
            label = (self.hooks.describe_move(prev, move, None, "long")
                     if mover != CHANCE_PLAYER else f"chance: {move_to_json(move)!r}")
            nota = self.hooks.notation(prev, move, None) if mover != CHANCE_PLAYER else None
            mj = move_to_json(move)
        except BgrlError:
            raise
        except Exception as exc:  # noqa: BLE001 -- engine hooks are untrusted
            raise EngineError(f"describing move {move!r} raised {type(exc).__name__}: {exc}",
                              context={"ply": ply}) from exc
        mark = trace_len(st)
        try:
            _apply(st, mover, move)
            recs = self.events.record_ply(ply, prev, move, st, trace_since(st, mark),
                                          mover=mover)
            blocks = Hooks.last_ply_blocks_undo(st)
            dig = digest(st, self.digest_kind)
        except Exception as exc:
            self.state = prev
            self.events.truncate(ply)
            if isinstance(exc, EngineError):
                raise
            raise EngineError(f"ply {ply}: {type(exc).__name__}: {exc}",
                              context={"ply": ply, "move": mj}) from exc
        rec = PlyRecord(ply=ply, seat=mover, slot=slot, controller_kind=str(controller_kind),
                        move=mj, notation=label if nota is None else nota, label=label,
                        phase=str(prev.phase), blocks_undo=blocks, events=tuple(recs),
                        agent_info=None if agent_info is None else dict(agent_info),
                        digest=dig)
        self.plies.append(rec)
        self._moves.append(move)
        if (ply + 1) % self.keyframe_every == 0:
            self._keyframes[ply + 1] = st.clone()
        return rec

    def apply_logged(self, p: Mapping[str, Any]) -> PlyRecord:
        """Apply a GameLog ply dict (load): the engine's legal move matching
        p['move'] (by move_key) with the logged seat / slot / controller /
        agent_info. PlayError bad_request if it is not legal here."""
        seat = int(p["seat"])
        st = self.state
        if st.is_terminal() or int(st.current_player) != seat:
            raise PlayError("bad_request", f"GameLog ply {self.head_ply}: seat {seat} is not "
                            f"to move", {"field": "plies"})
        move = move_from_json(p["move"])
        if seat != CHANCE_PLAYER:
            key = move_key(move)
            legal = [m for m in st.legal_moves() if move_key(m) == key]
            if not legal:
                raise PlayError("bad_request", f"GameLog ply {self.head_ply}: move "
                                f"{p['move']!r} is not legal", {"field": "plies"})
            move = legal[0]
        slot = p.get("slot")
        return self.apply(move, seat=seat, slot=None if slot is None else int(slot),
                          controller_kind=str(p.get("controller_kind") or "external"),
                          agent_info=p.get("agent_info"))

    def _cut(self, ply: int) -> list[PlyRecord]:
        removed = self.plies[ply:]
        del self.plies[ply:]
        del self._moves[ply:]
        self._keyframes = {k: v for k, v in self._keyframes.items() if k <= ply}
        k = max(self._keyframes)
        s = self._keyframes[k].clone()
        for i in range(k, ply):
            _apply(s, self.plies[i].seat, self._moves[i])
        self.state = s
        self.events.truncate(ply)
        return removed

    def truncate(self, ply: int) -> list[PlyRecord]:
        """Undo: forget plies >= ply (NOT kept as a variation) and the
        variations that diverge after ply; restores state_at(ply) exactly
        (rng included). Returns the removed records."""
        ply = self.check_ply(ply)
        if ply == self.head_ply:
            return []
        removed = self._cut(ply)
        self.variations = {k: v for k, v in self.variations.items() if k <= ply}
        return removed

    def branch(self, ply: int) -> Variation | None:
        """Move the plies after `ply` (with their deeper variations) into a
        variation node at `ply` and continue from state_at(ply). None if
        there is nothing after `ply`."""
        ply = self.check_ply(ply)
        if ply == self.head_ply:
            return None
        node = Variation(start=ply, plies=list(self.plies[ply:]),
                         variations={k: v for k, v in self.variations.items() if k > ply})
        self.variations = {k: v for k, v in self.variations.items() if k <= ply}
        self.variations.setdefault(ply, []).append(node)
        self._cut(ply)
        return node

    # ---- variations ---------------------------------------------------------
    def list_variations(self) -> list[dict[str, Any]]:
        """[{at_ply, length, path}] depth-first; path = ((at_ply, index),
        ...) from the main line, for variation(path)."""
        out: list[dict[str, Any]] = []

        def walk(vars_: Mapping[int, list[Variation]], prefix: tuple) -> None:
            for k in sorted(vars_):
                for i, node in enumerate(vars_[k]):
                    path = prefix + ((k, i),)
                    out.append({"at_ply": k, "length": node.length, "path": path})
                    walk(node.variations, path)

        walk(self.variations, ())
        return out

    def variation(self, path: Sequence[Sequence[int]]) -> Variation:
        vars_: Mapping[int, list[Variation]] = self.variations
        node = None
        for k, i in path:
            try:
                node = vars_[int(k)][int(i)]
            except (KeyError, IndexError):
                raise PlayError("not_found", f"no variation at {list(path)}",
                                {"what": "variation"}) from None
            vars_ = node.variations
        if node is None:
            raise PlayError("not_found", "empty variation path", {"what": "variation"})
        return node

    def switch_variation(self, path: Sequence[Sequence[int]]) -> None:
        """Make the variation at `path` the main line (PGN
        'promote'): the main-line plies after its branch point, with their deeper variations, become a variation in its place, so
        switching back is the same call on the new path. A nested path
        switches one level at a time. Each level is checked on a clone
        first: a variation move that is no longer legal -> PlayError
        bad_request and the history is unchanged at that level."""
        steps = [(int(k), int(i)) for k, i in path]
        self.variation(steps)                       # whole path exists, else not_found
        for k, i in steps:
            self._switch_one(k, i)

    def _switch_one(self, k: int, i: int) -> None:
        node = self.variations[k][i]
        s = self.state_at(k)
        moves = []
        for rec in node.plies:
            mv = _logged_move(s, rec.seat, rec.move, rec.ply)
            _apply(s, rec.seat, mv)
            moves.append(mv)
        tail = Variation(start=k, plies=list(self.plies[k:]),
                         variations={kk: v for kk, v in self.variations.items() if kk > k})
        rest = {kk: list(v) for kk, v in self.variations.items() if kk <= k}
        rest[k].pop(i)
        if tail.plies:
            rest[k].insert(i, tail)
        if not rest[k]:
            del rest[k]
        self._cut(k)
        for rec, mv in zip(node.plies, moves):
            self.apply(mv, seat=rec.seat, slot=rec.slot, controller_kind=rec.controller_kind,
                       agent_info=rec.agent_info)
        self.variations = {**rest, **node.variations}

    # ---- GameLog -------------------------------------------------------------
    def to_gamelog_plies(self) -> list[dict[str, Any]]:
        """Main-line ply dicts with 'variations' (lists of ply-dict lists,
        nested) on the ply each one is an alternative to. Variations at the
        head (no main-line ply there yet) are not included: see
        head_variations_json()."""
        out = []
        for rec in self.plies:
            d = rec.to_gamelog_ply()
            v = _variations_json(self.variations, rec.ply)
            if v:
                d["variations"] = v
            out.append(d)
        return out

    def head_variations_json(self) -> list[list[dict[str, Any]]] | None:
        """Variations diverging at the head ply (after an undo / branch with
        no new move yet); a GameLog stores them under 'head_variations'."""
        return _variations_json(self.variations, self.head_ply)

    def attach_variations(self, plies: Sequence[Mapping[str, Any]],
                          head_variations: Sequence[Sequence[Mapping[str, Any]]] | None = None
                          ) -> None:
        """Restore variations from GameLog ply dicts (after the main line was
        replayed); entries beyond the replayed head are ignored."""
        for p in plies:
            k = int(p["ply"])
            if k > self.head_ply:
                break
            for sub in p.get("variations") or ():
                self.variations.setdefault(k, []).append(_node_from_json(sub))
        for sub in head_variations or ():
            self.variations.setdefault(self.head_ply, []).append(_node_from_json(sub))


# ----------------------------------------------------------------- helpers

def _trace_on(state: Any) -> None:
    if hasattr(state, "trace") and getattr(state, "trace") is None:
        try:
            state.trace = []
        except AttributeError:
            pass


def _logged_move(state: Any, seat: int, move_json: Any, ply: int) -> Any:
    """The engine move a logged (seat, JSON move) stands for in `state`;
    PlayError bad_request when it is not legal / not that seat's turn."""
    move = move_from_json(move_json)
    if int(seat) == CHANCE_PLAYER:
        return move
    if state.is_terminal() or int(state.current_player) != int(seat):
        raise PlayError("bad_request", f"ply {ply}: seat {seat} is not to move",
                        {"field": "path"})
    key = move_key(move)
    legal = [m for m in state.legal_moves() if move_key(m) == key]
    if not legal:
        raise PlayError("bad_request", f"ply {ply}: move {move_json!r} is not legal",
                        {"field": "path"})
    return legal[0]


def _apply(state: Any, seat: int, move: Any) -> None:
    if int(seat) == CHANCE_PLAYER:
        try:
            state.apply_chance(move)
        except BgrlError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise EngineError(f"apply_chance({move!r}) raised {type(exc).__name__}: {exc}",
                              context={"move": move}) from exc
    else:
        commit(state, move)


__all__ = ["KEYFRAME_INTERACTIVE", "KEYFRAME_API", "PlyRecord", "Variation", "History"]

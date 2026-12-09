"""Dead ends: positions with no legal move that are not the end of the game.

They appear when a move is split into several decisions and an early one
offers an option that cannot be completed. The position that fails is then
not the one to fix. This module takes a game that ran into a dead end,
looks for a shorter example, and finds the decision that offered the bad
option.

The searches work on clones, stay within one turn and stop at a budget, so
they can miss things. What they return is checked by replay.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from bgrl.core.errors import NoLegalMovesError
from bgrl.core.game import CHANCE_PLAYER
from bgrl.core.records import move_from_json, move_key, move_to_json

MAX_DEPTH = 12                 # decisions looked ahead within a turn
MAX_PATH = 50                  # the same for one random path
PROBES_PER_GAME = 5            # decisions of one game to look ahead from
PROBE_APPLIES = 100            # moves tried from one of them


class Budget:
    """Limits a search by applied moves and by time."""

    def __init__(self, applies: int, seconds: float = 5.0):
        self.applies = applies
        self.until = time.monotonic() + seconds

    def spend(self) -> bool:
        """Count one applied move; False when the budget is used up."""
        self.applies -= 1
        return self.applies >= 0 and time.monotonic() < self.until


@dataclass
class DeadEnd:
    """moves[:bad_ply] leads to the decision that offered the bad option
    moves[bad_ply]; after all moves there is no legal move in `phase`. With no
    moves, the starting position itself is the dead end."""
    phase: str
    spec: dict
    seed: int
    moves: list
    bad_ply: int = 0
    bad_phase: str = ""

    def fixture(self) -> tuple[dict, int, list]:
        """The position before the bad option, for GameHooks.fixture_states."""
        return self.spec, self.seed, self.moves[:self.bad_ply]

    def to_dict(self) -> dict:
        return {"phase": self.phase, "spec": self.spec, "seed": self.seed,
                "moves": [move_to_json(m) for m in self.moves], "bad_ply": self.bad_ply,
                "bad_phase": self.bad_phase}

    def describe(self) -> str:
        if not self.moves:
            return f"new_state({self.spec!r}, {self.seed}) already has no legal move"
        rest = self.moves[self.bad_ply + 1:]
        then = f" and then {rest!r}" if rest else ""
        return (f"the option {self.moves[self.bad_ply]!r}, offered at ply {self.bad_ply} in phase "
                f"{self.bad_phase!r}, cannot be completed\n"
                f"      position before it, as a GameHooks.fixture_states entry:\n"
                f"        {self.fixture()!r}\n"
                f"      to reproduce, play {self.moves[self.bad_ply]!r}{then}")


def stuck(state: Any) -> bool:
    """No legal move at a decision of an unfinished game."""
    return (not state.is_terminal() and state.current_player != CHANCE_PLAYER
            and len(state.legal_moves()) == 0)


def _apply(state: Any, move: Any) -> str | None:
    """Apply in place; the phase of the dead end it ran into, or None."""
    try:
        state.apply(move)
    except NoLegalMovesError as exc:            # raised by settle() inside apply()
        return str(exc.context.get("phase") or "")
    return str(state.phase) if stuck(state) else None


def _try(state: Any, move: Any) -> tuple[Any, str | None]:
    """(successor, dead-end phase); (None, None) when the engine fails in
    another way, which other checks report."""
    try:
        c = state.clone()
        return c, _apply(c, move)
    except Exception:  # noqa: BLE001 -- a broken engine must not stop the report
        return None, None


def _turn_goes_on(state: Any, turn: Any) -> bool:
    return (not state.is_terminal() and state.current_player != CHANCE_PLAYER
            and state.turn == turn)


def find(state: Any, budget: Budget, *, phase: str | None = None, depth: int = MAX_DEPTH
         ) -> tuple[list, str] | None:
    """(moves, phase) of the nearest dead end within this turn (breadth
    first), in `phase` if given; None when none was found."""
    level = [(state, [])]
    for _ in range(depth):
        below = []
        for s, path in level:
            for m in list(s.legal_moves()):
                if not budget.spend():
                    return None
                c, dead = _try(s, m)
                if dead is not None:
                    if phase is None or dead == phase:
                        return path + [m], dead
                elif c is not None and _turn_goes_on(c, state.turn):
                    below.append((c, path + [m]))
        level = below
    return None


def probe(state: Any, rng: np.random.Generator, budget: Budget) -> list | None:
    """Play each option of this decision, then random moves to the end of the
    turn. The moves that ran into a dead end, or None. Unlike `find`, it reaches
    the end of a long chain also when every decision has many options."""
    legal = list(state.legal_moves())
    for i in rng.permutation(len(legal)):
        s, path, options = state.clone(), [], [legal[i]]
        while options and len(path) < MAX_PATH:
            if not budget.spend():
                return None
            path.append(options[int(rng.integers(len(options)))])
            try:
                if _apply(s, path[-1]) is not None:
                    return path
                options = list(s.legal_moves()) if _turn_goes_on(s, state.turn) else []
            except Exception:  # noqa: BLE001 -- other checks report a broken engine
                break
    return None


def look_ahead(gm: Any, games: Sequence[tuple[dict, int, list]], rng: np.random.Generator, *,
               applies: int, seconds: float) -> list[DeadEnd]:
    """Dead ends that the games (spec, seed, moves) passed by: `probe` from a few
    random decisions of each. At most one per phase."""
    budget = Budget(applies, seconds)
    out: dict[str, DeadEnd] = {}
    for g in rng.permutation(len(games)):
        spec, seed, moves = games[g]
        if not moves:
            continue
        state = gm.new_state(dict(spec), seed, gm.config_cls())
        at = set(rng.integers(len(moves), size=PROBES_PER_GAME).tolist())
        for k in range(max(at) + 1):
            if k in at:
                part = Budget(min(PROBE_APPLIES, budget.applies), budget.until - time.monotonic())
                before = part.applies
                path = probe(state, rng, part)
                budget.applies -= before - max(part.applies, 0)
                if path is not None:
                    d = explain(gm, spec, seed, list(moves[:k]) + path)
                    if d is not None:
                        out.setdefault(d.phase, d)
                if budget.applies <= 0 or time.monotonic() >= budget.until:
                    return list(out.values())
            legal = {move_key(x): x for x in state.legal_moves()}
            if move_key(moves[k]) not in legal:     # the clones changed the game itself (T3)
                break
            state.apply(legal[move_key(moves[k])])
    return list(out.values())


def _all_dead(state: Any, turn: Any, budget: Budget, depth: int) -> bool:
    """Every way to go on ends in a dead end. False also means 'not known'."""
    for m in list(state.legal_moves()):
        if not budget.spend():
            return False
        c, dead = _try(state, m)
        if dead is not None:
            continue
        if c is None or depth <= 1 or not _turn_goes_on(c, turn) \
                or not _all_dead(c, turn, budget, depth - 1):
            return False
    return True


def _walk(gm: Any, spec: dict, seed: int, moves: Sequence[Any]) -> tuple[list, str | None]:
    """(states before every move that was applied, dead-end phase after the
    last one or None)."""
    try:
        state = gm.new_state(dict(spec), seed, gm.config_cls())
    except NoLegalMovesError as exc:
        return [], str(exc.context.get("phase") or "")
    if stuck(state):
        return [], str(state.phase)
    states = []
    for mv in moves:
        legal = {move_key(x): x for x in state.legal_moves()}
        if move_key(mv) not in legal:           # found on a clone that differs from the game (T3)
            break
        states.append(state.clone())
        dead = _apply(state, legal[move_key(mv)])
        if dead is not None:
            return states, dead
    states.append(state)
    return states, None


def dead_phase(gm: Any, spec: dict, seed: int, moves: Sequence[Any]) -> str | None:
    """The phase of the dead end that `moves` lead to (None: they do not)."""
    return _walk(gm, spec, seed, moves)[1]


def explain(gm: Any, spec: dict, seed: int, moves: Sequence[Any], *, applies: int = 4000,
            seconds: float = 5.0) -> DeadEnd | None:
    """The dead end of a game that failed after `moves` (plain engine moves):
    made shorter if possible, with the decision that offered the bad option.
    None when replaying the moves does not lead to one, nor a search from the
    last position (a planning bot may have met it in its own search)."""
    spec = dict(spec)
    states, phase = _walk(gm, spec, seed, moves)
    best = list(moves[:len(states)])
    if phase is None:
        hit = find(states[-1], Budget(applies, seconds))
        if hit is None:
            return None
        best, phase = list(moves) + hit[0], hit[1]
    else:
        budget = Budget(applies, seconds)
        for k, s in enumerate(states):
            if budget.applies <= 0 or k + 1 >= len(best):
                break
            # a share per position, so that a wide early one does not use it all
            part = Budget(min(200, budget.applies), seconds=max(0.0, budget.until
                                                                - time.monotonic()))
            before = part.applies
            hit = find(s, part, phase=phase, depth=min(MAX_DEPTH, len(best) - k - 1))
            budget.applies -= before - max(part.applies, 0)
            if hit is not None:
                best = best[:k] + hit[0]
                break
    states, again = _walk(gm, spec, seed, best)
    if again != phase:                          # clone() and replay disagree: keep the original
        best = list(moves)
        states, phase = _walk(gm, spec, seed, best)
        if phase is None:
            return None
    out = DeadEnd(phase, spec, int(seed), [move_from_json(move_to_json(m)) for m in best])
    budget = Budget(applies, seconds)
    for k in range(len(best) - 1, -1, -1):
        out.bad_ply, out.bad_phase = k, str(states[k].phase)
        if not _all_dead(states[k], states[k].turn, budget, MAX_DEPTH):
            break                               # another option works here: this one is bad
    return out


__all__ = ["Budget", "DeadEnd", "dead_phase", "explain", "find", "look_ahead", "probe", "stuck"]

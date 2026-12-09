"""Offer only options that can be completed.

When an action is played as a chain of decisions (build, then what, then
where), an early option is legal only if the rest of the chain has a legal
way to the end. `completable` adds this rule to an engine's legal_moves():

    class State:
        @completable
        def legal_moves(self):
            ...                         # the engine's own rules

Every option is tried on a clone with the engine's own apply() and
legal_moves(), and dropped when each way to go on ends at a decision without
a legal move. The search stops at the first way to finish.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable, Hashable
from typing import Any

from bgrl.core.errors import ConfigError, EngineError, NoLegalMovesError
from bgrl.core.game import CHANCE_PLAYER
from bgrl.core.rng import RngStreams

MAX_STEPS = 2000
ON_LIMIT = ("error", "keep")

_search = threading.local()    # .on: this thread is searching, so use the plain rules


class _Draw(BaseException):
    """The search reached a random draw. Not an Exception, so that an engine's
    own `except Exception` does not hide it."""


class _NoDraws(dict):
    """The random streams of a clone in the search: asking for one stops it."""

    def get(self, key: Any, default: Any = None) -> Any:
        raise _Draw

    __getitem__ = get


def _try(state: Any, move: Any) -> tuple[Any, str]:
    """(the clone after `move`, 'ok' | 'draw' | 'dead')."""
    c = state.clone()
    if isinstance(c, RngStreams):
        c._streams = _NoDraws()
    try:
        c.apply(move)
    except _Draw:
        return c, "draw"
    except NoLegalMovesError:                   # from settle() inside apply()
        return c, "dead"
    return c, "ok"


def completable(rules: Callable | None = None, *, only: Callable[[Any], bool] | None = None,
                can_finish: Callable[[Any], bool | None] | None = None,
                done: Callable[[Any], bool] | None = None,
                key: Callable[[Any], Hashable] | None = None,
                max_steps: int = MAX_STEPS, on_limit: str = "error") -> Callable:
    """Decorator for legal_moves(): drop options that cannot be completed.

    only(move)         the options to check; the others are kept as they are.
                       Default: all.
    can_finish(state)  a shortcut, asked after each step of the chain: True or
                       False when the engine can tell at once whether the chain
                       can be finished from here, None to search on.
    done(state)        the chain is finished. It always ends with the turn, when
                       another player is to act, at a chance node and at the
                       end of the game; give `done` when a turn has several
                       actions, so that the search stops after this one.
    key(state)         a hashable value that is equal only for positions with
                       the same ways to go on. Positions already checked in the
                       same call are then skipped, also when moves lead back to
                       them (undo).
    max_steps          most moves tried for one option. Beyond it: an
                       EngineError, or with on_limit='keep' the option stays.

    An option also stays when the chain reaches a random draw: the list of
    legal moves must not depend on it. The search sees draws from
    bgrl.core.rng.RngStreams only. With other random sources, or when a rule
    in the chain reads hidden information, stop before it with `done`."""
    if on_limit not in ON_LIMIT or max_steps < 1:
        raise ConfigError(f"completable: on_limit must be one of {ON_LIMIT} and max_steps at "
                          f"least 1, got {on_limit!r} and {max_steps!r}")

    def wrap(rules: Callable) -> Callable:
        @functools.wraps(rules)
        def legal_moves(self: Any) -> Any:
            moves = rules(self)
            if getattr(_search, "on", False) or len(moves) == 0:
                return moves
            known: dict[Hashable, bool] = {}
            _search.on = True
            try:
                return [m for m in moves
                        if (only is not None and not only(m)) or finishes(self, m, known)]
            finally:
                _search.on = False
        return legal_moves

    def finishes(start: Any, move: Any, known: dict[Hashable, bool]) -> bool:
        turn, player = start.turn, start.current_player

        def over(s: Any) -> bool:
            return bool(s.is_terminal() or s.current_player == CHANCE_PLAYER or s.turn != turn
                        or s.current_player != player or (done is not None and done(s)))

        seen: set[Hashable] = set()
        path: list[tuple[Any, Any, Hashable]] = [(start, iter((move,)), None)]
        steps = 0
        while path:
            state, left, _ = path[-1]
            m = next(left, path)                # `path`: no option left here
            if m is path:
                path.pop()
                continue
            steps += 1
            if steps > max_steps:
                if on_limit == "keep":
                    return True
                raise EngineError(
                    f"completable: {max_steps} moves tried without finding out whether the option "
                    f"can be completed. Give `done` or `can_finish`, `key` if moves can lead back "
                    f"to the same position, or on_limit='keep'",
                    context={"phase": str(getattr(start, "phase", "")), "turn": int(turn),
                             "move": repr(move)})
            c, end = _try(state, m)
            good = end == "draw" or over(c)     # also when a LATER decision has no legal move
            if not good and end == "dead":
                continue
            if not good and can_finish is not None:
                says = can_finish(c)
                if says is not None and not says:
                    continue
                good = bool(says)
            k = None
            if not good and key is not None:
                k = key(c)
                if k in seen or known.get(k) is False:
                    continue
                good = known.get(k, False)
                seen.add(k)
            if good:
                known.update((k, True) for _, _, k in path[1:] if key is not None)
                return True
            path.append((c, iter(c.legal_moves()), k))
        known.update((k, False) for k in seen)  # nothing reachable from here finishes
        return False

    return wrap if rules is None else wrap(rules)


__all__ = ["completable"]

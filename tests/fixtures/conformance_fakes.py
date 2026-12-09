"""Deliberately broken Goofspiel variants for the conformance kit tests.
Each breaks exactly ONE contract (the last one none):

  NONINJ       move_to_cell maps cards 1 and 2 to the same cell   -> T4
  FORCED       apply() does not settle (last round is forced)     -> T1
  CLONE_SHARED clone() shares the hands list with the original    -> T3
  STATIC_MOVES the static 'rules' tensor changes every round      -> T5
  BAD_RETURNS  the primary stream sums to 0.9                     -> T1
  CFG_FREE     new_state reads a free (non-'data') config field   -> T1b
  CFG_DATA     the same field marked cls='data'                   -> passes

Global randomness lives in its own file (conformance_globalrand.py), since
T2 scans the game's whole source file. Every module here defines its own
new_state so core.play.game_path finds 'fixtures.conformance_fakes:<NAME>'.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from bgrl.core.config import knob
from bgrl.core.game import GameModule, StreamSpec, tie_split
from bgrl.games import goofspiel as G


def _module(name: str, new_state: Any, encoder: Any = G.ENCODER, **kw: Any) -> GameModule:
    args = dict(
        name=name, max_seats=G.MAX_SEATS, outcome="ffa",
        streams=(StreamSpec("win", "prob"),
                 StreamSpec("margin", "real", scale=G.MARGIN_SCALE)),
        primary_stream="win", phases=(G.PHASE,), simultaneous_phases=(G.PHASE,),
        hidden_info=True, max_decisions_per_turn=G.MAX_SEATS,
        encoder=encoder, new_state=new_state,
        spec_generators={"default": G.spec_default, "small": G.spec_small},
        eval_specs=G.eval_specs, turn_unit="round", bots={"match": G.match_bot})
    args.update(kw)
    return GameModule(**args)


class _Keep:
    """clone() keeps the subclass (GoofspielState.clone builds the base)."""

    def clone(self):
        c = super().clone()
        c.__class__ = type(self)
        return c


# ---- T4: non-injective cells --------------------------------------------------
class NonInjEncoder(G.GoofspielEncoder):
    legal_cells = None           # force the derived path (move_to_cell)

    def move_to_cell(self, state, player, move):
        h, f = super().move_to_cell(state, player, move)
        return (h, 0) if f == 1 else (h, f)        # cards 1 and 2 share cell 0


def new_state_noninj(spec, seed, cfg=None):
    return G.GoofspielState(spec, seed)


NONINJ = _module("fake_noninj", new_state_noninj, NonInjEncoder(pointer=False))


# ---- T1: forced single-move states ----------------------------------------------
class ForcedState(_Keep, G.GoofspielState):
    def apply(self, move):
        self._apply_raw(move)                      # no settle()


def new_state_forced(spec, seed, cfg=None):
    s = G.GoofspielState(spec, seed)
    s.__class__ = ForcedState
    return s


FORCED = _module("fake_forced", new_state_forced)


# ---- T3: clone shares a list ------------------------------------------------------
class SharedCloneState(G.GoofspielState):
    def clone(self):
        c = super().clone()
        c.__class__ = SharedCloneState
        c.hands = self.hands                       # BUG: shared, not copied
        return c


def new_state_shared(spec, seed, cfg=None):
    s = G.GoofspielState(spec, seed)
    s.__class__ = SharedCloneState
    return s


CLONE_SHARED = _module("fake_clone_shared", new_state_shared)


# ---- T5: a static tensor that changes --------------------------------------------
class StaticMovesEncoder(G.GoofspielEncoder):
    def encode(self, state, player, view="infoset"):
        out = super().encode(state, player, view)
        out["rules"] = np.array([state.n_cards / G.K_MAX, state.round / G.K_MAX],
                                dtype=np.float32)
        return out


def new_state_static(spec, seed, cfg=None):
    return G.GoofspielState(spec, seed)


STATIC_MOVES = _module("fake_static_moves", new_state_static,
                       StaticMovesEncoder(pointer=False))


# ---- T1: returns not summing to 1 -------------------------------------------------
class BadReturnsState(_Keep, G.GoofspielState):
    def returns(self):
        r = super().returns()
        if r is not None:
            r["win"] = tie_split(np.asarray(self.points, dtype=np.float64)) * 0.9
        return r


def new_state_badret(spec, seed, cfg=None):
    s = G.GoofspielState(spec, seed)
    s.__class__ = BadReturnsState
    return s


BAD_RETURNS = _module("fake_bad_returns", new_state_badret)


# ---- T1b: a config field read by new_state -----------------------------------------
@dataclasses.dataclass(frozen=True)
class FreeCfg:
    prize_bonus: int = knob(0, doc="added to every prize (WRONGLY a free knob)")


@dataclasses.dataclass(frozen=True)
class DataCfg:
    prize_bonus: int = knob(0, cls="data", doc="added to every prize")


def new_state_cfg(spec, seed, cfg=None):
    s = G.GoofspielState(spec, seed)
    bonus = int(getattr(cfg, "prize_bonus", 0) or 0)
    s.prizes = [min(p + bonus, G.K_MAX) for p in s.prizes]
    return s


CFG_FREE = _module("fake_cfg_free", new_state_cfg, config_cls=FreeCfg)
CFG_DATA = _module("fake_cfg_data", new_state_cfg, config_cls=DataCfg)

FAKES = {"NONINJ": "T4", "FORCED": "T1", "CLONE_SHARED": "T3", "STATIC_MOVES": "T5",
         "BAD_RETURNS": "T1", "CFG_FREE": "T1b"}

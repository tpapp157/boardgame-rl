"""Deliberately broken game variants for the conformance checks T6 and
T9 - T13. Each breaks ONE contract, except the ones marked 'passes':

  LEAK_INFO      the infoset encoding shows the next (hidden) prize    -> T6
                 (simultaneous_phases=() so the leak is T6's, not T10's)
  PLANNER_PEEK   a planning=True bot reads the hidden prize order      -> T9
  PENDING_SHOWN  other seats' hands drop their pending bid             -> T10
  COMMIT_HIDDEN  the committed-seat count is not encoded               -> T10
  TIE_ARGMAX     ties on points go to the lowest seat (argmax)         -> T11
  SWAP_BAD       hooks.permute_seats is not invertible                 -> T11
  SWAP_OK        hooks.permute_seats on a seat-symmetric spec          -> passes
  SYM_OK         tic-tac-toe with an exact left-right mirror           -> passes
  SYM_BAD_INV    the mirror with a wrong inv_cell_fn                   -> T12
  SYM_NOT_EQUIV  enc_fn transposes while the state is mirrored         -> T12
  PRIV_IN_INFO   the privileged tensor also in the infoset view        -> T13
                 (validate_item rejects it too, so T4 / T5 / T7 fail)
  PRIV_ALTERS    the privileged view changes a shared tensor           -> T13

Like conformance_fakes.py: every module defines its own new_state (so
core.play.game_path finds 'fixtures.conformance_fakes2:<NAME>') and the
file never calls numpy's global random functions (T2 scans it).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from bgrl.core.game import GameHooks, GameModule, StreamSpec
from bgrl.games import goofspiel as G
from fixtures import tictactoe as TTT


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


def _keep(cls: type) -> Callable:
    def new_state(spec, seed, cfg=None):
        s = G.GoofspielState(spec, seed)
        s.__class__ = cls
        return s
    return new_state


class _Keep:
    def clone(self):
        c = super().clone()
        c.__class__ = type(self)
        return c


# ---- T6: hidden information in the infoset encoding ---------------------------
class LeakEncoder(G.GoofspielEncoder):
    def encode(self, state, player, view="infoset"):
        out = super().encode(state, player, view)
        nxt = state.round + 1
        if nxt < state.n_cards:                    # BUG: the next prize is hidden
            g = out["global"].copy()
            g[G.G_PRIZE + state.prizes[nxt] - 1] += 0.5
            out["global"] = g
        return out


def new_state_leak(spec, seed, cfg=None):
    return G.GoofspielState(spec, seed)


LEAK_INFO = _module("fake_leak_info", new_state_leak, LeakEncoder(pointer=False),
                    simultaneous_phases=())


# ---- T9: a planner reading hidden state ---------------------------------------
def peek_bot(state, rng):
    """Bids nearest to the NEXT prize, read from the hidden deck (BUG)."""
    del rng
    nxt = state.round + 1
    target = state.prizes[nxt] if nxt < state.n_cards else state.prize
    return min(state.legal_moves(), key=lambda c: (abs(c - target), c))


peek_bot.planning = True


def new_state_peek(spec, seed, cfg=None):
    return G.GoofspielState(spec, seed)


PLANNER_PEEK = _module("fake_planner_peek", new_state_peek,
                       bots={"match": G.match_bot, "peek": peek_bot})


# ---- T10: a pending bid shows ---------------------------------------------------
class PendingEncoder(G.GoofspielEncoder):
    def encode(self, state, player, view="infoset"):
        out = super().encode(state, player, view)
        g = out["global"].copy()
        n = state.num_players
        for j in range(1, n):
            s = (player + j) % n
            base = G.G_HANDS + (j - 1) * G.K_MAX - 1
            g[base + 1:base + 1 + G.K_MAX] = 0.0
            for c in state.hands[s]:               # BUG: hands, not public_hand
                g[base + c] = 1.0
        out["global"] = g
        return out


def new_state_pending(spec, seed, cfg=None):
    return G.GoofspielState(spec, seed)


PENDING_SHOWN = _module("fake_pending_shown", new_state_pending,
                        PendingEncoder(pointer=False))


# ---- T10: the committed count is not encoded -------------------------------------
class CommitHiddenEncoder(G.GoofspielEncoder):
    def encode(self, state, player, view="infoset"):
        out = super().encode(state, player, view)
        g = out["global"].copy()
        g[G.G_COMMITTED] = 0.0                     # BUG
        out["global"] = g
        return out


def new_state_commit(spec, seed, cfg=None):
    return G.GoofspielState(spec, seed)


COMMIT_HIDDEN = _module("fake_commit_hidden", new_state_commit,
                        CommitHiddenEncoder(pointer=False))


# ---- T11: ties broken by argmax --------------------------------------------------
class ArgmaxState(_Keep, G.GoofspielState):
    def returns(self):
        r = super().returns()
        if r is not None:
            win = np.zeros(self.num_players)
            win[int(np.argmax(self.points))] = 1.0  # BUG: ties go to the lowest seat
            r["win"] = win
        return r


TIE_ARGMAX = _module("fake_tie_argmax", _keep(ArgmaxState))


# ---- T11: seat-swap hook ---------------------------------------------------------
def permute_ok(spec, perm):
    """Goofspiel seats are symmetric: the spec does not change."""
    return dict(spec)


def permute_bad(spec, perm):
    out = dict(spec)
    if list(perm) != sorted(perm):                 # BUG: not invertible
        out["n_cards"] = G.K_MIN
    return out


def new_state_swap_ok(spec, seed, cfg=None):
    return G.GoofspielState(spec, seed)


def new_state_swap_bad(spec, seed, cfg=None):
    return G.GoofspielState(spec, seed)


SWAP_OK = _module("fake_swap_ok", new_state_swap_ok,
                  hooks=GameHooks(permute_seats=permute_ok))
SWAP_BAD = _module("fake_swap_bad", new_state_swap_bad,
                   hooks=GameHooks(permute_seats=permute_bad))


# ---- T12: symmetries on tic-tac-toe ------------------------------------------------
MIRROR = tuple(3 * (i // 3) + (2 - i % 3) for i in range(9))     # left-right
TRANSPOSE = tuple(3 * (i % 3) + i // 3 for i in range(9))


def _perm_rows(x: np.ndarray, m: tuple) -> np.ndarray:
    out = np.empty_like(x)
    for i, j in enumerate(m):
        out[j] = x[i]
    return out


def _enc_by(m):
    return lambda enc: {"board": _perm_rows(np.asarray(enc["board"]), m)}


def _cell_by(m):
    return lambda c: (int(c[0]), m[int(c[1])])


def mirror_state(state):
    s = state.clone()
    s.board = [state.board[MIRROR[i]] for i in range(9)]
    return s


@dataclass(frozen=True)
class Sym:
    enc_fn: Callable
    cell_fn: Callable
    inv_cell_fn: Callable
    state_fn: Callable | None = None


class SymEncoder(TTT.TTTEncoder):
    def __init__(self, kind: str):
        self.kind = kind

    def symmetries(self, spec):
        if self.kind == "ok":
            return [Sym(_enc_by(MIRROR), _cell_by(MIRROR), _cell_by(MIRROR), mirror_state)]
        if self.kind == "bad_inverse":                 # BUG: inverse is the transpose
            return [(_enc_by(MIRROR), _cell_by(MIRROR), _cell_by(TRANSPOSE))]
        # BUG: the encoding is transposed while state and cells are mirrored
        return [(_enc_by(TRANSPOSE), _cell_by(MIRROR), _cell_by(MIRROR), mirror_state)]


def new_state_ttt(spec, seed, cfg=None):
    return TTT.TTTState()


def _ttt(name: str, kind: str) -> GameModule:
    return GameModule(name=name, max_seats=2, outcome="ffa",
                      streams=(StreamSpec("win", "prob"),), phases=("move",),
                      hidden_info=False, encoder=SymEncoder(kind), new_state=new_state_ttt,
                      max_decisions_per_turn=1)


SYM_OK = _ttt("fake_sym_ok", "ok")
SYM_BAD_INV = _ttt("fake_sym_bad_inverse", "bad_inverse")
SYM_NOT_EQUIV = _ttt("fake_sym_not_equivariant", "not_equivariant")


# ---- T13: privileged tensors ------------------------------------------------------
class PrivInInfoEncoder(G.GoofspielEncoder):
    def encode(self, state, player, view="infoset"):
        out = super().encode(state, player, "privileged")
        if view == "infoset":                      # BUG: privileged tensor kept
            out["opp_bids"] = np.zeros_like(out["opp_bids"])
        return out


class PrivAltersEncoder(G.GoofspielEncoder):
    def encode(self, state, player, view="infoset"):
        out = super().encode(state, player, view)
        if view == "privileged":                   # BUG: changes a shared tensor
            g = out["global"].copy()
            g[G.G_COMMITTED] += 0.125
            out["global"] = g
        return out


def new_state_priv_info(spec, seed, cfg=None):
    return G.GoofspielState(spec, seed)


def new_state_priv_alters(spec, seed, cfg=None):
    return G.GoofspielState(spec, seed)


PRIV_IN_INFO = _module("fake_priv_in_info", new_state_priv_info,
                       PrivInInfoEncoder(pointer=False))
PRIV_ALTERS = _module("fake_priv_alters", new_state_priv_alters,
                      PrivAltersEncoder(pointer=False))

FAKES2 = {"LEAK_INFO": "T6", "PLANNER_PEEK": "T9", "PENDING_SHOWN": "T10",
          "COMMIT_HIDDEN": "T10", "TIE_ARGMAX": "T11", "SWAP_BAD": "T11",
          "SYM_BAD_INV": "T12", "SYM_NOT_EQUIV": "T12", "PRIV_IN_INFO": "T13",
          "PRIV_ALTERS": "T13"}
PASSING = ("SWAP_OK", "SYM_OK")

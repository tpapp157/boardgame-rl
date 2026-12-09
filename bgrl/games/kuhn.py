"""N-player Kuhn poker, N in {2, 3} -- a small benchmark game.

Rules (standard; Kuhn 1950, the 3p generalisation of Abou Risk &
Szafron): a deck of N+1 cards ranked 0..N, every seat antes 1 and gets one
card. One betting round in seat order 0..N-1; actions 'p' and 'b'. While
no one has bet, 'p' checks and 'b' bets 1. Once seat j has bet, each other
seat in turn (j+1, ..., j+N-1 mod N) answers 'b' (call 1) or 'p' (fold).
The game ends when every seat checked (showdown among all) or every other
seat answered the bet (showdown among the bettor and the callers; the
bettor wins if all fold). The highest card in the showdown takes the pot.
Ties are impossible.

Streams: 'win' (prob, primary: 1 for the pot winner) and 'chips'
(real, zero-sum: pot won minus chips put in; scale 2(N-1) = the largest
possible win, so |chips| / scale <= 1). raw_outcome {'chips'}.

EXPLICIT-CHANCE MODE: spec {'explicit_chance': True}
stops at the deal: current_player = CHANCE_PLAYER, phase = CHANCE_PHASE,
chance_outcomes() -> [(deal tuple, prob)], apply_chance(deal). Tree walks
(exact benchmarks, tests) use it; spec generators never emit it and
play_game refuses it. Default mode deals from rng_for('deal') in new_state.
Moves are the strings 'p' and 'b'.
"""

from __future__ import annotations

import functools
import itertools
import json
import math
from typing import Any

import numpy as np

from bgrl.core.errors import ConfigError, EngineError, SchemaError
from bgrl.core.game import (CHANCE_PHASE, CHANCE_PLAYER, EmptyGameConfig, GameHooks,
                            GameModule, StreamSpec)
from bgrl.games import kuhn_ui as ui
from bgrl.core.rng import RngStreams
from bgrl.core.schema import ActionSchema, HeadSpec, TensorSchema, TensorSpec
from bgrl.core.seats import offset_features

PHASE = "bet"
PASS, BET = "p", "b"
ACTIONS = (PASS, BET)
SPEC_KEYS = ("num_players", "explicit_chance")


def chips_scale(n: int) -> float:
    return 2.0 * (n - 1)


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------
class KuhnState(RngStreams):
    """GameState for N-player Kuhn poker."""

    def __init__(self, spec: dict, seed: int, n_default: int):
        unknown = sorted(set(spec) - set(SPEC_KEYS))
        if unknown:
            raise ConfigError(f"kuhn: unknown spec keys {unknown} (allowed {SPEC_KEYS})")
        n = spec.get("num_players", n_default)
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) != n_default:
            raise ConfigError(f"kuhn: this module plays num_players={n_default}, spec "
                              f"says {n!r}")
        super().__init__(seed)
        self.spec = dict(spec)
        self.num_players = int(n)
        self.explicit = bool(spec.get("explicit_chance", False))
        self.cards: list[int] | None = None
        self.history: list[str] = []
        self.contrib = [1] * self.num_players
        self.folded = [False] * self.num_players
        self.bettor: int | None = None
        self.last_ply_blocks_undo = False
        self.trace: list | None = None
        self._done = False
        if self.explicit:
            self.current_player = CHANCE_PLAYER
            self.phase = CHANCE_PHASE
        else:
            deck = self.rng_for("deal").permutation(self.num_players + 1)
            self._deal(tuple(int(c) for c in deck[:self.num_players]))

    def _deal(self, cards: tuple[int, ...]) -> None:
        self.cards = list(cards)
        self.current_player = 0
        self.phase = PHASE

    # ---- protocol ---------------------------------------------------------
    @property
    def turn(self) -> int:
        """Actions taken (turn_unit 'player_turn')."""
        return len(self.history)

    def is_terminal(self) -> bool:
        return self._done

    def legal_moves(self) -> list[str]:
        if self.current_player == CHANCE_PLAYER:
            raise EngineError("kuhn: legal_moves() at a chance node; use chance_outcomes()")
        return [] if self._done else list(ACTIONS)

    def apply(self, move: Any) -> None:
        if self._done:
            raise EngineError("kuhn: apply() on a terminal state")
        if self.current_player == CHANCE_PLAYER:
            raise EngineError("kuhn: apply() at a chance node; use apply_chance()")
        if move not in ACTIONS:
            raise EngineError(f"kuhn: illegal move {move!r} (legal {list(ACTIONS)})")
        n, p = self.num_players, self.current_player
        self.history.append(move)
        if self.bettor is None:
            if move == BET:
                self.bettor = p
                self.contrib[p] += 1
            elif len(self.history) == n:            # everyone checked
                return self._end()
            self.current_player = (p + 1) % n
            self.last_ply_blocks_undo = False
            return
        if move == BET:
            self.contrib[p] += 1
        else:
            self.folded[p] = True
        nxt = (p + 1) % n
        if nxt == self.bettor:                      # every other seat answered
            return self._end()
        self.current_player = nxt
        self.last_ply_blocks_undo = False

    def _end(self) -> None:
        live = [s for s in range(self.num_players) if not self.folded[s]]
        self.winner = max(live, key=lambda s: self.cards[s])
        self._done = True
        self.current_player = self.winner
        self.last_ply_blocks_undo = True            # showdown reveals cards
        if self.trace is not None:
            self.trace.append({"kind": "showdown", "live": live, "winner": self.winner,
                               "cards": [self.cards[s] for s in live]})

    def chips(self) -> np.ndarray:
        pot = sum(self.contrib)
        c = -np.asarray(self.contrib, dtype=np.float64)
        c[self.winner] += pot
        return c

    def returns(self) -> dict[str, np.ndarray] | None:
        if not self._done:
            return None
        win = np.zeros(self.num_players)
        win[self.winner] = 1.0
        return {"win": win, "chips": self.chips()}

    def raw_outcome(self) -> dict[str, np.ndarray] | None:
        return {"chips": self.chips()} if self._done else None

    def clone(self) -> KuhnState:
        c = KuhnState.__new__(KuhnState)
        self._copy_streams_into(c)
        for k, v in self.__dict__.items():
            if k.startswith("_rng") or k == "_streams":
                continue
            c.__dict__[k] = list(v) if isinstance(v, list) else (
                dict(v) if isinstance(v, dict) else v)
        return c

    # ---- explicit chance ------------------------------------------------------
    def chance_outcomes(self) -> list[tuple[tuple[int, ...], float]]:
        if self.current_player != CHANCE_PLAYER:
            raise EngineError("kuhn: chance_outcomes() at a decision node")
        deals = list(itertools.permutations(range(self.num_players + 1), self.num_players))
        return [(d, 1.0 / len(deals)) for d in deals]

    def apply_chance(self, outcome: Any) -> None:
        if self.current_player != CHANCE_PLAYER:
            raise EngineError("kuhn: apply_chance() at a decision node")
        d = tuple(int(c) for c in outcome)
        if len(d) != self.num_players or len(set(d)) != len(d) \
                or not all(0 <= c <= self.num_players for c in d):
            raise EngineError(f"kuhn: invalid deal {outcome!r}")
        self._deal(d)

    # ---- optional members ---------------------------------------------------
    def resample_hidden(self, player: int, rng: np.random.Generator) -> KuhnState:
        """Opponents' cards redealt from the cards `player` has not seen;
        the rng streams re-drawn (has_chance)."""
        c = self.clone()
        if c.cards is None:
            c.reseed(rng)
            return c
        unseen = [x for x in range(c.num_players + 1) if x != c.cards[player]]
        pick = [unseen[i] for i in rng.permutation(len(unseen))]
        j = 0
        for s in range(c.num_players):
            if s != player:
                c.cards[s] = pick[j]
                j += 1
        c.reseed(rng)
        return c

    def heuristic_value(self, player: int) -> dict[str, np.ndarray]:
        """From `player`'s information set only: P(own card beats the k
        still-live opponents) under uniform unseen cards, the rest of the win
        mass split over them; chips = win * pot - own stake (others: their
        share of the pot minus their stake)."""
        n = self.num_players
        live = [s for s in range(n) if not self.folded[s] and s != player]
        if self.cards is None:
            w = 1.0 / n
        elif self.folded[player]:
            w = 0.0
        elif not live:
            w = 1.0
        else:
            k = len(live)
            w = math.comb(self.cards[player], k) / math.comb(n, k)
        win = np.zeros(n)
        win[player] = w
        if live:
            win[live] = (1.0 - w) / len(live)
        elif w < 1.0:
            win[[s for s in range(n) if s != player]] = (1.0 - w) / (n - 1)
        pot = float(sum(self.contrib))
        chips = win * pot - np.asarray(self.contrib, dtype=np.float64)
        return {"win": win, "chips": chips}

    def state_digest(self) -> dict:
        return {"history": "".join(self.history), "current_player": self.current_player,
                "contrib": list(self.contrib), "dealt": self.cards is not None,
                "done": self._done}


def new_state2(spec: dict, seed: int, cfg: Any = None) -> KuhnState:
    return KuhnState(spec, seed, 2)


def new_state3(spec: dict, seed: int, cfg: Any = None) -> KuhnState:
    return KuhnState(spec, seed, 3)


def infoset_key(state: KuhnState, player: int) -> str:
    """Bench infoset id: player count, seat, own card, public history."""
    card = None if state.cards is None else state.cards[player]
    return json.dumps([state.num_players, player, card, "".join(state.history)],
                      separators=(",", ":"))


# ---------------------------------------------------------------------------
# encoder
# ---------------------------------------------------------------------------
class KuhnEncoder:
    """global = own card one-hot (N+1) | history one-hot (2N-1 positions x
    {p, b}) | own seat one-hot (N) | offset_features (N x 2). Head 'act'
    fixed (2,): cell 0 = 'p', 1 = 'b'."""

    def __init__(self, n: int):
        self.n = n
        self.h_len = 2 * n - 1
        self.g_card = 0
        self.g_hist = n + 1
        self.g_seat = self.g_hist + 2 * self.h_len
        self.g_off = self.g_seat + n
        self.size = self.g_off + 2 * n
        self.schema = TensorSchema(tensors=(TensorSpec("global", (self.size,), "float32",
                                                       role="global"),))
        self.actions = ActionSchema(heads=(HeadSpec("act", "fixed", (2,), source="global"),))
        self.encoder_version = f"kuhn-{n}p-1"
        self._off = offset_features(0, n, n).reshape(-1)

    def encode(self, state: KuhnState, player: int, view: str = "infoset"
               ) -> dict[str, np.ndarray]:
        if view not in ("infoset", "privileged"):
            raise SchemaError(f"kuhn: unknown view {view!r}")
        g = np.zeros(self.size, dtype=np.float32)
        if state.cards is not None:
            g[self.g_card + state.cards[player]] = 1.0
        for i, a in enumerate(state.history):
            g[self.g_hist + 2 * i + (a == BET)] = 1.0
        g[self.g_seat + player] = 1.0
        g[self.g_off:] = self._off
        return {"global": g}

    def move_to_cell(self, state: KuhnState, player: int, move: Any) -> tuple[int, int]:
        if move not in ACTIONS:
            raise EngineError(f"kuhn: {move!r} is not a move")
        return (0, ACTIONS.index(move))

    def legal_cells(self, state: KuhnState, player: int) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(2, dtype=np.int8), np.arange(2, dtype=np.int32)


# ---------------------------------------------------------------------------
# bots, specs, modules
# ---------------------------------------------------------------------------
def honest_bot(state: KuhnState, rng: np.random.Generator) -> str:
    """Bet / call with the top card, otherwise check / fold. Deterministic."""
    del rng
    return BET if state.cards[state.current_player] == state.num_players else PASS


def spec_default(n: int, rng: np.random.Generator, params: dict, cfg: Any) -> dict:
    return {"num_players": n}


def eval_specs(n: int, cfg: Any) -> dict[str, list[dict]]:
    return {"default": [{"num_players": n}]}


def _module(n: int, new_state: Any) -> GameModule:
    return GameModule(
        name=f"kuhn{n}", max_seats=n, outcome="ffa",
        streams=(StreamSpec("win", "prob"), StreamSpec("chips", "real", scale=chips_scale(n))),
        primary_stream="win", phases=(PHASE,), hidden_info=True, has_chance=True,
        max_decisions_per_turn=1, encoder=KuhnEncoder(n), new_state=new_state,
        spec_generators={"default": functools.partial(spec_default, n)},
        eval_specs=functools.partial(eval_specs, n),
        turn_unit="player_turn", config_cls=EmptyGameConfig,
        bots={"honest": honest_bot},
        hooks=GameHooks(describe_move=ui.describe_move, notation=ui.notation,
                        move_visibility=ui.move_visibility,
                        trace_to_events=ui.trace_to_events, view_json=ui.view_json,
                        prompt=ui.prompt))


KUHN2 = _module(2, new_state2)
KUHN3 = _module(3, new_state3)

__all__ = ["KUHN2", "KUHN3", "KuhnState", "KuhnEncoder", "new_state2", "new_state3",
           "infoset_key", "honest_bot", "chips_scale", "PASS", "BET"]

"""2-player Leduc hold'em -- a small benchmark game.

Rules (standard; Southey et al. 2005): a
deck of 6 cards, ids 0..5, rank = id // 2 (J, Q, K; two suits). Each seat
antes 1 and gets one private card. Two betting rounds; seat 0 acts first
in both. Raise size 2 in round 1 and 4 in round 2, at most 2 raises per
round. Facing no bet: 'c' (check) or 'r' (raise); facing a bet: 'f'
(fold), 'c' (call) or 'r' (raise, while fewer than 2 raises this round).
Fold is not offered when there is nothing to call (dominated). A round
ends on any 'c' that is not the round's first action. One public card is
revealed between the rounds. Showdown: a pair with the public card wins,
else the higher rank; equal ranks split the pot.

Streams: 'win' (prob, primary; a split pot gives 0.5 each) and
'chips' (real, zero-sum: pot share minus chips put in; scale 13 = the
largest possible win, 1 + 2 + 2 + 4 + 4). raw_outcome {'chips'}.

EXPLICIT-CHANCE MODE: spec {'explicit_chance': True} stops
at both chance events: the deal (outcome = (card0, card1), 30 ordered
pairs of ids, prob 1/30 each) and the public card (outcome = card id, 4
remaining, 1/4 each). Default mode draws the whole deal (both private
cards and the pending public card) from rng_for('deal') in new_state.

infoset_key keys on RANKS (what the encoder sees): 288 decision infosets
in total. The literature's 936 counts suited card ids (6 private x 5
public); suits are strategically irrelevant (tests/unit/games/
test_leduc.py checks both counts).
"""

from __future__ import annotations

import itertools
import json
from typing import Any

import numpy as np

from bgrl.core.errors import ConfigError, EngineError, SchemaError
from bgrl.core.game import (CHANCE_PHASE, CHANCE_PLAYER, EmptyGameConfig, GameModule,
                            StreamSpec)
from bgrl.core.rng import RngStreams
from bgrl.core.schema import ActionSchema, HeadSpec, TensorSchema, TensorSpec
from bgrl.core.seats import offset_features

PHASE = "bet"
FOLD, CALL, RAISE = "f", "c", "r"
ACTIONS = (FOLD, CALL, RAISE)          # head cell order [fold, call/check, raise]
SPEC_KEYS = ("num_players", "explicit_chance")
N_CARDS = 6
N_RANKS = 3
RAISE_SIZE = (2, 4)
MAX_RAISES = 2
MAX_ROUND_ACTIONS = 4                  # 'crrc'
CHIPS_SCALE = 13.0


def rank(card: int) -> int:
    return int(card) // 2


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------
class LeducState(RngStreams):
    """GameState for 2-player Leduc hold'em."""

    def __init__(self, spec: dict, seed: int):
        unknown = sorted(set(spec) - set(SPEC_KEYS))
        if unknown:
            raise ConfigError(f"leduc: unknown spec keys {unknown} (allowed {SPEC_KEYS})")
        n = spec.get("num_players", 2)
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) != 2:
            raise ConfigError(f"leduc: plays num_players=2, spec says {n!r}")
        super().__init__(seed)
        self.spec = dict(spec)
        self.num_players = 2
        self.explicit = bool(spec.get("explicit_chance", False))
        self.cards: list[int] | None = None
        self.public: int | None = None          # revealed public card id
        self._pending_public: int | None = None  # default mode: pre-drawn
        self.round = 0
        self.history: list[list[str]] = [[], []]
        self.contrib = [1, 1]
        self.raises = 0
        self.folded: int | None = None
        self.win: np.ndarray | None = None
        self.last_ply_blocks_undo = False
        self.trace: list | None = None
        self._done = False
        if self.explicit:
            self.current_player = CHANCE_PLAYER
            self.phase = CHANCE_PHASE
        else:
            deck = self.rng_for("deal").permutation(N_CARDS)
            self._pending_public = int(deck[2])
            self._deal((int(deck[0]), int(deck[1])))

    def _deal(self, cards: tuple[int, int]) -> None:
        self.cards = list(cards)
        self.current_player = 0
        self.phase = PHASE

    # ---- protocol ---------------------------------------------------------
    @property
    def turn(self) -> int:
        """Actions taken (turn_unit 'player_turn')."""
        return len(self.history[0]) + len(self.history[1])

    @property
    def game_time(self) -> float:
        """Betting rounds, plus a part that grows with the actions of this one."""
        k = len(self.history[self.round])
        return self.round + k / (k + 4)

    def is_terminal(self) -> bool:
        return self._done

    def facing_bet(self) -> bool:
        p = self.current_player
        return self.contrib[p] < self.contrib[1 - p]

    def legal_moves(self) -> list[str]:
        if self.current_player == CHANCE_PLAYER:
            raise EngineError("leduc: legal_moves() at a chance node; use chance_outcomes()")
        if self._done:
            return []
        out = [FOLD, CALL] if self.facing_bet() else [CALL]
        if self.raises < MAX_RAISES:
            out.append(RAISE)
        return out

    def apply(self, move: Any) -> None:
        if self._done:
            raise EngineError("leduc: apply() on a terminal state")
        if self.current_player == CHANCE_PLAYER:
            raise EngineError("leduc: apply() at a chance node; use apply_chance()")
        legal = self.legal_moves()
        if move not in legal:
            raise EngineError(f"leduc: illegal move {move!r} (legal {legal})")
        p = self.current_player
        h = self.history[self.round]
        h.append(move)
        self.last_ply_blocks_undo = False
        if move == FOLD:
            self.folded = p
            return self._end()
        if move == RAISE:
            self.raises += 1
            self.contrib[p] = self.contrib[1 - p] + RAISE_SIZE[self.round]
            self.current_player = 1 - p
            return
        self.contrib[p] = self.contrib[1 - p]
        if len(h) == 1:                             # opening check
            self.current_player = 1 - p
            return
        if self.round == 1:
            return self._end()
        self.round = 1
        self.raises = 0
        if self.explicit:
            self.current_player = CHANCE_PLAYER
            self.phase = CHANCE_PHASE
        else:
            self._reveal(self._pending_public)

    def _reveal(self, card: int) -> None:
        self.public = int(card)
        self._pending_public = None
        self.current_player = 0
        self.phase = PHASE
        self.last_ply_blocks_undo = True            # reveals the public card
        if self.trace is not None:
            self.trace.append({"kind": "public", "card": self.public})

    def _end(self) -> None:
        win = np.zeros(2)
        if self.folded is not None:
            win[1 - self.folded] = 1.0
        else:
            s = [self._strength(q) for q in range(2)]
            win[:] = [0.5, 0.5] if s[0] == s[1] else ([1.0, 0.0] if s[0] > s[1] else [0.0, 1.0])
            self.last_ply_blocks_undo = True        # showdown reveals cards
        self.win = win
        self._done = True
        self.current_player = int(np.argmax(win))
        if self.trace is not None:
            self.trace.append({"kind": "end", "folded": self.folded, "cards": list(self.cards),
                               "public": self.public, "win": win.tolist()})

    def _strength(self, q: int) -> int:
        r = rank(self.cards[q])
        return 10 + r if r == rank(self.public) else r

    def chips(self) -> np.ndarray:
        pot = float(sum(self.contrib))
        return self.win * pot - np.asarray(self.contrib, dtype=np.float64)

    def returns(self) -> dict[str, np.ndarray] | None:
        if not self._done:
            return None
        return {"win": self.win.copy(), "chips": self.chips()}

    def raw_outcome(self) -> dict[str, np.ndarray] | None:
        return {"chips": self.chips()} if self._done else None

    def clone(self) -> LeducState:
        c = LeducState.__new__(LeducState)
        self._copy_streams_into(c)
        for k, v in self.__dict__.items():
            if k.startswith("_rng") or k == "_streams":
                continue
            c.__dict__[k] = v
        c.cards = None if self.cards is None else list(self.cards)
        c.history = [list(self.history[0]), list(self.history[1])]
        c.contrib = list(self.contrib)
        c.spec = dict(self.spec)
        c.win = None if self.win is None else self.win.copy()
        c.trace = None if self.trace is None else list(self.trace)
        return c

    # ---- explicit chance ------------------------------------------------------
    def chance_outcomes(self) -> list[tuple[Any, float]]:
        if self.current_player != CHANCE_PLAYER:
            raise EngineError("leduc: chance_outcomes() at a decision node")
        if self.cards is None:
            deals = list(itertools.permutations(range(N_CARDS), 2))
            return [(d, 1.0 / len(deals)) for d in deals]
        rest = [c for c in range(N_CARDS) if c not in self.cards]
        return [(c, 1.0 / len(rest)) for c in rest]

    def apply_chance(self, outcome: Any) -> None:
        if self.current_player != CHANCE_PLAYER:
            raise EngineError("leduc: apply_chance() at a decision node")
        if self.cards is None:
            try:
                d = tuple(int(c) for c in outcome)
            except (TypeError, ValueError):
                raise EngineError(f"leduc: invalid deal {outcome!r}") from None
            if len(d) != 2 or d[0] == d[1] or not all(0 <= c < N_CARDS for c in d):
                raise EngineError(f"leduc: invalid deal {outcome!r}")
            return self._deal(d)
        if isinstance(outcome, bool) or not isinstance(outcome, (int, np.integer)) \
                or not 0 <= int(outcome) < N_CARDS or int(outcome) in self.cards:
            raise EngineError(f"leduc: invalid public card {outcome!r}")
        self._reveal(int(outcome))

    # ---- optional members ---------------------------------------------------
    def resample_hidden(self, player: int, rng: np.random.Generator) -> LeducState:
        """The opponent's card and a not-yet-revealed (pre-drawn) public
        card redrawn from the cards `player` has not seen; the rng streams
        re-drawn (has_chance)."""
        c = self.clone()
        if c.cards is None:
            c.reseed(rng)
            return c
        seen = {c.cards[player]} | ({c.public} if c.public is not None else set())
        unseen = [x for x in range(N_CARDS) if x not in seen]
        pick = [unseen[i] for i in rng.permutation(len(unseen))]
        c.cards[1 - player] = pick[0]
        if c._pending_public is not None:
            c._pending_public = pick[1]
        c.reseed(rng)
        return c

    def heuristic_value(self, player: int) -> dict[str, np.ndarray]:
        """From `player`'s information set only: showdown equity against a
        uniform unseen opponent card (and public card, if not yet out);
        chips = win * pot - stake."""
        win = np.full(2, 0.5)
        if self.cards is not None:
            if self.folded is not None:
                w = 0.0 if self.folded == player else 1.0
            else:
                own = self.cards[player]
                seen = {own} | ({self.public} if self.public is not None else set())
                unseen = [x for x in range(N_CARDS) if x not in seen]
                tot, n = 0.0, 0
                for opp in unseen:
                    pubs = [self.public] if self.public is not None else \
                        [x for x in unseen if x != opp]
                    for pub in pubs:
                        a = 10 + rank(own) if rank(own) == rank(pub) else rank(own)
                        b = 10 + rank(opp) if rank(opp) == rank(pub) else rank(opp)
                        tot += 1.0 if a > b else (0.5 if a == b else 0.0)
                        n += 1
                w = tot / n
            win[player], win[1 - player] = w, 1.0 - w
        pot = float(sum(self.contrib))
        return {"win": win, "chips": win * pot - np.asarray(self.contrib, dtype=np.float64)}

    def state_digest(self) -> dict:
        return {"history": "|".join("".join(h) for h in self.history),
                "current_player": self.current_player, "contrib": list(self.contrib),
                "dealt": self.cards is not None, "public": self.public is not None,
                "done": self._done}


def new_state(spec: dict, seed: int, cfg: Any = None) -> LeducState:
    return LeducState(spec, seed)


def infoset_key(state: LeducState, player: int) -> str:
    """Bench infoset id: seat, own rank, public rank (None before the flop),
    public action history per round ('cr|rc')."""
    card = None if state.cards is None else rank(state.cards[player])
    pub = None if state.public is None else rank(state.public)
    hist = "|".join("".join(h) for h in state.history[:state.round + 1])
    return json.dumps([player, card, pub, hist], separators=(",", ":"))


# ---------------------------------------------------------------------------
# encoder
# ---------------------------------------------------------------------------
class LeducEncoder:
    """global = own rank one-hot (3) | public card (4: none + 3 ranks) |
    round one-hot (2) | action history (2 rounds x 4 positions x {call,
    raise}) | pot / 13 (in [2/13, 2]) | own seat one-hot (2) | offset_features (2 x 2).
    Head 'act' fixed (3,): cell 0 = fold, 1 = call/check, 2 = raise."""

    def __init__(self) -> None:
        self.g_card = 0
        self.g_pub = 3
        self.g_round = 7
        self.g_hist = 9
        self.g_pot = self.g_hist + 2 * MAX_ROUND_ACTIONS * 2
        self.g_seat = self.g_pot + 1
        self.g_off = self.g_seat + 2
        self.size = self.g_off + 4
        self.schema = TensorSchema(tensors=(TensorSpec("global", (self.size,), "float32",
                                                       role="global"),))
        self.actions = ActionSchema(heads=(HeadSpec("act", "fixed", (3,), source="global"),))
        self.encoder_version = "leduc-1"
        self._off = offset_features(0, 2, 2).reshape(-1)

    def encode(self, state: LeducState, player: int, view: str = "infoset"
               ) -> dict[str, np.ndarray]:
        if view not in ("infoset", "privileged"):
            raise SchemaError(f"leduc: unknown view {view!r}")
        g = np.zeros(self.size, dtype=np.float32)
        if state.cards is not None:
            g[self.g_card + rank(state.cards[player])] = 1.0
        g[self.g_pub + (0 if state.public is None else 1 + rank(state.public))] = 1.0
        g[self.g_round + state.round] = 1.0
        for r, h in enumerate(state.history):
            for i, a in enumerate(h):
                if a != FOLD:
                    g[self.g_hist + (r * MAX_ROUND_ACTIONS + i) * 2 + (a == RAISE)] = 1.0
        g[self.g_pot] = sum(state.contrib) / CHIPS_SCALE
        g[self.g_seat + player] = 1.0
        g[self.g_off:] = self._off
        return {"global": g}

    def move_to_cell(self, state: LeducState, player: int, move: Any) -> tuple[int, int]:
        if move not in ACTIONS:
            raise EngineError(f"leduc: {move!r} is not a move")
        return (0, ACTIONS.index(move))

    def legal_cells(self, state: LeducState, player: int) -> tuple[np.ndarray, np.ndarray]:
        """Aligned with legal_moves()."""
        flat = np.asarray([ACTIONS.index(m) for m in state.legal_moves()], dtype=np.int32)
        return np.zeros(len(flat), dtype=np.int8), flat


# ---------------------------------------------------------------------------
# bots, specs, module
# ---------------------------------------------------------------------------
def honest_bot(state: LeducState, rng: np.random.Generator) -> str:
    """Raise (else call) with a pair or a king, call / check with a queen,
    otherwise check / fold. Deterministic."""
    del rng
    p = state.current_player
    r = rank(state.cards[p])
    legal = state.legal_moves()
    pair = state.public is not None and rank(state.public) == r
    if pair or r == 2:
        return RAISE if RAISE in legal else CALL
    if r == 1 or not state.facing_bet():
        return CALL
    return FOLD


def spec_default(rng: np.random.Generator, params: dict, cfg: Any) -> dict:
    return {"num_players": 2}


def eval_specs(cfg: Any) -> dict[str, list[dict]]:
    return {"default": [{"num_players": 2}]}


LEDUC = GameModule(
    name="leduc", max_seats=2, outcome="ffa",
    streams=(StreamSpec("win", "prob"), StreamSpec("chips", "real", scale=CHIPS_SCALE)),
    primary_stream="win", phases=(PHASE,), hidden_info=True, has_chance=True,
    max_decisions_per_turn=1, encoder=LeducEncoder(), new_state=new_state,
    spec_generators={"default": spec_default}, eval_specs=eval_specs,
    turn_unit="player_turn", config_cls=EmptyGameConfig,
    bots={"honest": honest_bot})

__all__ = ["LEDUC", "LeducState", "LeducEncoder", "new_state", "infoset_key", "rank",
           "honest_bot", "CHIPS_SCALE", "FOLD", "CALL", "RAISE", "ACTIONS"]

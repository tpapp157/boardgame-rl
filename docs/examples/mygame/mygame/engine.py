"""The rules of mygame, the bgrl tutorial game.

2-4 players. A face-down deck holds the cards 1-10, two of each. Public
piles each show a prize from 1 to 5. Each player holds a hidden hand.

On your turn, either
  play: put a card from your hand face up onto an open pile, then draw a
        card if the deck has any; or
  swap: discard your whole hand face up and draw as many new cards (only
        when the deck holds enough).

A pile with `pile_size` cards is decided: the player with the highest total
on it takes its prize (equal highest totals: nobody does). The pile is
cleared and shows a new prize while the prize supply lasts; after that it
closes. The game ends when every hand is empty or no pile is open. Piles
still in play then go to their leader. Your score is the sum of your prizes.

Moves are tuples: ("play", card, pile) and ("swap",).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from bgrl.core.errors import ConfigError, EngineError
from bgrl.core.game import settle, tie_split
from bgrl.core.rng import RngStreams

CARDS = tuple(range(1, 11))            # card values
COPIES = 2                             # copies of each value in the deck
PRIZES = (1, 2, 3, 4, 5) * 2           # the prize supply
MIN_PLAYERS, MAX_PLAYERS = 2, 4
MAX_HAND, MAX_PILES = 4, 4
PHASE = "main"
SWAP = ("swap",)

DEFAULT_SPEC = {"num_players": 2, "hand_size": 3, "piles": 3, "pile_size": 3}


def check_spec(spec: dict) -> dict:
    """The spec with defaults filled in; ConfigError for a bad spec."""
    unknown = sorted(set(spec) - set(DEFAULT_SPEC))
    if unknown:
        raise ConfigError(f"mygame: unknown spec keys {unknown}")
    s = {**DEFAULT_SPEC, **spec}
    limits = {"num_players": (MIN_PLAYERS, MAX_PLAYERS), "hand_size": (1, MAX_HAND),
              "piles": (1, MAX_PILES), "pile_size": (2, 5)}
    for key, (lo, hi) in limits.items():
        v = s[key]
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not lo <= v <= hi:
            raise ConfigError(f"mygame: spec {key}={v!r} must be an int in [{lo}, {hi}]")
        s[key] = int(v)
    return s


class State(RngStreams):
    """One position of mygame. RngStreams gives seeded random streams."""

    def __init__(self, spec: dict, seed: int):
        super().__init__(seed)
        self.spec = check_spec(spec)
        n = self.num_players = self.spec["num_players"]
        self.deck = Counter({c: COPIES for c in CARDS})   # face down: counts, no order
        self.prize_supply = list(PRIZES)
        self.hands = [Counter() for _ in range(n)]
        self.piles = [[] for _ in range(self.spec["piles"])]   # [(seat, card), ...]
        self.prizes = [self._draw_prize() for _ in self.piles]  # 0 = pile closed
        self.scores = [0] * n
        self.out = Counter()                               # public discards
        self.turn = 0
        self.current_player = 0
        self.phase = PHASE
        for seat in range(n):
            for _ in range(self.spec["hand_size"]):
                self.hands[seat][self._draw_card()] += 1
        settle(self, apply=self._apply_raw)
        self.last_ply_blocks_undo = False

    # ---- random draws (late: the deck has no stored order) ------------------
    # A draw shows a new card, so the move that caused it cannot be taken
    # back in interactive play (last_ply_blocks_undo).
    def _draw_card(self) -> int:
        cards = sorted(self.deck.elements())
        card = cards[int(self.rng_for("deck").integers(len(cards)))]
        self.deck[card] -= 1
        self.last_ply_blocks_undo = True
        return card

    def _draw_prize(self) -> int:
        if not self.prize_supply:
            return 0
        self.last_ply_blocks_undo = True
        i = int(self.rng_for("prize").integers(len(self.prize_supply)))
        return self.prize_supply.pop(i)

    # ---- the GameState protocol ------------------------------------------------
    def legal_moves(self) -> list[Any]:
        if self.is_terminal():
            return []
        hand = self.hands[self.current_player]
        moves = [("play", card, pile) for card in sorted(hand)
                 for pile, prize in enumerate(self.prizes) if prize]
        size = sum(hand.values())
        if 0 < size <= sum(self.deck.values()):
            moves.append(SWAP)
        return moves

    def apply(self, move: Any) -> None:
        self.last_ply_blocks_undo = False
        self._apply_raw(move)
        settle(self, apply=self._apply_raw)

    def _apply_raw(self, move: Any) -> None:
        move = tuple(move)
        if move not in self.legal_moves():
            raise EngineError(f"mygame: illegal move {move!r}")
        p = self.current_player
        hand = self.hands[p]
        if move == SWAP:
            k = sum(hand.values())
            self.out.update(hand)
            hand.clear()
            for _ in range(k):
                hand[self._draw_card()] += 1
        else:
            _, card, pile = move
            hand[card] -= 1
            if hand[card] == 0:
                del hand[card]
            self.piles[pile].append((p, card))
            if len(self.piles[pile]) == self.spec["pile_size"]:
                self._decide(pile, refill=True)
            if sum(self.deck.values()):
                hand[self._draw_card()] += 1
        self.turn += 1
        self._next_player()

    def _decide(self, pile: int, refill: bool) -> None:
        winner = self.leader(pile)
        if winner is not None:
            self.scores[winner] += self.prizes[pile]
        self.out.update(card for _, card in self.piles[pile])
        self.piles[pile] = []
        self.prizes[pile] = self._draw_prize() if refill else 0

    def _next_player(self) -> None:
        if self._game_over():
            for pile, prize in enumerate(self.prizes):
                if prize and self.piles[pile]:
                    self._decide(pile, refill=False)
            self.prizes = [0] * len(self.prizes)
            return
        n = self.num_players
        for step in range(1, n + 1):                       # skip empty hands
            seat = (self.current_player + step) % n
            if self.hands[seat]:
                self.current_player = seat
                return

    def _game_over(self) -> bool:
        return not any(self.hands) or not any(self.prizes)

    def is_terminal(self) -> bool:
        return self._game_over()

    def returns(self) -> dict[str, np.ndarray] | None:
        if not self.is_terminal():
            return None
        s = np.asarray(self.scores, dtype=np.float64)
        return {"win": tie_split(s), "margin": s - s.mean()}

    def clone(self) -> State:
        c = State.__new__(State)
        self._copy_streams_into(c)
        c.spec = dict(self.spec)
        c.num_players = self.num_players
        c.deck = Counter(self.deck)
        c.prize_supply = list(self.prize_supply)
        c.hands = [Counter(h) for h in self.hands]
        c.piles = [list(p) for p in self.piles]
        c.prizes = list(self.prizes)
        c.scores = list(self.scores)
        c.out = Counter(self.out)
        c.turn = self.turn
        c.current_player = self.current_player
        c.phase = self.phase
        c.last_ply_blocks_undo = self.last_ply_blocks_undo
        return c

    # ---- helpers and optional members -----------------------------------------
    def totals(self, pile: int) -> list[int]:
        """Each seat's total on a pile."""
        t = [0] * self.num_players
        for seat, card in self.piles[pile]:
            t[seat] += card
        return t

    def leader(self, pile: int) -> int | None:
        """The seat with the unique highest total on a pile, else None."""
        t = self.totals(pile)
        best = max(t)
        return t.index(best) if best > 0 and t.count(best) == 1 else None

    def raw_outcome(self) -> dict[str, np.ndarray] | None:
        if not self.is_terminal():
            return None
        return {"score": np.asarray(self.scores, dtype=np.float64)}

    def heuristic_value(self, player: int) -> dict[str, np.ndarray]:
        """Public information only: score plus the prizes each seat leads.
        Enables the framework's bot:greedy1."""
        del player
        v = np.asarray(self.scores, dtype=np.float64)
        for pile, prize in enumerate(self.prizes):
            lead = self.leader(pile)
            if prize and lead is not None:
                v[lead] += prize
        e = np.exp(v - v.max())
        return {"win": e / e.sum(), "margin": v - v.mean()}

    def state_digest(self) -> dict:
        """Public facts that change with every move. Saved games store it per
        move, so a corrupted save is caught at the move that differs."""
        return {"turn": self.turn, "player": self.current_player,
                "piles": [[list(x) for x in p] for p in self.piles],
                "prizes": list(self.prizes), "scores": list(self.scores),
                "hand_sizes": [sum(h.values()) for h in self.hands],
                "out": sorted(self.out.elements())}

    def resample_hidden(self, player: int, rng: np.random.Generator) -> State:
        """A state `player` cannot tell apart from this one: the other hands
        and the deck redrawn from the cards `player` has not seen."""
        c = self.clone()
        unseen = Counter(c.deck)
        for seat in range(c.num_players):
            if seat != player:
                unseen.update(c.hands[seat])
        pool = sorted(unseen.elements())
        order = [pool[i] for i in rng.permutation(len(pool))]
        for seat in range(c.num_players):
            if seat != player:
                k = sum(c.hands[seat].values())
                c.hands[seat] = Counter(order[:k])
                order = order[k:]
        c.deck = Counter(order)
        c.reseed(rng)                                   # future draws differ too
        return c


def new_state(spec: dict, seed: int, cfg: Any = None) -> State:
    return State(spec, seed)

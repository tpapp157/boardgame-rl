"""A minimal encoder for mygame: one global vector, one entity set.

  hand_x  (hand, 2)   one row per distinct card value in the player's hand:
                      [value / 10, copies / 2]
  global  (G,)        everything else, per-seat blocks in RELATIVE order
                      (slot 0 = the player being encoded)

Heads (every legal move gets its own cell):
  swap  fixed   (1,)                ("swap",)
  play  pointer ("hand", MAX_PILES)  ("play", card, pile): the card's row and
                                     the pile
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bgrl.core.errors import EngineError
from bgrl.core.schema import ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec
from bgrl.core.seats import offset_features, seat_map

from mygame.engine import MAX_HAND, MAX_PILES, MAX_PLAYERS, PRIZES, SWAP, State

N_CARDS = 20
G_SIZE = 3 * MAX_PILES + MAX_PILES * MAX_PLAYERS + 2 * MAX_PLAYERS + 2 + 2 * MAX_PLAYERS


def hand_rows(state: State, player: int) -> tuple[list[int], np.ndarray]:
    """The distinct card values in the hand, ascending, and their rows."""
    hand = state.hands[player]
    values = sorted(hand)
    x = np.array([[v / 10.0, hand[v] / 2.0] for v in values], dtype=np.float32)
    return values, x.reshape(len(values), 2)


def seat_features(state: State, player: int) -> np.ndarray:
    """Scores, hand sizes and offset features, per RELATIVE slot."""
    out = np.zeros((MAX_PLAYERS, 4), dtype=np.float32)
    for slot, seat in enumerate(seat_map(player, state.num_players)):
        out[slot, 0] = state.scores[seat] / 30.0
        out[slot, 1] = sum(state.hands[seat].values()) / MAX_HAND
    out[:, 2:] = offset_features(player, state.num_players, MAX_PLAYERS)
    return out


class BasicEncoder:
    schema = TensorSchema(
        tensors=(TensorSpec("hand_x", ("hand", 2), role="entities:hand"),
                 TensorSpec("global", (G_SIZE,), role="global")),
        axes=(AxisSpec("hand"),))
    actions = ActionSchema(heads=(HeadSpec("swap", "fixed", (1,), source="global"),
                                  HeadSpec("play", "pointer", ("hand", MAX_PILES),
                                           source="hand")))
    encoder_version = "mygame-basic-1"

    def encode(self, state: State, player: int, view: str = "infoset"
               ) -> dict[str, np.ndarray]:
        _, hand_x = hand_rows(state, player)
        g = np.zeros(G_SIZE, dtype=np.float32)
        i = 0
        for pile, prize in enumerate(state.prizes):       # prize, open, fill
            g[i + pile] = prize / 5.0
            g[i + MAX_PILES + pile] = prize > 0
            g[i + 2 * MAX_PILES + pile] = len(state.piles[pile]) / state.spec["pile_size"]
        i += 3 * MAX_PILES
        seats = seat_map(player, state.num_players)
        for pile in range(len(state.piles)):              # totals per relative slot
            t = state.totals(pile)
            for slot, seat in enumerate(seats):
                g[i + pile * MAX_PLAYERS + slot] = t[seat] / 30.0
        i += MAX_PILES * MAX_PLAYERS
        sf = seat_features(state, player)
        g[i:i + 2 * MAX_PLAYERS] = sf[:, :2].reshape(-1)
        i += 2 * MAX_PLAYERS
        g[i] = sum(state.deck.values()) / N_CARDS
        g[i + 1] = len(state.prize_supply) / len(PRIZES)
        i += 2
        g[i:] = sf[:, 2:].reshape(-1)
        return {"hand_x": hand_x, "global": g}

    def move_to_cell(self, state: State, player: int, move: Any) -> tuple[int, int]:
        move = tuple(move)
        if move == SWAP:
            return (0, 0)
        values, _ = hand_rows(state, player)
        _, card, pile = move
        if card not in values:
            raise EngineError(f"mygame: card {card} is not in seat {player}'s hand")
        return (1, values.index(card) * MAX_PILES + pile)

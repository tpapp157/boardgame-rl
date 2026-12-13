"""The encoder mygame trains with: the hand and the piles as entity sets.

  hand_x   (hand, 2)                 one row per distinct card value in hand:
                                     [value / 10, copies / 2]
  pile_x   (pile, 4 + MAX_PLAYERS)   one row per pile: [prize / 5, open,
                                     fill, I lead, total per RELATIVE slot / 30]
  global   (4 * MAX_PLAYERS + 2,)    per relative slot: score, hand size,
                                     offset features; deck and prize supply

Heads:
  swap   fixed  (1,)              ("swap",)
  play   pair   ("hand", "pile")  ("play", card, pile): scored from the
                                  card's token and the pile's token
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bgrl.core.errors import EngineError
from bgrl.core.schema import ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec
from bgrl.core.seats import seat_map

from mygame.encoder_basic import N_CARDS, hand_rows, seat_features
from mygame.engine import MAX_PLAYERS, PRIZES, SWAP, State

PILE_F = 4 + MAX_PLAYERS
G_SIZE = 4 * MAX_PLAYERS + 2


class Encoder:
    schema = TensorSchema(
        tensors=(TensorSpec("hand_x", ("hand", 2), role="entities:hand"),
                 TensorSpec("pile_x", ("pile", PILE_F), role="entities:piles"),
                 TensorSpec("global", (G_SIZE,), role="global")),
        axes=(AxisSpec("hand"), AxisSpec("pile")))
    actions = ActionSchema(heads=(HeadSpec("swap", "fixed", (1,), source="global"),
                                  HeadSpec("play", "pair", ("hand", "pile"),
                                           source="hand,piles")))
    encoder_version = "mygame-1"

    def encode(self, state: State, player: int, view: str = "infoset"
               ) -> dict[str, np.ndarray]:
        _, hand_x = hand_rows(state, player)
        seats = seat_map(player, state.num_players)
        pile_x = np.zeros((len(state.piles), PILE_F), dtype=np.float32)
        for pile, prize in enumerate(state.prizes):
            t = state.totals(pile)
            pile_x[pile, 0] = prize / 5.0
            pile_x[pile, 1] = prize > 0
            pile_x[pile, 2] = len(state.piles[pile]) / state.spec["pile_size"]
            pile_x[pile, 3] = state.leader(pile) == player
            for slot, seat in enumerate(seats):
                pile_x[pile, 4 + slot] = t[seat] / 30.0
        g = np.zeros(G_SIZE, dtype=np.float32)
        g[:4 * MAX_PLAYERS] = seat_features(state, player).reshape(-1)
        g[-2] = sum(state.deck.values()) / N_CARDS
        g[-1] = len(state.prize_supply) / len(PRIZES)
        return {"hand_x": hand_x, "pile_x": pile_x, "global": g}

    def move_to_cell(self, state: State, player: int, move: Any) -> tuple[int, int]:
        move = tuple(move)
        if move == SWAP:
            return (0, 0)
        values, _ = hand_rows(state, player)
        _, card, pile = move
        if card not in values:
            raise EngineError(f"mygame: card {card} is not in seat {player}'s hand")
        return (1, values.index(card) * len(state.piles) + pile)

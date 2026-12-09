"""Tic-tac-toe: a tiny 2p perfect-information game (minimax_k, symmetries).
Moves are cell indices 0..8; win = 1/0, a draw splits 0.5."""

from __future__ import annotations

import numpy as np

from bgrl.core.game import GameModule, StreamSpec, settle
from bgrl.core.schema import ActionSchema, HeadSpec, TensorSchema, TensorSpec

LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8),
         (0, 4, 8), (2, 4, 6))


class TTTState:
    num_players = 2
    phase = "move"

    def __init__(self):
        self.board = [-1] * 9
        self.current_player = 0
        self.turn = 0
        settle(self)

    def winner(self):
        for a, b, c in LINES:
            if self.board[a] >= 0 and self.board[a] == self.board[b] == self.board[c]:
                return self.board[a]
        return None

    def is_terminal(self):
        return self.winner() is not None or all(x >= 0 for x in self.board)

    def legal_moves(self):
        return [] if self.is_terminal() else [i for i in range(9) if self.board[i] < 0]

    def _raw(self, m):
        self.board[int(m)] = self.current_player
        self.current_player = 1 - self.current_player
        self.turn += 1

    def apply(self, m):
        if self.is_terminal() or not 0 <= int(m) < 9 or self.board[int(m)] >= 0:
            raise ValueError(f"illegal {m}")
        self._raw(m)
        settle(self, apply=self._raw)

    def returns(self):
        if not self.is_terminal():
            return None
        w = self.winner()
        win = np.full(2, 0.5) if w is None else np.eye(2)[w]
        return {"win": win}

    def heuristic_value(self, p):
        return {"win": np.full(2, 0.5)}

    def clone(self):
        c = TTTState.__new__(TTTState)
        c.board = list(self.board)
        c.current_player = self.current_player
        c.turn = self.turn
        return c


class TTTEncoder:
    schema = TensorSchema(tensors=(TensorSpec("board", (9, 3), "float32", role="global"),))
    actions = ActionSchema(heads=(HeadSpec("cell", "fixed", (9,), source="global"),))
    encoder_version = "ttt-1"

    def encode(self, state, player, view="infoset"):
        x = np.zeros((9, 3), dtype=np.float32)
        for i, v in enumerate(state.board):
            x[i, 0 if v < 0 else 1 + (v != player)] = 1.0
        return {"board": x}

    def move_to_cell(self, state, player, move):
        return (0, int(move))


def new_state(spec, seed, cfg=None):
    return TTTState()


TICTACTOE = GameModule(name="tictactoe", max_seats=2, outcome="ffa",
                       streams=(StreamSpec("win", "prob"),), phases=("move",),
                       hidden_info=False, encoder=TTTEncoder(), new_state=new_state,
                       max_decisions_per_turn=1)

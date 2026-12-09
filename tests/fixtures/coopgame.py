"""A tiny co-operative fixture (outcome='coop'): 1 or 2 seats take turns
adding 0, 1 or 2 to a shared total over ROUNDS decisions; repeating the
previous pick scores nothing. Every seat shares the result: 'score' (real,
the primary stream: the total) and 'win' (prob: total >= TARGET)."""

from __future__ import annotations

import numpy as np

from bgrl.core.game import GameModule, StreamSpec, settle
from bgrl.core.schema import ActionSchema, HeadSpec, TensorSchema, TensorSpec

ROUNDS = 4
TARGET = 5


class CoopState:
    phase = "pick"

    def __init__(self, n: int):
        self.num_players = n
        self.current_player = 0
        self.turn = 0
        self.total = 0
        self.last = -1
        self.picks = 0
        settle(self)

    def is_terminal(self):
        return self.picks >= ROUNDS

    def legal_moves(self):
        return [] if self.is_terminal() else [0, 1, 2]

    def apply(self, m):
        m = int(m)
        if self.is_terminal() or m not in (0, 1, 2):
            raise ValueError(f"illegal {m}")
        if m != self.last:
            self.total += m
        self.last = m
        self.picks += 1
        self.turn += 1
        self.current_player = (self.current_player + 1) % self.num_players
        settle(self)

    def returns(self):
        if not self.is_terminal():
            return None
        n = self.num_players
        return {"score": np.full(n, float(self.total)),
                "win": np.full(n, float(self.total >= TARGET))}

    def heuristic_value(self, p):
        n = self.num_players
        return {"score": np.full(n, float(self.total)), "win": np.full(n, 0.5)}

    def clone(self):
        c = CoopState.__new__(CoopState)
        c.__dict__.update(self.__dict__)
        return c


class CoopEncoder:
    schema = TensorSchema(tensors=(TensorSpec("g", (6,), "float32", role="global"),))
    actions = ActionSchema(heads=(HeadSpec("pick", "fixed", (3,), source="global"),))
    encoder_version = "coop-1"

    def encode(self, state, player, view="infoset"):
        x = np.zeros(6, dtype=np.float32)
        x[0] = state.total / 8.0
        x[1] = state.picks / ROUNDS
        if state.last >= 0:
            x[2 + state.last] = 1.0
        x[5] = state.num_players - 1
        return {"g": x}

    def move_to_cell(self, state, player, move):
        return (0, int(move))


def new_state(spec, seed, cfg=None):
    return CoopState(int(spec.get("num_players", 1)))


def _eval_specs(cfg):
    return {"solo": [{"num_players": 1}], "duo": [{"num_players": 2}]}


SOLO = GameModule(name="coopsolo", max_seats=1, outcome="coop",
                  streams=(StreamSpec("score", "real", scale=8.0), StreamSpec("win", "prob")),
                  primary_stream="score", phases=("pick",), hidden_info=False,
                  encoder=CoopEncoder(), new_state=new_state, max_decisions_per_turn=1,
                  eval_specs=lambda cfg: {"solo": [{"num_players": 1}]})

DUO = GameModule(name="coopduo", max_seats=2, outcome="coop",
                 streams=(StreamSpec("win", "prob"), StreamSpec("score", "real", scale=8.0)),
                 primary_stream="win", phases=("pick",), hidden_info=False,
                 encoder=CoopEncoder(), new_state=new_state, max_decisions_per_turn=1,
                 eval_specs=_eval_specs)

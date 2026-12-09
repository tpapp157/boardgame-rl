"""T24 relative seats: encoder.seat_tensors must rotate with
the encoded player; absolute seat order is caught."""

import dataclasses

import numpy as np

from bgrl.core.game import GameModule, StreamSpec, settle, tie_split
from bgrl.core.schema import ActionSchema, HeadSpec, TensorSchema, TensorSpec
from bgrl.core.seats import to_absolute
from bgrl.testing.conformance import (TITLES, KitConfig, _SlotColumns, check_names,
                                      check_t24)

MAX = 4


class RaceState:
    """Seats in turn add 1 or 2 to their own score for 6 decisions."""
    phase = "add"

    def __init__(self, n):
        self.num_players, self.current_player, self.turn = n, 0, 0
        self.score = [0] * n
        settle(self)

    def is_terminal(self):
        return self.turn >= 6

    def legal_moves(self):
        return [] if self.is_terminal() else [1, 2]

    def apply(self, m):
        self.score[self.current_player] += int(m)
        self.turn += 1
        self.current_player = (self.current_player + 1) % self.num_players
        settle(self)

    def returns(self):
        return None if not self.is_terminal() else {"win": tie_split(self.score)}

    def clone(self):
        c = RaceState.__new__(RaceState)
        c.__dict__.update(self.__dict__, score=list(self.score))
        return c


class RaceEncoder:
    schema = TensorSchema(tensors=(
        TensorSpec("seats", (MAX, 3), "float32", role="global"),
        TensorSpec("g", (1,), "float32", role="global")))
    actions = ActionSchema(heads=(HeadSpec("add", "fixed", (2,), source="global"),))
    encoder_version = "race-1"
    seat_tensors = {"seats": 0}

    def __init__(self, relative=True):
        self.relative = relative

    def encode(self, state, player, view="infoset"):
        n = state.num_players
        x = np.zeros((MAX, 3), dtype=np.float32)        # absent slots stay 0
        for j in range(n):
            s = to_absolute(j, player, n) if self.relative else j
            x[j, 0] = state.score[s] / 12.0
            x[j, 1] = 1.0
            x[j, 2] = float(s == state.current_player)
        return {"seats": x, "g": np.array([state.turn / 6.0], np.float32)}

    def move_to_cell(self, state, player, move):
        return (0, int(move) - 1)


def new_state(spec, seed, cfg=None):
    return RaceState(int(spec.get("num_players", 3)))


GOOD = GameModule(name="race", max_seats=MAX, outcome="ffa", streams=(StreamSpec("win", "prob"),),
                  phases=("add",), hidden_info=False, encoder=RaceEncoder(True),
                  new_state=new_state, max_decisions_per_turn=1,
                  eval_specs=lambda cfg: {"default": [{"num_players": 3}]})
KIT = KitConfig(games=6, max_seconds=30)


def test_t24_registered():
    assert "T24" in check_names() and "relative seats" in TITLES["T24"]


def test_relative_encoder_passes():
    r = check_t24(GOOD, KIT)
    assert r.passed, r
    assert r.stats["points"] > 0 and r.stats["compared"] > 0


def test_absolute_seat_order_fails():
    bad = dataclasses.replace(GOOD, encoder=RaceEncoder(False))
    r = check_t24(bad, KIT)
    assert not r.passed and "absolute seat order" in r.details


class AllyEncoder(RaceEncoder):
    """Column 2 of 'seats' is a fact about (viewer, seat): same team."""

    def encode(self, state, player, view="infoset"):
        out = super().encode(state, player, view)
        for j in range(state.num_players):
            s = to_absolute(j, player, state.num_players)
            out["seats"][j, 2] = float(s % 2 == player % 2)
        return out


def test_viewer_relative_column_gets_a_hint():
    r = check_t24(dataclasses.replace(GOOD, encoder=AllyEncoder()), KIT)
    assert not r.passed
    assert "HINT: 'seats' column(s) [2]" in r.details and "ally" in r.details
    # absolute order: the failing columns do vary in slot 0, so no hint
    r = check_t24(dataclasses.replace(GOOD, encoder=RaceEncoder(False)), KIT)
    assert not r.passed and "HINT" not in r.details
    assert "HINT" not in check_t24(GOOD, KIT).details


def test_hint_with_seat_axis_last_and_ragged_dims():
    c = _SlotColumns(("card", MAX), 1)                  # no int feature dim: one column
    c.see(np.zeros(5))
    c.see(np.zeros(0))
    c.differ(np.ones(5), np.zeros(5))
    assert "column(s) [0]" in c.hint("x")
    c.see(np.ones(5))
    assert c.hint("x") == ""


def test_undeclared_skips_and_bad_declaration_fails():
    class NoDecl(RaceEncoder):
        seat_tensors = None

    r = check_t24(dataclasses.replace(GOOD, encoder=NoDecl()), KIT)
    assert r.passed and "skipped" in r.details

    class Wrong(RaceEncoder):
        seat_tensors = {"g": 0}

    r = check_t24(dataclasses.replace(GOOD, encoder=Wrong()), KIT)
    assert not r.passed and "max_seats" in r.details

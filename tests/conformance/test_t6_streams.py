"""The T6 chance-stream warning and the lazily registered interactive group."""

import subprocess
import sys

import numpy as np
import pytest

from bgrl.core.game import GameModule, StreamSpec, tie_split
from bgrl.core.rng import RngStreams
from bgrl.core.schema import ActionSchema, HeadSpec, TensorSchema, TensorSpec
from bgrl.testing import conformance as C

KIT = C.KitConfig(games=4, seed=0)
ROUNDS = 4


class DiceEncoder:
    schema = TensorSchema(axes=(), tensors=(TensorSpec("global", (3,), "float32",
                                                       role="global"),))
    actions = ActionSchema(heads=(HeadSpec("act", "fixed", (2,), source="global"),))
    encoder_version = "dice-1"

    def encode(self, s, p, view="infoset"):
        return {"global": np.array([s.points[p], s.points[1 - p], s.turn], dtype=np.float32)}

    def move_to_cell(self, s, p, move):
        return (0, int(move == "roll"))


class DiceState(RngStreams):
    """Two seats alternate: 'safe' = 2 points, 'roll' = a die. 'setup' is
    drawn once, 'dice' during play. `how` selects resample_hidden."""

    phase = "main"
    num_players = 2

    def __init__(self, seed, how):
        super().__init__(seed)
        self.how = how
        self.points = [int(x) for x in self.rng_for("setup").integers(3, size=2)]
        self.turn = 0

    @property
    def current_player(self):
        return self.turn % 2

    def legal_moves(self):
        return [] if self.is_terminal() else ["safe", "roll"]

    def apply(self, move):
        gain = 2 if move == "safe" else int(self.rng_for("dice").integers(1, 7))
        self.points[self.current_player] += gain
        self.turn += 1

    def is_terminal(self):
        return self.turn >= 2 * ROUNDS

    def returns(self):
        return {"win": tie_split(self.points)} if self.is_terminal() else None

    def clone(self):
        c = DiceState.__new__(DiceState)
        c.how, c.points, c.turn = self.how, list(self.points), self.turn
        self._copy_streams_into(c)
        return c

    def resample_hidden(self, player, rng):
        c = self.clone()
        if self.how == "all":
            c.reseed(rng)
        elif self.how == "dice":
            c.reseed(rng, ("dice",))
        elif self.how == "used":               # forgets the streams not used yet
            c.reseed(rng, tuple(c._streams))
        elif self.how == "raise":
            raise RuntimeError("no resample")
        return c


def dice_game(how, hidden_info=True, has_chance=True):
    return GameModule(name="dice", max_seats=2, outcome="ffa", streams=(StreamSpec("win", "prob"),),
                      phases=("main",), hidden_info=hidden_info, has_chance=has_chance,
                      encoder=DiceEncoder(), new_state=lambda spec, seed, cfg: DiceState(seed, how))


@pytest.mark.parametrize("hidden", [True, False])
@pytest.mark.parametrize("how,kept", [("all", []), ("dice", []), ("keep", ["dice"]),
                                      ("used", ["dice"])])
def test_t6_warns_about_kept_streams(how, kept, hidden):
    """Only streams that play draws from count: 'setup' may stay."""
    r = C.run_check(dice_game(how, hidden), "T6", KIT)
    assert r.passed, r.details                          # a warning, never a failure
    assert r.stats["streams_kept"] == kept and r.stats["stream_playouts"] > 0
    assert ("WARNING" in r.details and "reseed(rng)" in r.details) == bool(kept)
    assert ("not applicable: hidden_info=False" in r.details) == (not hidden)


def test_t6_stream_check_scope():
    r = C.run_check(dice_game("keep", has_chance=False), "T6", KIT)
    assert r.passed and r.details == "" and "streams_kept" not in r.stats
    r = C.run_check(dice_game("keep", hidden_info=False, has_chance=False), "T6", KIT)
    assert r.details == "not applicable: hidden_info=False"
    r = C.run_check(dice_game("raise", hidden_info=False), "T6", KIT)
    assert r.passed and "WARNING: resample_hidden" in r.details


LAZY = """
import sys
from bgrl.testing import conformance as C
assert "bgrl.testing.interactive" not in sys.modules
{first}
assert "bgrl.testing.interactive" in sys.modules
print(" ".join(n for _, n in C.pytest_cases("bgrl.games.goofspiel:GOOFSPIEL")))
"""
G = "'bgrl.games.goofspiel:GOOFSPIEL'"


@pytest.mark.parametrize("first", [
    f"C.pytest_cases({G})", "C.check_names()",
    f"assert C.run_check({G}, 'T14', C.KitConfig(games=2)).passed",
    f"assert [r.name for r in C.run_conformance({G}, C.KitConfig(games=2), ['T14'])] == ['T14']",
], ids=["pytest_cases", "check_names", "run_check", "run_conformance"])
def test_interactive_checks_listed_in_a_fresh_process(first, tmp_path):
    script = tmp_path / "lazy.py"
    script.write_text(LAZY.format(first=first), encoding="utf-8")
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                          timeout=120)
    assert proc.returncode == 0, proc.stderr
    names = proc.stdout.split()
    assert names[-8:] == ["T14", "T15", "T16", "T17", "T18", "T19", "T20", "T22"]
    assert len(names) == len(set(names))


def test_unknown_check_lists_all():
    with pytest.raises(KeyError, match="T1'.*T22"):
        C.run_check("bgrl.games.goofspiel:GOOFSPIEL", "T99", KIT)

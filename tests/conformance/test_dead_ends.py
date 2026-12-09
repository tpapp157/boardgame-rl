"""T1 explains decisions without a legal move: the phase, the earlier option
that could not be completed, and an example that replays."""

import ast
import dataclasses
import json

import numpy as np
import pytest

from bgrl.core import completable
from bgrl.core.errors import EngineError, NoLegalMovesError
from bgrl.core.game import GameHooks, GameModule, StreamSpec, settle
from bgrl.core.schema import ActionSchema, HeadSpec, TensorSchema, TensorSpec
from bgrl.testing import conformance as C
from bgrl.testing import deadends as DE
from bgrl.testing.cli import main

KIT = C.KitConfig(games=20, planning_bots="skip")
OPTIONS = {"main": ["pass", "build"], "kind": ["road", "town"], "site": [0, 1], "pay": [0, 1]}
CELLS = [(p, m) for p, ms in OPTIONS.items() for m in ms]


class BuildState:
    """Six turns: 'pass', or 'build' = kind, then site, then payment. From turn
    `bad_from` on, a town has no way to pay: the dead end ('pay') is two
    decisions after the bad option 'town' (phase 'kind'). settles=False leaves
    the empty decision to the caller; fixed=True no longer offers the town."""

    num_players = 2

    def __init__(self, bad_from=2, settles=True, fixed=False):
        self.bad_from, self.settles, self.fixed = bad_from, settles, fixed
        self.turn, self.phase, self.kind, self.current_player = 0, "main", None, 0

    def is_terminal(self):
        return self.turn >= 6

    def legal_moves(self):
        if self.is_terminal():
            return []
        bad = self.turn >= self.bad_from
        if self.phase == "kind" and bad and self.fixed:
            return ["road", "road2"]
        if self.phase == "pay" and bad and self.kind == "town":
            return []
        return list(OPTIONS[self.phase])

    def apply(self, m):
        assert m in self.legal_moves()
        if self.phase == "main" and m == "build":
            self.phase = "kind"
        elif self.phase == "kind":
            self.phase, self.kind = "site", m
        elif self.phase == "site":
            self.phase = "pay"
        else:
            self.phase, self.kind = "main", None
            self.turn += 1
            self.current_player = self.turn % 2
        if self.settles:
            settle(self)

    def returns(self):
        return {"win": np.array([0.5, 0.5])} if self.is_terminal() else None

    def clone(self):
        c = type(self).__new__(type(self))
        c.__dict__.update(self.__dict__)
        return c


class Encoder:
    schema = TensorSchema(tensors=(TensorSpec("g", (2,), "float32", role="global"),))
    actions = ActionSchema(heads=(HeadSpec("move", "fixed", (len(CELLS) + 1,), source="global"),))
    encoder_version = "build-1"

    def encode(self, state, player, view="infoset"):
        return {"g": np.array([state.turn, player], np.float32)}

    def move_to_cell(self, state, player, move):
        key = (state.phase, move)
        return (0, CELLS.index(key) if key in CELLS else len(CELLS))


def game(fixtures=None, **kw):
    return GameModule(name="build", max_seats=2, outcome="ffa", streams=(StreamSpec("win", "prob"),),
                      primary_stream="win", phases=tuple(OPTIONS), hidden_info=False,
                      encoder=Encoder(), new_state=lambda spec, seed, cfg=None: BuildState(**kw),
                      max_decisions_per_turn=4,
                      eval_specs=lambda cfg: {"base": [{"num_players": 2}]},
                      hooks=GameHooks(fixture_states=fixtures))


GAME = game()                                     # for the command line


def replays(gm, d):
    """The example leads to a decision without legal moves, by plain replay."""
    s = gm.new_state(d["spec"], d["seed"], None)
    for m in d["moves"][:-1]:
        s.apply(m)
    try:
        s.apply(d["moves"][-1])
    except NoLegalMovesError as e:
        return e.context["phase"] == d["phase"]
    return s.legal_moves() == [] and not s.is_terminal() and s.phase == d["phase"]


@pytest.mark.parametrize("settles", [True, False])
def test_reports_the_phase_and_the_bad_option(settles):
    gm = game(settles=settles)
    r = C.run_check(gm, "T1", KIT)
    assert not r.passed
    (d,) = r.stats["dead_ends"]
    assert d["phase"] == "pay" and replays(gm, d)
    assert d["bad_phase"] == "kind" and d["moves"][d["bad_ply"]] == "town"
    assert len(d["moves"]) - d["bad_ply"] == 2     # town, site -> no way to pay
    # one line for the dead end, not one per game; and no follow-up noise
    assert r.details.count("C-legal") == 1 and "abandoned with" not in r.details
    assert f"{r.stats['abandoned']} of {r.stats['games']} games" in r.details


def test_the_message_alone_reproduces_it():
    gm = game()
    text = C.run_check(gm, "T1", KIT).details
    entry = next(ln for ln in text.splitlines() if ln.strip().startswith("({"))
    spec, seed, moves = fixture = ast.literal_eval(entry.strip())
    play = text.split("to reproduce, play ")[1].splitlines()[0]
    first, rest = play.split(" and then ")
    s = gm.new_state(spec, seed, None)
    for m in moves + [ast.literal_eval(first)] + ast.literal_eval(rest)[:-1]:
        s.apply(m)
    with pytest.raises(NoLegalMovesError):
        s.apply(ast.literal_eval(rest)[-1])

    # kept as a fixture: found again without any failing random game, gone after the fix
    few = dataclasses.replace(KIT, games=1)
    bad = C._Fails()
    assert C._dead_ends(game([fixture]), [], {}, bad)[0][0]["phase"] == "pay"
    assert "after fixture_states[0]" in bad.lines[0]
    assert C.run_check(game([fixture], fixed=True), "T1", few).passed


def test_a_shorter_example_is_found():
    long = ["build", "road", 0, 0] * 5 + ["build", "town", 1]
    d = DE.explain(game(), {"num_players": 2}, 0, long)
    assert len(d.moves) == 2 * 4 + 3 and d.bad_ply == 2 * 4 + 1
    assert DE.explain(game(), {"num_players": 2}, 0, long[:8], applies=1) is None


def test_a_dead_end_met_only_in_a_search():
    """The moves do not reach it, but the turn after them does."""
    d = DE.explain(game(bad_from=0), {"num_players": 2}, 0, [])
    assert d.moves[:2] == ["build", "town"] and d.bad_ply == 1


def test_start_position_without_moves():
    gm = game()
    stuck = BuildState(bad_from=0)
    stuck.phase, stuck.kind = "pay", "town"
    gm = dataclasses.replace(gm, new_state=lambda spec, seed, cfg=None: stuck.clone())
    r = C.run_check(gm, "T1", KIT)
    assert not r.passed and "already has no legal move" in r.details


def test_clean_game_and_error_type():
    r = C.run_check(game(bad_from=99), "T1", KIT)
    assert r.passed and r.stats["dead_ends"] == []
    assert issubclass(NoLegalMovesError, EngineError)


class RareState(BuildState):
    """Building is one of 40 options, so random games seldom start a town."""

    def legal_moves(self):
        out = super().legal_moves()
        return [f"wait{i}" for i in range(39)] + ["build"] if self.phase == "main" and out else out


class CheckedState(RareState):
    """The same rules; options that cannot be completed are dropped."""

    legal_moves = completable(RareState.legal_moves, only=lambda m: m in ("build", "town", "road"))


def rare(cls):
    return dataclasses.replace(game(), new_state=lambda spec, seed, cfg=None: cls(bad_from=5))


def test_looking_ahead_finds_what_no_game_ran_into():
    gm = rare(RareState)
    r = C.run_check(gm, "T1", KIT)
    assert r.stats["abandoned"] == 0              # every game went well
    (d,) = r.stats["dead_ends"]
    assert not r.passed and "found by looking ahead" in r.details and "completable" in r.details
    assert d["phase"] == "pay" and d["moves"][d["bad_ply"]] == "town" and replays(gm, d)


def test_completable_fixes_it():
    for settles in (True, False):
        s = CheckedState(bad_from=0, settles=settles)
        s.apply("build")
        # only 'road' is left: settle() plays it at once
        assert s.phase == "site" if settles else s.legal_moves() == ["road"]
    r = C.run_check(rare(CheckedState), "T1", KIT)
    assert r.passed, r.details
    assert r.stats["dead_ends"] == []


def test_a_clone_that_differs_from_the_game():
    """Found on the clone only: no crash, and nothing that cannot be replayed."""
    class Wrong(CheckedState):
        def clone(self):
            c = RareState.__new__(RareState)      # loses the check
            c.__dict__.update(self.__dict__)
            return c

    r = C.run_check(rare(Wrong), "T1", KIT)
    assert r.passed and r.stats["dead_ends"] == []


def test_json_output(tmp_path, capsys):
    import sys
    sys.modules.setdefault("dead_end_game", sys.modules[__name__])
    out = tmp_path / "r.json"
    rc = main(["--game", "dead_end_game:GAME", "--only", "T1", "--games", "10", "--planning-bots",
               "skip", "--json", str(out)])
    assert rc == 1 and "cannot be completed" in capsys.readouterr().out
    (res,) = json.loads(out.read_text(encoding="utf-8"))["results"]
    assert replays(GAME, res["stats"]["dead_ends"][0])

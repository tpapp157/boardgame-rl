"""auto_macros, macro application with stop reasons, set selection."""

from typing import Any

import numpy as np
import pytest

from bgrl.core.game import GameHooks, GameModule, StreamSpec, tie_split
from bgrl.core.rng import RngStreams
from bgrl.play.macros import auto_macros, expand_selection
from bgrl.play.hooks import Hooks
from bgrl.play.session import Session
from bgrl.play.types import Capabilities, Playback, PlayError, SessionSettings
from fixtures import schemas as FX


class FakeEncoder:
    schema = FX.SCHEMA
    actions = FX.ACTIONS
    encoder_version = FX.ENCODER_VERSION

    def encode(self, state, player, view="infoset"):
        return {}

    def move_to_cell(self, state, player, move):
        return (0, 0)


class TwoStep(RngStreams):
    """Seat 0 first KEEPs a subset of {1..4} (one ply per member, then
    DONE); then seats alternate 2-ply turns: PICK a token (0..2), then TO a
    cell (0..3). TO cell 3 is engine-flagged (blocks undo). 4 turns."""
    num_players = 2

    def __init__(self, spec, seed):
        super().__init__(seed)
        self.spec = dict(spec)
        self.kept: list[int] = []
        self.phase = "keep" if spec.get("keep", True) else "pick"
        self.current_player = 0
        self.turn = 0
        self.picked: int | None = None
        self.score = [0, 0]
        self.last_ply_blocks_undo = False

    def is_terminal(self):
        return self.turn >= 4

    def legal_moves(self):
        if self.is_terminal():
            return []
        if self.phase == "keep":
            ms = [("keep", k) for k in range(1, 5) if k not in self.kept]
            return ms + ([("done",)] if self.kept else [])
        if self.phase == "pick":
            return [("pick", i) for i in range(3)]
        return [("to", c) for c in range(4)]

    def apply(self, m):
        m = tuple(m)
        if m not in [tuple(x) for x in self.legal_moves()]:
            from bgrl.core.errors import EngineError
            raise EngineError(f"illegal {m}")
        self.last_ply_blocks_undo = False
        if m[0] == "keep":
            self.kept.append(m[1])
        elif m[0] == "done":
            self.phase = "pick"
        elif m[0] == "pick":
            self.picked, self.phase = m[1], "to"
        else:
            self.score[self.current_player] += self.picked + m[1]
            self.last_ply_blocks_undo = m[1] == 3
            self.phase, self.turn = "pick", self.turn + 1
            self.current_player = 1 - self.current_player

    def returns(self):
        if not self.is_terminal():
            return None
        s = np.array(self.score, dtype=float)
        return {"win": tie_split(s)}

    def raw_outcome(self):
        return {"score": np.array(self.score, dtype=float)}

    def clone(self):
        c = TwoStep.__new__(TwoStep)
        self._copy_streams_into(c)
        c.__dict__.update({k: (list(v) if isinstance(v, list) else v)
                           for k, v in self.__dict__.items() if k != "_streams"})
        return c


def _describe(state, move, viewer=None, form="long"):
    return " ".join(str(x) for x in move)


def _move_ui(state, viewer, legal):
    out = []
    for m in legal:
        m = tuple(m)
        if m[0] == "keep":
            out.append({"anchor_paths": [[f"keep:{m[1]}"]],
                        "hints": {"select": {"group": "keep", "key": m[1], "min": 1, "max": 3}}})
        elif m[0] == "done":
            out.append({"hints": {"select": {"group": "keep", "done": True}}})
        elif m[0] == "pick":
            out.append({"anchor_paths": [[f"tok:{m[1]}"]]})
        else:
            out.append({"anchor_paths": [[f"cell:{m[1]}"]]})
    return out


def make_gm(**extra):
    return GameModule(
        name="twostep", max_seats=2, outcome="ffa", streams=(StreamSpec("win", "prob"),),
        phases=("keep", "pick", "to"), hidden_info=False, encoder=FakeEncoder(),
        new_state=lambda spec, seed, cfg=None: TwoStep(spec, seed),
        spec_generators={"default": lambda r, p, c: {"num_players": 2}},
        hooks=GameHooks(describe_move=_describe, move_ui=_move_ui, **extra))


def _sess(gm=None, keep=True):
    st = SessionSettings(spec={"num_players": 2, "keep": keep}, seed=1,
                         slots=("external:human", "external:human"),
                         playback=Playback("manual", 0))
    return Session(gm or make_gm(), st, capabilities=Capabilities())


def test_auto_macro_last_anchor_is_clicked():
    h = Hooks(make_gm())
    st = TwoStep({"keep": False}, 0)
    ms = auto_macros(h, st, 0, "cell:2")
    assert [m["cost"] for m in ms] == [2, 2, 2]
    for m in ms:
        assert m["steps"][-1]["anchors"] == ["cell:2"]
        assert m["steps"][0]["move"][0] == "pick"
    assert len({m["id"] for m in ms}) == 3
    one = auto_macros(h, st, 0, "tok:1")
    assert len(one) == 1 and one[0]["cost"] == 1
    assert auto_macros(h, st, 1, "cell:2") == []          # not seat 1's turn
    assert st.phase == "pick" and st.current_player == 0   # head untouched


def test_session_macro_apply_and_flagged_stop():
    def macros_hook(state, seat, anchor, auto):
        # a custom 4-step macro crossing the flagged TO 3 ply
        return [{"label": "chain", "steps": [
            {"move": ["pick", 0], "anchors": ["tok:0"], "label": "p0"},
            {"move": ["to", 3], "anchors": ["cell:3"], "label": "t3"},
            {"move": ["pick", 1], "anchors": ["tok:1"], "label": "p1"},
            {"move": ["to", 1], "anchors": ["cell:1"], "label": "t1"}]}] + auto
    s = _sess(make_gm(macros=macros_hook), keep=False)
    h = s.host
    ms = s.macros(h, "cell:3")
    assert ms[0]["label"] == "chain" and len(ms) == 4
    v = s.observe(h).snapshot.version
    r = s.submit_macro(h, ms[0]["id"], v)
    assert (r["applied"], r["stopped"], r["total"]) == (2, "blocks_undo", 4)
    assert s.history.head_ply == 2
    # an auto macro completes
    ms = [m for m in s.macros(h, "cell:1") if m["label"] != "chain"]
    r = s.submit_macro(h, ms[0]["id"], r["snapshot"].version)
    assert (r["applied"], r["stopped"]) == (2, "complete")
    with pytest.raises(PlayError) as e:
        s.submit_macro(h, ms[0]["id"], r["snapshot"].version)
    assert e.value.code == "not_found"
    s.close()


def test_selection_expands_to_canonical_plies_each_undoable():
    s = _sess()
    h = s.host
    snap = s.observe(h).snapshot
    assert snap.legal[0].hints["select"]["group"] == "keep"
    snap = s.submit_selection(h, "keep", [3, 1], snap.version)
    moves = [s.history.engine_move(i) for i in range(s.history.head_ply)]
    assert [tuple(m) for m in moves] == [("keep", 1), ("keep", 3), ("done",)]
    assert snap.version == 3 and snap.undo_depth == 3
    snap = s.undo(h, snap.version)
    assert s.history.head_ply == 2 and s.history.state.phase == "keep"
    s.close()


@pytest.mark.parametrize("members,why", [([7], "not available"), ([], "needs"),
                                         ([1, 2, 3, 4], "needs"), ([2, 2], "multiset")])
def test_bad_selection_is_bad_request_and_commits_nothing(members, why):
    s = _sess()
    h = s.host
    v = s.observe(h).snapshot.version
    with pytest.raises(PlayError) as e:
        s.submit_selection(h, "keep", members, v)
    assert e.value.code == "bad_request" and why in str(e.value)
    assert s.history.head_ply == 0
    with pytest.raises(PlayError):
        expand_selection(Hooks(make_gm()), s.history.state, 0, "nope", [1])
    s.close()


def test_macros_empty_when_not_awaited():
    s = _sess(keep=False)
    assert s.macros(s.spectator, "cell:1") == []
    assert s.macros(s.principal_for_slot(1), "cell:1") == []
    s.close()

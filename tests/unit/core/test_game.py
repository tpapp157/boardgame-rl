"""GameModule validation, load_game, settle, check_returns, planning_state,
tie_split."""

import dataclasses
import pickle

import numpy as np
import pytest

from bgrl.core import game as G
from bgrl.core.errors import AgentError, ConfigError, EngineError
from bgrl.core.schema import ActionSchema, HeadSpec
from fixtures import schemas as FX


class FakeEncoder:
    schema = FX.SCHEMA
    actions = FX.ACTIONS
    encoder_version = FX.ENCODER_VERSION

    def encode(self, state, player, view="infoset"):
        return {}

    def move_to_cell(self, state, player, move):
        return (0, 0)


def _new_state(spec, seed, cfg):
    return None


def make_gm(**kw):
    base = dict(name="fake", max_seats=3, outcome="ffa",
                streams=(G.StreamSpec("win", "prob"), G.StreamSpec("margin", "real", scale=10.0)),
                phases=("bid",), hidden_info=False, encoder=FakeEncoder(),
                new_state=_new_state)
    base.update(kw)
    return G.GameModule(**base)


GM = make_gm()


# ---------------------------------------------------------------------------
def test_gamemodule_defaults():
    gm = GM
    assert gm.primary_stream == "win"
    assert gm.has_chance is False and gm.simultaneous_phases == ()
    assert gm.max_decisions_per_turn is None
    assert gm.spec_generators["default"](np.random.default_rng(0), {}, None) == {}
    assert gm.eval_specs(None) == {"default": [{}]}
    assert gm.turn_cap({}) is None
    assert gm.turn_unit == "player_turn"
    assert gm.config_cls is G.EmptyGameConfig
    assert gm.stream_index == {"win": 0, "margin": 1}
    assert gm.stream("margin").loss == "mse" and gm.stream("win").loss == "bce"
    assert gm.phase_index("bid") == 0 and gm.phase_index(G.CHANCE_PHASE) == -1
    with pytest.raises(EngineError):
        gm.phase_index("nope")
    assert gm.num_players({}) == 3 and gm.num_players({"num_players": 2}) == 2
    for bad in (0, 4, "2", 2.0, True):
        with pytest.raises(ConfigError):
            gm.num_players({"num_players": bad})
    with pytest.raises(dataclasses.FrozenInstanceError):
        gm.name = "x"
    # defaults are module-level functions, so the defaults pickle
    pickle.dumps((gm.eval_specs, gm.turn_cap, gm.spec_generators["default"]))


def test_gamemodule_validation():
    with pytest.raises(ConfigError, match="primary stream"):
        make_gm(primary_stream="score")
    with pytest.raises(ConfigError, match="primary stream"):
        make_gm(streams=(G.StreamSpec("margin", "real"),))
    with pytest.raises(ConfigError, match="kind 'prob'"):
        make_gm(streams=(G.StreamSpec("win", "real"),))
    with pytest.raises(NotImplementedError):
        make_gm(outcome="teams")
    assert make_gm(outcome="coop").outcome == "coop"
    make_gm(outcome="coop", streams=(G.StreamSpec("win", "real"),))   # real primary ok
    with pytest.raises(ConfigError):
        make_gm(outcome="solo")
    with pytest.raises(ConfigError, match="non-empty"):
        make_gm(phases=())
    with pytest.raises(ConfigError, match="reserved"):
        make_gm(phases=("bid", G.CHANCE_PHASE))
    with pytest.raises(ConfigError, match="reserved"):
        make_gm(phases=("_internal",))
    with pytest.raises(ConfigError, match="duplicate"):
        make_gm(phases=("bid", "bid"))
    with pytest.raises(ConfigError, match="simultaneous"):
        make_gm(simultaneous_phases=("play",))
    assert make_gm(simultaneous_phases=["bid"]).simultaneous_phases == ("bid",)
    with pytest.raises(ConfigError, match="max_seats"):
        make_gm(max_seats=0)
    with pytest.raises(ConfigError, match="max_decisions_per_turn"):
        make_gm(max_decisions_per_turn=0)
    with pytest.raises(ConfigError, match="duplicate stream"):
        make_gm(streams=(G.StreamSpec("win", "prob"), G.StreamSpec("win", "prob")))
    with pytest.raises(ConfigError, match="encoder lacks"):
        make_gm(encoder=object())
    with pytest.raises(ConfigError, match="reserved"):
        make_gm(bots={"random": lambda s, r: None})
    with pytest.raises(ConfigError, match="spec_generators"):
        make_gm(spec_generators={})
    with pytest.raises(ConfigError, match="config_cls"):
        make_gm(config_cls=dict)
    with pytest.raises(ConfigError, match="hooks"):
        make_gm(hooks={})
    with pytest.raises(TypeError):
        G.GameHooks(not_a_hook=print)
    hooks = G.GameHooks(permute_seats=lambda spec, perm: spec, summary_splits=["n"])
    assert make_gm(hooks=hooks).hooks.permute_seats is not None


def test_seat_head_max_seats():
    class SeatEnc(FakeEncoder):
        actions = ActionSchema(heads=(HeadSpec("target", "seat", ()),), max_seats=4)
    with pytest.raises(ConfigError, match="max_seats"):
        make_gm(encoder=SeatEnc(), max_seats=3)
    assert make_gm(encoder=SeatEnc(), max_seats=4).max_seats == 4


def test_streamspec_validation():
    assert G.StreamSpec("v", "real", loss="hlgauss").loss == "hlgauss"
    for kw in (dict(kind="int"), dict(kind="prob", loss="mse"),
               dict(kind="real", loss="bce"), dict(kind="real", scale=0.0),
               dict(kind="prob", lam=1.5)):
        with pytest.raises(ConfigError):
            G.StreamSpec("v", **kw)


# ---------------------------------------------------------------------------
def test_load_game():
    assert G.load_game(f"{__name__}:GM") is GM
    with pytest.raises(TypeError):
        G.load_game("bgrl.core.game:settle")
    with pytest.raises(TypeError):
        G.load_game("fixtures.schemas:SCHEMA")
    for bad in ("bgrl.core.game", "a:b:c", ":GM", "no_such_module_xyz:GAME",
                "bgrl.core.game:NO_SUCH"):
        with pytest.raises(ConfigError):
            G.load_game(bad)


def test_load_game_goofspiel():
    gm = G.load_game("bgrl.games.goofspiel:GOOFSPIEL")
    assert isinstance(gm, G.GameModule)


# ---------------------------------------------------------------------------
class ScriptedState:
    """A fake engine: `script[i]` is the legal-move list at ply i; after
    the script the state is terminal. `loop=True` makes every ply forced
    forever (an infinite forced chain)."""

    def __init__(self, script, loop=False, player=0):
        self.script = script
        self.loop = loop
        self.i = 0
        self.applied = []
        self.num_players = 2
        self.current_player = player
        self.turn = 0
        self.phase = "bid"

    def legal_moves(self):
        return [0] if self.loop else list(self.script[self.i])

    def apply(self, move):
        assert move in self.legal_moves()
        self.applied.append(move)
        self.i += 1

    def is_terminal(self):
        return not self.loop and self.i >= len(self.script)

    def returns(self):
        return None

    def clone(self):
        c = ScriptedState(self.script, self.loop, self.current_player)
        c.i, c.applied = self.i, list(self.applied)
        return c


def test_settle():
    s = ScriptedState([["a"], ["b"], ["c"], ["x", "y"], ["z"]])
    assert isinstance(s, G.GameState)
    assert G.settle(s) == 3
    assert s.applied == ["a", "b", "c"] and s.legal_moves() == ["x", "y"]
    assert G.settle(s) == 0                       # already at a decision
    s.apply("x")
    assert G.settle(s) == 1 and s.is_terminal()   # forced into the terminal
    assert G.settle(s) == 0


def test_settle_stops_at_chance():
    s = ScriptedState([["a"], ["b"]], player=G.CHANCE_PLAYER)
    assert G.settle(s) == 0 and s.applied == []


def test_settle_custom_apply_and_loop():
    s = ScriptedState([["a"], ["b"], ["x", "y"]])
    calls = []

    def raw(move):
        calls.append(move)
        s.i += 1
    assert G.settle(s, apply=raw) == 2 and calls == ["a", "b"] and s.applied == []

    loop = ScriptedState([], loop=True)
    with pytest.raises(EngineError, match="max_iter|forced"):
        G.settle(loop, max_iter=50)
    assert len(loop.applied) == 50


def test_settle_empty_legal():
    s = ScriptedState([[]])
    with pytest.raises(EngineError, match="is empty at a non-terminal state"):
        G.settle(s)


# ---------------------------------------------------------------------------
def test_check_returns():
    gm = GM
    ok = {"win": np.array([0.5, 0.5, 0.0]), "margin": np.array([3.0, -1.5, -1.5])}
    G.check_returns(gm, ok, 3)
    G.check_returns(gm, {"win": [1, 0, 0], "margin": [0, 0, 0]}, 3)   # lists OK
    bad_cases = [
        None,
        {"win": ok["win"]},                                          # missing
        {**ok, "extra": np.zeros(3)},                                # undeclared
        {**ok, "win": np.array([0.5, 0.5])},                         # shape
        {**ok, "win": np.array([[0.5, 0.5, 0.0]])},                  # shape 2-d
        {**ok, "margin": np.array([np.nan, 0, 0])},                  # finite
        {**ok, "win": np.array([1.5, -0.5, 0.0])},                   # range
        {**ok, "win": np.array([0.5, 0.4, 0.0])},                    # sum
    ]
    for r in bad_cases:
        with pytest.raises(EngineError):
            G.check_returns(gm, r, 3)
    G.check_returns(gm, {"win": [1 / 3] * 3, "margin": [0, 0, 0]}, 3)   # atol


def test_tie_split():
    np.testing.assert_array_equal(G.tie_split([3, 1, 2]), [1, 0, 0])
    np.testing.assert_allclose(G.tie_split([3, 3, 2]), [0.5, 0.5, 0])
    np.testing.assert_allclose(G.tie_split([0, 0, 0, 0]), [0.25] * 4)
    np.testing.assert_allclose(G.tie_split([-1.0, -2.0]), [1, 0])
    np.testing.assert_allclose(G.tie_split([7]), [1])
    for v in ([5, 5, 5], [1, 2, 2, 0], [10, 3, 10]):
        assert G.tie_split(v).sum() == pytest.approx(1.0, abs=1e-12)
    for bad in ([], [[1, 2]], [1, np.nan]):
        with pytest.raises(EngineError):
            G.tie_split(bad)


# ---------------------------------------------------------------------------
class HiddenState(ScriptedState):
    def resample_hidden(self, player, rng):
        c = self.clone()
        c.resampled_for = (player, int(rng.integers(1 << 30)))
        return c


def test_planning_state():
    rng = np.random.default_rng(0)
    hidden = make_gm(hidden_info=True)
    with pytest.raises(AgentError, match="resample_hidden"):
        G.planning_state(hidden, ScriptedState([["a", "b"]]), 0, rng)
    s = HiddenState([["a", "b"]])
    r = G.planning_state(hidden, s, 1, np.random.default_rng(5))
    assert r is not s and r.resampled_for == (1, int(np.random.default_rng(5).integers(1 << 30)))

    # has_chance without hidden info still refuses a raw clone
    chance = make_gm(has_chance=True)
    with pytest.raises(AgentError, match="has_chance"):
        G.planning_state(chance, ScriptedState([["a", "b"]]), 0, rng)

    s = ScriptedState([["a", "b"], ["c", "d"]])
    c = G.planning_state(GM, s, 0, rng)
    assert c is not s and c.i == s.i
    c.apply("a")
    assert s.i == 0 and s.applied == []

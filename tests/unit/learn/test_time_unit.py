"""learner.time_unit: lambda and gamma per decision, per turn or in game time."""

import dataclasses

import numpy as np
import pytest

from bgrl.core.agents import NNAgent, SeatAssignment
from bgrl.core.config import PlayConfig, RunClocks
from bgrl.core.errors import ConfigError, EngineError, SchemaError
from bgrl.core.game import StreamSpec, read_game_time
from bgrl.core.play import play_game, run_sync, uniform_forward_for
from bgrl.core.records import from_wire, to_wire
from bgrl.core.rng import GameSeeds
from bgrl.games.goofspiel import GOOFSPIEL
from bgrl.games.leduc import LEDUC
from bgrl.learn.targets import TargetConfig, build_targets, seat_dt
from bgrl.nn.learner_config import LearnerConfig
from bgrl.runtime.config import fresh_config
from bgrl.runtime.run import check_run_time
from bgrl.testing import conformance as C

KINDS = ("vtrace", "gae", "mc")
# seat 0 takes three decisions in turn 0 and two in turn 2; seat 1 reacts in
# turn 0, has turn 1, and acts twice in seat 0's turn 2
PLAYERS = [0, 0, 1, 0, 1, 1, 0, 1, 1, 0]
TURNS = [0, 0, 0, 0, 1, 1, 2, 2, 2, 2]
V = np.array([.2, .4, .5, .3, .6, .7, .5, .4, .2, .8])


def win(lam=1.0):
    return (StreamSpec("win", "prob", lam=lam),)


def rec(finished=True, players=PLAYERS, turns=TURNS, time=None, end=None, v=V):
    T = len(players)
    r = {"meta": {"spec": {}, "seed": 1, "finished": finished, "abandoned": False},
         "steps": {"player": np.array(players, np.int8), "turn_id": np.array(turns, np.int32),
                   "behavior_prob": np.full(T, 0.5, np.float32),
                   "temperature": np.ones(T, np.float32), "sampled": np.ones(T, bool),
                   "value:win": np.asarray(v[:T], np.float32)},
         "returns": {"win": np.array([1.0, 0.0], np.float32)}}
    if not finished:
        r["bootstrap"] = {"win": np.array([0.6, 0.4], np.float32)}
    if time is not None:
        r["steps"]["game_time"] = np.asarray(time, np.float64)
        r["meta"]["game_time_end"] = end
    return r


def targets(r, lam=1.0, **kw):
    shaping = kw.pop("shaping", None)
    return build_targets(r, win(lam), TargetConfig(**kw), shaping=shaping)["win"]


def same(a, b):
    np.testing.assert_array_equal(a.adv, b.adv)
    np.testing.assert_array_equal(a.v_hat, b.v_hat)
    np.testing.assert_array_equal(a.outcome, b.outcome)


# ---- dt ------------------------------------------------------------------------
def test_seat_dt_by_hand():
    r = rec(time=[0, .5, .5, 1, 1, 2, 3.25, 4, 4, 5], end=7)
    s0, s1 = [0, 1, 3, 6, 9], [2, 4, 5, 7, 8]
    assert seat_dt(r, s0, "decision").tolist() == [1, 1, 1, 1, 1]
    assert seat_dt(r, s0, "turn").tolist() == [0, 0, 1, 0, 1]
    assert seat_dt(r, s1, "turn").tolist() == [1, 0, 1, 0, 1]
    assert seat_dt(r, s0, "game").tolist() == [.5, .5, 2.25, 1.75, 2]


# ---- turn ----------------------------------------------------------------------
@pytest.mark.parametrize("finished", [True, False])
@pytest.mark.parametrize("kind", KINDS)
def test_one_decision_turns_equal_the_default(kind, finished):
    r = rec(finished, turns=range(10))
    phi = {"phi": np.linspace(-1, 1, 10) ** 2, "phi_end": [.3, .1]}
    for k in (0.0, 0.7):
        a, b = (targets(r, .8, targets=kind, gamma=.9, k_shape=k, shaping=phi, time_unit=u)
                for u in ("decision", "turn"))
        same(a, b)


@pytest.mark.parametrize("finished", [True, False])
@pytest.mark.parametrize("lam", [0.0, 0.8])
def test_a_turn_shares_one_return(lam, finished):
    """GAE at ratio 1: A_t + V_t is the same for every decision of a turn."""
    t = targets(rec(finished), lam, targets="gae", gamma=.9, time_unit="turn")
    G = t.adv + V
    for turn in ([0, 1, 3], [6, 9], [4, 5], [7, 8]):
        np.testing.assert_allclose(G[turn], G[turn[0]], atol=1e-6)
    assert abs(G[0] - G[6]) > 1e-3
    # by hand, seat 0: the last turn sees the end, the first one the next turn's value
    end = 1.0 if finished else .9 * .6
    np.testing.assert_allclose(G[6], end, atol=1e-6)
    np.testing.assert_allclose(G[0], .9 * ((1 - lam) * V[6] + lam * end), atol=1e-6)


def test_lambda_zero_continues_inside_the_turn():
    """vtrace value targets too: one-step TD between turns, not within them."""
    t = targets(rec(), 0.0, time_unit="turn")
    np.testing.assert_allclose(t.v_hat[[0, 1, 3]], V[6], atol=1e-6)
    d = targets(rec(), 0.0)
    np.testing.assert_allclose(d.v_hat[[0, 1, 3]], V[[1, 3, 6]], atol=1e-6)


@pytest.mark.parametrize("finished", [True, False])
@pytest.mark.parametrize("unit", ["decision", "turn", "game"])
@pytest.mark.parametrize("kind", ["vtrace", "gae"])
def test_shaping_telescopes_with_gamma(kind, unit, finished):
    """At lambda 1 shaping only adds the baseline -k Phi(s_t), plus the
    discounted potential of a truncated end."""
    r = rec(finished, time=np.arange(10) / 3, end=4.0)
    phi = np.linspace(-1, 1, 10) ** 2
    kw = dict(targets=kind, gamma=.8, time_unit=unit)
    plain = targets(r, **kw)
    shaped = targets(r, k_shape=.5, shaping={"phi": phi, "phi_end": [.6, .4]}, **kw)
    # phi_end equals the bootstrap, so its discounted value is the outcome
    end = 0.0 if finished else plain.outcome
    np.testing.assert_allclose(shaped.adv - plain.adv, .5 * (end - phi), atol=1e-6)
    np.testing.assert_array_equal(shaped.v_hat, plain.v_hat)


# ---- gamma ---------------------------------------------------------------------
@pytest.mark.parametrize("unit", ["decision", "turn"])
@pytest.mark.parametrize("finished", [True, False])
def test_gamma_is_used_by_every_kind(finished, unit):
    """At lambda 1 and ratio 1 the three kinds agree, with and without gamma."""
    for gamma in (1.0, 0.9):
        out = [targets(rec(finished), targets=k, gamma=gamma, time_unit=unit) for k in KINDS]
        for t in out[1:]:
            np.testing.assert_allclose(t.adv, out[0].adv, atol=1e-6)
            np.testing.assert_allclose(t.v_hat, out[0].v_hat, atol=1e-6)
        np.testing.assert_allclose(out[0].v_hat, out[0].outcome, atol=1e-6)
    s0 = [0, 1, 3, 6, 9]
    steps = {"decision": [4, 3, 2, 1, 0], "turn": [1, 1, 1, 0, 0]}[unit]
    end = 1.0 if finished else .6 * .9
    np.testing.assert_allclose(out[0].v_hat[s0], end * .9 ** np.array(steps), atol=1e-6)


# ---- game time -----------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
def test_game_time_that_counts_turns_equals_turn(kind):
    players, turns = [0, 0, 1, 0, 1, 1, 0, 1], [0, 0, 0, 1, 1, 1, 2, 2]
    for finished in (True, False):
        r = rec(finished, players, turns, time=turns, end=3)
        same(*(targets(r, .8, targets=kind, gamma=.9, time_unit=u) for u in ("turn", "game")))


def test_fractional_game_time():
    r = rec(players=[0, 0, 0], turns=[0, 0, 1], time=[0, .5, 2], end=9)
    t = targets(r, .5, targets="gae", gamma=.9, time_unit="game")
    a2 = 1 - V[2]
    a1 = .9 ** 1.5 * V[2] - V[1] + (.9 * .5) ** 1.5 * a2
    a0 = .9 ** .5 * V[1] - V[0] + (.9 * .5) ** .5 * a1
    np.testing.assert_allclose(t.adv, [a0, a1, a2], atol=1e-6)


def test_bad_or_missing_game_time():
    with pytest.raises(SchemaError, match="game_time"):
        targets(rec(), time_unit="game")
    for time in (list(range(9)) + [0], [0] * 9 + [np.nan]):
        with pytest.raises(EngineError, match="game_time"):
            targets(rec(time=time, end=20), time_unit="game")
    with pytest.raises(EngineError, match="game_time"):           # the end lies before a step
        targets(rec(time=range(10), end=5), time_unit="game")


def play(gm, spec, cfg=None):
    gen = play_game(gm, spec, "default", GameSeeds.for_game("t", 0, 3),
                    SeatAssignment.mirror(NNAgent(gm, "m"), 2), cfg or PlayConfig(), context=0,
                    game_idx=3, bootstrap_model="m")
    return run_sync([gen], uniform_forward_for(gm))[0]


def test_game_time_is_logged_and_survives_the_wire():
    for cfg in (None, PlayConfig(max_decisions=1)):
        r = from_wire(to_wire(play(LEDUC, {"num_players": 2}, cfg)))
        time = r["steps"]["game_time"]
        assert time.dtype == np.float64 and time.shape == r["steps"]["player"].shape
        assert time[0] == 0 and (np.diff(np.append(time, r["meta"]["game_time_end"])) > 0).all()
        for kind in KINDS:
            t = build_targets(r, LEDUC.streams, TargetConfig(
                targets=kind, time_unit="game", gamma=.9, lam={"win": .5}))
            assert all(np.isfinite(x.adv).all() for x in t.values())
    none = play(GOOFSPIEL, {"num_players": 2, "n_cards": 3})
    assert "game_time" not in none["steps"] and "game_time_end" not in none["meta"]
    r["steps"]["game_time"] = time.astype(np.float32)
    with pytest.raises(SchemaError, match="game_time"):
        from_wire(r)


# ---- config and start-up -------------------------------------------------------
def test_config():
    assert LearnerConfig().time_unit == "decision"
    with pytest.raises(ConfigError, match="time_unit"):
        TargetConfig(time_unit="day")


def test_start_up_check():
    goof, leduc = "bgrl.games.goofspiel:GOOFSPIEL", "bgrl.games.leduc:LEDUC"
    clocks = RunClocks()
    game = ["learner.time_unit=game"]
    assert check_run_time(leduc, fresh_config(LEDUC, game), clocks) == []
    with pytest.raises(ConfigError, match="game_time"):
        check_run_time(goof, fresh_config(GOOFSPIEL, game), clocks)
    seat = ['model.value_family={"win": "seat_vector"}']
    assert check_run_time(goof, fresh_config(GOOFSPIEL, seat), clocks) == []
    notes = check_run_time(goof, fresh_config(GOOFSPIEL, seat + ["learner.gamma=0.99"]), clocks)
    assert len(notes) == 1 and "win" in notes[0]


# ---- conformance ---------------------------------------------------------------
def clocked(fn):
    """Leduc with another clock."""
    base = type(LEDUC.new_state({"num_players": 2}, 0, None))

    class State(base):
        game_time = property(fn)

    def new_state(spec, seed, cfg=None):
        s = LEDUC.new_state(spec, seed, cfg)
        s.__class__ = State
        return s

    return dataclasses.replace(LEDUC, new_state=new_state)


@pytest.mark.parametrize("fn,match", [
    (lambda s: -s.turn, "went back"),
    (lambda s: None if s.turn == 1 else s.turn, "missing in some states"),
    (lambda s: 0.0 if s.is_terminal() else s.turn + 1, "went back"),
    (lambda s: float("inf"), "finite"),
])
def test_conformance_finds_a_bad_clock(fn, match):
    r = C.run_check(clocked(fn), "T1", C.KitConfig(games=6))
    assert not r.passed and match in r.details


def test_conformance_compares_the_clock_of_a_clone():
    s = LEDUC.new_state({"num_players": 2}, 0, None)
    assert read_game_time(s) == 0.0
    a, b = C._snap(LEDUC, s), C._snap(LEDUC, s.clone())
    assert C._diff(a, b) is None
    assert "game_time" in C._diff(a, {**b, "game_time": 1.0})

"""Kuhn poker 2p / 3p with explicit chance."""

import itertools

import numpy as np
import pytest

from bgrl.core.agents import RandomBot, SeatAssignment
from bgrl.core.config import PlayConfig
from bgrl.core.errors import ConfigError, EngineError
from bgrl.core.game import CHANCE_PHASE, CHANCE_PLAYER, check_returns
from bgrl.core.play import play_game
from bgrl.core.rng import GameSeeds
from bgrl.games import kuhn as K
from bgrl.games.kuhn import KUHN2, KUHN3

J, Q, KING = 0, 1, 2


def explicit(n=2):
    return (K.new_state2 if n == 2 else K.new_state3)(
        {"num_players": n, "explicit_chance": True}, 0)


def dealt(cards, moves=()):
    s = explicit(len(cards))
    s.apply_chance(tuple(cards))
    for m in moves:
        s.apply(m)
    return s


def ev(state, policy):
    """Exact expected returns (chips) by walking the tree."""
    if state.is_terminal():
        return state.returns()["chips"]
    if state.current_player == CHANCE_PLAYER:
        tot = 0.0
        for o, p in state.chance_outcomes():
            c = state.clone()
            c.apply_chance(o)
            tot = tot + p * ev(c, policy)
        return tot
    tot = 0.0
    for m, p in policy(state).items():
        if p:
            c = state.clone()
            c.apply(m)
            tot = tot + p * ev(c, policy)
    return tot


def uniform(state):
    return {"p": 0.5, "b": 0.5}


def test_kuhn2_values():
    v = ev(explicit(2), uniform)
    assert abs(v.sum()) < 1e-12
    # NOT 0 per seat, although the game looks symmetric: showdowns
    # cancel over deals, but uniform play folds unevenly by position:
    # 'bp' (1/4) gives seat 0 +1, 'pbp' (1/8) gives it -1 -> EV0 = +1/8.
    np.testing.assert_allclose(v, [0.125, -0.125], atol=1e-12)
    table = {("p", "p"): [1, -1], ("b", "b"): [2, -2], ("b", "p"): [1, -1],
             ("p", "b", "p"): [-1, 1], ("p", "b", "b"): [2, -2]}
    for moves, want in table.items():
        s = dealt((KING, J), moves)
        assert s.is_terminal()
        np.testing.assert_array_equal(s.returns()["chips"], want)
        np.testing.assert_array_equal(s.returns()["win"], [want[0] > 0, want[0] < 0])
        check_returns(KUHN2, s.returns(), 2)
    s = dealt((J, KING), ("b", "b"))
    np.testing.assert_array_equal(s.returns()["chips"], [-2, 2])


def nash_alpha0(state):
    """The alpha = 0 member of the Kuhn Nash family."""
    p, h, card = state.current_player, "".join(state.history), state.cards[state.current_player]
    if p == 0 and h == "":
        return {"p": 1.0, "b": 0.0}
    if p == 0 and h == "pb":
        call = {J: 0.0, Q: 1 / 3, KING: 1.0}[card]
        return {"p": 1 - call, "b": call}
    if h == "p":
        bet = {J: 1 / 3, Q: 0.0, KING: 1.0}[card]
        return {"p": 1 - bet, "b": bet}
    call = {J: 0.0, Q: 1 / 3, KING: 1.0}[card]       # facing a bet
    return {"p": 1 - call, "b": call}


def test_kuhn2_nash_value():
    v = ev(explicit(2), nash_alpha0)
    assert abs(v[0] - (-1 / 18)) < 1e-12 and abs(v.sum()) < 1e-12


def test_kuhn3_rules():
    s = dealt((3, 1, 0))
    assert s.legal_moves() == ["p", "b"] and s.current_player == 0
    for m in ("p", "b", "p", "b"):                   # 1 bets, 2 folds, 0 calls
        assert not s.is_terminal()
        s.apply(m)
    assert s.is_terminal() and s.folded == [False, False, True]
    np.testing.assert_array_equal(s.returns()["chips"], [3, -2, -1])   # 0 has the top card
    s = dealt((0, 1, 2), ("b", "p", "p"))            # everyone folds to the bettor
    np.testing.assert_array_equal(s.returns()["chips"], [2, -1, -1])
    assert abs(ev(explicit(3), uniform).sum()) < 1e-12
    assert KUHN3.stream("chips").scale == 4.0 and KUHN2.stream("chips").scale == 2.0


def test_explicit_mode():
    s = explicit(2)
    assert s.current_player == CHANCE_PLAYER and s.phase == CHANCE_PHASE
    with pytest.raises(EngineError):
        s.legal_moves()
    with pytest.raises(EngineError):
        s.apply("p")
    outs = s.chance_outcomes()
    assert len(outs) == 6 and abs(sum(p for _, p in outs) - 1) < 1e-12
    with pytest.raises(EngineError):
        s.apply_chance((1, 1))
    d = K.new_state2({"num_players": 2}, 7)          # default mode: dealt already
    assert d.current_player == 0 and d.phase == K.PHASE and d.cards is not None
    seats = SeatAssignment(agents=(RandomBot(), RandomBot()))
    gen = play_game(KUHN2, {"num_players": 2, "explicit_chance": True}, "x",
                    GameSeeds.for_game("k", 0, 0), seats, PlayConfig())
    with pytest.raises(ConfigError, match="explicit_chance"):
        next(gen)
    for gm in (KUHN2, KUHN3):
        rng = np.random.default_rng(0)
        for fn in gm.spec_generators.values():
            assert "explicit_chance" not in fn(rng, {}, None)
    with pytest.raises(ConfigError):
        K.new_state2({"num_players": 3}, 0)
    with pytest.raises(ConfigError):
        K.new_state2({"bogus": 1}, 0)


def test_infoset_key():
    a, b = dealt((1, 0), ("p",)), dealt((1, 2), ("p",))
    assert K.infoset_key(a, 0) == K.infoset_key(b, 0)
    assert K.infoset_key(a, 1) != K.infoset_key(b, 1)
    assert K.infoset_key(a, 0) != K.infoset_key(dealt((1, 0), ("b",)), 0)


def test_resample_hidden_and_encoding():
    rng = np.random.default_rng(0)
    for cards in itertools.permutations(range(4), 3):
        s = dealt(cards, ("p",))
        for p in range(3):
            r = s.resample_hidden(p, rng)
            assert r.cards[p] == s.cards[p] and sorted(set(r.cards)) == sorted(r.cards)
            e1, e2 = KUHN3.encoder.encode(s, p), KUHN3.encoder.encode(r, p)
            np.testing.assert_array_equal(e1["global"], e2["global"])
            assert K.infoset_key(r, p) == K.infoset_key(s, p)
            assert r.rng_for('x').random() != s.clone().rng_for('x').random()


def test_heuristic_value():
    s = dealt((KING, J))
    hv = s.heuristic_value(0)
    assert hv["win"][0] == 1.0 and abs(hv["win"].sum() - 1) < 1e-12
    hv = dealt((J, KING)).heuristic_value(0)
    assert hv["win"][0] == 0.0
    hv = dealt((Q, J)).heuristic_value(0)
    assert abs(hv["win"][0] - 0.5) < 1e-12

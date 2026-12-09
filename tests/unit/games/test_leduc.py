"""Leduc hold'em with explicit chance."""

import json

import numpy as np
import pytest

from bgrl.core.agents import RandomBot, SeatAssignment
from bgrl.core.config import PlayConfig
from bgrl.core.errors import ConfigError, EngineError
from bgrl.core.game import CHANCE_PHASE, CHANCE_PLAYER, check_returns
from bgrl.core.play import play_game
from bgrl.core.rng import GameSeeds
from bgrl.games import leduc as L
from bgrl.games.leduc import LEDUC

J1, J2, Q1, Q2, K1, K2 = range(6)


def explicit():
    return L.new_state({"num_players": 2, "explicit_chance": True}, 0)


def dealt(cards, moves=(), public=None):
    """Deal `cards`; apply moves; the public card is applied when the engine
    stops for it."""
    s = explicit()
    s.apply_chance(tuple(cards))
    for m in moves:
        if s.current_player == CHANCE_PLAYER:
            s.apply_chance(public)
        s.apply(m)
    if s.current_player == CHANCE_PLAYER and public is not None:
        s.apply_chance(public)
    return s


def walk(state, visit):
    """Visit every decision node of the explicit-chance tree."""
    if state.is_terminal():
        return
    if state.current_player == CHANCE_PLAYER:
        for o, _ in state.chance_outcomes():
            c = state.clone()
            c.apply_chance(o)
            walk(c, visit)
        return
    visit(state)
    for m in state.legal_moves():
        c = state.clone()
        c.apply(m)
        walk(c, visit)


# ---- independent enumerator (from the rules, not the engine) ----------------
def round_prefixes():
    """(decision prefixes, sequences that end the round with a call)."""
    dec, cont = [], []

    def go(seq, raises, facing):
        dec.append(seq)
        moves = (["f", "c"] if facing else ["c"]) + (["r"] if raises < 2 else [])
        for m in moves:
            s = seq + m
            if m == "r":
                go(s, raises + 1, True)
            elif m == "c":
                if len(s) >= 2:
                    cont.append(s)
                else:
                    go(s, raises, False)
    go("", 0, False)
    return dec, cont


def brute_counts():
    dec, cont = round_prefixes()
    by_rank, by_card = set(), set()
    for p in dec:
        for card in range(6):
            by_rank.add((len(p) % 2, card // 2, None, p))
            by_card.add((len(p) % 2, card, None, p))
    for s1 in cont:
        for p in dec:
            for card in range(6):
                for pub in range(6):
                    if pub == card:
                        continue
                    by_rank.add((len(p) % 2, card // 2, pub // 2, s1 + "|" + p))
                    by_card.add((len(p) % 2, card, pub, s1 + "|" + p))
    return len(by_rank), len(by_card), len(dec), len(cont)


def test_leduc_tree():
    keys, suited = set(), set()

    def visit(s):
        p = s.current_player
        keys.add(L.infoset_key(s, p))
        hist = "|".join("".join(h) for h in s.history[:s.round + 1])
        suited.add(json.dumps([p, s.cards[p], s.public, hist]))
    walk(explicit(), visit)
    n_rank, n_card, n_dec, n_cont = brute_counts()
    assert (n_dec, n_cont) == (6, 5)
    # Rank-keyed (what infoset_key and the encoder see): 2 x 3 x (3 + 5 x 3 x 3) = 288.
    assert len(keys) == n_rank == 288
    # The literature's 936 keys on suited card ids: 6 x (6 + 5 x 6 x 5 x ... ) --
    # 6 round-1 nodes x 6 cards + 5 x 6 round-2 nodes x 30 (card, public) = 936.
    assert len(suited) == n_card == 936


def uniform_ev(state):
    if state.is_terminal():
        return state.returns()["chips"]
    if state.current_player == CHANCE_PLAYER:
        tot = 0.0
        for o, p in state.chance_outcomes():
            c = state.clone()
            c.apply_chance(o)
            tot = tot + p * uniform_ev(c)
        return tot
    legal = state.legal_moves()
    tot = 0.0
    for m in legal:
        c = state.clone()
        c.apply(m)
        tot = tot + uniform_ev(c) / len(legal)
    return tot


def test_uniform_value_zero_sum():
    v = uniform_ev(explicit())
    assert abs(v.sum()) < 1e-12
    # Frozen exact value (computed by this tree walk; seat 0 under uniform play).
    assert abs(v[0] - UNIFORM_EV0) < 1e-12, v


UNIFORM_EV0 = -0.078125


def test_raise_limits():
    s = dealt((K1, J1))
    assert s.legal_moves() == ["c", "r"]
    s.apply("r")
    assert s.contrib == [3, 1] and s.legal_moves() == ["f", "c", "r"]
    s.apply("r")
    assert s.contrib == [3, 5] and s.legal_moves() == ["f", "c"]     # 2 raises: capped
    with pytest.raises(EngineError):
        s.apply("r")
    s.apply("c")
    assert s.current_player == CHANCE_PLAYER and s.round == 1
    s.apply_chance(Q1)
    assert s.legal_moves() == ["c", "r"] and s.current_player == 0
    for m, want in (("c", ["c", "r"]), ("r", ["c", "r"]), ("r", ["f", "c", "r"]),
                    ("c", ["f", "c"])):
        assert s.legal_moves() == want
        s.apply(m)
    assert s.is_terminal() and s.contrib == [13, 13]
    np.testing.assert_array_equal(s.returns()["chips"], [13, -13])
    assert LEDUC.stream("chips").scale == 13.0
    check_returns(LEDUC, s.returns(), 2)


def test_fold_not_offered_without_bet():
    s = dealt((Q1, K1))
    enc = LEDUC.encoder
    assert s.legal_moves() == ["c", "r"]
    head, flat = enc.legal_cells(s, 0)
    assert flat.tolist() == [1, 2] and head.tolist() == [0, 0]
    with pytest.raises(EngineError):
        s.apply("f")
    s.apply("c")
    assert s.legal_moves() == ["c", "r"]
    s.apply("c")
    s.apply_chance(J1)
    assert s.legal_moves() == ["c", "r"]
    s.apply("r")
    assert s.legal_moves() == ["f", "c", "r"]
    assert enc.legal_cells(s, 1)[1].tolist() == [0, 1, 2]
    for m in s.legal_moves():
        assert enc.move_to_cell(s, 1, m) == (0, L.ACTIONS.index(m))


def test_showdown_and_fold():
    # pair with the public card beats a higher rank
    s = dealt((J1, K1), ("c", "c", "c", "c"), public=J2)
    np.testing.assert_array_equal(s.returns()["win"], [1, 0])
    np.testing.assert_array_equal(s.returns()["chips"], [1, -1])
    # higher rank wins without a pair
    s = dealt((Q1, K1), ("r", "c", "r", "c"), public=J1)
    np.testing.assert_array_equal(s.returns()["chips"], [-7, 7])
    # equal ranks split
    s = dealt((Q1, Q2), ("c", "c", "r", "c"), public=K1)
    np.testing.assert_array_equal(s.returns()["win"], [0.5, 0.5])
    np.testing.assert_array_equal(s.returns()["chips"], [0, 0])
    check_returns(LEDUC, s.returns(), 2)
    # fold
    s = dealt((K1, J1), ("r", "f"))
    assert s.is_terminal()
    np.testing.assert_array_equal(s.returns()["chips"], [1, -1])
    assert s.raw_outcome()["chips"].tolist() == [1, -1]


def test_explicit_mode():
    s = explicit()
    assert s.current_player == CHANCE_PLAYER and s.phase == CHANCE_PHASE
    with pytest.raises(EngineError):
        s.legal_moves()
    with pytest.raises(EngineError):
        s.apply("c")
    outs = s.chance_outcomes()
    assert len(outs) == 30 and abs(sum(p for _, p in outs) - 1) < 1e-12
    for bad in ((1, 1), (0, 6), 3):
        with pytest.raises(EngineError):
            s.apply_chance(bad)
    s.apply_chance((K1, J1))
    s.apply("c")
    s.apply("c")
    outs = s.chance_outcomes()
    assert sorted(o for o, _ in outs) == [J2, Q1, Q2, K2]
    with pytest.raises(EngineError):
        s.apply_chance(K1)                           # already dealt
    d = L.new_state({"num_players": 2}, 7)           # default mode: dealt already
    assert d.current_player == 0 and d.phase == L.PHASE and d.cards is not None
    d.apply("c")
    d.apply("c")
    assert d.public is not None and d.public not in d.cards and d.current_player == 0
    seats = SeatAssignment(agents=(RandomBot(), RandomBot()))
    gen = play_game(LEDUC, {"num_players": 2, "explicit_chance": True}, "x",
                    GameSeeds.for_game("l", 0, 0), seats, PlayConfig())
    with pytest.raises(ConfigError, match="explicit_chance"):
        next(gen)
    rng = np.random.default_rng(0)
    for fn in LEDUC.spec_generators.values():
        assert "explicit_chance" not in fn(rng, {}, None)
    with pytest.raises(ConfigError):
        L.new_state({"num_players": 3}, 0)
    with pytest.raises(ConfigError):
        L.new_state({"bogus": 1}, 0)


def test_infoset_key_and_encoding():
    a = dealt((K1, J1), ("r",))
    b = dealt((K2, Q1), ("r",))
    assert L.infoset_key(a, 0) == L.infoset_key(b, 0)       # same rank, hidden differs
    assert L.infoset_key(a, 1) != L.infoset_key(b, 1)
    np.testing.assert_array_equal(LEDUC.encoder.encode(a, 0)["global"],
                                  LEDUC.encoder.encode(b, 0)["global"])
    # every distinct infoset key has a distinct encoding (and vice versa)
    enc = {}

    def visit(s):
        p = s.current_player
        k = L.infoset_key(s, p)
        e = LEDUC.encoder.encode(s, p)["global"].tobytes()
        assert enc.setdefault(k, e) == e
    walk(explicit(), visit)
    assert len(set(enc.values())) == len(enc) == 288


def test_resample_hidden():
    rng = np.random.default_rng(0)
    for seed in range(20):
        s = L.new_state({"num_players": 2}, seed)
        s.apply("c")
        for p in range(2):
            r = s.resample_hidden(p, rng)
            assert r.cards[p] == s.cards[p] and r.cards[0] != r.cards[1]
            assert r._pending_public not in r.cards and r._pending_public is not None
            assert L.infoset_key(r, p) == L.infoset_key(s, p)
            assert r.rng_for('x').random() != s.clone().rng_for('x').random()
        s.apply("c")                                  # public revealed
        r = s.resample_hidden(0, rng)
        assert r.public == s.public and r.cards[1] not in (r.cards[0], r.public)


def test_heuristic_value():
    hv = dealt((K1, J1), ("c", "c"), public=K2).heuristic_value(0)
    assert hv["win"][0] == 1.0
    hv = dealt((J1, K1)).heuristic_value(0)
    assert 0 < hv["win"][0] < 0.5 and abs(hv["win"].sum() - 1) < 1e-12

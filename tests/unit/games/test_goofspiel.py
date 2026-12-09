"""Goofspiel: engine, encoder and game modules."""

import json
import time

import numpy as np
import pytest

from bgrl.core import game as G
from bgrl.core.errors import ConfigError, EngineError
from bgrl.core.policy import cells_for, observe
from bgrl.core.rng import check_no_global_random
from bgrl.core.schema import validate_item
from bgrl.games import goofspiel as gs
from bgrl.games.goofspiel import GOOFSPIEL, GOOFSPIEL_PTR

MODULES = (GOOFSPIEL, GOOFSPIEL_PTR)


def random_states(n_games=20, seed=0, spec=None):
    """Every decision state of `n_games` random games (live objects cloned)."""
    rng = np.random.default_rng(seed)
    out = []
    for g in range(n_games):
        sp = spec or {"num_players": int(rng.integers(2, 5)), "n_cards": int(rng.integers(3, 9))}
        s = gs.new_state(sp, 1000 + g)
        while not s.is_terminal():
            out.append(s.clone())
            moves = s.legal_moves()
            s.apply(moves[int(rng.integers(len(moves)))])
    return out


def play(state, bids):
    for b in bids:
        assert not state.is_terminal()
        state.apply(b)


# ---------------------------------------------------------------------------
def test_rules():
    s = gs.new_state({"num_players": 3, "n_cards": 3}, 7)
    s.prizes = [3, 1, 2]                    # scripted deck (direct edit)
    assert s.prize == 3 and s.current_player == 0 and s.turn == 0
    # round 1: tie at the top bid (3, 3) -> both disqualified; seat 2's
    # unique bid of 1 takes the prize
    play(s, [3, 3, 1])
    assert s.points == [0, 0, 3] and s.history[-1] == (3, (3, 3, 1), 2)
    assert s.turn == 1 and s.prize == 1 and s.last_ply_blocks_undo
    # round 2: 2s tie -> disqualified; seat 1's unique 1 takes prize 1.
    play(s, [2, 1, 2])
    # round 3 is forced and settles at once: bids 1, 2, 3 -> seat 2 takes 2.
    assert s.history[-2] == (1, (2, 1, 2), 1)
    assert s.is_terminal() and s.turn == 3
    assert s.history[-1] == (2, (1, 2, 3), 2)
    assert s.points == [0, 1, 5]
    r = s.returns()
    np.testing.assert_allclose(r["win"], [0, 0, 1])
    np.testing.assert_allclose(r["margin"], [-3, -1.5, 4.5])
    np.testing.assert_allclose(s.raw_outcome()["points"], [0, 1, 5])
    # no unique bid at all -> prize discarded
    s4 = gs.new_state({"num_players": 2, "n_cards": 3}, 7)
    s4.prizes = [3, 1, 2]
    play(s4, [2, 2])
    assert s4.points == [0, 0] and s4.history[-1] == (3, (2, 2), -1)
    G.check_returns(GOOFSPIEL, r, 3)


def test_rules_unique_top_and_tied_final():
    s = gs.new_state({"num_players": 2, "n_cards": 3}, 3)
    s.prizes = [2, 1, 3]
    play(s, [3, 1])        # seat 0 takes 2
    play(s, [1, 3])        # seat 1 takes 1; last round forced: 2 vs 2 tie
    assert s.is_terminal() and s.points == [2, 1]
    s2 = gs.new_state({"num_players": 2, "n_cards": 3}, 3)
    s2.prizes = [1, 2, 3]
    play(s2, [3, 1])       # seat 0 takes 1
    play(s2, [1, 2])       # seat 1 takes 2; forced 2 vs 3 -> seat 1 takes 3
    assert s2.points == [1, 5]
    s3 = gs.new_state({"num_players": 2, "n_cards": 3}, 3)
    s3.prizes = [1, 2, 3]
    play(s3, [1, 2])       # seat 1 takes 1
    play(s3, [3, 1])       # seat 0 takes 2; forced 2 vs 3 -> seat 1 takes 3
    assert s3.points == [2, 4]
    s4 = gs.new_state({"num_players": 2, "n_cards": 4}, 3)
    s4.prizes = [1, 2, 3, 4]
    play(s4, [4, 1, 1, 4, 3, 2])   # 1 -> seat 0, 2 -> seat 1, 3 -> seat 0;
    assert s4.is_terminal()        # forced 2 vs 3 -> seat 1 takes 4
    assert s4.points == [4, 6]
    s5 = gs.new_state({"num_players": 2, "n_cards": 3}, 3)
    s5.prizes = [1, 2, 3]
    play(s5, [2, 1, 3, 2])         # 1 -> s0, 2 -> s0; forced 1 vs 3 -> s1 takes 3
    np.testing.assert_allclose(s5.returns()["win"], [0.5, 0.5])   # 3 vs 3


def test_illegal_and_terminal():
    s = gs.new_state({"num_players": 2, "n_cards": 4}, 0)
    with pytest.raises(EngineError):
        s.apply(9)
    with pytest.raises(EngineError):
        s.apply(True)
    assert s.returns() is None
    while not s.is_terminal():
        s.apply(s.legal_moves()[0])
    assert s.legal_moves() == []
    with pytest.raises(EngineError):
        s.apply(1)


def test_bad_spec():
    for spec in ({"num_players": 5}, {"num_players": 1}, {"n_cards": 2},
                 {"n_cards": 9}, {"n_cards": 4.0}, {"explicit_chance": True},
                 {"colour": 1}):
        with pytest.raises(ConfigError):
            gs.new_state(spec, 0)


def test_settle_last_round():
    for st in random_states(30, seed=1):
        # C-settle: no decision with a single legal move, never in round K
        assert len(st.legal_moves()) >= 2
        assert st.turn < st.n_cards - 1
    s = gs.new_state({"num_players": 4, "n_cards": 5}, 11)
    n_decisions = 0
    while not s.is_terminal():
        s.apply(s.legal_moves()[-1])
        n_decisions += 1
    assert n_decisions == 4 * (5 - 1) and len(s.history) == 5


def test_determinism_and_clone():
    a = gs.new_state({"num_players": 3, "n_cards": 6}, 42)
    b = gs.new_state({"num_players": 3, "n_cards": 6}, 42)
    assert a.prizes == b.prizes
    c = a.clone()
    a.apply(a.legal_moves()[0])
    assert c.pending == [] and c.hands[0] == list(range(1, 7))   # independent
    c.apply(c.legal_moves()[0])
    assert c.state_digest() == a.state_digest()
    # the deck streams continue identically
    assert a.rng_for("deck").integers(1 << 30) == c.rng_for("deck").integers(1 << 30)


def test_no_global_random():
    assert check_no_global_random(gs) == []


def test_hidden():
    s = gs.new_state({"num_players": 4, "n_cards": 6}, 5)
    play(s, [4, 2])                         # seats 0, 1 committed
    before = {p: GOOFSPIEL.encoder.encode(s, p) for p in (1, 2, 3)}
    # direct edit: seat 0's pending bid 4 -> 6 (hand swaps accordingly)
    s.hands[0].remove(6)
    s.hands[0].append(4)
    s.hands[0].sort()
    s.pending[0] = 6
    for p in (1, 2, 3):
        after = GOOFSPIEL.encoder.encode(s, p)
        for k in before[p]:
            np.testing.assert_array_equal(before[p][k], after[k], err_msg=f"p{p} {k}")
    # the privileged view does see it (T13 exercise)
    priv = GOOFSPIEL.encoder.encode(s, 2, "privileged")["opp_bids"]
    # seat 0 is relative slot 2 for player 2 (4 seats)
    assert priv[1, 5] == 1.0 and priv[2, 1] == 1.0 and priv.sum() == 2


def test_resample_hidden():
    rng = np.random.default_rng(3)
    for st in random_states(15, seed=2):
        for p in range(st.num_players):
            r = st.resample_hidden(p, rng)
            e0 = GOOFSPIEL.encoder.encode(st, p)
            e1 = GOOFSPIEL.encoder.encode(r, p)
            for k in e0:
                np.testing.assert_array_equal(e0[k], e1[k])
            assert gs.infoset_key(st, p) == gs.infoset_key(r, p)
            if p == st.current_player:
                assert r.legal_moves() == st.legal_moves()
            assert r.prize == st.prize and r.points == st.points
            assert sorted(r.prizes) == sorted(st.prizes)
            for q in range(st.num_players):
                assert r.public_hand(q) == st.public_hand(q)
            assert r.pending[p:p + 1] == st.pending[p:p + 1]
    # planning_state goes through resample_hidden (hidden_info)
    st = random_states(1, seed=4)[3]
    ps = G.planning_state(GOOFSPIEL, st, st.current_player, rng)
    assert ps is not st and ps.legal_moves() == st.legal_moves()


def test_heads():
    for st in random_states(15, seed=6):
        p = st.current_player
        moves = st.legal_moves()
        for gm in MODULES:
            enc = gm.encoder
            h, f = cells_for(enc, st, p, moves)          # injectivity checked
            fh, ff = enc.legal_cells(st, p)
            np.testing.assert_array_equal(h, fh)
            np.testing.assert_array_equal(f, ff)
            assert (h == 0).all()
            if gm is GOOFSPIEL:
                np.testing.assert_array_equal(f, np.asarray(moves) - 1)
            else:
                hx = enc.encode(st, p)["hand_x"]
                np.testing.assert_array_equal(f, np.arange(len(moves)))
                np.testing.assert_allclose(hx[f, 0] * gs.K_MAX, moves)
            obs = observe(gm, st, p)
            assert obs.legal["bid"].sum() == len(moves)
            if gm is GOOFSPIEL:
                assert obs.legal["bid"].shape == (gs.K_MAX,)
            else:
                assert obs.legal["bid"].shape == (len(moves),)
            for v in ("infoset", "privileged"):
                validate_item(enc.schema, enc.encode(st, p, v), view=v)


def test_encoding_layout():
    s = gs.new_state({"num_players": 3, "n_cards": 6}, 9)
    s.prizes = [5, 1, 2, 3, 4, 6]
    play(s, [5, 1, 2])                       # seat 0 takes 5
    play(s, [6])                             # seat 0 pending 6, seat 1 to act
    e = GOOFSPIEL.encoder.encode(s, 1)
    g = e["global"]
    assert g.shape == (gs.G_SIZE,) and g[gs.G_PRIZE + 0] == 1.0       # prize 1
    assert g[gs.G_ROUND] == pytest.approx(1 / 8)
    assert g[gs.G_COMMITTED] == pytest.approx(1 / 3)
    # points per relative slot: slot 0 = seat 1, slot 2 = seat 0
    np.testing.assert_allclose(g[gs.G_POINTS:gs.G_POINTS + 4], [0, 0, 5 / 21, 0])
    hands = g[gs.G_HANDS:gs.G_OFFSET].reshape(3, 8)
    np.testing.assert_array_equal(np.flatnonzero(hands[0]) + 1, [1, 3, 4, 5, 6])  # seat 2
    np.testing.assert_array_equal(np.flatnonzero(hands[1]) + 1, [1, 2, 3, 4, 6])  # seat 0, public
    assert hands[2].sum() == 0
    np.testing.assert_allclose(e["rules"], [6 / 8, 3 / 4])
    np.testing.assert_allclose(e["hand_x"][:, 0] * 8, [2, 3, 4, 5, 6])
    assert e["hand_x"].dtype == np.float32
    assert "opp_bids" not in e


def test_static_rules_constant():
    sts = random_states(1, seed=8, spec={"num_players": 4, "n_cards": 5})
    vals = {GOOFSPIEL.encoder.encode(st, p)["rules"].tobytes()
            for st in sts for p in range(4)}
    assert len(vals) == 1


def test_heuristic_value_and_bot():
    s = gs.new_state({"num_players": 3, "n_cards": 6}, 1)
    s.points = [6, 0, 3]
    hv = s.heuristic_value(1)
    assert hv["win"].sum() == pytest.approx(1.0) and np.argmax(hv["win"]) == 0
    np.testing.assert_allclose(hv["margin"], [4.5, -4.5, 0.0])
    s.prizes[0] = 4
    assert gs.match_bot(s, None) == 4
    s.hands[0].remove(4)
    assert gs.match_bot(s, None) == 3        # nearest, lower on ties
    assert GOOFSPIEL.bots["match"] is gs.match_bot


def test_modules_and_specs():
    for gm in MODULES:
        assert gm.simultaneous_phases == ("bid",) and gm.hidden_info
        assert gm.turn_unit == "round" and gm.primary_stream == "win"
        assert set(gm.spec_generators) == {"default", "small"}
    assert GOOFSPIEL.encoder.actions.heads[0].kind == "fixed"
    assert GOOFSPIEL_PTR.encoder.actions.heads[0].kind == "pointer"
    assert G.load_game("bgrl.games.goofspiel:GOOFSPIEL") is GOOFSPIEL
    assert G.load_game("bgrl.games.goofspiel:GOOFSPIEL_PTR") is GOOFSPIEL_PTR
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(200):
        sp = GOOFSPIEL.spec_generators["default"](rng, {}, None)
        assert sp["n_cards"] == 6 and GOOFSPIEL.num_players(sp) == sp["num_players"]
        seen.add(sp["num_players"])
        json.dumps(sp)
    assert seen == {2, 3, 4}
    assert GOOFSPIEL.spec_generators["default"](rng, {"num_players": 3}, None)["num_players"] == 3
    assert GOOFSPIEL.spec_generators["small"](rng, {}, None) == {"num_players": 2, "n_cards": 4}
    ev = GOOFSPIEL.eval_specs(None)
    assert [e["num_players"] for e in ev["default"]] == [2, 3, 4]
    for e in ev["default"]:
        gs.new_state(e, 0)


def test_moves_json_roundtrip():
    for st in random_states(5, seed=9):
        for m in st.legal_moves():
            assert json.loads(json.dumps(m)) == m and type(m) is int


def test_speed():
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for g in range(1000):
        s = gs.new_state({"num_players": 4, "n_cards": 6}, g)
        while not s.is_terminal():
            obs = observe(GOOFSPIEL, s, s.current_player)
            s.apply(obs.moves[int(rng.integers(len(obs.moves)))])
        G.check_returns(GOOFSPIEL, s.returns(), 4)
    assert time.perf_counter() - t0 < 10.0

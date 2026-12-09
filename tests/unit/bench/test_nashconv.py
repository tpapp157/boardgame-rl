"""Game tree walk and exact NashConv of the toy games."""

import itertools

import numpy as np
import pytest

from bgrl.core.errors import SchemaError
from bgrl.games import kuhn as K
from bgrl.games import leduc as L
from bgrl.games.kuhn import KUHN2, KUHN3
from bgrl.games.leduc import LEDUC
from bgrl.testing.bench.nashconv import nashconv, uniform_nashconv
from bgrl.testing.bench.treewalk import (CHANCE, TERMINAL, GameTree, encode_key,
                                         policy_from_fn, pure_policy, uniform_policy)

# Published uniform-random NashConv of the standard games: Kuhn poker = 11/12,
# Leduc poker = 4.747222222222222 (same rules as bgrl.games.leduc: no fold
# without a bet, raises 2/4, cap 2).
KUHN2_UNIFORM_NC = 11 / 12
LEDUC_UNIFORM_NC = 4.747222222222222
# Exact values from this walk, frozen as regression values:
KUHN3_UNIFORM_NC = 2.0625
LEDUC_UNIFORM_V0 = -0.078125


@pytest.fixture(scope="module")
def trees():
    return {"kuhn2": GameTree.build(KUHN2), "kuhn3": GameTree.build(KUHN3),
            "leduc": GameTree.build(LEDUC)}


def random_policy(tree, seed):
    rng = np.random.default_rng(seed)
    return {k: rng.dirichlet(np.ones(len(i.moves))) for k, i in tree.infosets.items()}


def kuhn_nash_alpha0(state, player, moves):
    J, Q, KING = 0, 1, 2
    h, card = "".join(state.history), state.cards[player]
    if player == 0 and h == "":
        b = 0.0
    elif h == "p":
        b = {J: 1 / 3, Q: 0.0, KING: 1.0}[card]
    else:                                             # facing a bet: 'b' = call
        b = {J: 0.0, Q: 1 / 3, KING: 1.0}[card]
    return {"p": 1 - b, "b": b}


def test_kuhn2_uniform_and_nash(trees):
    t = trees["kuhn2"]
    assert t.infoset_count(0) == t.infoset_count(1) == 6
    r = uniform_nashconv(t)
    assert abs(r.nashconv - KUHN2_UNIFORM_NC) < 1e-9
    assert abs(r.exploitability - KUHN2_UNIFORM_NC / 2) < 1e-9
    np.testing.assert_allclose(r.values, [0.125, -0.125], atol=1e-12)
    r = nashconv(t, policy_from_fn(t, kuhn_nash_alpha0))
    assert abs(r.nashconv) < 1e-9 and np.all(r.gains > -1e-12)
    assert abs(r.values[0] + 1 / 18) < 1e-12


def test_best_response_matches_brute_force(trees):
    """BR value == max over ALL pure strategies of the seat (Kuhn 2p: 2^6)."""
    t = trees["kuhn2"]
    pol = random_policy(t, 0)
    for p in range(2):
        keys = [k for k, i in t.infosets.items() if i.player == p]
        best = max(t.expected_returns(pure_policy(t, dict(zip(keys, bits)), pol),
                                      "chips")["chips"][p]
                   for bits in itertools.product(range(2), repeat=len(keys)))
        v, choice = t.best_response(pol, p, "chips")
        assert abs(v - best) < 1e-12
        assert set(choice) == set(keys)
        # plugging the BR in reproduces its value
        v2 = t.expected_returns(pure_policy(t, choice, pol), "chips")["chips"][p]
        assert abs(v2 - v) < 1e-12


def test_kuhn3_walk(trees):
    t = trees["kuhn3"]
    assert t.n_nodes == 601 and [t.infoset_count(p) for p in range(3)] == [16, 16, 16]
    assert t.kind[0] == CHANCE and len(t.children[0]) == 24
    assert all(t.kind[c] == TERMINAL or c > n for n in range(t.n_nodes) for c in t.children[n])
    r = uniform_nashconv(t)
    assert abs(r.nashconv - KUHN3_UNIFORM_NC) < 1e-12
    assert abs(r.values.sum()) < 1e-12 and np.all(r.gains > 0)
    # every seat is treated alike: BR consistency + no random pure strategy beats it
    pol = random_policy(t, 1)
    res = nashconv(t, pol)
    rng = np.random.default_rng(2)
    for p in range(3):
        keys = [k for k, i in t.infosets.items() if i.player == p]
        v2 = t.expected_returns(pure_policy(t, res.br[p], pol), "chips")["chips"][p]
        assert abs(v2 - res.br_values[p]) < 1e-12
        for _ in range(50):
            ch = {k: int(rng.integers(2)) for k in keys}
            assert t.expected_returns(pure_policy(t, ch, pol), "chips")["chips"][p] \
                <= res.br_values[p] + 1e-12
    # relabelling the infosets (game's own infoset_key instead of the encoding)
    # changes nothing
    t2 = GameTree.build(KUHN3, key_fn=K.infoset_key)
    ek = encode_key(KUHN3)
    pol2 = {k: pol[ek(i.state, i.player)] for k, i in t2.infosets.items()}
    r2 = nashconv(t2, pol2)
    assert len(t2.infosets) == len(t.infosets)
    np.testing.assert_allclose(r2.br_values, res.br_values, atol=1e-12)
    np.testing.assert_allclose(r2.values, res.values, atol=1e-12)


def test_leduc_uniform(trees):
    t = trees["leduc"]
    assert len(t.infosets) == 288                     # encoder keys == rank keys
    r = uniform_nashconv(t)
    assert abs(r.nashconv - LEDUC_UNIFORM_NC) < 1e-9
    assert abs(r.values[0] - LEDUC_UNIFORM_V0) < 1e-12 and abs(r.values.sum()) < 1e-12
    t2 = GameTree.build(LEDUC, key_fn=L.infoset_key)
    assert abs(uniform_nashconv(t2).nashconv - LEDUC_UNIFORM_NC) < 1e-9
    pol = random_policy(t, 3)
    res = nashconv(t, pol)
    for p in range(2):
        v2 = t.expected_returns(pure_policy(t, res.br[p], pol), "chips")["chips"][p]
        assert abs(v2 - res.br_values[p]) < 1e-12 and res.gains[p] > 0


def test_policy_validation(trees):
    t = trees["kuhn2"]
    pol = uniform_policy(t)
    bad = dict(pol)
    bad.pop(next(iter(bad)))
    with pytest.raises(SchemaError):
        nashconv(t, bad)
    bad = {k: np.array([0.7, 0.7]) for k in pol}
    with pytest.raises(SchemaError):
        nashconv(t, bad)
    r = nashconv(t, pol, stream="win")             # any declared stream works
    assert r.stream == "win" and r.nashconv > 0


def test_merging_key_is_refused():
    with pytest.raises(SchemaError, match="merges"):
        GameTree.build(LEDUC, key_fn=lambda s, p: p)   # all of a seat's nodes in one key


def test_model_policy():
    torch = pytest.importorskip("torch")
    from bgrl.core.agents import NNAgent
    from bgrl.nn.local import LocalInference
    from bgrl.nn.model import build_for_game
    from bgrl.nn.model_config import ModelConfig
    from bgrl.nn.wrap import PolicyValue
    from bgrl.testing.bench.nashconv import model_policy, model_policy_from

    torch.manual_seed(0)
    pv = PolicyValue(build_for_game(KUHN2, ModelConfig(dim=16, blocks=1, heads=2)),
                     KUHN2.encoder.actions, KUHN2.streams)
    t = GameTree.build(KUHN2)
    pol = model_policy_from(t, KUHN2, pv)
    r = nashconv(t, pol)
    assert r.nashconv > 0 and np.all(r.gains > -1e-12)
    # same probabilities as NNAgent's behaviour policy
    li = LocalInference("cpu", gm=KUHN2)
    li.add_model("m", pv)
    rng = np.random.default_rng(0)
    for k, info in list(t.infosets.items())[:6]:
        gen = NNAgent(KUHN2, "m").act(info.state, info.player, rng)
        reqs = next(gen)
        try:
            gen.send(li.forward("m", reqs))
        except StopIteration as stop:
            move, ainfo = stop.value
        assert abs(ainfo.behavior_prob - pol[k][list(info.moves).index(move)]) < 1e-6
    # a very hot temperature is uniform: NashConv -> 11/12
    hot = model_policy(t, KUHN2, li.forward, "m", temperature=1e6)
    assert abs(nashconv(t, hot).nashconv - KUHN2_UNIFORM_NC) < 1e-4

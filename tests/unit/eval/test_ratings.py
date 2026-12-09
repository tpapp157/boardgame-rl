"""Ratings unit tests: rankings, ties, truncation modes, connectivity."""

from __future__ import annotations

import math
from itertools import permutations, product

import numpy as np
import pytest

from bgrl.core.errors import ConfigError, SchemaError
from bgrl.eval import ratings as R
from fixtures.ledger_sim import make_row, simulate


# ---------------------------------------------------------------- ranking_of
def test_ranking_of_primary_then_rank_key():
    row = {"returns": {"win": [0.0, 1.0, 0.0, 0.0]},
           "rank_key": [[5, 1], [9, 0], [5, 1], [7, 0]]}
    assert R.ranking_of(row, "win") == [(1,), (3,), (0, 2)]


def test_ranking_of_shared_win_and_no_rank_key():
    row = {"returns": {"win": [0.5, 0.0, 0.5]}, "rank_key": None}
    assert R.ranking_of(row, "win") == [(0, 2), (1,)]


def test_ranking_of_missing_stream():
    with pytest.raises(SchemaError):
        R.ranking_of({"returns": {"chips": [1, -1]}}, "win")


# ---------------------------------------------------------------- ties
def _brute_loglik(games, p):
    """Independent marginal PL likelihood: sum over all strict orders."""
    total = 0.0
    for g in games:
        lik = 0.0
        for combo in product(*[permutations(b) for b in g]):
            order = [x for blk in combo for x in blk]
            pr = 1.0
            for s in range(len(order) - 1):
                pr *= p[order[s]] / sum(p[o] for o in order[s:])
            lik += pr
        total += math.log(lik)
    return total


GAMES_3 = [((0, 1), (2,)), ((0, 1), (2,)), ((1,), (2,), (0,)), ((2,), (0, 1)),
           ((0,), (2,)), ((2,), (1,)), ((1, 2), (0,)), ((0,), (1,), (2,))]


def test_pl_loglik_matches_brute_force():
    p = np.array([0.5, 0.3, 0.2])
    assert R.pl_loglik(GAMES_3, p) == pytest.approx(_brute_loglik(GAMES_3, p), abs=1e-12)


def test_top_tie_block_marginalised_exactly():
    p = R.pl_fit(GAMES_3, 3, tol=1e-14, iters=200000)
    base = _brute_loglik(GAMES_3, p)
    # stationary point of the brute-force marginal likelihood (log-space grad)
    h = 1e-5
    for i in range(3):
        up, dn = np.log(p), np.log(p)
        up[i] += h
        dn[i] -= h
        g = (_brute_loglik(GAMES_3, np.exp(up)) - _brute_loglik(GAMES_3, np.exp(dn))) / (2 * h)
        assert abs(g) < 1e-5
    # and a maximum: no random nearby point does better
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = p * np.exp(rng.normal(0, 0.2, 3))
        assert _brute_loglik(GAMES_3, q) <= base + 1e-9


def test_all_tied_game_contributes_nothing():
    g0 = [((0,), (1,), (2,)), ((1,), (0,)), ((2,), (0,)), ((1,), (2,)), ((0,), (2,))]
    p0 = R.pl_fit(g0, 3, tol=1e-14)
    p1 = R.pl_fit(g0 + [((0, 1, 2),), ((0, 2),)], 3, tol=1e-14)
    np.testing.assert_allclose(p0, p1, atol=1e-12)


def test_copies_only_pool_contributes_nothing():
    g0 = [((0,), (1,)), ((1,), (2,)), ((2,), (0,)), ((0,), (2,))]
    p0 = R.pl_fit(g0, 3, tol=1e-14)
    p1 = R.pl_fit(g0 + [((1,), (1,))], 3, tol=1e-14)
    np.testing.assert_allclose(p0, p1, atol=1e-12)


def test_bt_equals_pl_on_2p():
    rng = np.random.default_rng(3)
    p_true = np.array([0.1, 0.3, 0.6, 0.2])
    games, W = [], np.zeros((4, 4))
    for _ in range(400):
        a, b = (int(x) for x in rng.choice(4, 2, replace=False))
        if rng.random() < p_true[a] / (p_true[a] + p_true[b]):
            games.append(((a,), (b,)))
            W[a, b] += 1
        else:
            games.append(((b,), (a,)))
            W[b, a] += 1
    np.testing.assert_allclose(R.pl_fit(games, 4, tol=1e-14, iters=100000),
                               R.bt_fit(W, tol=1e-14), atol=1e-6)


# ---------------------------------------------------------------- fit()
def _rows_abc(rng, n=300):
    return simulate(["bot:a", "bot:b", "bot:c"], [0.2, 0.3, 0.5], n, rng, sizes=(2, 3))


def test_truncated_modes():
    rng = np.random.default_rng(1)
    rows = _rows_abc(rng)
    trunc = make_row(["bot:a", "bot:c"], [0, 1], finished=False)
    trunc["returns"] = {"win": [0.5, 0.5]}
    rows += [dict(trunc, game_idx=1000 + i) for i in range(5)]
    ex = R.fit(rows, split_by=(), truncated_as="exclude", n_boot=10, n_sim=10)
    tie = R.fit(rows, split_by=(), truncated_as="tie", n_boot=10, n_sim=10)
    assert ex["_counts"]["truncated"] == 5 and ex["_counts"]["truncated_excluded"] == 5
    assert tie["_counts"]["truncated"] == 5 and tie["_counts"]["truncated_excluded"] == 0
    assert tie["all"]["games"] == ex["all"]["games"] + 5
    assert tie["all"]["entrants"]["bot:a"]["games"] == ex["all"]["entrants"]["bot:a"]["games"] + 5
    # a tie block carries no PL information: Elo unchanged
    for e in ("bot:a", "bot:b", "bot:c"):
        assert tie["all"]["entrants"][e]["elo"] == pytest.approx(
            ex["all"]["entrants"][e]["elo"], abs=1e-6)
    with pytest.raises(ConfigError):
        R.fit(rows, truncated_as="draw")


def test_duplicates_excluded_with_count():
    rng = np.random.default_rng(2)
    rows = _rows_abc(rng, 50)
    rows.append(dict(rows[0], duplicate_of=0))
    res = R.fit(rows, split_by=(), n_boot=5, n_sim=5)
    assert res["_counts"]["duplicate"] == 1 and res["_counts"]["used"] == 50


def test_disconnected():
    rng = np.random.default_rng(4)
    rows = simulate(["bot:a", "bot:b"], [0.3, 0.7], 100, rng, sizes=(2,))
    rows += simulate(["x/100", "x/200"], [0.4, 0.6], 100, rng, sizes=(2,))
    res = R.fit(rows, split_by=(), anchor="bot:a", n_boot=20, n_sim=5)["all"]
    assert res["components"] == 2
    ents = res["entrants"]
    assert ents["bot:a"]["component"] == ents["bot:b"]["component"]
    assert ents["x/100"]["component"] == ents["x/200"]["component"]
    assert ents["bot:a"]["component"] != ents["x/100"]["component"]
    assert ents["bot:a"]["anchor"] == "bot:a" and ents["bot:a"]["elo"] == 0.0
    # the other component has its own reference, not bot:a
    assert ents["x/100"]["anchor"] == "x/100" and ents["x/100"]["elo"] == 0.0
    assert res["lookback"][1] and res["lookback"][1][0][:2] == ("x/200", "x/100")


def test_splits_composition_and_margins():
    rng = np.random.default_rng(5)
    rows = simulate(["bot:a", "bot:b", "bot:c"], [0.2, 0.3, 0.5], 200, rng,
                    sizes=(2, 3, 5), copies_frac=0.5)
    res = R.fit(rows, n_boot=5, n_sim=5)
    keys = [k for k in res if k != "_counts"]
    assert "num_players=2|spec_family=std" in keys
    assert any("|composition=" in k for k in keys)
    m = res["num_players=2|spec_family=std"]["margins"]
    assert all(a < b for a, b in m)
    mean, lo, hi = m[("bot:a", "bot:c")]
    assert lo <= mean <= hi and mean < 0      # c is stronger


def test_transitive_null_rejects_rps():
    rng = np.random.default_rng(11)
    beats = {(0, 1): 0.9, (1, 2): 0.9, (2, 0): 0.9}
    games = []
    for _ in range(300):
        a, b = (int(x) for x in rng.choice(3, 2, replace=False))
        pa = beats.get((a, b), 1 - beats.get((b, a), 0.5))
        games.append(((a,), (b,)) if rng.random() < pa else ((b,), (a,)))
    out = R.transitive_null(games, 3, rng=np.random.default_rng(0), n_sim=100)
    assert out["observed"] == 1 and out["p_value"] < 0.05


def test_reference_score_headroom():
    A = np.array([[np.nan, 0.75], [0.25, np.nan]])
    out = R.reference_score(A, ["m", "bot:r"], ["bot:r"])
    assert out[0]["entrant"] == "m" and out[0]["headroom"] == pytest.approx(50.0)


def test_step_of():
    assert R.step_of("run7/1200") == ("run7", 1200)
    assert R.step_of("bot:greedy") is None
    assert R.step_of("external:a/b") is None

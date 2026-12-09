"""F8: ratings recover known strengths on simulated
ledgers. 8 entrants with known PL strengths, 2p-5p tables, some multi-copy
tables; fitted Elo intervals cover the truth for >= 90% of entrants;
BT and PL agree on 2p data within 1e-6; a transitive population passes the
null audit."""

from __future__ import annotations

import numpy as np

from bgrl.eval import ratings as R
from fixtures.ledger_sim import simulate

IDS = ["bot:random", "bot:greedy", "r/1000", "r/2000", "r/3000", "r/4000",
       "r/5000", "r/6000"]


def _truth(seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, len(IDS))
    return np.exp(z) / np.exp(z).sum()


def test_F8_recovers_strengths_mixed_tables():
    p = _truth()
    rows = simulate(IDS, p, 1500, np.random.default_rng(1), sizes=(2, 3, 4, 5),
                    copies_frac=0.25)
    res = R.fit(rows, split_by=(), anchor="bot:random", n_boot=100, n_sim=50, seed=3)
    s = res["all"]
    assert s["components"] == 1
    true_elo = R.to_elo(p, 0)
    covered = sum(1 for i, e in enumerate(IDS)
                  if s["entrants"][e]["lo"] <= true_elo[i] <= s["entrants"][e]["hi"])
    assert covered >= 0.9 * len(IDS) - 1e-9, (covered, s["entrants"], true_elo)
    fitted = np.array([s["entrants"][e]["elo"] for e in IDS])
    assert np.corrcoef(fitted, true_elo)[0, 1] > 0.95
    # a transitive population: the null audit does not reject
    assert s["null_p"] is None or s["null_p"] > 0.01
    # multi-copy tables appear as their own composition splits
    assert any("composition=" in k for k in res)


def test_F8_per_player_count_splits():
    p = _truth(5)
    rows = simulate(IDS, p, 2400, np.random.default_rng(2), sizes=(2, 3, 4, 5))
    res = R.fit(rows, anchor="bot:random", n_boot=60, n_sim=20, seed=4)
    true_elo = R.to_elo(p, 0)
    covered = total = 0
    for k in (2, 3, 4, 5):
        s = res[f"num_players={k}|spec_family=std"]
        for i, e in enumerate(IDS):
            d = s["entrants"][e]
            total += 1
            covered += d["lo"] <= true_elo[i] <= d["hi"]
    assert covered >= 0.9 * total


def test_F8_bt_equals_pl_on_2p():
    p = _truth(7)
    rows = simulate(IDS, p, 1000, np.random.default_rng(8), sizes=(2,))
    ix = {e: i for i, e in enumerate(IDS)}
    games, W = [], np.zeros((len(IDS), len(IDS)))
    for r in rows:
        blocks = R.ranking_of(r, "win")
        seats = [s["entrant"] for s in r["slots"]]
        g = tuple(tuple(ix[seats[s]] for s in b) for b in blocks)
        games.append(g)
        W[g[0][0], g[1][0]] += 1
    p_pl = R.pl_fit(games, len(IDS), tol=1e-14, iters=200000)
    p_bt = R.bt_fit(W, tol=1e-14, iters=200000)
    np.testing.assert_allclose(p_pl, p_bt, atol=1e-6)

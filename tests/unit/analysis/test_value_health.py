"""Value health by progress decile."""

import itertools

import numpy as np
import pytest

from bgrl.analysis import discover as D
from bgrl.analysis import rows as R
from bgrl.analysis import value_health as V
from bgrl.analysis.cpu import cpu_guard

from fixtures.analysis_toy import GOOF


def test_murphy_identity():
    rng = np.random.default_rng(0)
    for n_bins in (5, 10):
        # forecasts constant inside each bin: rel - res + unc == brier exactly
        v = (rng.integers(0, n_bins, 4000) + 0.5) / n_bins
        y = (rng.random(4000) < v * 0.8 + 0.1).astype(float)
        m = V.murphy(v, y, n_bins)
        assert m["wbv"] == pytest.approx(0, abs=1e-12)
        assert m["rel"] - m["res"] + m["unc"] == pytest.approx(m["brier"], abs=1e-12)
        assert m["unc"] == pytest.approx(y.mean() * (1 - y.mean()), abs=1e-12)
        # continuous forecasts and fractional (tie) outcomes: the full identity
        v = rng.random(3000)
        y = rng.choice([0.0, 0.5, 1.0], size=3000)
        m = V.murphy(v, y, n_bins)
        assert (m["rel"] - m["res"] + m["unc"] + m["wbv"] - 2 * m["wbc"]
                == pytest.approx(m["brier"], abs=1e-12))
        assert sum(b["n"] for b in m["bins"]) == 3000
    assert V.murphy([], [])["n"] == 0


def test_auc_matches_pair_count():
    rng = np.random.default_rng(1)
    s = rng.integers(0, 5, 60).astype(float)          # many ties
    y = rng.random(60) < 0.4
    pos, neg = s[y], s[~y]
    want = np.mean([1.0 if a > b else 0.5 if a == b else 0.0
                    for a, b in itertools.product(pos, neg)])
    assert V.auc(s, y) == pytest.approx(want, abs=1e-12)
    assert np.isnan(V.auc(s, np.ones(60, bool)))
    c = V.committed([0.95, 0.97, 0.05, 0.5], [1, 0, 0, 1])
    assert c["n_up"] == 2 and c["p_up"] == 0.5 and c["n_dn"] == 1 and c["p_dn"] == 1.0
    assert c["coverage"] == 0.75


def test_game_auc_bootstraps_over_games():
    rng = np.random.default_rng(2)
    games = np.repeat(np.arange(40), 10)
    seat = np.tile(np.repeat([0, 1], 5), 40)
    won = np.repeat(rng.random(80) < 0.5, 5).astype(float)
    v = won * 0.3 + rng.random(400) * 0.7
    g = V.game_auc(games, seat, v, won, n_boot=200)
    assert g["n"] == 80 and g["lo"] <= g["auc"] <= g["hi"] and g["auc"] > 0.6
    d = V.paired_auc_delta(games, seat, v, rng.random(400), won, n_boot=200)
    assert d["delta"] > 0 and d["lo"] <= d["delta"] <= d["hi"]
    same = V.paired_auc_delta(games, seat, v, v, won, n_boot=50)
    assert same["delta"] == 0 and same["lo"] == 0 and same["hi"] == 0


def test_value_health_goofspiel(toy_run):
    guard = cpu_guard()
    root = toy_run.runs_root
    res = V.value_health("toy", ckpt="toy/20", heuristic=True, guard=guard, n_boot=50,
                         runs_root_=root)
    assert res["ckpt"] == "toy/20" and res["rows_resolved"] == res["rows"] > 0
    assert set(res["streams"]) == {"win", "margin"}
    for s, st in res["streams"].items():
        fams = st["by_family"]
        assert set(fams) == {"all", "small"}
        dec = fams["all"]["deciles"]
        assert [d["decile"] for d in dec] == list(range(V.N_DECILES))
        assert all(d["n"] > 0 and d["n_games"] > 0 for d in dec)
        assert sum(d["n"] for d in dec) == st["n"]
        assert "heur_auc" in dec[0] and "paired_auc_delta" in st
        if st["kind"] == "prob":
            assert all(np.isfinite(d["brier"]) and 0 <= d["abs_dev"] <= 0.5 for d in dec)
        else:
            assert all(np.isfinite(d["mse"]) for d in dec)
    text = V.report_value(res)
    assert "decile" in text and "stream win" in text and "config segments: [0]" in text

    # logged values (no model) work too
    logged = V.value_health("toy", guard=guard, n_boot=20, runs_root_=root)
    assert logged["ckpt"] == "logged" and logged["streams"]["win"]["n"] > 0


def test_rescoring_the_generator_reproduces_logged_values(toy_run):
    sel = D.select("toy", "newest", 1, runs_root_=toy_run.runs_root)      # gen toy/10
    t = R.rows(sel, gm=GOOF)
    vals = V.score_rows(t, "toy/10", GOOF, guard=cpu_guard(), runs_root_=toy_run.runs_root)
    np.testing.assert_allclose(vals["win"], t["value:win"], atol=1e-5)
    np.testing.assert_allclose(vals["margin"], t["value:margin"], atol=1e-5)
    other = V.score_rows(t, "toy/0", GOOF, guard=cpu_guard(), runs_root_=toy_run.runs_root)
    assert not np.allclose(other["win"], t["value:win"], atol=1e-3)

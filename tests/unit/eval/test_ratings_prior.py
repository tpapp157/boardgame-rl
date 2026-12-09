"""ratings: the optional Gamma prior keeps separated entrants finite."""

import numpy as np

from bgrl.eval import ratings as R
from bgrl.runtime.report import mini_eval_line


def test_prior_makes_all_win_finite():
    games = [((0,), (1,))] * 8                       # entrant 0 wins 8/8
    info = {}
    p = R.pl_fit(games, 2, info=info)
    assert not info["converged"] or R.to_elo(p, 1)[0] > 2000
    info = {}
    q = R.pl_fit(games, 2, info=info, prior=1.0)
    elo = R.to_elo(q, 1)[0]
    assert info["converged"] and 100 < elo < 800
    # plenty of balanced data: the prior barely moves the MLE
    bal = [((0,), (1,))] * 300 + [((1,), (0,))] * 200
    a, b = R.to_elo(R.pl_fit(bal, 2), 1)[0], R.to_elo(R.pl_fit(bal, 2, prior=1.0), 1)[0]
    assert abs(a - b) < 5 and abs(a - 70.4) < 1


def test_fit_flags_bound_and_report_marks_it():
    from fixtures.ledger_sim import make_row
    rows = [dict(make_row(["a", "b"], [0, 1]), game_idx=i) for i in range(6)]
    res = R.fit(rows, split_by=(), anchor="b", n_boot=5, n_sim=5, prior=1.0)
    ent = res["all"]["entrants"]
    assert ent["a"]["bound"] == "lower" and ent["b"]["bound"] == "upper"
    assert np.isfinite(ent["a"]["elo"]) and ent["a"]["elo"] < 1000
    line = mini_eval_line({"latest": "a", "anchor": "b",
                           "ratings": {"a": {"elo": 300.0, "lo": 100.0, "hi": 500.0,
                                             "bound": "lower"}}})
    assert "Elo >+300" in line

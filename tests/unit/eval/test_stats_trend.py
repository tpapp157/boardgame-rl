"""Fair-share anchor scores, finished-ahead, Theil-Sen trends with a
block-bootstrap verdict, and the instability ratio (eval.stats)."""

import numpy as np
import pytest

from bgrl.eval import stats


def _ledger(n, p_win, games, *, seed=0, entrant="A", copies=1, bot="bot:b", study="s"):
    """n-seat games: `copies` seats of `entrant`, the rest `bot`; one seat
    wins; an entrant seat wins with total probability p_win."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(games):
        seats = [entrant] * copies + [bot] * (n - copies)
        if rng.random() < p_win:
            w = int(rng.integers(0, copies))
        else:
            w = int(rng.integers(copies, n))
        win = [1.0 if i == w else 0.0 for i in range(n)]
        rows.append({"study": study, "cell": 0, "game_in_cell": g, "num_players": n,
                     "finished": True, "duplicate_of": None,
                     "slots": [{"seat": i, "entrant": e} for i, e in enumerate(seats)],
                     "returns": {"win": win}})
    return rows


def test_fair_share_score_known():
    r3 = _ledger(3, 0.5, 3000, seed=1)                     # 1.5x a fair share
    r5 = _ledger(5, 0.2, 3000, seed=2)                     # exactly fair
    s3 = stats.fair_share_score(r3 + r5, "A", n=3, n_boot=200)
    s5 = stats.fair_share_score(r3 + r5, "A", n=5, n_boot=200)
    assert s3["n_games"] == 3000 and s3["n"] == 3
    assert s3["lo"] < 1.5 < s3["hi"] and s3["score"] == pytest.approx(1.5, abs=0.08)
    assert s5["lo"] < 1.0 < s5["hi"]
    # two copies of the entrant: the mean over its seats, scaled by N
    rc = _ledger(4, 0.5, 4000, seed=3, copies=2)             # each copy 0.25 -> 1.0
    sc = stats.fair_share_score(rc, "A", n=4)
    assert sc["lo"] < 1.0 < sc["hi"]
    assert stats.fair_share_score(r3, "nobody")["score"] is None
    # rotations of one deal are one cluster: six perfectly correlated copies
    # of each game give a CI ~sqrt(6) wider than treating them as i.i.d.
    base = _ledger(3, 0.5, 500, seed=5)
    rot = [dict(r, game_idx=6 * r["game_in_cell"] + k) for r in base for k in range(6)]
    iid = [dict(r, game_in_cell=r["game_idx"]) for r in rot]
    a = stats.fair_share_score(iid, "A", n=3)
    b = stats.fair_share_score(rot, "A", n=3)
    assert a["score"] == pytest.approx(b["score"])
    assert (b["hi"] - b["lo"]) > 1.8 * (a["hi"] - a["lo"])


def test_finished_ahead():
    rows = _ledger(3, 0.5, 2000, seed=4)
    fa = stats.finished_ahead(rows, "A", "bot:b")
    # A wins half; when a bot wins A ties the other bot (0) and loses to the
    # winner: per pair, ahead = 0.5 * 1 + 0.5 * (0.5 * 0.5 + 0.5 * 0) = 0.625
    assert fa["score"] == pytest.approx(0.625, abs=0.03)
    assert fa["lo"] < fa["score"] < fa["hi"]


def test_trend_flat_on_noise():
    rng = np.random.default_rng(0)
    x = np.arange(40) * 2000.0
    flat = 0
    for k in range(20):
        y = rng.normal(0, 30, size=40)
        flat += stats.trend(x, y, seed=k)["verdict"] == "flat"
    assert flat >= 16                                     # ~95% coverage, block CI


def test_trend_up_on_ramp():
    rng = np.random.default_rng(1)
    x = np.arange(40) * 2000.0
    y = 0.004 * x + rng.normal(0, 30, size=40)            # +320 Elo over the run
    t = stats.trend(x, y)
    assert t["verdict"] == "up" and t["lo"] > 0
    assert t["slope"] == pytest.approx(0.004, rel=0.3)
    assert stats.trend(x[:3], y[:3])["verdict"] == "unknown"
    assert stats.trend(-x, y)["verdict"] == "down"
    s, b = stats.theil_sen_trend([0, 1, 2, 3, 100], [0, 1, 2, 3, -50])   # one outlier
    assert s == pytest.approx(1.0)
    assert stats.theil_sen_trend([1, 1], [0, 5]) == (None, None)


def test_instability_ratio_noise_vs_oscillation():
    rng = np.random.default_rng(2)
    se = np.full(30, 0.03)
    noise = 0.5 + rng.normal(0, 0.03, size=30)            # moves only by its SE
    osc = 0.5 + 0.15 * np.sin(np.arange(30) * 2.1) + rng.normal(0, 0.03, size=30)
    r_noise = stats.instability_ratio(noise, se)
    r_osc = stats.instability_ratio(osc, se)
    assert 0.6 < r_noise < 1.5 and r_osc > 3.0
    assert stats.instability_ratio([0.5, 0.6], [0.1, 0.1]) is None

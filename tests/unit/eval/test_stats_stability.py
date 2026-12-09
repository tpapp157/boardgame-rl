"""Recent trend, drawdown, detrended instability, boundary-safe intervals and
Newcombe differences (eval.stats)."""

import math

import numpy as np
import pytest

from bgrl.core.errors import ConfigError
from bgrl.eval import stats


def _ledger(n, p_win, games, *, seed=0, entrant="A", copies=1, bot="bot:b", study="s"):
    """n-seat games: `copies` seats of `entrant`, the rest `bot`; an entrant
    seat wins with total probability p_win."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(games):
        seats = [entrant] * copies + [bot] * (n - copies)
        w = int(rng.integers(0, copies)) if rng.random() < p_win else int(rng.integers(copies, n))
        rows.append({"study": study, "cell": 0, "game_in_cell": g, "num_players": n,
                     "finished": True, "duplicate_of": None,
                     "slots": [{"seat": i, "entrant": e} for i, e in enumerate(seats)],
                     "returns": {"win": [1.0 if i == w else 0.0 for i in range(n)]}})
    return rows


# ---- drawdown ----------------------------------------------------------------------
def _first_flag(x, y, se):
    for t in range(1, len(x) + 1):
        if stats.drawdown(x[:t], y[:t], se[:t])["flagged"]:
            return t - 1
    return None


def test_drawdown_flags_peak_collapse():
    # rise for 12 cycles, a plateau of 6, then a collapse from index 18 on
    rng = np.random.default_rng(3)
    level = np.concatenate([np.linspace(0.1, 1.0, 12), np.full(6, 1.0), np.full(8, 0.3)])
    se = np.full(len(level), 0.03)
    y = level + rng.normal(0.0, 0.03, len(level))
    x = np.arange(len(level)) * 2000
    first = _first_flag(x, y, se)
    # a median of 3 moves once 2 of the last 3 cycles are low: index 19, never 18
    assert first == 19
    dd = stats.drawdown(x, y, se)
    assert dd["flagged"] and dd["gap"] < -0.5 and dd["hi"] < 0 < dd["z"] * -1
    assert 12 * 2000 <= dd["peak_x"] <= 17 * 2000 and dd["peak"] == pytest.approx(1.0, abs=0.05)
    assert dd["now"] == pytest.approx(0.3, abs=0.05) and dd["now_x"] == x[-1]
    # a single bad cycle (the median of 3 ignores it) -> not flagged
    y1 = np.concatenate([level[:18], [0.3], [1.0]]) + rng.normal(0.0, 0.03, 20)
    assert not stats.drawdown(x[:20], y1, se[:20])["flagged"]


def test_drawdown_noisy_flat_series_rarely_flags():
    flagged = 0
    for s in range(1000):
        rng = np.random.default_rng(s)
        y = 1.0 + rng.normal(0.0, 0.05, 30)
        flagged += stats.drawdown(np.arange(30), y, np.full(30, 0.05))["flagged"]
    assert flagged / 1000 <= 0.03


# Real learner-among-bots shapes from training runs: score and SE per cycle. tk_all / v2_3p / v1_3p peaked and collapsed; mixaug oscillates
# (instability ~5) around a flat level.
REAL = {
    "tk_all": ([0.0, 0.0, 0.017, 0.074, 0.075, 0.096, 0.086, 0.031, 0.01, 0.007],
               [0.0, 0.0, 0.0067, 0.0142, 0.0133, 0.0153, 0.0145, 0.0091, 0.0052, 0.0043]),
    "v2_3p": ([0.0, 0.0, 0.008, 0.043, 0.039, 0.076, 0.081, 0.046, 0.014, 0.029],
              [0.0, 0.0, 0.0044, 0.0106, 0.0103, 0.0147, 0.014, 0.0109, 0.0059, 0.0085]),
    "v1_3p": ([0.001, 0.009, 0.019, 0.021, 0.0, 0.018, 0.016, 0.027, 0.029, 0.003, 0.039,
               0.017, 0.033, 0.047, 0.098, 0.047, 0.078, 0.128, 0.057, 0.012, 0.014, 0.028,
               0.092, 0.117, 0.092, 0.156, 0.267, 0.081, 0.093, 0.066, 0.1, 0.143, 0.232,
               0.076, 0.073, 0.204, 0.248, 0.002, 0.032, 0.019, 0.029, 0.026, 0.043, 0.058,
               0.099, 0.052, 0.003, 0.02, 0.116],
              [0.0014, 0.0044, 0.0072, 0.0074, 0.0, 0.0068, 0.0063, 0.0081, 0.0087, 0.0028,
               0.0101, 0.0066, 0.009, 0.0106, 0.0155, 0.0111, 0.0137, 0.0178, 0.0121, 0.0054,
               0.0059, 0.0083, 0.0156, 0.0179, 0.0149, 0.0196, 0.0258, 0.0137, 0.0146, 0.0087,
               0.0161, 0.0192, 0.0185, 0.0144, 0.0135, 0.0228, 0.0247, 0.0018, 0.0092, 0.0067,
               0.0085, 0.0082, 0.0105, 0.0118, 0.0161, 0.0116, 0.0026, 0.0072, 0.0168]),
    "mixaug": ([1.279, 0.585, 1.387, 1.069, 1.167, 1.52, 0.998, 1.671, 1.706, 1.972, 1.493,
                1.6, 1.783, 1.659, 1.599, 1.778, 1.455, 1.349, 1.435, 1.482, 1.096, 1.589,
                1.603, 1.208, 1.126, 1.31, 1.465, 1.633, 1.823, 1.635, 1.861, 1.432, 1.341,
                1.899, 1.83, 2.069, 1.49, 1.796, 2.015, 1.978, 1.613, 1.016, 1.825, 1.467,
                1.185], [0.055] * 45),
}


@pytest.mark.parametrize("name,flag", [("tk_all", True), ("v2_3p", True), ("v1_3p", True),
                                       ("mixaug", False)])
def test_drawdown_real_shapes(name, flag):
    y, se = REAL[name]
    dd = stats.drawdown(range(len(y)), y, se)
    assert dd["flagged"] is flag


def test_drawdown_oscillation_is_noise_for_the_level():
    # mixaug swings far beyond its measurement SE: against the measurement SE
    # alone its last median would be 9 SE "down"; its own cycle-to-cycle SD
    # (tau) makes that noise for the level
    y, se = REAL["mixaug"]
    dd = stats.drawdown(range(45), y, se)
    assert dd["tau"] > 0.15 and not dd["flagged"] and dd["z"] > -3
    assert dd["gap"] / math.hypot(0.6698 * 0.055, 0.6698 * 0.055) < -3


def test_drawdown_short_and_boundary_series():
    assert stats.drawdown([0, 1, 2], [0.1, 0.2, 0.1], [0.01] * 3)["reason"] == "too few cycles"
    zero = stats.drawdown(range(8), [0.0] * 8, [0.0] * 8)
    assert not zero["flagged"] and zero["reason"]


# ---- recent trend ------------------------------------------------------------------
def test_recent_trend_window():
    # the window: last 25% of the steps, but at least 10 points
    x = np.arange(100) * 1000.0
    assert stats.recent_window(x) == 75
    assert stats.recent_window(x[:30]) == 20                 # 10 points beat 25% (8)
    assert stats.recent_window(x[:6]) == 0
    # rise then fall: the whole-run slope is up, the recent one is down
    rng = np.random.default_rng(1)
    y = np.concatenate([np.linspace(0, 1, 70), np.linspace(1, 0.4, 30)]) + \
        rng.normal(0, 0.01, 100)
    assert stats.trend(x, y)["verdict"] == "up"
    r = stats.recent_trend(x, y)
    assert r["verdict"] == "down" and r["n"] == 25 and r["from_x"] == 75000.0
    assert stats.recent_trend(x[:3], y[:3])["verdict"] == "unknown"


# ---- instability -------------------------------------------------------------------
def test_instability_detrended():
    rng = np.random.default_rng(2)
    n, se = 65, 0.03
    x = np.arange(n) * 2000.0
    noise = rng.normal(0.0, 6 * se, n)                       # policy moves ~6x the SE
    flat = 0.5 + noise
    trended = 0.02 * np.arange(n) + noise                    # a learning curve on top
    e = np.full(n, se)
    base = stats.instability_ratio(flat, e)
    assert base == pytest.approx(6.0, rel=0.25)
    d = stats.instability_ratio(trended, e, x=x)
    assert d == pytest.approx(base, rel=1e-9)                # differences ignore a line
    res = stats.instability_ratio(trended, e, method="residual", x=x)
    assert res == pytest.approx(6.0, rel=0.25)
    raw = stats.instability_ratio(trended, e, method="raw")
    assert raw > 1.5 * d                                     # the old ratio: ~2x too large
    with pytest.raises(ConfigError):
        stats.instability_ratio(flat, e, method="nope")


# ---- boundary-safe intervals -------------------------------------------------------
def test_boundary_interval_nonzero_width():
    # 3p, the learners hold 2 seats, the bot wins every one of 64 games
    rows = _ledger(3, 0.0, 64, copies=2)
    fs = stats.fair_share_score(rows, "A", n=3)
    cap = 3 / 2
    assert fs["score"] == 0.0 and fs["method"] == "wilson"
    assert fs["lo"] == 0.0 and 0.0 < fs["hi"] <= cap
    assert fs["hi"] == pytest.approx(stats.wilson(0.0, 64)[1] * cap)
    # all wins: the upper bound is the ceiling, the lower one below it
    top = stats.fair_share_score(_ledger(3, 1.0, 64, copies=2), "A", n=3)
    assert top["score"] == pytest.approx(cap) and top["hi"] == pytest.approx(cap)
    assert top["lo"] < cap
    # an ordinary sample keeps the cluster bootstrap
    mid = stats.fair_share_score(_ledger(3, 0.5, 300, copies=1), "A", n=3)
    assert mid["method"] == "cluster_bootstrap" and mid["lo"] < mid["score"] < mid["hi"]
    # bgrl-eval's summary: 0/64 is not [0, 0]; bounds stay in [0, 1]
    m, lo, hi, n = stats.mean_ci([0.0] * 64, bounds=(0.0, 1.0))
    assert (m, lo, n) == (0.0, 0.0, 64) and hi > 0.0
    m, lo, hi, n = stats.mean_ci([0.0] * 63 + [1.0], bounds=(0.0, 1.0))
    assert lo == 0.0 and hi > m                              # clamped, not negative
    assert stats.mean_ci([0.0] * 64)[1:3] == (0.0, 0.0)       # unbounded: unchanged
    assert stats.clamp_ci(-0.01, 3.2, 0.0, 3.0) == (0.0, 3.0)
    assert stats.clamp_ci(None, 0.5) == (None, 0.5)


def test_newcombe_difference():
    # Newcombe (1998), Table II example: 56/70 - 48/80 -> method 10 [0.0524, 0.3339]
    d = stats.newcombe_diff(56 / 70, 70, 48 / 80, 80)
    assert d["d"] == pytest.approx(0.2)
    assert d["lo"] == pytest.approx(0.0524, abs=5e-4) and d["hi"] == pytest.approx(0.3339, abs=5e-4)
    assert d["sig"] and d["insufficient"] is None
    # one arm at 0/64: the CI is still finite and honest
    b = stats.newcombe_diff(0.0, 64, 10 / 64, 64)
    assert b["lo"] < b["d"] < b["hi"] and b["hi"] < 0
    # a zero-width arm is never used as information
    z = stats.diff_interval(0.188, 0.0, 0.376, 0.0, 0.0, 0.0)
    assert z["lo"] is None and not z["sig"]
    assert z["insufficient"] == "insufficient: one arm at the boundary"
    assert stats.diff_interval(1.0, None, 1.2, 0.5, 0.4, 0.6)["insufficient"]

"""Read-time relations from probe records: the recurrence matrix
shows a checkerboard on a cycle and a gradient on drift, the return ratio is
below 1 on a cycle and above 1 on drift, contested items are the ones the
checkpoints disagree on, and the grid keeps the newest checkpoint."""

import numpy as np
import pytest

from bgrl.analysis.probe import PolicyRecord
from bgrl.dash import recurrence as R

N = 12


def rec(step, p_first, *, n=N, phase=None):
    """Items with 2 legal cells on one head; item i's policy (p, 1-p) with
    p = p_first[i] (a scalar applies to every item)."""
    p = np.broadcast_to(np.asarray(p_first, np.float64), (n,))
    probs = np.stack([p, 1 - p], axis=1).reshape(-1).astype(np.float32)
    off = np.arange(0, 2 * n + 1, 2, dtype=np.int64)
    ph = np.zeros(n, np.int64) if phase is None else np.asarray(phase, np.int64)
    ent = np.full(n, np.nan)
    return PolicyRecord(ckpt=f"r/{step}", probe_id="pid", heads=["h"],
                        phase_names=["bid", "play"], phase=ph, probs={"h": probs},
                        off={"h": off}, entropy={"joint": ent, "h": ent})


def _sig(x):
    return 1 / (1 + np.exp(-x))


def test_recurrence_checkerboard_on_synthetic_cycle():
    steps = [1000 * i for i in range(8)]
    cyc = {s: rec(s, 0.9 if i % 2 == 0 else 0.1) for i, s in enumerate(steps)}
    m = np.array(R.matrix(cyc, steps, metric="tv"), dtype=float)
    assert m.shape == (8, 8) and np.allclose(np.diag(m), 0) and np.allclose(m, m.T)
    for i in range(6):
        assert m[i, i + 2] < m[i, i + 1]                # t closer to t+2 than to t+1
    assert m[0, 2] == pytest.approx(0) and m[0, 1] == pytest.approx(0.8)
    # drift: a smooth gradient (distance grows with |i - j|)
    drift = {s: rec(s, _sig(-2 + 0.5 * i)) for i, s in enumerate(steps)}
    d = np.array(R.matrix(drift, steps, metric="tv"), dtype=float)
    for i in range(6):
        assert d[i, i + 2] > d[i, i + 1] > 0
    # KL is row || column and a missing record leaves its row and column empty
    k = R.matrix({s: r for s, r in drift.items() if s != 3000}, steps, metric="kl")
    assert k[3][0] is None and k[0][3] is None and k[0][1] > 0 and k[1][0] > 0
    with pytest.raises(ValueError):
        R.matrix(cyc, steps, metric="js")


def test_return_ratio_below_one_on_cycle():
    steps = [1000 * i for i in range(8)]
    cyc = {s: rec(s, 0.8 if i % 2 == 0 else 0.3) for i, s in enumerate(steps)}
    rr = R.return_ratio(cyc, steps)
    assert len(rr) == 6 and all(p["ratio"] < 0.01 for p in rr)   # back where it was
    drift = {s: rec(s, _sig(-2 + 0.3 * i)) for i, s in enumerate(steps)}
    rr = R.return_ratio(drift, steps)
    assert all(p["ratio"] > 1.0 for p in rr)                     # keeps moving away
    assert 3.0 < np.median([p["ratio"] for p in rr]) < 5.0       # ~4 for a straight drift
    # a different stride breaks the chain: that point is left out
    odd = [0, 1000, 2000, 3500, 4500, 5500]
    rr = R.return_ratio({s: rec(s, _sig(0.2 * i)) for i, s in enumerate(odd)}, odd)
    assert [p["step"] for p in rr] == [2000, 5500]
    # phase filter: only items of that phase
    ph = [0] * 6 + [1] * 6
    mixed = {s: rec(s, [0.9 if i % 2 == 0 else 0.1] * 6 + [_sig(-2 + 0.3 * i)] * 6, phase=ph)
             for i, s in enumerate(steps)}
    assert all(p["ratio"] < 0.01 for p in R.return_ratio(mixed, steps, phase="bid"))
    assert all(p["ratio"] > 1 for p in R.return_ratio(mixed, steps, phase="play"))


def test_contested_selection():
    steps = [1000 * i for i in range(10)]
    # items 3 and 7 flip between checkpoints; the rest barely move
    def p(i, t):
        base = np.full(N, 0.5) + 0.001 * t
        base[3] = 0.95 if t % 2 else 0.05
        base[7] = 0.7 if t % 2 else 0.3
        return base
    recs = {s: rec(s, p(None, i), phase=[0] * 6 + [1] * 6) for i, s in enumerate(steps)}
    c = R.contested(recs, steps, w=4, k=3)
    assert c["steps"] == steps[-4:]
    assert [it["item"] for it in c["items"][:2]] == [3, 7]
    assert c["items"][0]["tv"] == pytest.approx(0.9) and c["items"][0]["phase"] == "bid"
    assert c["items"][1]["phase"] == "play"
    a, b = c["items"][0]["between"]
    assert a in steps[-4:] and b in steps[-4:] and a < b
    assert R.contested({0: recs[0]}, [0])["items"] == []


def test_grid_keeps_newest():
    assert R.grid([5, 1, 3]) == [1, 3, 5]
    g = R.grid(list(range(100)), max_n=10)
    assert g[-1] == 99 and len(g) <= 10 and g == sorted(g)
    assert len(set(np.diff(g))) == 1                              # one stride

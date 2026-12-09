"""Eval statistics: power / games-needed, SPRT, head-to-head scores, held-out plan."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bgrl.core.errors import ConfigError, SchemaError
from bgrl.eval import design
from bgrl.eval import stats as S


def _trinomial(rng, s, d, size):
    """Game scores (0, .5, 1) with expected score s and draw rate d."""
    w = s - d / 2.0
    return rng.choice(S.TRINOMIAL, size=size, p=[1.0 - w - d, d, w])


# ---------------------------------------------------------------------------
# elo <-> score
# ---------------------------------------------------------------------------
def test_elo_score_roundtrip():
    assert S.elo_to_score(0) == 0.5
    assert S.elo_to_score(400) == pytest.approx(10 / 11)
    for e in (-300.0, -12.5, 0.0, 7.0, 250.0):
        assert S.score_to_elo(S.elo_to_score(e)) == pytest.approx(e)
    assert S.score_to_elo(1.0) == math.inf and S.score_to_elo(0.0) == -math.inf
    with pytest.raises(ConfigError):
        S.score_to_elo(1.5)


# ---------------------------------------------------------------------------
# power / games needed
# ---------------------------------------------------------------------------
def test_power_monotone():
    ns = [10, 50, 100, 400, 1600]
    p = [S.power(n, 30) for n in ns]
    assert all(a < b for a, b in zip(p, p[1:]))
    e = [S.power(400, d) for d in (5, 10, 20, 40, 80)]
    assert all(a < b for a, b in zip(e, e[1:]))
    assert S.power(400, -30) == pytest.approx(S.power(400, 30))
    assert S.power(400, 30, alpha=0.01) < S.power(400, 30, alpha=0.05)
    assert S.power(400, 30, two_sided=False) > S.power(400, 30)
    # draws lower the variance -> more power at the same Elo gap
    assert S.power(400, 30, draw_rate=0.4) > S.power(400, 30)
    assert S.power(1000, 0.0) == pytest.approx(0.05, abs=1e-9)
    for d, dr in ((20, 0.0), (50, 0.3), (100, 0.1)):
        n = S.games_needed(d, 0.05, 0.8, dr)
        assert S.power(n, d, 0.05, dr) >= 0.8 > S.power(max(1, n - 2), d, 0.05, dr)
    assert S.games_needed(20) > S.games_needed(40) > S.games_needed(80)
    assert S.games_needed(30, power=0.9) > S.games_needed(30, power=0.8)
    with pytest.raises(ConfigError):
        S.games_needed(0)
    with pytest.raises(ConfigError):
        S.power(100, 30, draw_rate=1.0)
    with pytest.raises(ConfigError):
        S.games_needed(400, draw_rate=0.5)       # impossible at s = 0.91


def _sim_power(n, delta, draw, alpha, reps, rng):
    s = S.elo_to_score(delta)
    x = _trinomial(rng, s, draw, (reps, n))
    z = (x.mean(axis=1) - 0.5) / math.sqrt((1 - draw) / 4.0 / n)
    crit = S._z_alpha(alpha, True)
    return float(np.mean(np.abs(z) > crit))


@pytest.mark.parametrize("delta,draw", [(40.0, 0.0), (25.0, 0.3)])
def test_games_needed_matches_simulation(delta, draw):
    """The z-test at games_needed reaches the target power in simulation,
    and the simulated games-needed is within +-15% of the formula."""
    rng = np.random.default_rng(1234)
    n = S.games_needed(delta, 0.05, 0.8, draw)
    reps = 4000
    at = _sim_power(n, delta, draw, 0.05, reps, rng)
    assert at == pytest.approx(0.8, abs=0.03)
    assert at == pytest.approx(S.power(n, delta, 0.05, draw), abs=0.03)
    assert _sim_power(int(n * 0.85), delta, draw, 0.05, reps, rng) < 0.8
    assert _sim_power(int(math.ceil(n * 1.15)), delta, draw, 0.05, reps, rng) > 0.8


# ---------------------------------------------------------------------------
# SPRT
# ---------------------------------------------------------------------------
def test_sprt_basics():
    lo, hi = S.sprt_bounds(0.05, 0.05)
    assert lo == pytest.approx(-math.log(19)) and hi == pytest.approx(math.log(19))
    r = S.sprt([], 0, 10)
    assert r.decision == "continue" and r.llr == 0.0 and r.n == 0
    assert S.sprt([1.0] * 400, 0, 20).decision == "accept1"
    assert S.sprt([0.0] * 400, 0, 20).decision == "accept0"
    r = S.sprt([1, 0.5, 0, 1], 0, 20)
    assert r.counts == (1, 1, 2) and r.n == 4 and r.score == pytest.approx(0.625)
    # pair rows and pair totals give the same answer
    pairs = [(1, 0.5), (0, 0), (1, 1), (0.5, 0.5)]
    a = S.sprt(pairs, 0, 20, paired=True)
    b = S.sprt([sum(p) for p in pairs], 0, 20, paired=True)
    assert a.llr == pytest.approx(b.llr) and a.counts == (1, 0, 1, 1, 1) and a.n == 4
    with pytest.raises(SchemaError):
        S.sprt([0.3], 0, 10)
    with pytest.raises(SchemaError):
        S.sprt([[1, 0, 1]], 0, 10, paired=True)
    with pytest.raises(ConfigError):
        S.sprt([1], 10, 0)
    with pytest.raises(ConfigError):
        S.sprt([1], 0, 10, alpha=0.6, beta=0.5)


def test_mle_with_mean_constraint():
    rng = np.random.default_rng(0)
    for x in (S.TRINOMIAL, S.PENTANOMIAL):
        ph = rng.dirichlet(np.ones(x.size), size=50)
        for s in (0.2, 0.5, 0.57):
            p = S.mle_with_mean(ph, x, s)
            np.testing.assert_allclose(p @ x, s, atol=1e-9)
            np.testing.assert_allclose(p.sum(axis=1), 1.0)
            assert (p > 0).all()
    # if the empirical mean already equals s, the MLE is the empirical law
    ph = np.array([0.25, 0.5, 0.25])
    np.testing.assert_allclose(S.mle_with_mean(ph, S.TRINOMIAL, 0.5), ph, atol=1e-9)
    # batched llr equals the scalar one
    c = np.array([[3, 4, 9], [10, 2, 1], [0, 0, 0]])
    batch = S.sprt_llr(c, S.TRINOMIAL, 0, 20)
    for row, v in zip(c, batch):
        assert S.sprt_llr(row, S.TRINOMIAL, 0, 20) == pytest.approx(v)
    assert batch[2] == 0.0


def _run_sprt_sim(draw_fn, n_runs, elo0, elo1, alpha, beta, max_n, step, K, x):
    """Batched sequential runs; draw_fn(size) -> category indices. A run
    stops at the first look (every `step` outcomes) where the LLR crosses a
    bound. Returns (accept0, accept1, undecided) fractions and mean n."""
    lo, hi = S.sprt_bounds(alpha, beta)
    counts = np.zeros((n_runs, K))
    decided = np.zeros(n_runs, dtype=np.int8)        # 0 open, -1 H0, +1 H1
    n_at = np.zeros(n_runs)
    for look in range(max_n // step):
        live = np.flatnonzero(decided == 0)
        if not live.size:
            break
        cat = draw_fn((live.size, step))
        for k in range(K):
            counts[live, k] += (cat == k).sum(axis=1)
        llr = S.sprt_llr(counts[live], x, elo0, elo1)
        up, down = live[llr >= hi], live[llr <= lo]
        decided[up], decided[down] = 1, -1
        n_at[up] = n_at[down] = (look + 1) * step
    return (float(np.mean(decided == -1)), float(np.mean(decided == 1)),
            float(np.mean(decided == 0)), float(n_at[decided != 0].mean()))


@pytest.mark.parametrize("draw", [0.0, 0.35])
def test_sprt_simulated(draw):
    """Type I / II error rates on 2k simulated runs at the two hypotheses
    (looks every 4 games, so the realised errors sit slightly below the
    nominal Wald rates)."""
    rng = np.random.default_rng(99)
    elo0, elo1, alpha, beta = 0.0, 40.0, 0.05, 0.05

    def drawer(s):
        w = s - draw / 2.0
        p = [1.0 - w - draw, draw, w]
        return lambda size: rng.choice(3, size=size, p=p)

    a0, a1, open_, n0 = _run_sprt_sim(drawer(S.elo_to_score(elo0)), 2000, elo0, elo1,
                                      alpha, beta, 6000, 4, 3, S.TRINOMIAL)
    assert open_ < 0.01
    assert a1 < alpha + 0.02, f"type I {a1}"              # true H0, accepted H1
    a0b, a1b, open_b, n1 = _run_sprt_sim(drawer(S.elo_to_score(elo1)), 2000, elo0, elo1,
                                         alpha, beta, 6000, 4, 3, S.TRINOMIAL)
    assert open_b < 0.01
    assert a0b < beta + 0.02, f"type II {a0b}"            # true H1, accepted H0
    # the sequential test is cheaper than the fixed-n test of equal errors
    assert max(n0, n1) < S.games_needed(elo1, 2 * alpha, 1 - beta, draw)
    # a much stronger player is accepted fast and almost surely
    _, a1c, _, nc = _run_sprt_sim(drawer(S.elo_to_score(120.0)), 500, elo0, elo1,
                                  alpha, beta, 2000, 4, 3, S.TRINOMIAL)
    assert a1c > 0.99 and nc < n1


def test_sprt_paired_correlated():
    """Pentanomial SPRT on strongly correlated pairs (the second game
    repeats the first with prob 0.6) keeps its Type I rate."""
    rng = np.random.default_rng(7)
    elo0, elo1 = 0.0, 40.0

    def pairs(size):
        g1 = rng.choice(3, size=size, p=[0.4, 0.2, 0.4])
        g2 = np.where(rng.random(size) < 0.6, g1, rng.choice(3, size=size, p=[0.4, 0.2, 0.4]))
        return g1 + g2                                  # pair total in halves: 0..4

    a0, a1, open_, _ = _run_sprt_sim(pairs, 2000, elo0, elo1, 0.05, 0.05, 4000, 2, 5,
                                     S.PENTANOMIAL)
    assert open_ < 0.01 and a1 < 0.05 + 0.02


# ---------------------------------------------------------------------------
# head-to-head
# ---------------------------------------------------------------------------
def _row(a_seat, a_score, *, cell=0, g=0, finished=True, dup=None, other="bot:b"):
    win = [0.0, 0.0]
    win[a_seat], win[1 - a_seat] = a_score, 1.0 - a_score
    slots = [{"seat": a_seat, "entrant": "bot:a"}, {"seat": 1 - a_seat, "entrant": other}]
    return {"study": "s", "cell": cell, "game_in_cell": g, "seed_key": [1, cell, g],
            "num_players": 2, "slots": slots, "returns": {"win": win},
            "finished": finished, "duplicate_of": dup}


def test_head_to_head():
    rows = [_row(0, 1.0, g=0), _row(1, 0.5, g=0), _row(0, 0.0, g=1), _row(1, 1.0, g=1),
            _row(0, 1.0, g=2),                                  # incomplete pair
            _row(0, 0.0, g=3, finished=False), _row(1, 0.0, g=3),
            _row(0, 1.0, g=4, dup=0), _row(0, 1.0, g=5, other="bot:c")]
    s = S.head_to_head(rows, "bot:a", "bot:b")
    np.testing.assert_array_equal(s, [1.0, 0.5, 0.0, 1.0, 1.0, 0.5, 0.0])
    s = S.head_to_head(rows, "bot:a", "bot:b", truncated_as="exclude")
    assert s.size == 6
    p = S.head_to_head(rows, "bot:a", "bot:b", paired=True)
    np.testing.assert_array_equal(p, [[1.0, 0.5], [0.0, 1.0], [0.5, 0.0]])
    assert S.sprt(p, 0, 20, paired=True).n == 3
    b = S.head_to_head(rows, "bot:b", "bot:a")
    np.testing.assert_array_equal(b, 1.0 - S.head_to_head(rows, "bot:a", "bot:b"))


# ---------------------------------------------------------------------------
# held out
# ---------------------------------------------------------------------------
def _plan():
    return design.plan(["r/1", "r/2", "r/3"], ["bot:random"], {"default": [{}]}, 4,
                       study="ladder", k=1, chords=0)


def test_held_out_plan():
    plan = _plan()
    ho = S.held_out_plan(plan, "r/3", "ladder.heldout")
    assert ho.study == "ladder.heldout" and ho.entrants == plan.entrants
    assert ho.cells and all("r/3" in c["composition"] for c in ho.cells)
    assert len(ho.cells) < len(plan.cells)
    import zlib
    key = zlib.crc32(b"ladder.heldout")
    assert [c["seed_key"] for c in ho.cells] == [[key, i] for i in range(len(ho.cells))]
    assert [c["cell"] for c in ho.cells] == list(range(len(ho.cells)))
    assert ho.params["held_out_of"] == {"study": "ladder", "best_id": "r/3",
                                        "cells": "involving"}
    allc = S.held_out_plan(plan, "r/3", "x", cells="all")
    assert len(allc.cells) == len(plan.cells)
    assert design.Plan.from_json(ho.to_json()) == ho
    with pytest.raises(ConfigError):
        S.held_out_plan(plan, "r/3", "ladder")
    with pytest.raises(ConfigError):
        S.held_out_plan(plan, "r/9", "x")


def test_held_out_runs_fresh_study(tmp_path, monkeypatch):
    """held_out reads the original plan, runs the held-out plan through
    run_study (stubbed here: it writes a ledger where r/3 is weaker) and
    returns both estimates."""
    from bgrl.eval import ledger as L
    from bgrl.eval import tournament as T

    plan = _plan()
    rng = np.random.default_rng(5)

    def write(study, pl, p_best):
        d = tmp_path / study
        d.mkdir(parents=True, exist_ok=True)
        pl.write(d / T.PLAN_NAME)
        rows, gi = [], 0
        for c in pl.cells:
            for g in range(c["games_per_cell"]):
                for r, arr in enumerate(c["rotations"]):
                    best = "r/3" in arr
                    p = p_best if best else 0.5
                    seat_b = arr.index("r/3") if best else 0
                    win = float(rng.random() < p)
                    ret = [0.0, 0.0]
                    ret[seat_b], ret[1 - seat_b] = win, 1.0 - win
                    rows.append(L.make_row(study=study, game="g", game_idx=gi,
                                           slots=[{"seat": i, "entrant": e}
                                                  for i, e in enumerate(arr)],
                                           returns={"win": ret}, finished=True,
                                           cell=c["cell"], rotation=r,
                                           seed_key=c["seed_key"] + [g], game_in_cell=g))
                    gi += 1
        L.Ledger(d / L.LEDGER_NAME, fsync=False).append(rows)
        return d / L.LEDGER_NAME

    big = design.Plan(study=plan.study, entrants=plan.entrants, anchors=plan.anchors,
                      cells=tuple(dict(c, games_per_cell=40) for c in plan.cells),
                      params=plan.params)
    write("ladder", big, 0.85)
    calls = []

    def fake_run_study(study, pl, cfg=None, *, game, eval_root, runs_root=None):
        calls.append((study, pl))
        path = write(study, design.Plan(study=pl.study, entrants=pl.entrants,
                                        anchors=pl.anchors,
                                        cells=tuple(dict(c, games_per_cell=40)
                                                    for c in pl.cells), params=pl.params),
                     0.6)
        return type("R", (), {"ledger_path": path})()

    monkeypatch.setattr(T, "run_study", fake_run_study)
    monkeypatch.setattr(S, "_primary_stream", lambda game: "win")
    res = S.held_out("ladder", "r/3", game="x:Y", eval_root=tmp_path, n_boot=20)
    assert len(calls) == 1 and calls[0][0] == "ladder.heldout"
    assert all("r/3" in c["composition"] for c in calls[0][1].cells)
    assert res.original and res.held_out and set(res.original) == set(res.held_out)
    shrink = res.shrinkage()
    assert all(v > 0 for v in shrink.values()), shrink      # the winner's curse shows
    with pytest.raises(ConfigError):
        S.held_out("nope", "r/3", game="x:Y", eval_root=tmp_path)


def test_bootstrap_slopes_equal_the_scalar_fit():
    """The default (all resamples at once) gives exactly what one
    theil_sen_trend per resample gives, also with repeated x and ties."""
    from bgrl.eval import stats as ST
    rng = np.random.default_rng(3)
    for n in (4, 5, 12, 41):
        for x in (np.arange(n) * 1.7, np.cumsum(rng.integers(0, 3, n)) * 2.0, np.zeros(n)):
            y = np.round(rng.normal(size=n), 1)
            one_by_one = ST.block_bootstrap_ci(x, y, lambda a, b: ST.theil_sen_trend(a, b)[0],
                                               n_boot=60, seed=n)
            assert ST.block_bootstrap_ci(x, y, n_boot=60, seed=n) == one_by_one

"""Balanced row sampling (learner.balance): target shares, weights, caps, the
shortfall ladder, the value sample, and 'off' against stored plans."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from bgrl.core.errors import ConfigError
from bgrl.learn import sampling as S
from bgrl.learn import strata as ST
from bgrl.learn.rows import rows_from_draws


def rng(seed=0):
    return np.random.default_rng(seed)


def mk(player, phase, head, *, role=None, sampled=None, family="f", truncated=False):
    T = len(player)
    return {"meta": {"truncated": truncated, "spec_family": family}, "steps": {
        "player": np.asarray(player, np.int16), "turn_id": np.arange(T, dtype=np.int32),
        "role": np.asarray([0] * T if role is None else role, np.int8),
        "sampled": np.asarray([True] * T if sampled is None else sampled, bool),
        "phase": np.asarray(phase, np.int16), "cell_head": np.asarray(head, np.int8),
        "behavior_prob": np.full(T, 0.5, np.float32)}}


def game(T=40, **kw):
    """Two seats. Common: (0, 0); less common: (1, 0), every 5th step; rare:
    (0, 1), steps 7 and 20."""
    phase = [1 if t % 5 == 3 else 0 for t in range(T)]
    head = [1 if t in (7, 20) else 0 for t in range(T)]
    return mk([t % 2 if t < 30 else 0 for t in range(T)], phase, head, **kw)


def shares(plan):
    n = sum(s["drawn"] for s in plan.balance)
    return {(s["phase"], s["head"]): s["drawn"] / n for s in plan.balance}


# ---- off ---------------------------------------------------------------------------------
def mixed_records():
    g = rng(11)
    out = {}
    for i in range(12):
        T = int(g.integers(8, 40))
        out[(0, i)] = {
            "meta": {"truncated": i % 5 == 4, "spec_family": "ab"[i % 2]},
            "steps": {"player": g.integers(0, 3, T).astype(np.int16),
                      "turn_id": np.arange(T, dtype=np.int32) // 2,
                      "role": (g.random(T) < 0.2).astype(np.int8),
                      "sampled": g.random(T) < 0.9,
                      "phase": g.integers(0, 3, T).astype(np.int16),
                      "cell_head": g.integers(0, 2, T).astype(np.int16),
                      "behavior_prob": np.full(T, 0.5, np.float32)}}
    return out


CASES = {
    "game": (dict(cap=9), 60),
    "seat": (dict(cap=5, cap_unit="seat", phase_cap={1: 3}, phase_weight={0: 0.5}), 60),
    "others": (dict(cap=9, other_cap=3, log_others="value+policy", other_row_weight=0.25,
                    unsampled_value_rows=True, value_rows_per_seat_game=2), 60),
    "rung2": (dict(cap=8, value_rows_per_seat_game=3), 110),
    "rung4": (dict(cap=8, value_rows_per_seat_game=3), 900),
    "rung4_seat": (dict(cap=8, cap_unit="seat", phase_cap={1: 6}), 900),
}
# (rung, rows, digest of the plan and the next rng output) of the plain uniform
# draw: with balance off, neither the plan nor the rng use may change
STORED = {
    "game": (0, 84, "4e7faa25a3ae2a42"),
    "seat": (0, 91, "2721b5ee8fdd7040"),
    "others": (0, 113, "dc85d88607149a41"),
    "rung2": (2, 137, "8c58269b1eb514f6"),
    "rung4": (4, 900, "a6c75bca2c3c4129"),
    "rung4_seat": (4, 655, "5f18adb2cc9d70ce"),
}


def digest(plan, g):
    h = hashlib.sha256()
    for d in plan.draws:
        h.update(repr(tuple(d.game)).encode())
        for a in (d.steps, d.policy_w, d.value_w, d.row_w):
            h.update(a.tobytes())
    h.update(repr((plan.rung, plan.cap, plan.rows, plan.notes, plan.discarded_frac)).encode())
    h.update(g.bytes(16))
    return h.hexdigest()[:16]


@pytest.mark.parametrize("name", CASES)
def test_off_draws_the_stored_plans(name):
    kw, need = CASES[name]
    for extra in ({}, {"balance": None}, {"balance": {"mode": "off", "n0": 0.1}}):
        g = rng(7)
        p = S.plan_draws(mixed_records(), S.SamplingConfig(**kw, **extra), g, need)
        assert (p.rung, p.rows, digest(p, g)) == STORED[name]
        assert p.balance is None and all(d.balance_w is None for d in p.draws)


# ---- target shares -----------------------------------------------------------------------
def test_target_shares_worked_by_hand():
    """Strata of 100000 / 10000 / 1000 / 100 rows in 100 seat-games, so f =
    1000 / 100 / 10 / 1 rows per seat-game. With n0 = 1 the log targets are
    ln 1001, ln 101, ln 11, ln 2 = 6.909, 4.615, 2.398, 0.693 (sum 14.615)."""
    n = np.array([100_000, 10_000, 1_000, 100])

    def pct(seat_games=100, **kw):
        b = ST.boosts(ST.BalanceSpec(**kw), n, seat_games)
        return np.round(100 * b * n / n.sum(), 1).tolist()
    assert pct(mode="log") == [47.3, 31.6, 16.4, 4.7]
    assert pct(mode="log", n0=0.01) == [35.7, 28.6, 21.4, 14.3]
    assert pct(mode="temperature", tau=0.5) == [69.1, 21.8, 6.9, 2.2]
    assert pct(mode="temperature", tau=0.0) == [90.0, 9.0, 0.9, 0.1]
    assert pct(mode="inverse") == [25.0] * 4
    # the rarest stratum is drawn 53 times as often with log, 278 times with inverse
    assert ST.boosts(ST.BalanceSpec("log"), n, 100)[3] == pytest.approx(52.7, abs=0.05)
    assert ST.boosts(ST.BalanceSpec("inverse"), n, 100)[3] == pytest.approx(277.75)
    # a window three times as long has the same mix
    np.testing.assert_allclose(ST.boosts(ST.BalanceSpec("log"), 3 * n, 300),
                               ST.boosts(ST.BalanceSpec("log"), n, 100))


def test_shares_reach_the_target_in_a_plan():
    """300 equal games of one seat, 20 rows: 18 common and 2 rare. Inverse
    wants 10 and 10. With 4 value rows a seat the other 16 rows can reach it."""
    rec = mk([0] * 20, [0] * 20, [1 if t in (3, 11) else 0 for t in range(20)])
    cfg = S.SamplingConfig(cap=20, value_rows_per_seat_game=4, balance={"mode": "inverse"})
    p = S.plan_draws([rec] * 300, cfg, rng(), 1)
    assert p.rows == 6000
    got = shares(p)
    assert got[0, 1] == pytest.approx(0.5, abs=0.01) and got[0, 0] == pytest.approx(0.5, abs=0.01)
    rare = next(s for s in p.balance if s["head"] == 1)
    assert (rare["phase"], rare["seat"], rare["eligible"]) == (0, None, 600)
    # weight = uniform count / balanced count: 1 / 5 and 1 / (10 / 18)
    assert rare["weight_min"] == rare["weight_max"] == pytest.approx(0.2)
    assert p.balance[0]["weight_max"] == pytest.approx(1.8)
    assert rare["repeat"] == pytest.approx(5.0, abs=0.1)


def test_small_strata_are_not_boosted():
    rec, plain = game(), mk([0, 1] * 20, [0] * 40, [0] * 40)
    recs = [rec] * 2 + [plain] * 60                          # the rare stratum has 4 rows
    cfg = dict(cap=40, value_rows_per_seat_game=2)
    boosted = S.plan_draws(recs, S.SamplingConfig(**cfg, balance={
        "mode": "inverse", "min_rows": 0}), rng(), 1)
    guarded = S.plan_draws(recs, S.SamplingConfig(**cfg, balance={"mode": "inverse"}), rng(), 1)
    natural = 4 / sum(s["eligible"] for s in guarded.balance)
    assert shares(boosted)[0, 1] > 3 * natural
    n = np.array([5000, 300, 5])
    for mode in ("log", "temperature", "inverse"):
        b = ST.boosts(ST.BalanceSpec(mode), n, 100)
        assert b[2] == b.min() <= 1                          # at most the natural share
    assert next(s for s in guarded.balance if s["head"] == 1)["weight_min"] >= 1 - 1e-6
    np.testing.assert_allclose(ST.boosts(ST.BalanceSpec("inverse"), np.array([3, 2]), 4), 1)


# ---- unbiased weights --------------------------------------------------------------------
def step_mass(plan, T, w):
    """Mean total weight each step of the (repeated) game gets per plan."""
    m = np.zeros(T)
    for d in plan.draws:
        np.add.at(m, d.steps, w(d))
    return m / len(plan.draws)


UNBIASED = {
    "all rows": dict(cap=64),
    "cap binds": dict(cap=16),
    "cap below the value budget": dict(cap=5),
    "seat": dict(cap=12, cap_unit="seat"),
    "phase cap": dict(cap=30, phase_cap={0: 9}),
    "value-only rows": dict(cap=24, unsampled_value_rows=True),
}


@pytest.mark.parametrize("name", UNBIASED)
@pytest.mark.parametrize("need", [1, 250_000])                # rung 0; rung 4 (replacement)
def test_weighted_mean_equals_the_uniform_mean(name, need):
    """Monte Carlo over 3000 copies of one game: the weighted mean of any row
    function is the uniform one. Checked for every step (its total weight) and
    for a random function of the step."""
    N, T = 3000, 40
    rec = game(T, sampled=[t % 7 != 1 for t in range(T)])
    kw = dict(value_rows_per_seat_game=3, **UNBIASED[name])
    off = S.plan_draws([rec] * N, S.SamplingConfig(**kw), rng(1), need)
    bal = S.plan_draws([rec] * N, S.SamplingConfig(**kw, balance={"mode": "inverse"}), rng(1),
                       need)
    assert off.rung == bal.rung == (0 if need == 1 else 4) and off.rows == bal.rows
    a = step_mass(off, T, lambda d: d.policy_w)
    b = step_mass(bal, T, lambda d: d.policy_w * d.balance_w)
    # the two masses differ by noise of a few percent of a row's typical mass
    scale = a[a > 0].mean()
    assert np.abs(a - b).max() < 0.15 * scale
    f = rng(5).normal(size=T)
    assert (b @ f) / b.sum() == pytest.approx((a @ f) / a.sum(), abs=0.02)
    assert b.sum() == pytest.approx(a.sum(), rel=0.01)        # weights are 1 on average
    plain = step_mass(bal, T, lambda d: d.policy_w)           # and they matter
    if name == "all rows":
        assert np.abs(a - plain).max() > 1.0 * scale


def test_nothing_changes_when_the_value_budget_fills_the_cap():
    cfg = dict(cap=8, value_rows_per_seat_game=8)
    off = S.plan_draws([game()] * 5, S.SamplingConfig(**cfg), rng(), 1)
    bal = S.plan_draws([game()] * 5, S.SamplingConfig(**cfg, balance={"mode": "inverse"}), rng(), 1)
    for a, b in zip(off.draws, bal.draws, strict=True):
        np.testing.assert_array_equal(a.steps, b.steps)
        assert (b.balance_w == 1).all()


def test_weight_cap_limits_the_weights():
    cfg = dict(cap=40, value_rows_per_seat_game=2)
    free = S.plan_draws([game()] * 50, S.SamplingConfig(**cfg, balance={"mode": "inverse"}),
                        rng(), 1)
    cut = S.plan_draws([game()] * 50, S.SamplingConfig(**cfg, balance={
        "mode": "inverse", "weight_cap": 1.1}), rng(), 1)
    top = max(d.balance_w.max() for d in free.draws)
    assert top > 1.2 and max(d.balance_w.max() for d in cut.draws) == pytest.approx(1.1)
    for x, y in zip(free.draws, cut.draws):
        np.testing.assert_array_equal(x.steps, y.steps)
        np.testing.assert_allclose(np.minimum(x.balance_w, 1.1), y.balance_w, rtol=1e-6)


# ---- value rows --------------------------------------------------------------------------
@pytest.mark.parametrize("name", CASES)
def test_value_rows_caps_and_ladder_are_those_of_the_uniform_plan(name):
    kw, need = CASES[name]
    kw = {**kw, "value_rows_per_seat_game": 2}      # leaves rows to exchange at cap 5
    recs = mixed_records()
    off = S.plan_draws(recs, S.SamplingConfig(**kw), rng(7), need)
    for mode in ("log", "temperature", "inverse"):
        spec = {"mode": mode, "min_rows": 0, "by_seat": mode == "log"}
        p = S.plan_draws(recs, S.SamplingConfig(**kw, balance=spec), rng(7), need)
        again = S.plan_draws(recs, S.SamplingConfig(**kw, balance=spec), rng(7), need)
        assert (p.rung, p.cap, p.rows, p.notes) == (off.rung, off.cap, off.rows, off.notes)
        assert p.balance == again.balance
        moved = 0
        for a, b, c in zip(off.draws, p.draws, again.draws, strict=True):
            st = recs[a.game]["steps"]
            # the value sample is the same one
            np.testing.assert_array_equal(a.steps[a.value_w > 0], b.steps[b.value_w > 0])
            assert set(np.unique(b.value_w)) <= {0.0, 1.0}
            assert a.steps.size == b.steps.size and b.lo == b.steps.min()
            assert (np.diff(b.steps) >= 0).all() and (b.balance_w > 0).all()
            moved += not np.array_equal(a.steps, b.steps)
            other = st["role"] == 1
            np.testing.assert_array_equal(a.steps[other[a.steps]], b.steps[other[b.steps]])
            assert (b.balance_w[other[b.steps]] == 1).all()
            assert int(a.policy_w.sum()) == int(b.policy_w.sum())
            if kw.get("cap_unit") == "seat":                  # cap per seat still holds
                for s in range(3):
                    assert (st["player"][b.steps] == s).sum() <= p.cap
            for ph, m in kw.get("phase_cap", {}).items():
                assert (st["phase"][b.steps] == ph).sum() <= m
            want = [kw.get("phase_weight", {}).get(int(st["phase"][t]), 1.0)
                    * (kw.get("other_row_weight", 1.0) if other[t] else 1.0) for t in b.steps]
            np.testing.assert_allclose(b.row_w, want)
            np.testing.assert_array_equal(b.steps, c.steps)
            np.testing.assert_array_equal(b.balance_w, c.balance_w)
        assert moved > 0


@pytest.mark.parametrize("k", [0, 3])
@pytest.mark.parametrize("unit", ["game", "seat"])
def test_balanced_value_rows_are_weighted_to_the_uniform_mean(k, unit):
    N, T = 3000, 40
    kw = dict(cap=14, cap_unit=unit, value_rows_per_seat_game=k)
    off = S.plan_draws([game(T)] * N, S.SamplingConfig(**kw), rng(1), 1)
    bal = S.plan_draws([game(T)] * N, S.SamplingConfig(**kw, balance={
        "mode": "inverse", "value_rows": "balanced"}), rng(1), 1)
    a = step_mass(off, T, lambda d: d.value_w)
    b = step_mass(bal, T, lambda d: d.value_w)
    assert np.abs(a - b).max() < 0.25 * a.mean()
    assert b.sum() == pytest.approx(a.sum(), rel=0.02)
    n = step_mass(bal, T, lambda d: d.value_w > 0)            # rare rows are used more often
    assert n[[7, 20]].mean() > 2 * a[[7, 20]].mean()
    if k:
        player = game(T)["steps"]["player"]
        assert all(((d.value_w > 0) & (player[d.steps] == s)).sum() <= k
                   for d in bal.draws for s in (0, 1))


# ---- strata, rows, config ----------------------------------------------------------------
def test_by_seat_separates_a_rare_seat():
    """Seat 1 makes 4 of 40 decisions, all of the common kind."""
    rec = mk([1 if t % 10 == 5 else 0 for t in range(40)], [0] * 40, [0] * 40)
    cfg = dict(cap=40, value_rows_per_seat_game=2)

    def seat1(by_seat):
        p = S.plan_draws([rec] * 20, S.SamplingConfig(**cfg, balance={
            "mode": "inverse", "by_seat": by_seat}), rng(), 1)
        return p, sum(int((rec["steps"]["player"][d.steps] == 1).sum()) for d in p.draws)
    p, n = seat1(False)
    assert len(p.balance) == 1 and n / p.rows == pytest.approx(0.1, abs=0.03)
    assert all(np.allclose(d.balance_w, 1) for d in p.draws)
    p, n = seat1(True)
    assert [s["seat"] for s in p.balance] == [0, 1] and n / p.rows > 0.4


def test_rows_carry_the_weights_to_the_aux_masks():
    rec = game()
    recs = {(0, 0): rec}
    T = 40
    adv, vh = {(0, 0): np.zeros(T)}, {(0, 0): {"win": np.zeros(T)}}
    extra = {(0, 0): {"next": np.zeros(T), "end": np.zeros(T)}}
    for spec in ("off", "inverse"):
        p = S.plan_draws(recs, S.SamplingConfig(value_rows_per_seat_game=3,
                                                balance={"mode": spec, "min_rows": 0}), rng(), 1)
        rows = rows_from_draws(p, recs, adv, vh, extra=extra, outcome_aux=("end",))[0, 0]
        for r, t in zip(rows, p.draws[0].steps):
            assert r.step == t
            assert float(r.extra["end"][1]) == r.value_w
            if spec == "off":
                assert r.balance_w is None and float(r.extra["next"][1]) == 1.0
            else:
                assert float(r.extra["next"][1]) == pytest.approx(r.balance_w)


def test_no_learner_rows_and_bad_settings():
    rec = mk([0, 1], [0, 0], [0, 0], role=[1, 1])
    p = S.plan_draws([rec], S.SamplingConfig(log_others="value", balance={"mode": "log"}), rng(), 1)
    assert p.balance == [] and p.rows == 2
    for bad in ({"mode": "max"}, {"n0": 0}, {"tau": 1.5}, {"min_rows": -1}, {"weight_cap": 0.5},
                {"value_rows": "none"}, {"temperature": 1}):
        with pytest.raises(ConfigError, match="balance"):
            S.plan_draws([rec], S.SamplingConfig(balance=bad), rng(), 1)
    assert ST.BalanceSpec.of({"mode": "log", "n0": 0.5}).describe() == "log, n0 0.5"
    key = ST.stratum_keys({"phase": np.array([3]), "cell_head": np.array([2]),
                           "player": np.array([4])}, True)[0]
    assert ST.split_key(key) == (3, 2, 4)

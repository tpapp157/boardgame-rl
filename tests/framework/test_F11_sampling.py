"""F11 sampling: draw plan, k value rows per seat-game (also under
replacement), roles, phase caps / weights, the shortfall ladder, thin-pool
rule, determinism, coverage numbers; cap_unit 'game' / 'seat'."""

from __future__ import annotations

import numpy as np
import pytest

from bgrl.core.errors import ConfigError
from bgrl.learn import sampling as S


def mk(player, turn=None, *, role=None, sampled=None, phase=None, mu=None,
       truncated=False, family="f"):
    T = len(player)
    return {"meta": {"truncated": truncated, "spec_family": family}, "steps": {
        "player": np.asarray(player, np.int16),
        "turn_id": np.asarray(turn if turn is not None else range(T), np.int32),
        "role": np.asarray(role if role is not None else [0] * T, np.int8),
        "sampled": np.asarray(sampled if sampled is not None else [True] * T, bool),
        "phase": np.asarray(phase if phase is not None else [0] * T, np.int16),
        "behavior_prob": np.asarray(mu if mu is not None else [0.5] * T, np.float32)}}


def three_seat(n=30, **kw):
    return mk([t % 3 for t in range(n)], **kw)


def rng(seed=0):
    return np.random.default_rng(seed)


def per_seat_value(rec, d):
    p = rec["steps"]["player"][d.steps]
    return {int(s): float(d.value_w[p == s].sum()) for s in np.unique(p)}


def test_k_value_rows_per_seat_exactly():
    recs = [three_seat() for _ in range(3)]
    plan = S.plan_draws(recs, S.SamplingConfig(cap=20, value_rows_per_seat_game=4), rng(), 10)
    assert plan.rung == 0 and not plan.with_replacement
    for d in plan.draws:
        assert d.steps.size == 20 and len(set(d.steps.tolist())) == 20
        assert per_seat_value(recs[d.game[1]], d) == {0: 4.0, 1: 4.0, 2: 4.0}
        assert d.lo == d.steps.min()


def test_k_value_rows_under_replacement_rows_repeat():
    recs = [three_seat(9), three_seat(9)]
    plan = S.plan_draws(recs, S.SamplingConfig(cap=4, value_rows_per_seat_game=2), rng(), 100)
    assert plan.rung == 4 and plan.with_replacement and plan.cap == 50
    for d in plan.draws:
        assert d.steps.size == 50 and len(set(d.steps.tolist())) < 50
        assert per_seat_value(recs[d.game[1]], d) == {0: 2.0, 1: 2.0, 2: 2.0}


def test_k_zero_means_every_drawn_row():
    plan = S.plan_draws([three_seat()], S.SamplingConfig(cap=10, value_rows_per_seat_game=0),
                        rng(), 1)
    assert (plan.draws[0].value_w == 1).all()


def test_unsampled_rows_never_policy_rows():
    sampled = [t % 2 == 0 for t in range(30)]
    rec = three_seat(sampled=sampled)
    d = S.plan_draws([rec], S.SamplingConfig(cap=30), rng(), 1).draws[0]
    assert rec["steps"]["sampled"][d.steps].all()            # value-only rows off (C15)
    cfg = S.SamplingConfig(cap=30, unsampled_value_rows=True, value_rows_per_seat_game=0)
    d = S.plan_draws([rec], cfg, rng(), 1).draws[0]
    unsampled = ~rec["steps"]["sampled"][d.steps]
    assert unsampled.any()
    assert (d.policy_w[unsampled] == 0).all() and (d.value_w[unsampled] == 1).all()
    assert (d.policy_w[~unsampled] == 1).all()


def test_other_rows_only_under_log_others():
    role = [1 if t % 3 == 2 else 0 for t in range(30)]
    mu = [np.nan if t == 29 else 0.5 for t in range(30)]
    rec = three_seat(role=role, mu=mu)
    base = dict(cap=30, other_cap=30, value_rows_per_seat_game=0, other_row_weight=0.25)

    def draw(lo):
        d = S.plan_draws([rec], S.SamplingConfig(log_others=lo, **base), rng(), 1).draws[0]
        return d, rec["steps"]["role"][d.steps] == 1

    d, other = draw("none")
    assert not other.any()
    d, other = draw("value")
    assert other.sum() == 10 and (d.policy_w[other] == 0).all()
    assert np.allclose(d.row_w[other], 0.25) and np.allclose(d.row_w[~other], 1.0)
    d, other = draw("value+policy")
    nan_mu = d.steps == 29
    assert (d.policy_w[other & ~nan_mu] == 1).all() and (d.policy_w[nan_mu] == 0).all()


def test_phase_cap_and_weights():
    rec = three_seat(phase=[t % 2 for t in range(30)], family="fam")
    cfg = S.SamplingConfig(cap=30, phase_cap={1: 2}, phase_weight={0: 0.5},
                           family_weight={"fam": 2.0})
    d = S.plan_draws([rec], cfg, rng(), 1).draws[0]
    ph = rec["steps"]["phase"][d.steps]
    assert (ph == 1).sum() == 2 and (ph == 0).sum() == 15
    assert np.allclose(d.row_w[ph == 0], 1.0) and np.allclose(d.row_w[ph == 1], 2.0)
    cfg = S.SamplingConfig(cap=30, phase_cap={"b": 1})
    d = S.plan_draws([rec], cfg, rng(), 1, phases=["a", "b"]).draws[0]
    assert (rec["steps"]["phase"][d.steps] == 1).sum() == 1


def _ladder_pool():
    recs = {(0, i): three_seat(10) for i in range(4)}
    recs.update({(0, 4 + i): three_seat(10, truncated=True) for i in range(2)})
    return recs


def test_ladder_rungs_in_order():
    cfg = S.SamplingConfig(cap=5)
    p = S.plan_draws(_ladder_pool(), cfg, rng(), 20)
    assert p.rung == 0 and not p.admit_truncated and len(p.draws) == 4
    p = S.plan_draws(_ladder_pool(), cfg, rng(), 25)
    assert p.rung == 1 and p.admit_truncated and len(p.draws) == 6 and p.rows == 30
    p = S.plan_draws(_ladder_pool(), cfg, rng(), 50)
    assert p.rung == 2 and p.cap == 10 and p.rows == 60
    p = S.plan_draws(_ladder_pool(), cfg, rng(), 70)              # no rung 3 possible
    assert p.rung == 4 and p.with_replacement and p.cap == 12 and p.rows == 72
    assert [n.split(":")[0] for n in p.notes] == ["rung 1", "rung 2", "rung 4"]


def test_ladder_rung3_via_callback():
    calls = []

    def more(n):
        calls.append(n)
        return {(1, i): three_seat(10) for i in range(2)}

    cfg = S.SamplingConfig(cap=5, max_window_shards=2)
    p = S.plan_draws(_ladder_pool(), cfg, rng(), 70, more_records=more)
    assert calls == [2] and p.rung == 3 and p.window_shards_used == 2
    assert p.rows == 80 and not p.with_replacement and p.pool_games == 8


def test_rung5_only_with_flag():
    # last step unsampled and alone in the final turn: turns-0 window is empty
    recs = [mk([0, 1, 0, 1], sampled=[True, True, True, False]) for _ in range(2)]
    cfg = S.SamplingConfig(window=S.WindowSpec("turns", 0), cap=4)
    p = S.plan_draws(recs, cfg, rng(), 3)
    assert p.rung == 4 and p.rows == 0 and p.shortfall == 3 and not p.widened_window
    assert p.notes[-1].startswith("shortfall")
    cfg = S.SamplingConfig(window=S.WindowSpec("turns", 0), cap=4, shortfall_widen_window=True)
    p = S.plan_draws(recs, cfg, rng(), 3)
    assert p.rung == 5 and p.widened_window and p.rows == 4 and p.shortfall == 0


def test_thin_pool_reported_not_climbed_past():
    p = S.plan_draws(_ladder_pool(), S.SamplingConfig(cap=5), rng(), 50, batch_size=4)
    assert p.rung == 1 and any(n.startswith("thin pool") for n in p.notes)
    assert p.shortfall == 20


def test_plans_identical_for_identical_seeds():
    cfg = S.SamplingConfig(cap=7, value_rows_per_seat_game=2)
    a = S.plan_draws(_ladder_pool(), cfg, rng(5), 30)
    b = S.plan_draws(_ladder_pool(), cfg, rng(5), 30)
    c = S.plan_draws(_ladder_pool(), cfg, rng(6), 30)
    key = lambda p: [(d.game, d.steps.tolist(), d.value_w.tolist()) for d in p.draws]  # noqa: E731
    assert key(a) == key(b) and key(a) != key(c)


def test_coverage_numbers_on_known_fixture():
    player = [0, 1, 2, 0, 0, 1, 2, 2, 0, 1, 2, 0]
    turn = [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3]
    recs = {(0, 0): mk(player, turn, family="a"), (0, 1): mk(player, turn, truncated=True)}
    cfg = S.SamplingConfig(window=S.WindowSpec("own_steps", 2), value_rows_per_seat_game=1)
    plan = S.plan_draws(recs, cfg, rng(), 1)
    q = S.derived_quantities(plan, recs, cfg)
    cov = q["window_coverage"]
    assert plan.admitted_games == 1 and plan.pool_games == 2
    assert np.isclose(cov["overall"], 0.5) and np.isclose(cov["median"], 0.5)
    assert np.isclose(cov["p10"], 0.42) and cov["per_family"] == {"a": 0.5}
    assert q["value_rows"] == 3 and q["value_presentations_per_seat_game"] == 1.0
    assert np.isclose(q["lifetime_presentations_est"], 0.5)
    assert q["rows_by_role"] == {"learner": 6} and q["rows_by_family"] == {"a": 6}
    assert q["median_logged_length"] == {"a": 12.0}


# ---- cap_unit ----------------------------------------------------------------------------
def uneven(**kw):
    """Seat 0 makes 20 decisions, seat 1 five, seat 2 two."""
    return mk([0] * 10 + [1, 2] + [0] * 10 + [1] * 4 + [2], **kw)


def seat_rows(rec, d):
    p = rec["steps"]["player"][d.steps]
    return {int(s): int((p == s).sum()) for s in np.unique(p)}


def test_cap_unit_game_draws_the_same_plan_as_before():
    """'game' makes the rng calls the plan made before cap_unit existed: per
    game one draw over all learner steps, one over the other steps, then the
    value rows per seat."""
    role = [1 if t % 3 == 2 else 0 for t in range(30)]
    recs = [three_seat(role=role), three_seat(8), uneven(role=[0] * 26 + [1])]
    base = dict(cap=7, other_cap=4, value_rows_per_seat_game=2, log_others="value")
    plan = S.plan_draws(recs, S.SamplingConfig(cap_unit="game", **base), rng(3), 1)
    g = rng(3)

    def old(pool, cap):
        if pool.size == 0:
            return pool
        return g.permutation(pool) if pool.size <= cap else g.choice(pool, size=cap,
                                                                     replace=False)
    assert len(plan.draws) == 3
    for rec, d in zip(recs, plan.draws):
        r, p = rec["steps"]["role"], rec["steps"]["player"]
        steps = np.sort(np.concatenate([old(np.flatnonzero(r == 0), 7),
                                        old(np.flatnonzero(r == 1), 4)]))
        vw = np.zeros(steps.size, np.float32)
        for s in np.unique(p[steps]):
            pos = np.flatnonzero(p[steps] == s)
            vw[pos if pos.size <= 2 else g.choice(pos, size=2, replace=False)] = 1
        np.testing.assert_array_equal(d.steps, steps)
        np.testing.assert_array_equal(d.value_w, vw)
    # a cfg object that has never heard of cap_unit gets 'game'
    class Old:
        pass
    for k, v in base.items():
        setattr(Old, k, v)
    again = S.plan_draws(recs, Old, rng(3), 1)
    assert again.cap_unit == "game"
    assert [d.steps.tolist() for d in again.draws] == [d.steps.tolist() for d in plan.draws]


def test_cap_unit_seat_with_unequal_seats():
    rec = uneven()
    d = S.plan_draws([rec], S.SamplingConfig(cap=6), rng(), 1).draws[0]
    assert d.steps.size == 6                                  # shared by the three seats
    plan = S.plan_draws([rec], S.SamplingConfig(cap=6, cap_unit="seat"), rng(), 1)
    assert seat_rows(rec, plan.draws[0]) == {0: 6, 1: 5, 2: 2}
    assert plan.cap_unit == "seat" and plan.cap == 6 and plan.eligible_rows == 27
    assert np.isclose(plan.discarded_frac, 1 - 13 / 27)
    with pytest.raises(ConfigError, match="cap_unit"):
        S.plan_draws([rec], S.SamplingConfig(cap_unit="table"), rng(), 1)


@pytest.mark.parametrize("unit", ["game", "seat"])
def test_usable_rows_equal_the_rows_drawn_at_rung_0(unit):
    role = [1 if t % 3 == 2 else 0 for t in range(30)]
    recs = [uneven(), three_seat(role=role), three_seat(4), mk([1] * 9, role=[1] * 9)]
    for lo in ("none", "value"):
        cfg = S.SamplingConfig(cap=6, cap_unit=unit, log_others=lo,
                               window=S.WindowSpec("own_steps", 12))
        plan = S.plan_draws(recs, cfg, rng(), 1)
        assert plan.rung == 0
        drawn = {d.game[1]: int((recs[d.game[1]]["steps"]["role"][d.steps] == 0).sum())
                 for d in plan.draws}
        u = [S.usable_rows(r, cfg) for r in recs]
        assert [drawn.get(i, 0) for i in range(4)] == [x["learner"] for x in u]
        assert plan.eligible_rows == sum(x["raw"] for x in u)
        assert np.isclose(plan.discarded_frac,
                          1 - sum(x["learner"] for x in u) / plan.eligible_rows)


def test_cap_unit_seat_other_and_phase_caps_stay_per_game():
    role = [1 if t % 3 == 2 else 0 for t in range(30)]
    rec = three_seat(role=role)
    cfg = S.SamplingConfig(cap=8, cap_unit="seat", other_cap=5, log_others="value")
    d = S.plan_draws([rec], cfg, rng(), 1).draws[0]
    assert seat_rows(rec, d) == {0: 8, 1: 8, 2: 5}
    # phase_cap: 3 rows per game, and no seat is favoured over many games
    recs = [three_seat() for _ in range(300)]
    plan = S.plan_draws(recs, S.SamplingConfig(cap=10, cap_unit="seat", phase_cap={0: 3}),
                        rng(), 1)
    assert all(d.steps.size == 3 for d in plan.draws)
    seats = np.concatenate([d.steps % 3 for d in plan.draws])
    share = np.bincount(seats, minlength=3) / seats.size
    assert (np.abs(share - 1 / 3) < 0.06).all(), share


def test_cap_unit_seat_ladder_rungs_2_and_4():
    cfg = S.SamplingConfig(cap=4, cap_unit="seat")
    recs = [uneven(), uneven()]                       # 2 * (4 + 4 + 2) = 20 rows at rung 0
    assert S.plan_draws(recs, cfg, rng(), 20).rung == 0
    p = S.plan_draws(recs, cfg, rng(), 30)
    assert p.rung == 2 and p.cap == 8 and p.rows == 2 * (8 + 5 + 2)
    # rung 4: need / live seat-games (6), not need / games (2)
    p = S.plan_draws(recs, cfg, rng(), 100)
    assert p.rung == 4 and p.with_replacement and p.cap == 17 and p.rows == 6 * 17
    assert p.shortfall == 0 and 0.0 <= p.discarded_frac < 1.0     # repeats count once
    for d in p.draws:
        assert seat_rows(recs[0], d) == {0: 17, 1: 17, 2: 17}
    # seats without an eligible step are not counted
    recs = [uneven(role=[0] * 10 + [0, 1] + [0] * 14 + [1])] * 2
    p = S.plan_draws(recs, cfg, rng(), 100)
    assert p.rung == 4 and p.cap == 25 and p.rows == 100


def test_discarded_frac_is_none_without_eligible_rows():
    p = S.plan_draws([mk([0, 1], role=[1, 1])], S.SamplingConfig(), rng(), 0)
    assert p.eligible_rows == 0 and p.discarded_frac is None

"""bgrl.learn.sampling unit tests: windows, TrajectoryPool, config checks."""

from __future__ import annotations

import numpy as np
import pytest

from bgrl.core.errors import ConfigError
from bgrl.learn import sampling as S

# 3 seats, interleaved, mid-turn seat changes (seat 0 acts twice in turn 1).
PLAYER = [0, 1, 2, 0, 0, 1, 2, 2, 0, 1, 2, 0]
TURN = [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3]


def mk(player=PLAYER, turn=TURN, *, role=None, sampled=None, phase=None, mu=None,
       truncated=False, family="f"):
    T = len(player)
    steps = {
        "player": np.asarray(player, np.int16),
        "turn_id": np.asarray(turn, np.int32),
        "role": np.asarray(role if role is not None else [0] * T, np.int8),
        "sampled": np.asarray(sampled if sampled is not None else [True] * T, bool),
        "phase": np.asarray(phase if phase is not None else [0] * T, np.int16),
        "behavior_prob": np.asarray(mu if mu is not None else [0.5] * T, np.float32),
    }
    return {"meta": {"truncated": truncated, "spec_family": family}, "steps": steps}


def los(rec, spec, **kw):
    return [S.window_lo(rec, s, spec, **kw) for s in (0, 1, 2)]


def test_windows_select_expected_indices():
    r = mk()
    assert los(r, S.WindowSpec()) == [0, 1, 2]
    assert los(r, S.WindowSpec("own_steps", 2)) == [8, 5, 7]
    assert los(r, S.WindowSpec("own_steps", 99)) == [0, 1, 2]
    assert los(r, S.WindowSpec("turns", 1)) == [8, 9, 7]
    assert los(r, S.WindowSpec("turns", 0)) == [11, 12, 12]   # seats 1, 2: none
    assert los(r, S.WindowSpec("fraction", 0.5)) == [4, 5, 7]
    assert los(r, S.WindowSpec("fraction", 1.0)) == [0, 1, 2]


def test_truncated_game_windows_back_from_last_logged_step():
    r = mk(PLAYER[:9], TURN[:9], truncated=True)
    assert los(r, S.WindowSpec("own_steps", 2)) == [4, 1, 6]
    assert los(r, S.WindowSpec("turns", 0)) == [8, 9, 7]


@pytest.mark.parametrize("unit,size", [("bogus", 1), ("own_steps", 0), ("fraction", 0),
                                       ("fraction", 1.5), ("turns", 0.5)])
def test_window_spec_validation(unit, size):
    with pytest.raises(ConfigError):
        S.WindowSpec(unit, size)


def test_as_window_mapping_and_widen():
    assert S.as_window({"unit": "own_steps", "size": 3}) == S.WindowSpec("own_steps", 3)
    assert S.WindowSpec("fraction", 0.75).widened() == S.WindowSpec("fraction", 1.0)
    assert S.WindowSpec("turns", 0).widened() == S.WindowSpec("turns", 1)
    assert S.WindowSpec().widened() == S.WindowSpec()


def test_pool_distinct_games_and_drains():
    rows = {(0, g): [(g, i) for i in range(g + 1)] for g in range(6)}
    pool = S.TrajectoryPool(rows, np.random.default_rng(0))
    assert len(pool) == 6 and pool.rows() == 21
    seen = []
    while len(pool):
        batch = pool.sample(4)
        games = [g for g, _ in batch]
        assert len(set(games)) == len(games)
        seen += batch
    assert sorted(seen) == sorted(r for v in rows.values() for r in v)
    assert pool.sample(3) == []


def test_pool_deterministic_with_seed():
    rows = {(0, g): list(range(10 * g, 10 * g + 5)) for g in range(8)}
    a = S.TrajectoryPool(rows, np.random.default_rng(3))
    b = S.TrajectoryPool(rows, np.random.default_rng(3))
    assert [a.sample(3) for _ in range(5)] == [b.sample(3) for _ in range(5)]


def test_all_window_is_whole_game():
    r = mk()
    d = S.plan_draws([r], S.SamplingConfig(cap=100, value_rows_per_seat_game=0),
                     np.random.default_rng(0), 1).draws[0]
    assert d.steps.tolist() == list(range(len(PLAYER))) and d.lo == 0
    assert (d.policy_w == 1).all() and (d.value_w == 1).all()


def test_own_steps_window_draws_only_eligible_steps():
    r = mk()
    d = S.plan_draws([r], S.SamplingConfig(window=S.WindowSpec("own_steps", 2), cap=100),
                     np.random.default_rng(0), 1).draws[0]
    assert d.steps.tolist() == [5, 7, 8, 9, 10, 11]           # last 2 own steps per seat


def test_value_window_differs_from_policy_window():
    r = mk()
    cfg = S.SamplingConfig(window=S.WindowSpec("own_steps", 1),
                           value_window=S.WindowSpec("own_steps", 2),
                           cap=100, value_rows_per_seat_game=0)
    d = S.plan_draws([r], cfg, np.random.default_rng(0), 1).draws[0]
    assert d.steps.tolist() == [5, 7, 8, 9, 10, 11]
    pol = {int(t) for t, w in zip(d.steps, d.policy_w) if w}
    assert pol == {9, 10, 11} and (d.value_w == 1).all()


def test_rung2_keeps_k_per_seat_game():
    recs = [mk() for _ in range(2)]
    cfg = S.SamplingConfig(cap=3, value_rows_per_seat_game=1)
    p = S.plan_draws(recs, cfg, np.random.default_rng(1), 12)
    assert p.rung == 2 and p.cap == 6
    for d in p.draws:
        pl = np.asarray(PLAYER)[d.steps]
        assert {int(s): float(d.value_w[pl == s].sum()) for s in np.unique(pl)} == \
            {int(s): 1.0 for s in np.unique(pl)}


def test_rung4_cap_counts_only_games_with_eligible_steps():
    empty = mk([0, 1], [0, 0], sampled=[False, False])
    recs = [mk(), mk(), empty]
    p = S.plan_draws(recs, S.SamplingConfig(cap=1), np.random.default_rng(0), 40)
    assert p.rung == 4 and p.cap == 20 and p.rows == 40 and len(p.draws) == 2


def test_pool_at_min_ratio_is_not_thin_and_climbs():
    def more(n):
        return {(1, 0): mk()}
    cfg = S.SamplingConfig(cap=2, max_window_shards=3, min_pool_ratio=2)
    p = S.plan_draws([mk(), mk()], cfg, np.random.default_rng(0), 100, batch_size=1,
                     more_records=more)
    assert p.rung == 4 and p.window_shards_used == 3 and p.rows == 102
    assert not any(n.startswith("thin pool") for n in p.notes)
    assert [n.split(":")[0] for n in p.notes] == ["rung 1", "rung 2", "rung 3", "rung 4"]


def test_abandoned_records_never_drawn():
    a = mk()
    a["meta"]["abandoned"] = True
    p = S.plan_draws({(0, 0): a, (0, 1): mk()}, S.SamplingConfig(cap=4),
                     np.random.default_rng(0), 1)
    assert [d.game for d in p.draws] == [(0, 1)] and p.pool_games == 1


def test_bad_log_others_rejected():
    with pytest.raises(ConfigError):
        S.plan_draws([mk()], S.SamplingConfig(log_others="all"), np.random.default_rng(0), 1)


def test_plan_on_real_goofspiel_records():
    from bgrl.core.agents import NNAgent, SeatAssignment
    from bgrl.core.config import PlayConfig
    from bgrl.core.play import play_game, run_sync, uniform_forward_for
    from bgrl.core.rng import GameSeeds
    from bgrl.games.goofspiel import GOOFSPIEL

    def goof(i, cfg=None):
        seats = SeatAssignment.mirror(NNAgent(GOOFSPIEL, "m"), 2)
        return play_game(GOOFSPIEL, {"num_players": 2, "n_cards": 6}, "default",
                         GameSeeds.for_game("smp", 0, i), seats, cfg or PlayConfig(),
                         context=0, game_idx=i, bootstrap_model="m")
    recs = run_sync([goof(0), goof(1), goof(2, PlayConfig(turn_cap=2))],
                    uniform_forward_for(GOOFSPIEL))
    cfg = S.SamplingConfig(window=S.WindowSpec("turns", 2), cap=4, value_rows_per_seat_game=1)
    p = S.plan_draws(recs, cfg, np.random.default_rng(0), 8)
    assert p.rung == 0 and len(p.draws) == 2               # truncated game not needed
    for d in p.draws:
        st = recs[d.game[1]]["steps"]
        assert (st["turn_id"][d.steps] >= st["turn_id"].max() - 2).all()
        assert d.value_w.sum() == 2                         # k = 1 per seat, 2 seats
    q = S.derived_quantities(p, recs, cfg)
    assert 0 < q["window_coverage"]["overall"] <= 1

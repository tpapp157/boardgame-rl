"""Runtime spec mixture and the round accounting (no processes)."""

import dataclasses

import numpy as np
import pytest

from bgrl.core.agents import SeatAssignment, make_agent
from bgrl.core.config import PlayConfig, RunClocks, Schedule
from bgrl.core.errors import ConfigError
from bgrl.core.game import GameHooks, load_game
from bgrl.core.mixture import SpecEntry
from bgrl.core.play import play_game, run_sync, uniform_forward_for
from bgrl.core.rng import GameSeeds
from bgrl.learn.sampling import usable_rows
from bgrl.nn.learner_config import LearnerConfig
from bgrl.runtime.mixture import SpecMixture, WeightedEntries
from bgrl.runtime.selfplay import RoundAccount, legal_counts

GOOF = load_game("bgrl.games.goofspiel:GOOFSPIEL")


def test_from_config_validates_generators():
    with pytest.raises(ConfigError, match="unknown generator 'nope'"):
        SpecMixture.from_config([SpecEntry(family="x", gen="nope")], GOOF)
    with pytest.raises(ConfigError, match="unique"):
        SpecMixture.from_config([SpecEntry(family="x", gen="small"),
                                 SpecEntry(family="x", gen="default")], GOOF)
    m = SpecMixture.from_config([], GOOF)
    assert m.names == ("default",) and m.weights_at(RunClocks()) == {"default": 1.0}


def test_weights_and_draw_agree_with_draw_spec():
    es = [SpecEntry(family="a", gen="small", weight=1.0),
          SpecEntry(family="b", gen="default", weight=3.0, params={"num_players": 3})]
    m = SpecMixture.from_config(es, GOOF)
    assert m.weights_at(RunClocks()) == {"a": 0.25, "b": 0.75}
    for i in range(50):
        fam, gen, _params = m.draw(np.random.default_rng(i), RunClocks())
        fam2, gen2, spec = m.draw_spec(np.random.default_rng(i), None, RunClocks())
        assert (fam, gen) == (fam2, gen2)
        assert spec["num_players"] == (2 if fam == "a" else 3)


def test_weighted_entries_zero_weights():
    es = [SpecEntry(family="a", weight=0.0), SpecEntry(family="b", weight=0.0)]
    with pytest.raises(ConfigError, match="sum to 0"):
        WeightedEntries(es, lambda e: e.family).weights_at(RunClocks())


def _records(n=6, play=None):
    a = make_agent(GOOF, "m/0")
    seats = SeatAssignment(agents=(a, a), learner_seats=frozenset({0, 1}),
                           log_seats=frozenset({0, 1}), entry="mirror")
    gens = [play_game(GOOF, {"num_players": 2, "n_cards": 4}, "small",
                      GameSeeds.for_game("r", 0, i), seats, play or PlayConfig(),
                      bootstrap_model="m/0", game_idx=i) for i in range(n)]
    return run_sync(gens, uniform_forward_for(GOOF))


def test_legal_counts_match_unpacked():
    rec = _records(1)[0]
    st = rec["steps"]
    got = legal_counts(st, ["bid"])
    n = st["legal:bid:n"]
    bits = st["legal:bid:bits"]
    off = 0
    want = []
    for k in n:
        nb = (int(k) + 7) // 8
        want.append(int(np.unpackbits(bits[off:off + nb])[:k].sum()))
        off += nb
    assert got.tolist() == want and max(want) == 4      # 4 cards at the first bid


def test_round_account_quota_and_summary():
    recs = _records(6)
    lopts = LearnerConfig(cap=3).as_options()
    acc = RoundAccount(GOOF, lopts, count_truncated=False)
    added = [acc.add(r) for r in recs]
    learner_steps = [int((r["steps"]["role"] == 0).sum()) for r in recs]
    assert added == [min(3, s) for s in learner_steps]
    assert acc.quota_rows == sum(added) == sum(usable_rows(r, lopts)["learner"] for r in recs)
    s = acc.summary()
    assert s["games"] == 6 and s["resolved_frac"] == 1.0 and s["rows_other"] == 0
    assert set(s["per_family"]) == {"small"} and s["per_family"]["small"]["games"] == 6
    assert s["per_entry"]["mirror"]["games"] == 6
    assert s["decisions_per_turn"]["max"] == 2              # two simultaneous bids per turn
    assert abs(sum(s["action_mix"].values()) - 1) < 1e-9
    # uniform play: normalised entropy is exactly 1 per phase
    assert all(abs(v - 1.0) < 1e-6 for v in s["entropy_norm"].values())


def test_round_account_cap_per_seat():
    recs = _records(3)
    acc = RoundAccount(GOOF, LearnerConfig(cap=2, cap_unit="seat").as_options(), False)
    assert [acc.add(r) for r in recs] == [4, 4, 4]          # two seats, 2 rows each
    s = acc.summary()
    assert s["rows_usable"] == 12 and s["rows_eligible"] > 12


def _play(gm, n, i, **spec):
    a = make_agent(gm, "m/0")
    return play_game(gm, {"num_players": n, **spec}, f"{n}p", GameSeeds.for_game("t", 0, i),
                     SeatAssignment.mirror(a, n), PlayConfig(), bootstrap_model="m/0", game_idx=i)


def test_per_family_length_spread_and_ties():
    """p10 / p90 length and the share of finished games whose best
    primary return is shared, per family, on mixed player counts."""
    recs = run_sync([_play(GOOF, 2 + i % 3, i, n_cards=3) for i in range(60)],
                    uniform_forward_for(GOOF))
    cut = _records(2, PlayConfig(turn_cap=2))                # truncated: no tie either way
    acc = RoundAccount(GOOF, LearnerConfig().as_options(), count_truncated=False)
    for r in recs + cut:
        acc.add(r)
    fam = acc.summary()["per_family"]
    seen = 0
    for n in (2, 3, 4):
        rs = [r for r in recs if r["meta"]["num_players"] == n]
        ties = sum(sorted(r["returns"]["win"])[-1] < 1.0 - 1e-6 for r in rs)   # a split win
        f = fam[f"{n}p"]
        assert f["tie_frac"] == ties / len(rs)
        assert f["p10_len"] <= f["median_len"] <= f["p90_len"]
        lens = [len(r["steps"]["player"]) for r in rs]
        assert f["p90_len"] == pytest.approx(np.percentile(lens, 90))
        seen += ties
    assert 0 < seen < len(recs)
    assert fam["small"]["tie_frac"] is None                  # no finished game


def test_tie_share_is_null_for_coop():
    from fixtures.coopgame import DUO
    acc = RoundAccount(DUO, LearnerConfig().as_options(), count_truncated=False)
    for r in run_sync([_play(DUO, 2, i) for i in range(3)], uniform_forward_for(DUO)):
        acc.add(r)
    f = acc.summary()["per_family"]["2p"]
    assert f["resolved"] == 1.0 and f["tie_frac"] is None


def test_truncated_rows_counted_apart():
    recs = _records(4, PlayConfig(turn_cap=2))
    assert all(r["meta"]["truncated"] for r in recs)
    acc = RoundAccount(GOOF, LearnerConfig().as_options(), count_truncated=False)
    for r in recs:
        acc.add(r)
    assert acc.quota_rows == 0 and acc.rows_truncated > 0
    assert set(acc.summary()["trunc_by_reason"]) == {"turn_cap"}
    acc2 = RoundAccount(GOOF, LearnerConfig().as_options(), count_truncated=True)
    for r in recs:
        acc2.add(r)
    assert acc2.quota_rows == acc.rows_truncated


def test_schedule_weight_on_cycle_clock():
    es = [SpecEntry(family="a", gen="small",
                    weight_schedule=Schedule(clock="cycle", at=(0, 10), value=(1.0, 3.0))),
          SpecEntry(family="b", gen="small", weight=1.0)]
    m = SpecMixture.from_config(es, GOOF)
    assert m.weights_at(RunClocks(cycle=5))["a"] == pytest.approx(2 / 3)
    assert m.weights_at(RunClocks(cycle=50))["a"] == pytest.approx(3 / 4)


def test_dead_summary_split_warns_once_per_round(caplog):
    """A summary_splits key that no spec has is one warning, not silent."""
    def diags(splits):
        gm = dataclasses.replace(GOOF, hooks=GameHooks(
            diag_game=lambda *a: {}, summarize_round=lambda ds: {"n": len(ds)},
            summary_splits=splits))
        acc = RoundAccount(gm, LearnerConfig().as_options(), False)
        acc.diags = [({"num_players": n, "n_cards": 4}, {}, "f") for n in (2, 2, 3)]
        caplog.clear()
        with caplog.at_level("WARNING", logger="bgrl.selfplay"):
            return acc.game_diag(), [r.getMessage() for r in caplog.records]
    d, warned = diags(["players", "seats", "num_players"])
    assert d["by_split"] == {"players": {"None": {"n": 3}}, "seats": {"None": {"n": 3}},
                             "num_players": {"2": {"n": 2}, "3": {"n": 1}}}
    assert len(warned) == 1 and "['players', 'seats']" in warned[0] and "n_cards" in warned[0]
    assert diags(["num_players"])[1] == []

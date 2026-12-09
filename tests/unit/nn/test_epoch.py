"""run_epoch on real Goofspiel records."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from bgrl.core.agents import InferReply, NNAgent, SeatAssignment
from bgrl.core.batching import collate, slice_back
from bgrl.core.config import PlayConfig, RunClocks
from bgrl.core.errors import ConfigError
from bgrl.core.play import play_game, run_sync
from bgrl.core.rng import GameSeeds
from bgrl.games.goofspiel import GOOFSPIEL
from bgrl.learn import aux_targets as AX
from bgrl.nn.epoch import EpochOptions, run_epoch, snapshot_forward_many
from bgrl.nn.learner import Learner, LearnerOptions
from bgrl.nn.model import ModelConfig, build_for_game

ENC = GOOFSPIEL.encoder
MCFG = ModelConfig(dim=16, blocks=1, heads=2)


def model_forward(pv):
    """A run_sync forward backed by a PolicyValue (mu = the model's pi)."""
    def fwd(model_id, reqs):
        items = [r.enc for r in reqs]
        legal = [r.legal for r in reqs]
        batch, sizes = collate(ENC.schema, items, legal=legal, actions=ENC.actions)
        with torch.no_grad():
            out = pv(batch)
        replies = []
        for i, r in enumerate(reqs):
            vals = {s: float(out["value"][s][i]) for s in out["value"]}
            if r.want == "value":
                replies.append(InferReply(priors=None, values=vals))
                continue
            pr = slice_back(ENC.actions, {h: out["probs"][h].numpy() for h in out["probs"]},
                            sizes, i)
            replies.append(InferReply(priors=pr, values=vals))
        return replies
    return fwd


def make_learner(seed=0):
    torch.manual_seed(seed)
    return Learner(lambda: build_for_game(GOOFSPIEL, MCFG), ENC.schema, ENC.actions,
                   GOOFSPIEL.streams, LearnerOptions(lr=1e-3))


class Cfg:
    """Learner + epoch + sampling fields on one object."""
    def __init__(self, **kw):
        base = dict(steps_per_epoch=4, batch_size=4, cap=8, value_rows_per_seat_game=2,
                    probe_rows=8, lr=1e-3)
        base.update(kw)
        self.__dict__.update(base)


def records(learner, n=6, generator="snap0", trunc=1):
    seats = SeatAssignment.mirror(NNAgent(GOOFSPIEL, "m"), 2)
    gens = [play_game(GOOFSPIEL, {"num_players": 2, "n_cards": 5}, "default",
                      GameSeeds.for_game("ep", 0, i), seats,
                      PlayConfig(turn_cap=2) if i < trunc else PlayConfig(),
                      context=0, game_idx=i, generator=generator, bootstrap_model="m")
            for i in range(n)]
    return {(0, i): r for i, r in enumerate(run_sync(gens, model_forward(learner.model)))}


def run(L, recs, cfg=None, seed=0, **kw):
    L.cfg = cfg or Cfg()
    return run_epoch(L, recs, L.cfg, np.random.default_rng(seed), RunClocks(), **kw)


def test_completes_with_ratio_one_when_generator_is_snapshot():
    L = make_learner()
    recs = records(L)
    res = run(L, recs, snapshot_id="snap0")
    assert res.steps == 4 and res.stopped == "steps"
    assert res.counters["logged_games"] == res.counters["games_drawn"] > 0
    assert res.counters["forwarded_games"] == 0
    assert res.ratio["n"] > 0 and abs(res.ratio["p05"] - 1) < 0.2  # after 4 steps
    assert L.clocks.step == 4 and L.clocks.epoch == 1 and res.prox is None
    assert all(math.isfinite(v) for v in res.parts_median.values())
    json.dumps(res.to_dict())


def test_step0_ratio_is_one():
    L = make_learner()
    recs = records(L)
    cfg = Cfg(steps_per_epoch=1)
    res = run(L, recs, cfg, snapshot_id="snap0")       # check_ratio=True passes
    assert res.ratio["n"] > 0
    assert abs(res.ratio["p05"] - 1) < 1e-3 and abs(res.ratio["p95"] - 1) < 1e-3


def test_step0_check_catches_mislabelled_generator():
    from bgrl.core.errors import InfraError
    recs = records(make_learner(seed=1))               # labelled snap0, other weights
    L = make_learner(seed=2)
    with pytest.raises(InfraError):
        run(L, recs, Cfg(steps_per_epoch=1), snapshot_id="snap0")


def test_mismatched_generator_forwards_snapshot():
    L0 = make_learner(seed=1)
    recs = records(L0, generator="old")
    L = make_learner(seed=2)
    res = run(L, recs, snapshot_id="snap0")
    assert res.counters["forwarded_games"] == res.counters["games_drawn"] > 0
    assert res.counters["forward_rows"] > 0 and res.steps == 4
    assert all(math.isfinite(v) for v in res.parts_median.values())
    assert res.ratio["n"] > 0 and math.isfinite(res.ratio["mean"])


def test_snapshot_forward_matches_logged_for_own_records():
    L = make_learner()
    recs = records(L, n=2)
    L.sync_snapshot()
    ref = (0, 1)
    [(vals, probs, n)] = snapshot_forward_many(L, recs, [(ref, 0)])
    st = recs[ref]["steps"]
    assert n == len(st["player"])
    np.testing.assert_allclose(vals["win"], st["value:win"], atol=1e-5)
    np.testing.assert_allclose(probs, st["behavior_prob"], atol=1e-5)


def test_ladder_notes_propagate_and_truncated_admitted():
    L = make_learner()
    recs = records(L, n=3, trunc=1)
    res = run(L, recs, Cfg(cap=2, steps_per_epoch=50, batch_size=4), snapshot_id="snap0")
    assert res.plan["rung"] >= 1 and res.plan["notes"]
    assert res.plan["notes"][0].startswith("rung 1") and res.plan["admit_truncated"]
    assert res.stopped == "pool_dry" and 0 < res.steps < 50


def test_deterministic_for_fixed_rng():
    out = []
    for _ in range(2):
        L = make_learner()
        recs = records(L)
        res = run(L, recs, snapshot_id="snap0", seed=7)
        out.append((res.parts_median, {k: v.clone() for k, v in L.net.state_dict().items()}))
    assert out[0][0] == out[1][0]
    for k in out[0][1]:
        assert torch.equal(out[0][1][k], out[1][1][k])


def test_rms_to_mc_and_aux_and_config_checks():
    L = make_learner()
    recs = records(L)
    aux = [AX.steps_to_end()]
    res = run(L, recs, Cfg(adv_epoch_mode="rms_to_mc", targets="gae"), snapshot_id="snap0",
              aux_targets=aux)
    assert res.steps == 4 and set(res.adv_scales) == {s.name for s in GOOFSPIEL.streams}
    assert all(math.isfinite(v) and v > 0 for v in res.adv_scales.values())
    assert "win" in res.held_out and 0 <= res.held_out["win"]["brier"] <= 1
    with pytest.raises(ConfigError):
        run(L, recs, Cfg(targets_from="bogus"))
    with pytest.raises(ConfigError):
        run(L, recs, Cfg(adv_epoch_mode="bogus"))


def test_epoch_options_defaults():
    o = EpochOptions()
    assert o.targets_from == "logged" and o.need_rows is None and o.probe_rows == 1024


@pytest.mark.parametrize("chunk", [1, 7, 4096])
def test_batched_refresh_matches_per_game(chunk):
    """snapshot_forward_many (rows of many games per forward) gives the same
    V and pi(a) as forwarding each game on its own, for any chunk size."""
    L = make_learner(seed=1)
    recs = records(make_learner(seed=2), n=4, generator="old")
    L.sync_snapshot()
    jobs = [((0, 0), 0), ((0, 1), 2), ((0, 2), 0), ((0, 3), 1)]
    many = snapshot_forward_many(L, recs, jobs, chunk=chunk)
    for (ref, lo), (v2, p2, n2) in zip(jobs, many):
        [(v1, p1, n1)] = snapshot_forward_many(L, recs, [(ref, lo)])
        assert n1 == n2
        np.testing.assert_allclose(p2, p1, atol=1e-5)
        for s in v1:
            np.testing.assert_allclose(v2[s], v1[s], atol=1e-5)
    assert snapshot_forward_many(L, recs, []) == []


def test_plan_block_and_zero_weight_streams():
    """The plan block has games, eligible rows and the discarded share;
    cap_unit defaults to 'game' with the same numbers; idle streams are named."""
    out = {}
    for unit in (None, "game", "seat"):
        L = make_learner()
        cfg = Cfg(cap=3, **({} if unit is None else {"cap_unit": unit}))
        out[unit] = run(L, records(L, trunc=0), cfg, snapshot_id="snap0").to_dict()
    for d in out.values():
        d.pop("timing")
    assert out[None] == out["game"]
    g, s = out["game"]["plan"], out["seat"]["plan"]
    assert g["cap_unit"] == "game" and s["cap_unit"] == "seat"
    assert g["games_drawn"] == s["games_drawn"] == 6 and g["eligible_rows"] == s["eligible_rows"]
    assert s["rows"] == 2 * g["rows"] and 0 <= s["discarded_frac"] < g["discarded_frac"]
    assert np.isclose(g["discarded_frac"], 1 - g["rows"] / g["eligible_rows"])
    names = [x.name for x in GOOFSPIEL.streams]
    assert out["game"]["metrics"]["zero_weight_streams"] == names[1:]


def test_balance_off_trains_as_stored():
    """Median loss parts and probe KL recorded before balanced sampling was
    added; off adds no batch key and no metric."""
    out = []
    for kw in ({}, {"balance": {"mode": "off"}}):
        L = make_learner()
        d = run(L, records(L, n=10), Cfg(**kw)).to_dict()
        d.pop("timing")
        assert "balance" not in d["metrics"] and "balance" not in d["plan"]
        for k, v in (("L_pol", -0.0625), ("kl:magnet", 0.004527), ("L_v:win", 0.276664),
                     ("L_v:margin", 0.011005), ("loss", 0.168723)):
            assert d["parts_median"][k] == pytest.approx(v, abs=2e-5), k
        assert d["metrics"]["probe_kl_end"] == pytest.approx(0.0107529, abs=2e-5)
        out.append(d)
    assert out[0] == out[1]


def test_balance_metrics_report_and_dashboard_keys():
    from bgrl.dash import helptext
    from bgrl.dash import keys as K
    from bgrl.runtime.report import balance_lines
    bal = {"mode": "inverse", "min_rows": 0, "by_seat": True}
    L = make_learner()
    recs = records(L, n=10, trunc=0)
    d = run(L, recs, Cfg(balance=bal, cap=10), game=GOOFSPIEL).to_dict()
    json.dumps(d)
    m = d["metrics"]["balance"]
    head, phase = ENC.actions.heads[0].name, GOOFSPIEL.phases[0]
    assert d["plan"]["balance"] == "inverse" and f"{phase}/{head}/seat 1" in m
    assert sum(s["natural_rows"] for s in m.values()) == d["plan"]["eligible_rows"]
    assert sum(s["drawn_rows"] for s in m.values()) == d["plan"]["rows"]
    assert sum(s["trained_rows"] for s in m.values()) == 4 * 4        # steps * batch
    assert sum(s["trained_share"] for s in m.values()) == pytest.approx(1)
    assert all(s["repeat"] is None or s["repeat"] >= 1 for s in m.values())
    trip = [t for t in K.normalise({"kind": "epoch", "cycle": 1, "step": 4, **d})
            if t[0].startswith("metrics.balance")]
    assert {k for k, _, _ in trip} == {f"metrics.balance.{k}" for s in m.values() for k in s}
    for key, dims, _ in trip:
        assert key in helptext.METRICS and [x for x, _ in dims] == ["stratum"]
    assert "stratum" in K.SPLIT_DIMS
    lines = balance_lines({"epochs": [d]})
    assert lines[0].startswith("balanced draw (inverse)") and len(lines) == 2 + len(m)
    # another table of the same records without balance prints nothing
    assert balance_lines({"epochs": [run(make_learner(), recs).to_dict()]}) == []


def test_probe_rows_of_a_balanced_draw_have_the_natural_mix():
    """Step 0 was drawn 8 times with weight 1/8, steps 1..15 once each."""
    from bgrl.learn.rows import Row
    from bgrl.nn.epoch import _probe_rows
    rows = [Row(game=(0, 0), step=0, balance_w=1 / 8)] * 8
    rows += [Row(game=(0, 0), step=t, balance_w=1.0) for t in range(1, 16)]
    g = np.random.default_rng(0)
    hits = 0
    for _ in range(2000):
        got = [r.step for r in _probe_rows(rows, 4, g)]
        assert len(set(got)) == 4
        hits += 0 in got
    assert hits / 2000 == pytest.approx(4 / 16, abs=0.04)

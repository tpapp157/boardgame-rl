"""GameHooks.shaping_potential end to end: self-play logs Phi per
logged step and at a truncation, records validate, targets read it."""

import dataclasses

import numpy as np
import pytest

from bgrl.core.agents import NNAgent, SeatAssignment
from bgrl.core.config import PlayConfig, RunClocks, Schedule
from bgrl.core.errors import ConfigError
from bgrl.core.game import GameHooks
from bgrl.core.play import play_game, run_sync, uniform_forward_for
from bgrl.core.records import from_wire, to_wire
from bgrl.core.rng import GameSeeds
from bgrl.learn.targets import TargetConfig, build_targets, record_shaping
from bgrl.nn.epoch import target_config
from tests.fixtures.coopgame import DUO


def phi(state):
    n = state.num_players
    return {"score": np.full(n, float(state.total))}


GM = dataclasses.replace(DUO, hooks=GameHooks(shaping_potential=phi))


def play(gm=GM, cfg=None, i=0):
    seats = SeatAssignment.mirror(NNAgent(gm, "m"), 2)
    gen = play_game(gm, {"num_players": 2}, "default", GameSeeds.for_game("s", 0, i), seats,
                    cfg or PlayConfig(), context=0, game_idx=i, bootstrap_model="m")
    return run_sync([gen], uniform_forward_for(gm))[0]


def test_phi_is_logged_and_survives_the_wire():
    rec = play()
    assert rec["meta"]["finished"] and "phi_end" not in rec
    col = rec["steps"]["phi:score"]
    assert col.dtype == np.float32 and col.shape == rec["steps"]["player"].shape
    assert col[0] == 0.0 and (np.diff(col) >= 0).all()          # totals only grow
    assert "phi:win" not in rec["steps"]
    back = from_wire(to_wire(rec))
    np.testing.assert_array_equal(back["steps"]["phi:score"], col)


def test_truncated_game_logs_phi_end():
    rec = play(cfg=PlayConfig(max_decisions=2))
    assert rec["meta"]["truncated"]
    assert rec["phi_end"]["score"].shape == (2,)
    to_wire(rec)                                                    # validates
    sh = record_shaping(rec, GM.streams)
    assert set(sh) == {"score"}
    np.testing.assert_allclose(sh["score"]["phi"], rec["steps"]["phi:score"] / 8.0)
    np.testing.assert_allclose(sh["score"]["phi_end"], rec["phi_end"]["score"] / 8.0)


def test_record_targets_shape_only_the_advantage():
    rec = play()
    sh = record_shaping(rec, GM.streams)
    base = build_targets(rec, GM.streams, TargetConfig(targets="gae"))
    out = build_targets(rec, GM.streams, TargetConfig(targets="gae", k_shape=1.0), shaping=sh)
    for s in ("win", "score"):
        np.testing.assert_allclose(out[s].v_hat, base[s].v_hat)
    np.testing.assert_allclose(out["win"].adv, base["win"].adv)
    np.testing.assert_allclose(out["score"].adv, base["score"].adv - sh["score"]["phi"],
                               atol=1e-6)


def test_bad_potential_abandons_the_game():
    bad = dataclasses.replace(DUO, hooks=GameHooks(shaping_potential=lambda s: {"score": [1.0]}))
    rec = play(bad)
    assert rec["meta"]["abandoned"]
    assert "shaping_potential" in rec["meta"]["error"]["message"]
    unknown = dataclasses.replace(DUO, hooks=GameHooks(
        shaping_potential=lambda s: {"nope": [0.0, 0.0]}))
    assert play(unknown)["meta"]["abandoned"]


def test_k_shape_schedule_is_resolved_at_the_clocks():
    class Cfg:
        k_shape = Schedule(clock="step", at=(0, 100), value=(1.0, 0.0))

    with pytest.raises(ConfigError, match="clocks"):
        target_config(Cfg)
    assert abs(target_config(Cfg, RunClocks(step=50)).k_shape - 0.5) < 1e-9


def test_k_shape_per_stream_resolves_each_schedule():
    class Cfg:
        k_shape = {"score": Schedule(clock="step", at=(0, 100), value=(1.0, 0.0)), "win": 0.25}

    with pytest.raises(ConfigError, match="clocks"):
        target_config(Cfg)
    assert target_config(Cfg, RunClocks(step=50)).k_shape == {"score": 0.5, "win": 0.25}
    rec = play()
    sh = record_shaping(rec, GM.streams)
    got = build_targets(rec, GM.streams, target_config(Cfg, RunClocks(step=50)), shaping=sh)
    want = build_targets(rec, GM.streams, TargetConfig(k_shape=0.5), shaping=sh)
    np.testing.assert_array_equal(got["score"].adv, want["score"].adv)

    class Scalar:
        k_shape = 0.5
    assert target_config(Scalar).k_shape == 0.5               # a scalar stays a scalar

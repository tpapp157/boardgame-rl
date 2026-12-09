"""Per-stream targets, bootstrap, shaping, epoch advantage modes."""

import numpy as np
import pytest

from bgrl.core.agents import NNAgent, SeatAssignment
from bgrl.core.config import PlayConfig
from bgrl.core.errors import ConfigError, EngineError
from bgrl.core.game import StreamSpec
from bgrl.core.play import play_game, run_sync, uniform_forward_for
from bgrl.core.rng import GameSeeds
from bgrl.games.goofspiel import GOOFSPIEL
from bgrl.learn.targets import (TargetConfig, build_targets, combine_streams,
                                normalise_advantages, zero_weight_streams)

WIN = StreamSpec("win", "prob")
WIN_HALF = StreamSpec("win", "prob", lam=0.5)
MARGIN = StreamSpec("margin", "real", scale=10.0)
PLAYERS = [0, 1, 0, 0, 1]
S0, S1 = [0, 2, 3], [1, 4]


def rec(finished=True, mu=None, temp=None):
    T = len(PLAYERS)
    steps = {
        "player": np.array(PLAYERS, np.int8),
        "behavior_prob": np.full(T, 0.5, np.float32) if mu is None else np.asarray(mu, np.float32),
        "temperature": np.ones(T, np.float32) if temp is None else np.asarray(temp, np.float32),
        "sampled": np.ones(T, bool),
        "value:win": np.array([0.2, 0.4, 0.5, 0.7, 0.6], np.float32),
        "value:margin": np.zeros(T, np.float32),
    }
    r = {"meta": {"spec": {"x": 1}, "seed": 7, "finished": finished, "abandoned": False},
         "steps": steps,
         "returns": {"win": np.array([1.0, 0.0], np.float32),
                     "margin": np.array([4.0, -4.0], np.float32)}}
    if not finished:
        r["bootstrap"] = {"win": np.array([0.9, 0.1], np.float32),
                          "margin": np.array([2.0, -2.0], np.float32)}
    return r


def close(a, b):
    np.testing.assert_allclose(np.asarray(a, np.float64), b, atol=1e-6)


def test_mc_hand_values():
    t = build_targets(rec(), (WIN,), TargetConfig(targets="mc"))["win"]
    close(t.adv[S0], [0.8, 0.5, 0.3])
    close(t.adv[S1], [-0.4, -0.6])
    close(t.v_hat[S0], [1, 1, 1])
    close(t.v_hat[S1], [0, 0])
    assert t.kind == "mc"


def test_gae_hand_values():
    t = build_targets(rec(), (WIN_HALF,), TargetConfig(targets="gae"))["win"]
    close(t.adv[S0], [0.475, 0.35, 0.3])
    close(t.adv[S1], [-0.1, -0.6])
    close(t.v_hat[S0], [1, 1, 1])  # value target stays the outcome at every lambda


def test_vtrace_hand_values_on_and_off_policy():
    t = build_targets(rec(), (WIN,), TargetConfig())["win"]
    close(t.v_hat[S0], [1, 1, 1])
    close(t.adv[S0], [0.8, 0.5, 0.3])
    # ratios (0.5, 2.0, 1.0) on seat 0, rho_bar = c_bar = 1
    tp = np.array([0.25, 0.5, 1.0, 0.5, 0.5])
    t = build_targets(rec(), (WIN,), TargetConfig(), target_probs=tp)["win"]
    close(t.ratios[S0], [0.5, 2.0, 1.0])
    close(t.v_hat[S0], [0.6, 1.0, 1.0])
    close(t.adv[S0], [0.4, 0.5, 0.3])


def test_truncated_uses_bootstrap_and_real_divides_by_scale():
    out = build_targets(rec(finished=False), (WIN, MARGIN), TargetConfig())
    close(out["win"].v_hat[S0], [0.9] * 3)
    close(out["win"].adv[S0][-1], 0.9 - 0.7)
    close(out["win"].v_hat[S1], [0.1] * 2)
    close(out["margin"].v_hat[S0], [0.2] * 3)    # 2.0 game units / scale 10
    out = build_targets(rec(), (MARGIN,), TargetConfig(targets="mc"))
    close(out["margin"].adv[S0], [0.4] * 3)
    close(out["margin"].adv[S1], [-0.4] * 2)


def test_rows_without_mu_fall_back_to_mc():
    mu = [0.5, np.nan, 0.5, 0.5, np.nan]
    t = build_targets(rec(mu=mu), (WIN_HALF,), TargetConfig(targets="gae"))["win"]
    assert t.kinds == {0: "gae", 1: "mc"} and t.kind == "mc"
    close(t.adv[S1], [-0.4, -0.6])
    close(t.adv[S0], [0.475, 0.35, 0.3])


def test_tempered_rows_need_target_probs_or_are_excluded():
    temp = [1, 1, 0.5, 1, 1]
    with pytest.raises(ConfigError):
        build_targets(rec(temp=temp), (WIN,), TargetConfig())
    t = build_targets(rec(temp=temp), (WIN,), TargetConfig(tempered="exclude"))["win"]
    assert t.mask.tolist() == [True, True, False, True, True]
    t = build_targets(rec(temp=temp), (WIN,), TargetConfig(), target_probs=np.full(5, 0.5))
    assert t["win"].mask.all()


def test_lo_leaves_early_steps_zero():
    full = build_targets(rec(), (WIN_HALF,), TargetConfig(targets="gae"))["win"]
    part = build_targets(rec(), (WIN_HALF,), TargetConfig(targets="gae"), lo=2)["win"]
    close(part.adv[:2], [0, 0])
    close(part.adv[2:], full.adv[2:])
    assert part.mask.tolist() == [False, False, True, True, True]


def test_shaping_telescopes_and_broken_phi_raises():
    phi = np.array([0.3, -0.2, 0.1, 0.4, 0.5])
    cfg = TargetConfig(targets="gae", k_shape=2.0)
    base = build_targets(rec(), (WIN,), TargetConfig(targets="mc"))["win"]
    sh = build_targets(rec(), (WIN,), cfg, shaping=phi)["win"]
    close(sh.adv, base.adv - 2.0 * phi)   # lam = 1: shaping only adds a state baseline
    lam_half = build_targets(rec(), (WIN_HALF,), cfg, shaping=phi)["win"]
    plain = build_targets(rec(), (WIN_HALF,), TargetConfig(targets="gae"))["win"]
    assert not np.allclose(lam_half.adv, plain.adv)
    close(lam_half.v_hat, plain.v_hat)            # value targets are never shaped
    # a terminal's Phi is 0: phi_end only matters for a truncated game
    fin = build_targets(rec(), (WIN,), cfg, shaping={"phi": phi, "phi_end": [0.3, 0.0]})
    close(fin["win"].adv, sh.adv)
    tr0 = build_targets(rec(False), (WIN,), cfg, shaping=phi)["win"]
    tr1 = build_targets(rec(False), (WIN,), cfg, shaping={"phi": phi, "phi_end": [0.3, 0.0]})
    close(tr1["win"].adv[S0] - tr0.adv[S0], [0.6] * 3)    # k * phi_end at lambda = 1
    close(tr1["win"].v_hat, tr0.v_hat)
    with pytest.raises(EngineError):
        build_targets(rec(), (WIN,), cfg, shaping=np.array([0.3, np.nan, 0, 0, 0]))


def test_shaping_per_stream_and_vtrace():
    phi = np.array([0.3, -0.2, 0.1, 0.4, 0.5])
    cfg = TargetConfig(targets="vtrace", k_shape=1.0)
    plain = build_targets(rec(), (WIN, MARGIN), TargetConfig())
    out = build_targets(rec(), (WIN, MARGIN), cfg, shaping={"margin": {"phi": phi}})
    close(out["win"].adv, plain["win"].adv)                       # unshaped stream
    close(out["margin"].v_hat, plain["margin"].v_hat)
    close(out["margin"].adv, plain["margin"].adv - phi)           # lam = 1 baseline shift
    off = build_targets(rec(), (WIN, MARGIN), TargetConfig(k_shape=0.0),
                        shaping={"margin": {"phi": phi}})
    close(off["margin"].adv, plain["margin"].adv)                 # k = 0: off
    with pytest.raises(Exception, match="unknown streams"):
        build_targets(rec(), (WIN,), cfg, shaping={"nope": phi})


def test_k_shape_per_stream():
    phi = np.array([0.3, -0.2, 0.1, 0.4, 0.5])
    for kind in ("gae", "vtrace"):
        one = build_targets(rec(), (WIN, MARGIN), TargetConfig(targets=kind, k_shape=0.7),
                            shaping=phi)
        plain = build_targets(rec(), (WIN, MARGIN), TargetConfig(targets=kind))
        both = build_targets(rec(), (WIN, MARGIN), TargetConfig(
            targets=kind, k_shape={"win": 0.7, "margin": 0.7}), shaping=phi)
        some = build_targets(rec(), (WIN, MARGIN), TargetConfig(
            targets=kind, k_shape={"margin": 0.7}), shaping=phi)
        for s in ("win", "margin"):                     # the same k everywhere == a scalar
            np.testing.assert_array_equal(both[s].adv, one[s].adv)
        np.testing.assert_array_equal(some["margin"].adv, one["margin"].adv)
        np.testing.assert_array_equal(some["win"].adv, plain["win"].adv)     # unlisted: 0
        assert not np.allclose(one["win"].adv, plain["win"].adv)
    assert not TargetConfig(k_shape={}).shaped and not TargetConfig(k_shape={"win": 0.0}).shaped
    with pytest.raises(ConfigError, match="unknown streams.*nope"):
        build_targets(rec(), (WIN,), TargetConfig(k_shape={"nope": 1.0}))


def test_zero_weight_streams():
    assert zero_weight_streams((WIN, MARGIN)) == ["margin"]          # None: first stream only
    assert zero_weight_streams((WIN, MARGIN), {"win": 1.0, "margin": 0.0}) == ["margin"]
    assert zero_weight_streams((WIN, MARGIN), {"margin": 1.0}) == ["win"]
    assert zero_weight_streams((WIN, MARGIN), {"win": 1.0, "margin": 0.5}) == []
    assert zero_weight_streams((WIN,)) == []


def test_privileged_baseline_gate():
    priv = {"priv:win": np.full(5, 0.25)}
    with pytest.raises(ConfigError):
        build_targets(rec(), (WIN_HALF,), TargetConfig(targets="gae", privileged_baseline=True),
                      values=priv)
    t = build_targets(rec(), (WIN,), TargetConfig(targets="gae", privileged_baseline=True),
                      values=priv)["win"]
    close(t.adv[S0], [0.75] * 3)
    close(t.adv[S1], [-0.25] * 2)


def test_rms_to_mc_arithmetic():
    gae_adv = np.array([0.1, 0.2, -0.3, 5.0])
    mc_adv = np.array([1.0, -1.0, 2.0, 5.0])
    mask = np.array([True, True, True, False])  # last row: game without values (mc)
    out, scales = normalise_advantages({"win": gae_adv}, mask, "rms_to_mc", {"win": mc_adv})
    am, ag = mc_adv[:3], gae_adv[:3]
    want = float(np.sqrt(np.mean(am ** 2)) / max(np.sqrt(np.mean(ag ** 2)), 1e-8))
    assert scales["win"] == pytest.approx(want)
    close(out["win"][:3], ag * want)
    close(out["win"][3], 5.0)
    same, sc = normalise_advantages({"win": gae_adv}, mask, "none")
    close(same["win"], gae_adv)
    assert sc == {"win": 1.0}
    with pytest.raises(ConfigError):
        normalise_advantages({"win": gae_adv}, mask, "bogus")


def test_combine_streams_weights():
    a = {"win": np.array([1.0, -1.0]), "score": np.array([0.5, 2.0])}
    W = 0.3
    close(combine_streams(a, {"win": 1 - W, "score": W}), [0.7 + 0.15, -0.7 + 0.6])
    close(combine_streams(a), [1.0, -1.0])
    with pytest.raises(ConfigError):
        combine_streams(a, {"nope": 1.0})


# --- real Goofspiel records -------------------------------------------------
def goof(i, cfg=None):
    seats = SeatAssignment.mirror(NNAgent(GOOFSPIEL, "m"), 2)
    return play_game(GOOFSPIEL, {"num_players": 2, "n_cards": 6}, "default",
                     GameSeeds.for_game("lt", 0, i), seats, cfg or PlayConfig(),
                     context=0, game_idx=i, bootstrap_model="m")


def test_goofspiel_finished_and_truncated():
    fwd = uniform_forward_for(GOOFSPIEL)
    done, trunc = run_sync([goof(0), goof(1, PlayConfig(turn_cap=2))], fwd)
    assert done["meta"]["finished"] and trunc["meta"]["truncated"]
    streams = GOOFSPIEL.streams
    for r, block in ((done, "returns"), (trunc, "bootstrap")):
        out = build_targets(r, streams, TargetConfig())
        pl = r["steps"]["player"]
        for st in streams:
            want = np.asarray(r[block][st.name], np.float64)[pl] / st.scale
            close(out[st.name].v_hat, want)   # on-policy v-trace = outcome / bootstrap
            vals = r["steps"][f"value:{st.name}"]
            mcv = build_targets(r, streams, TargetConfig(targets="mc"))[st.name]
            close(mcv.adv, want - vals)

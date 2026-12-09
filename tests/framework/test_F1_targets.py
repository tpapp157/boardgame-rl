"""F1: V-trace / GAE closed forms; current-ratio
V-trace reduces to the on-policy form at ratio 1."""

import numpy as np

from bgrl.learn.vtrace import gae, vtrace

rng = np.random.default_rng(0)


def test_F1a_on_policy_terminal_reward_closed_form():
    for n in (1, 5, 40):
        values = rng.random(n)
        z = float(rng.integers(0, 2))
        rewards = np.zeros(n)
        rewards[-1] = z
        v_hat, adv = vtrace(rewards, values, np.ones(n), 0.0)
        assert np.allclose(v_hat, z)
        assert np.allclose(adv, z - values, atol=1e-6)


def test_F1d_vtrace_at_ratio_one_equals_gae_lambda_one():
    for n in (2, 17):
        values = rng.random(n)
        rewards = np.zeros(n)
        rewards[-1] = 1.0
        _, adv = vtrace(rewards, values, np.ones(n), 0.0)
        assert np.allclose(adv, gae(rewards, values, 0.0), atol=1e-6)

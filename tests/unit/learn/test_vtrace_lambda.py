"""V-trace trace lambda (IMPALA c_t = lam * min(c_bar, r_t)) and the
TargetConfig.lam override."""

import numpy as np
import pytest

from bgrl.core.errors import ConfigError
from bgrl.learn.targets import TargetConfig
from bgrl.learn.vtrace import gae, vtrace


def _traj(n=7, seed=0):
    g = np.random.default_rng(seed)
    v = g.uniform(0.2, 0.8, n)
    rew = np.zeros(n)
    rew[-1] = 1.0
    r = g.uniform(0.5, 1.5, n)
    return rew, v, r


def _reference(rew, v, r, boot, lam, rho_bar=1.0, c_bar=1.0, gamma=1.0):
    """Direct sum: v_hat_s = V_s + sum_t gamma^(t-s) (prod_{i<t} c_i) delta_t."""
    n = len(v)
    rho, c = np.minimum(rho_bar, r), lam * np.minimum(c_bar, r)
    vn = np.append(v[1:], boot)
    delta = rho * (rew + gamma * vn - v)
    vh = np.empty(n)
    for s in range(n):
        acc, w = 0.0, 1.0
        for t in range(s, n):
            acc += w * delta[t]
            w *= gamma * c[t]
        vh[s] = v[s] + acc
    return vh


def test_lam_defaults_to_one():
    rew, v, r = _traj()
    a = vtrace(rew, v, r, 0.0)
    b = vtrace(rew, v, r, 0.0, lam=1.0)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.95, 1.0])
def test_matches_direct_sum(lam):
    rew, v, r = _traj(seed=3)
    vh, _ = vtrace(rew, v, r, 0.0, lam=lam)
    np.testing.assert_allclose(vh, _reference(rew, v, r, 0.0, lam), rtol=1e-5, atol=1e-6)


def test_lam_zero_is_one_step_td():
    rew, v, _ = _traj(seed=4)
    ones = np.ones_like(v)
    vh, _ = vtrace(rew, v, ones, 0.0, lam=0.0)
    np.testing.assert_allclose(vh, rew + np.append(v[1:], 0.0), rtol=1e-6)


def test_on_policy_value_targets_equal_lambda_returns():
    """ratios 1: v_hat - V == GAE(lam) advantage (terminal-only reward)."""
    rew, v, _ = _traj(seed=5)
    ones = np.ones_like(v)
    for lam in (0.0, 0.7, 0.95):
        vh, _ = vtrace(rew, v, ones, 0.0, lam=lam)
        np.testing.assert_allclose(vh - v, gae(rew, v, 0.0, lam=lam), rtol=1e-5, atol=1e-6)


def test_bad_lam_refused():
    rew, v, r = _traj()
    with pytest.raises(ValueError):
        vtrace(rew, v, r, 0.0, lam=1.5)
    with pytest.raises(ConfigError, match="lam"):
        TargetConfig(lam={"win": -0.1})
    assert TargetConfig(lam={"win": 0.9}).lam == {"win": 0.9}

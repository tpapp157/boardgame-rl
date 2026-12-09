import numpy as np
import pytest

from bgrl.learn.vtrace import gae, mc, per_seat, vtrace

V = np.array([0.2, 0.5, 0.7, 0.4])


def gae_end(values, result, lam, **kw):
    """GAE of a finished game whose only reward is the result."""
    return gae(np.append(np.zeros(len(values) - 1), result), values, 0.0, lam=lam, **kw)


def test_gae_lambda_one_is_mc():
    assert np.allclose(gae_end(V, 1.0, 1.0), mc(V, 1.0))


def test_gae_lambda_zero_is_one_step_td():
    assert np.allclose(gae_end(V, 1.0, 0.0), np.append(V[1:], 1.0) - V)


def test_hand_computed_three_steps():
    v_hat, adv = vtrace([0, 0, 1], [0.2, 0.5, 0.7], [0.5, 2.0, 1.0], 0.0)
    assert np.allclose(v_hat, [0.6, 1.0, 1.0])
    assert np.allclose(adv, [0.4, 0.5, 0.3])


def test_truncation_bootstrap_enters_once():
    v_hat, adv = vtrace(np.zeros(4), V, np.ones(4), bootstrap=0.3)
    assert np.allclose(v_hat, 0.3)
    assert np.isclose(adv[-1], 0.3 - V[-1])
    assert np.allclose(gae(np.zeros(4), V, 0.3), 0.3 - V)


def test_gae_ratio_truncation():
    adv = gae_end(V, 1.0, 1.0, ratios=[1.0, 0.0, 1.0, 1.0])
    td = np.append(V[1:], 1.0) - V
    assert np.isclose(adv[1], td[1])             # c_1 = 0 cuts the trace here
    assert np.isclose(adv[0], td[0] + td[1])
    assert np.allclose(adv[2:], mc(V, 1.0)[2:])


def test_per_seat_interleaved_equals_separate_calls():
    players = np.array([0, 0, 1, 0, 1, 1])
    values = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    term = {0: 1.0, 1: 0.0}
    got = per_seat(players, lambda values, terminal: gae_end(values, terminal, 0.9),
                   values=values, terminal=term)
    for seat in (0, 1):
        ix = players == seat
        assert np.allclose(got[ix], gae_end(values[ix], term[seat], 0.9))
    both = per_seat(players, lambda values, terminal: (mc(values, terminal),
                                                       gae_end(values, terminal, 0.0)),
                    values=values, terminal=term)
    assert isinstance(both, tuple) and both[0].shape == (6,)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        vtrace([0, 1], V, [1, 1], 0.0)
    with pytest.raises(ValueError):
        gae([0, 1], V, 0.0)


def test_gamma_and_lambda_per_step():
    rew, ones = np.array([0, 0, 0, 1.0]), np.ones(4)
    for fn in (lambda **k: vtrace(rew, V, ones, 0.2, **k)[0], lambda **k: gae(rew, V, 0.2, **k)):
        assert np.array_equal(fn(gamma=.9, lam=.8), fn(gamma=np.full(4, .9), lam=np.full(4, .8)))
        assert not np.allclose(fn(gamma=.9, lam=.8), fn(gamma=[.9, 1, .9, .9], lam=.8))
        with pytest.raises(ValueError):
            fn(lam=[1, 1, 1, 1.5])

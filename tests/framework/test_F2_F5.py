"""F2 (learner side) and F5: snapshot sync and name-keyed learner state.

F2: right after sync_snapshot the snapshot equals the learner and KL == 0; on
rows produced by the snapshot at T = 1, pi/mu == 1 at step 0.
F5: EMA, snapshot copy and optimizer state are keyed by parameter NAME, so
they survive a model whose submodules are registered in a different order.
"""

import itertools

import pytest
import torch

from bgrl.core.errors import InfraError
from bgrl.nn.learner import Learner, LearnerOptions
from bgrl.nn.refs import ema_decay
from fixtures.tinynet import ACTIONS, SCHEMA, STREAMS, build_tiny, make_batch


def make_learner(orders=(False,), lr=1e-2):
    """Builder calls cycle through `orders` (reverse flags): the learner, the
    snapshot and each reference may then differ in registration order."""
    torch.manual_seed(0)
    it = itertools.cycle(orders)
    return Learner(lambda: build_tiny(SCHEMA, ACTIONS, STREAMS, {"reverse": next(it)}),
                   SCHEMA, ACTIONS, STREAMS, LearnerOptions(lr=lr))


def named(m):
    return {k: v.detach().clone() for k, v in m.named_parameters()}


# ---------------------------------------------------------------------------
def test_F2_sync_kl_zero_and_ratio_one():
    L = make_learner()
    for s in range(3):                                   # move away from init
        L.train_step(make_batch(L.model, seed=s))
    probe = make_batch(L.model, n=16, seed=50)
    assert L.sync_snapshot(probe) == 0.0
    for k, v in named(L.snapshot).items():
        assert torch.equal(v, named(L.model)[k])
    batch = make_batch(L.model, n=24, seed=51, mu_from=L.snapshot, policy_frac=1.0)
    res = L.train_step(batch, check_ratio=True)          # step 0 of the epoch
    assert res.ratio["n"] > 0
    assert res.ratio["min"] == pytest.approx(1.0, abs=1e-6)
    assert res.ratio["max"] == pytest.approx(1.0, abs=1e-6)


def test_F2_ratio_check_fires_on_foreign_generator():
    L = make_learner()
    other = make_learner()
    torch.manual_seed(123)
    with torch.no_grad():
        for p in other.model.parameters():
            p.add_(torch.randn_like(p))
    L.sync_snapshot()
    batch = make_batch(L.model, n=24, seed=52, mu_from=other.model, policy_frac=1.0)
    with pytest.raises(InfraError, match="step-0 ratio check"):
        L.train_step(batch, check_ratio=True)
    # tempered rows are exempt from the check
    batch["temperature"][:] = 0.5
    L.train_step(batch, check_ratio=True)


# ---------------------------------------------------------------------------
def test_F5_registration_orders_differ():
    L = make_learner(orders=(False, True, True))
    a = [k for k, _ in L.net.named_parameters()]
    b = [k[len("model."):] for k, _ in L.refs["magnet"].model.named_parameters()]
    assert sorted(a) == sorted(b) and a != b


def test_F5_ema_and_snapshot_by_name():
    L = make_learner(orders=(False, True, True))               # snapshot / ref reversed
    for k, v in named(L.refs["magnet"].model).items():
        assert torch.equal(v, named(L.model)[k])
    d = ema_decay(2000)
    for s in range(3):
        ref_old = named(L.refs["magnet"].model)
        L.train_step(make_batch(L.model, seed=10 + s))
        new = named(L.model)
        for k, v in named(L.refs["magnet"].model).items():
            assert torch.allclose(v, d * ref_old[k] + (1 - d) * new[k], atol=1e-7), k
    L.sync_snapshot(make_batch(L.model, seed=20))
    for k, v in named(L.snapshot).items():
        assert torch.equal(v, named(L.model)[k])


def test_F5_optimizer_state_survives_reordered_model():
    A = make_learner(orders=(False,))
    for s in range(2):
        A.train_step(make_batch(A.model, seed=30 + s))
    sd = A.state_dict()
    B = make_learner(orders=(True,))                     # every copy reversed
    assert [k for k, _ in A.net.named_parameters()] != [k for k, _ in B.net.named_parameters()]
    rep = B.load_state_dict(sd)
    assert rep["optimizer"]["new"] == [] and rep["optimizer"]["dropped"] == []
    sa, sb = A.optimizer_state_by_name()["state"], B.optimizer_state_by_name()["state"]
    assert set(sa) == set(sb)
    for n in sa:
        for key in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(sa[n][key], sb[n][key]), (n, key)
    # the next step is identical by name
    batch = make_batch(A.model, seed=40)
    A.train_step(batch)
    B.train_step(batch)
    na, nb = named(A.net), named(B.net)
    for k in na:
        assert torch.allclose(na[k], nb[k], atol=1e-7, rtol=0), k
    for k, v in named(A.refs["magnet"].model).items():
        assert torch.allclose(v, named(B.refs["magnet"].model)[k], atol=1e-7, rtol=0), k

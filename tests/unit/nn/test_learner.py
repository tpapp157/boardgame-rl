"""Learner train_step, EMA reference, optimizer by name, NaN guard,
hyperparameter re-assertion."""

import math

import numpy as np
import pytest
import torch

from bgrl.core.config import RunClocks, Schedule
from bgrl.core.errors import ConfigError, InfraError
from bgrl.nn.builders import mark_baked
from bgrl.nn.learner import Learner, LearnerOptions, to_torch
from bgrl.nn.loss import compute_loss
from bgrl.nn.refs import EmaReference, ema_decay, lag_steps
from fixtures.tinynet import ACTIONS, SCHEMA, STREAMS, build_tiny, make_batch


def builder(**kw):
    torch.manual_seed(kw.pop("seed", 0))
    return build_tiny(SCHEMA, ACTIONS, STREAMS, kw)


def learner(cfg=None, **kw):
    torch.manual_seed(0)
    return Learner(lambda: build_tiny(SCHEMA, ACTIONS, STREAMS, {}), SCHEMA, ACTIONS,
                   STREAMS, cfg or LearnerOptions(lr=1e-2), **kw)


def params(m):
    return {k: v.detach().clone() for k, v in m.named_parameters()}


def test_train_step_updates_model_and_ema():
    L = learner()
    ref = L.refs["magnet"]
    assert isinstance(ref, EmaReference)
    before, ref_before = params(L.net), params(ref.model)
    for k in before:                                     # ref starts as a copy
        assert torch.equal(before[k], ref_before["model." + k])
    res = L.train_step(make_batch(L.model, seed=1), RunClocks())
    assert res.step == 1 and L.clocks.step == 1
    assert all(math.isfinite(v) for v in res.parts.values())
    assert {"loss", "L_pol", "L_ref", "kl:magnet", "L_v:win", "L_v:margin"} <= set(res.parts)
    assert res.grad_norm > 0 and res.lr == pytest.approx(1e-2)
    after = params(L.net)
    assert any(not torch.equal(before[k], after[k]) for k in before)
    # EMA by name: ref = d * ref_old + (1 - d) * learner_new
    d = ema_decay(2000)
    for k, v in params(ref.model).items():
        exp = d * ref_before[k] + (1 - d) * after[k[len("model."):]]
        assert torch.allclose(v, exp, atol=1e-7), k
    assert all(not p.requires_grad for p in ref.model.parameters())


def test_grad_norm_measured_with_clipping_off_and_on():
    L = learner()
    batch = make_batch(L.model, seed=2)
    # manual norm on an identical copy before the step
    M = learner()
    b = to_torch(batch, torch.device("cpu"))
    out = M.model(b)
    loss, _ = compute_loss(out, b, {"magnet": M.refs["magnet"].logp(b, out)}, M._loss_base)
    loss.backward()
    manual = math.sqrt(sum(float((p.grad ** 2).sum()) for p in M.params if p.grad is not None))
    res = L.train_step(batch)
    assert res.grad_norm == pytest.approx(manual, rel=1e-5)
    # clipping on: the measured norm is the PRE-clip norm, the step is smaller
    C = learner(LearnerOptions(lr=1e-2, grad_clip=1e-4))
    p0 = params(C.net)
    resc = C.train_step(batch)
    assert resc.grad_norm == pytest.approx(manual, rel=1e-5)
    d_clip = sum(float(((params(C.net)[k] - p0[k]) ** 2).sum()) for k in p0)
    d_free = sum(float(((params(L.net)[k] - p0[k]) ** 2).sum()) for k in p0)
    assert 0 < d_clip <= d_free


def test_nan_guard_no_param_change_and_dump(tmp_path):
    L = learner(crash_dir=tmp_path / "crash_logs")
    L.train_step(make_batch(L.model, seed=3))
    batch = make_batch(L.model, seed=4)
    i = int(np.flatnonzero(batch["value_w"] > 0)[0])
    batch["v_hat:margin"][i] = np.nan                     # NaN value target -> NaN loss
    before, ref_before = params(L.net), params(L.refs["magnet"].model)
    state_before = {k: {kk: vv.clone() for kk, vv in v.items()}
                    for k, v in L.optimizer.state_dict()["state"].items()}
    with pytest.raises(InfraError) as ei:
        L.train_step(batch)
    for k, v in params(L.net).items():
        assert torch.equal(v, before[k]), k
    for k, v in params(L.refs["magnet"].model).items():
        assert torch.equal(v, ref_before[k]), k
    for k, st in L.optimizer.state_dict()["state"].items():
        for kk, vv in st.items():
            assert torch.equal(vv, state_before[k][kk])
    assert L.clocks.step == 1 and L.n_skipped == 1
    dump = ei.value.context["dump"]
    assert dump and dump.endswith("nan_00000001.npz")
    with np.load(dump) as z:
        assert "batch/v_hat:margin" in z.files and "part/loss" in z.files
        assert not math.isfinite(float(z["part/loss"]))
        mp = str(z["model_path"])
    sd = torch.load(mp, weights_only=True)
    assert set(sd) == set(L.net.state_dict())
    # the learner still works afterwards
    assert L.train_step(make_batch(L.model, seed=5)).step == 2


def test_reassert_overrides_loaded_hyperparams():
    A = learner(LearnerOptions(lr=0.5, betas=(0.5, 0.6), eps=1e-3, weight_decay=0.1))
    A.train_step(make_batch(A.model, seed=6))
    sd = A.state_dict()
    assert sd["optimizer"]["param_groups"][0]["lr"] == 0.5
    B = learner(LearnerOptions(lr=1e-4))
    rep = B.load_state_dict(sd)
    g = B.optimizer.param_groups[0]
    assert g["lr"] == 1e-4 and tuple(g["betas"]) == (0.9, 0.999)
    assert g["eps"] == 1e-8 and g["weight_decay"] == 0.0
    assert rep["optimizer"]["new"] == [] and rep["optimizer"]["dropped"] == []
    assert B.clocks.step == 1
    # moments are kept (only hyperparameters come from the config)
    sa, sb = A.optimizer_state_by_name()["state"], B.optimizer_state_by_name()["state"]
    for n in sa:
        assert torch.equal(sa[n]["exp_avg"], sb[n]["exp_avg"])


def test_lr_scale_and_schedule():
    L = learner(LearnerOptions(lr=Schedule("step", (0, 10), (1e-2, 1e-3))))
    assert L.lr == pytest.approx(1e-2)
    L.train_step(make_batch(L.model, seed=7), RunClocks(step=5))
    assert L.lr == pytest.approx(5.5e-3)
    L.lr_scale(0.5)
    assert L.lr == pytest.approx(0.5 * L._lr_value())
    L.load_state_dict(L.state_dict())                    # resume: factor reset
    assert L.lr == pytest.approx(L._lr_value())


def test_ratio_summary():
    L = learner()
    L.sync_snapshot()
    for s in range(3):
        L.train_step(make_batch(L.model, seed=10 + s, mu_from=L.snapshot))
    summ = L.ratio_summary()
    assert summ["n"] > 0 and 0 < summ["p05"] <= summ["p95"]
    assert L.ratio_summary()["n"] == 0                   # reset


def test_lag_units_equivalent():
    a = lag_steps({"unit": "steps", "value": 2000}, steps_per_epoch=500, batch_size=256)
    b = lag_steps({"unit": "epochs", "value": 4}, steps_per_epoch=500, batch_size=256)
    c = lag_steps({"unit": "rows", "value": 512000}, steps_per_epoch=500, batch_size=256)
    assert a == b == c == 2000
    assert ema_decay(a) == 2000 / 2001
    with pytest.raises(ConfigError):
        lag_steps({"unit": "games", "value": 1}, steps_per_epoch=1, batch_size=1)


def test_config_refusals():
    with pytest.raises(ConfigError, match="prox"):
        learner(LearnerOptions(prox={"mode": "bogus", "coef": 0.1}))
    with pytest.raises(ConfigError, match="unknown reference kind"):
        learner(LearnerOptions(refs=({"kind": "bogus", "name": "m"},)))
    with pytest.raises(ConfigError, match="mix needs base"):
        learner(LearnerOptions(refs=({"kind": "mix", "name": "m"},)))
    baked = mark_baked(builder())
    with pytest.raises(ConfigError):
        Learner(baked, SCHEMA, ACTIONS, STREAMS)


def test_no_refs_and_alpha_schedule():
    L = learner(LearnerOptions(lr=1e-2, refs=()))
    res = L.train_step(make_batch(L.model, seed=8))
    assert res.parts["L_ref"] == 0.0
    sch = {"clock": "step", "at": [0, 10], "value": [0.0, 1.0]}
    L2 = learner(LearnerOptions(refs=({"kind": "ema", "name": "magnet", "alpha": sch},)))
    assert L2._alphas() == {"magnet": 0.0}
    L2.clocks = RunClocks(step=5)
    assert L2._alphas() == {"magnet": 0.5}

"""learner.optimizer = 'adamw': decoupled weight decay on weight matrices only."""

import pytest
import torch

from bgrl.core.errors import ConfigError
from bgrl.nn.learner import Learner, LearnerOptions
from fixtures.tinynet import ACTIONS, SCHEMA, STREAMS, build_tiny, make_batch


def learner(**kw):
    torch.manual_seed(0)
    return Learner(lambda: build_tiny(SCHEMA, ACTIONS, STREAMS, {}), SCHEMA, ACTIONS,
                   STREAMS, LearnerOptions(**kw))


def test_default_is_plain_adam_single_group():
    L = learner(lr=1e-2)
    assert type(L.optimizer) is torch.optim.Adam and len(L.optimizer.param_groups) == 1


def test_adamw_groups_decay_only_matrices():
    L = learner(lr=1e-2, optimizer="adamw", weight_decay=0.05)
    assert type(L.optimizer) is torch.optim.AdamW
    by_id = {id(p): n for n, p in zip(L.param_names, L.params)}
    for g in L.optimizer.param_groups:
        for p in g["params"]:
            if p.dim() >= 2:
                assert g["weight_decay"] == 0.05, by_id[id(p)]
            else:
                assert g["weight_decay"] == 0.0, by_id[id(p)]
    # param_names follow the groups' order (optimizer state stays name-mappable)
    flat = [p for g in L.optimizer.param_groups for p in g["params"]]
    assert [id(p) for p in flat] == [id(p) for p in L.params]


def test_adamw_decays_weights_without_gradient_signal():
    """Decoupled decay shrinks matrices even with zero gradients; biases and
    norms untouched."""
    L = learner(lr=1e-1, optimizer="adamw", weight_decay=0.5)
    before = {n: p.detach().clone() for n, p in zip(L.param_names, L.params)}
    for p in L.params:
        p.grad = torch.zeros_like(p)
    L.optimizer.step()
    for n, p in zip(L.param_names, L.params):
        if p.dim() >= 2 and before[n].abs().sum() > 0:
            assert p.detach().abs().sum() < before[n].abs().sum(), n
        if p.dim() < 2:
            assert torch.equal(p.detach(), before[n]), n


def test_adamw_state_by_name_round_trip_and_reassert():
    A = learner(lr=0.5, optimizer="adamw", weight_decay=0.2)
    A.train_step(make_batch(A.model, seed=3))
    sd = A.state_dict()
    B = learner(lr=1e-3, optimizer="adamw", weight_decay=0.05)
    rep = B.load_state_dict(sd)
    assert rep["optimizer"]["new"] == [] and rep["optimizer"]["dropped"] == []
    for g in B.optimizer.param_groups:                       # config wins, per group
        assert g["lr"] == 1e-3
        assert g["weight_decay"] == (0.05 if g["bgrl_decay"] else 0.0)
    sa, sb = A.optimizer_state_by_name()["state"], B.optimizer_state_by_name()["state"]
    assert set(sa) == set(sb)
    for n in sa:
        assert torch.equal(sa[n]["exp_avg"], sb[n]["exp_avg"]), n
    assert B.train_step(make_batch(B.model, seed=4)).step == 2


def test_unknown_optimizer_refused():
    with pytest.raises(ConfigError, match="adamw"):
        learner(optimizer="sgd")

"""Aux heads: the masked-mean loss ignores masked elements, heads hang off the reference
trunk under owned 'aux.<name>.' params, padded token positions are exactly 0."""

import numpy as np
import pytest
import torch

from bgrl.core.batching import collate
from bgrl.core.errors import ConfigError
from bgrl.nn.loss import AuxLossSpec, _aux_term
from bgrl.nn.model import ModelConfig, build_model
from fixtures.tinynet import ACTIONS, SCHEMA, STREAMS, make_items


def _case(loss, out_dim=1, B=6, N=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    if loss == "ce":
        pred = torch.randn(B, N, out_dim, generator=g, dtype=torch.float64)
        t = torch.randint(0, out_dim, (B, N), generator=g)
    else:
        pred = torch.randn(B, N, generator=g, dtype=torch.float64)
        t = torch.rand(B, N, generator=g, dtype=torch.float64)
    m = torch.rand(B, N, generator=g) > 0.4
    m[0, 0] = True
    return pred, t, m


@pytest.mark.parametrize("loss,out_dim", [("mse", 1), ("huber", 1), ("bce", 1), ("ce", 3)])
def test_masked_mean_ignores_masked_elements(loss, out_dim):
    spec = AuxLossSpec("a", loss, weight=2.0, out_dim=out_dim)
    pred, t, m = _case(loss, out_dim)
    pred.requires_grad_(True)
    v = _aux_term(spec, pred, {"aux:a": t, "aux_mask:a": m})
    v.backward()
    v = v.detach()
    # garbage targets and predictions at masked positions change nothing
    t2 = t.clone()
    pred2 = pred.detach().clone()
    if loss == "ce":
        t2[~m] = (t2[~m] + 1) % out_dim
        pred2[~m] = 1e3
    else:
        t2[~m] = 0.987
        pred2[~m] = -50.0
    v2 = _aux_term(spec, pred2, {"aux:a": t2, "aux_mask:a": m})
    assert abs(float(v) - float(v2)) < 1e-12
    assert (pred.grad[~m] == 0).all()
    # equals weight * mean over the live elements (hand value)
    p, tt = pred.detach(), t
    if loss == "mse":
        el = (p - tt) ** 2
    elif loss == "huber":
        d = (p - tt).abs()
        el = torch.where(d < 1.0, 0.5 * d ** 2, d - 0.5)
    elif loss == "bce":
        q = torch.sigmoid(p)
        el = -(tt * torch.log(q) + (1 - tt) * torch.log(1 - q))
    else:
        el = -torch.log_softmax(p, -1).gather(-1, tt[..., None]).squeeze(-1)
    hand = 2.0 * el[m].mean()
    assert abs(float(v) - float(hand)) < 1e-10


def test_all_masked_is_zero_not_nan():
    spec = AuxLossSpec("a", "mse")
    pred, t, m = _case("mse")
    v = _aux_term(spec, pred, {"aux:a": t, "aux_mask:a": torch.zeros_like(m)})
    assert float(v) == 0.0


def _batch(n=5, seed=0):
    items, legal = make_items(n, seed)
    batch, _ = collate(SCHEMA, items, legal=legal, actions=ACTIONS)
    return {k: torch.from_numpy(v) for k, v in batch.items()}


def test_aux_heads_on_reference_trunk():
    aux = [{"name": "prog", "source": "global"},
           {"name": "per_card", "source": "hand", "out_dim": 1},
           {"name": "cls", "source": "global", "out_dim": 3, "loss": "ce"}]
    cfg = ModelConfig(dim=16, blocks=1, heads=2, aux=aux)
    torch.manual_seed(0)
    model = build_model(SCHEMA, ACTIONS, STREAMS, cfg)
    # owned params: every aux param sits under '<...>aux.<name>.'
    names = [k for k in model.state_dict() if ".aux." in f".{k}"]
    assert {k.split("aux.", 1)[1].split(".")[0] for k in names} == {"prog", "per_card", "cls"}
    batch = _batch()
    out = model(batch)
    B = batch["global"].shape[0]
    assert set(out["aux"]) == {"prog", "per_card", "cls"}
    assert tuple(out["aux"]["prog"].shape) == (B,)
    assert tuple(out["aux"]["cls"].shape) == (B, 3)
    pc = out["aux"]["per_card"]
    hm = batch["hand_mask"].to(torch.bool)
    assert tuple(pc.shape) == tuple(hm.shape)
    assert (pc[~hm] == 0).all()


def test_aux_config_refusals():
    with pytest.raises(ConfigError):
        build_model(SCHEMA, ACTIONS, STREAMS,
                    ModelConfig(dim=16, blocks=1, heads=2,
                                aux=[{"name": "x", "source": "nowhere"}]))
    with pytest.raises(ConfigError):
        ModelConfig(dim=16, blocks=1, heads=2, aux=[{"name": "x"}, {"name": "x"}])
    with pytest.raises(ConfigError):
        ModelConfig(dim=16, blocks=1, heads=2, aux=[{"name": "x", "loss": "ce"}])
    with pytest.raises(ConfigError):
        ModelConfig(dim=16, blocks=1, heads=2, aux=[{"name": "x", "bogus": 1}])

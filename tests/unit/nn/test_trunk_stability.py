"""Reference trunk: the streams cannot run away. With the pool and global
weights set large, or after many high-lr steps, they stay bounded and every
output is finite."""

import numpy as np
import pytest
import torch

from bgrl.core.batching import collate
from bgrl.games.goofspiel import GOOFSPIEL
from bgrl.nn.model import ModelConfig
from bgrl.nn.testing import check_distinct_cells_model, check_padding_model, check_privileged_model
from bgrl.nn.trunk import build_reference_model
from fixtures.tinynet import ACTIONS, SCHEMA, STREAMS, make_items

CFG = ModelConfig(dim=32, blocks=3, heads=4)


def _batch(n=16, seed=0, scale=1.0):
    items, legal = make_items(n, seed)
    for it in items:
        it["hand_x"] = it["hand_x"] * scale
        it["global"] = it["global"] * scale
    batch, _ = collate(SCHEMA, items, legal=legal, actions=ACTIONS)
    return batch


def _blow_up(m, w=3.0):
    """Every pool / global-mlp weight set to +-w (adversarial drift)."""
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if any(k in name for k in (".pool.", "glob")):
                p.copy_(w * (2 * torch.rand(p.shape, generator=g) - 1))


@pytest.mark.parametrize("scale", [1.0, 100.0])
def test_streams_bounded_under_large_pool_weights(scale):
    torch.manual_seed(0)
    m = build_reference_model(SCHEMA, ACTIONS, STREAMS, CFG).eval()
    _blow_up(m)
    seen = {}
    for s, norm in m.out_norm.items():
        norm.register_forward_pre_hook(lambda mod, inp, s=s: seen.__setitem__(s, inp[0]))
    with torch.no_grad():
        out = m(_batch(scale=scale))
    for s, x in seen.items():
        assert torch.isfinite(x).all(), s
        # bounded writes keep it many orders smaller than an overflow
        assert float(x.abs().max()) < 1e6, (s, float(x.abs().max()))
    for h, lg in out["logits"].items():
        assert torch.isfinite(lg).all(), h


def test_kit_model_checks():
    cfg = ModelConfig(dim=32, blocks=2, heads=4)
    assert check_padding_model(GOOFSPIEL, cfg=cfg) == []
    assert check_privileged_model(GOOFSPIEL, cfg=cfg) == []
    rep = check_distinct_cells_model(GOOFSPIEL, cfg=cfg)
    assert rep["decisions"] > 0 and rep["tied_decisions"] == 0


def test_residual_stays_bounded_when_weights_grow():
    """Token collapse came with a residual that grew with the weights: here
    10x larger block weights barely change it."""
    def resid(w):
        torch.manual_seed(0)
        m = build_reference_model(SCHEMA, ACTIONS, STREAMS, ModelConfig(dim=32, blocks=6, heads=4))
        with torch.no_grad():
            for mod in m.blocks.modules():
                if isinstance(mod, torch.nn.Linear):
                    mod.weight.mul_(w)
            out = m.eval()(_batch(), token_streams=True)
        return max(float(s["resid"].abs().max()) for s in out["token_streams"].values())
    assert resid(10.0) < 3 * resid(1.0)


def test_training_steps_keep_streams_bounded():
    """A few hundred high-lr steps on a value + policy surrogate do not
    grow the streams without bound."""
    torch.manual_seed(1)
    m = build_reference_model(SCHEMA, ACTIONS, STREAMS, CFG)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    batch = _batch(n=32, seed=3)
    seen = {}
    for s, norm in m.out_norm.items():
        norm.register_forward_pre_hook(lambda mod, inp, s=s: seen.__setitem__(s, inp[0]))
    for _ in range(300):
        out = m(batch)
        loss = sum(lg.float().pow(2).mean() * -1e-3 for lg in out["logits"].values())
        loss = loss + sum(v.float().pow(2).mean() for v in out["value_logits"].values()) \
            if "value_logits" in out else loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    mx = max(float(x.detach().abs().max()) for x in seen.values())
    assert np.isfinite(mx) and mx < 1e6, mx

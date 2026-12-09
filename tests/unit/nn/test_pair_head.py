"""The 'pair' head kind (logits over the product of two entity sets, with
optional per-pair features), per-grid GridBlock kernels and the grid-head
int-dim error message."""

import numpy as np
import pytest
import torch

from bgrl.core.batching import collate
from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.game import StreamSpec
from bgrl.core.policy import infoset_policy
from bgrl.core.schema import ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec
from bgrl.nn.builders import GridBlock, kernel_hw
from bgrl.nn.model import ModelConfig, build_model, check_outputs

STREAMS = (StreamSpec("win", "prob"),)
CFG = ModelConfig(dim=16, blocks=1, heads=2)

SCHEMA = TensorSchema(
    axes=(AxisSpec("hand"), AxisSpec("flag")),
    tensors=(TensorSpec("card_x", ("hand", 3), "float32", role="entities:card"),
             TensorSpec("flag_x", ("flag", 4), "float32", role="entities:flags"),
             TensorSpec("fit", ("hand", "flag", 2), "float32", role="pair:card->flags"),
             TensorSpec("g", (5,), "float32", role="global")))
ACTIONS = ActionSchema(heads=(HeadSpec("place", "pair", ("hand", "flag"), source="card,flags"),
                              HeadSpec("pass", "fixed", (1,), source="global")))


def items(sizes, seed=0):
    rng = np.random.default_rng(seed)
    out, legal = [], []
    for h, f in sizes:
        out.append({"card_x": rng.normal(size=(h, 3)).astype(np.float32),
                    "flag_x": rng.normal(size=(f, 4)).astype(np.float32),
                    "fit": rng.normal(size=(h, f, 2)).astype(np.float32),
                    "g": rng.normal(size=5).astype(np.float32)})
        legal.append({"place": np.ones((h, f), bool), "pass": np.ones(1, bool)})
    return out, legal


def test_schema_validation():
    with pytest.raises(SchemaError, match="'A,B'"):
        HeadSpec("p", "pair", ("hand", "flag"), source="card")
    with pytest.raises(SchemaError, match="axis_A, axis_B"):
        HeadSpec("p", "pair", ("hand",), source="card,flags")
    HeadSpec("p", "pair", ("hand", "flag", 2), source="card,flags")     # extra channels
    bad = ActionSchema(heads=(HeadSpec("p", "pair", ("flag", "hand"), source="card,flags"),))
    with pytest.raises(SchemaError, match="spans"):
        build_model(SCHEMA, bad, STREAMS, CFG)


def test_pair_head_shapes_padding_and_distinct_cells():
    torch.manual_seed(0)
    m = build_model(SCHEMA, ACTIONS, STREAMS, CFG).eval()
    its, leg = items([(3, 9), (1, 9), (0, 9)])
    batch, sizes = collate(SCHEMA, its, legal=leg, actions=ACTIONS)
    with torch.no_grad():
        out = m(batch)
        check_outputs(out, batch, ACTIONS, ("win",))
        assert tuple(out["logits"]["place"].shape) == (3, 3, 9)
        # padding invariance: item alone == its slice of the batch
        for i, (it, lg) in enumerate(zip(its, leg)):
            one, _ = collate(SCHEMA, [it], legal=[lg], actions=ACTIONS)
            h = sizes["hand"][i]
            a = m(one)["logits"]["place"][0, :h]
            assert torch.allclose(a, out["logits"]["place"][i, :h], atol=1e-5)
    # every (card, flag) cell distinct even when all cards / flags look alike
    flat = {**its[0], "fit": np.zeros_like(its[0]["fit"])}
    one, _ = collate(SCHEMA, [flat], legal=[leg[0]], actions=ACTIONS)
    with torch.no_grad():
        v = m(one)["logits"]["place"][0].reshape(-1).numpy()
    assert len(np.unique(v)) == v.size


def test_pair_features_reach_the_logits_and_gradients_flow():
    torch.manual_seed(0)
    m = build_model(SCHEMA, ACTIONS, STREAMS, CFG)
    its, leg = items([(2, 9)])
    b1, _ = collate(SCHEMA, its, legal=leg, actions=ACTIONS)
    b2 = dict(b1)
    b2["fit"] = b1["fit"] + 1.0
    l1, l2 = m(b1)["logits"]["place"], m(b2)["logits"]["place"]
    assert not torch.allclose(l1, l2)
    l1.sum().backward()
    assert m.readout.policy["place"].f.weight.grad is not None
    assert m.stem["card"].weight.grad is not None


def test_policy_layer_is_generic_over_pair_cells():
    # one joint softmax over the pair cells + the fixed head
    head = np.array([0, 0, 1])
    flat = np.array([0, 4, 0])
    priors = {"place": np.full((2, 3), 1 / 7), "pass": np.full(1, 1 / 7)}
    pi = infoset_policy(priors, head, flat, 1.0, actions=ACTIONS)
    assert abs(pi.sum() - 1) < 1e-12 and len(pi) == 3


# ---------------------------------------------------------------- per-grid kernels
GRID = TensorSchema(
    axes=(AxisSpec("hand"), AxisSpec("flag")),
    tensors=(TensorSpec("cells", ("hand", "flag", 3), "float32", role="grid:pairs"),
             TensorSpec("g", (2,), "float32", role="global")))
GRID_ACT = ActionSchema(heads=(HeadSpec("place", "grid", ("hand", "flag"), source="pairs"),))


def test_grid_kernel_per_grid_and_rectangular():
    assert kernel_hw(3) == (3, 3) and kernel_hw([1, 3]) == (1, 3)
    with pytest.raises(ConfigError):
        kernel_hw((2, 3))
    assert GridBlock(8, (1, 3)).conv1.kernel_size == (1, 3)
    m = build_model(GRID, GRID_ACT, STREAMS, ModelConfig(dim=16, blocks=1, heads=2,
                                                        grid_kernel={"pairs": [1, 3]}))
    assert m.blocks[0]["grids"]["pairs"].conv1.kernel_size == (1, 3)
    with pytest.raises(ConfigError, match="not grid streams"):
        build_model(GRID, GRID_ACT, STREAMS, ModelConfig(grid_kernel={"nope": 3}))
    with pytest.raises(ConfigError, match="odd"):
        ModelConfig(grid_kernel={"pairs": [2, 3]})
    # a (1, 3) kernel never mixes along the hand axis
    torch.manual_seed(0)
    blk = GridBlock(4, (1, 3)).eval()
    x = torch.randn(1, 3, 5, 4)
    mask = torch.ones(1, 3, 5, dtype=torch.bool)
    y0 = blk(x, mask)
    x2 = x.clone()
    x2[0, 0] += 1.0                                   # change hand row 0 only
    y1 = blk(x2, mask)
    assert torch.allclose(y0[0, 1:], y1[0, 1:])


def test_int_grid_dim_error_explains_named_axes():
    schema = TensorSchema(
        axes=(AxisSpec("hand"),),
        tensors=(TensorSpec("cells", ("hand", 9, 3), "float32", role="grid:pairs"),
                 TensorSpec("g", (2,), "float32", role="global")))
    act = ActionSchema(heads=(HeadSpec("place", "grid", ("hand", 9), source="pairs"),))
    with pytest.raises(SchemaError, match="declare that dim as a named axis"):
        build_model(schema, act, STREAMS, CFG)

"""Grid gathers:'grid_index:<grid>' (an entity reads the cells it
covers) and index_into on a grid's (H, W, k) dims (a cell reads its
entities); -1 = none; padding / off-board invariance."""

import numpy as np
import pytest
import torch

from bgrl.core.batching import collate
from bgrl.core.errors import SchemaError
from bgrl.core.game import StreamSpec
from bgrl.core.schema import (ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec,
                              validate_item)
from bgrl.nn.builders import gather_rows
from bgrl.nn.model import ModelConfig, build_model

torch.set_num_threads(4)
STREAMS = (StreamSpec("win", "prob"),)
CFG = ModelConfig(dim=16, blocks=2, heads=2)
K = 3

SCHEMA = TensorSchema(
    axes=(AxisSpec("h"), AxisSpec("w"), AxisSpec("cand"), AxisSpec("feat")),
    tensors=(TensorSpec("board", ("h", "w", 2), "float32", role="grid:board"),
             TensorSpec("on", ("h", "w"), "bool", role="cellmask:board"),
             TensorSpec("cand_x", ("cand", 2), "float32", role="entities:cand"),
             TensorSpec("cand_cells", ("cand", K, 2), "int32", role="grid_index:board"),
             TensorSpec("feat_x", ("feat", 3), "float32", role="entities:feat"),
             TensorSpec("cell_feat", ("h", "w", 1), "int32", role="index_into:feat"),
             TensorSpec("g", (2,), "float32", role="global")))
ACTIONS = ActionSchema(heads=(HeadSpec("pick", "pointer", ("cand",), source="cand"),))


def item(rng, h, w, n_cand, n_feat, off=()):
    on = np.ones((h, w), bool)
    for c in off:
        on[c] = False
    cells = np.full((n_cand, K, 2), -1, np.int32)
    for i in range(n_cand):
        for k in range(rng.integers(1, K + 1)):
            cells[i, k] = rng.integers(0, h), rng.integers(0, w)
    cf = rng.integers(-1, n_feat, size=(h, w, 1)).astype(np.int32)
    return ({"board": rng.normal(size=(h, w, 2)).astype(np.float32), "on": on,
             "cand_x": rng.normal(size=(n_cand, 2)).astype(np.float32), "cand_cells": cells,
             "feat_x": rng.normal(size=(n_feat, 3)).astype(np.float32), "cell_feat": cf,
             "g": rng.normal(size=2).astype(np.float32)},
            {"pick": np.ones(n_cand, bool)})


def test_gather_rows():
    y = torch.arange(12.0).reshape(1, 4, 3)
    idx = torch.tensor([[[2, -1], [0, 3]]])
    out = gather_rows(y, idx, torch.ones(1, 2, 2, dtype=torch.bool))
    assert out.shape == (1, 2, 6)
    assert out[0, 0].tolist() == [6, 7, 8, 0, 0, 0] and out[0, 1].tolist() == [0, 1, 2, 9, 10, 11]
    out = gather_rows(y, idx, torch.tensor([[[True, True], [False, True]]]))
    assert out[0, 1, :3].tolist() == [0, 0, 0]


def test_trunk_builds_gather_modules():
    m = build_model(SCHEMA, ACTIONS, STREAMS, CFG)
    assert set(m.blocks[0]["gather"]) == {"cand_cells", "cell_feat"}
    assert m.grid_index == (("cand_cells", "cand", "board", K),)
    assert m.cell_index == (("cell_feat", "board", "feat", 1),)


def test_padding_invariance_and_inert_off_board_cells():
    torch.manual_seed(0)
    m = build_model(SCHEMA, ACTIONS, STREAMS, CFG).eval()
    rng = np.random.default_rng(0)
    its, legs = zip(item(rng, 3, 4, 5, 2, off=[(0, 0)]), item(rng, 5, 2, 2, 4),
                    item(rng, 2, 2, 7, 0))
    batch, _ = collate(SCHEMA, list(its), legal=list(legs), actions=ACTIONS)
    with torch.no_grad():
        out = m(batch)["logits"]["pick"]
        for i, (it, lg) in enumerate(zip(its, legs)):
            one, _ = collate(SCHEMA, [it], legal=[lg], actions=ACTIONS)
            n = it["cand_x"].shape[0]
            assert torch.allclose(m(one)["logits"]["pick"][0, :n], out[i, :n], atol=1e-5)


def test_candidates_read_their_cells():
    torch.manual_seed(0)
    m = build_model(SCHEMA, ACTIONS, STREAMS, ModelConfig(dim=16, blocks=1, heads=2,
                                                         self_attention=False)).eval()
    rng = np.random.default_rng(1)
    it, lg = item(rng, 3, 3, 2, 2)
    it["cand_x"][:] = 0.0                                  # candidates identical except cells
    it["cand_cells"][0] = [[0, 0], [-1, -1], [-1, -1]]
    it["cand_cells"][1] = [[2, 2], [-1, -1], [-1, -1]]
    with torch.no_grad():
        lo = m(collate(SCHEMA, [it], legal=[lg], actions=ACTIONS)[0])["logits"]["pick"][0]
        assert not torch.allclose(lo[0], lo[1])             # distinguishable by their cells
        it2 = dict(it, cand_cells=it["cand_cells"].copy())
        it2["cand_cells"][1] = it["cand_cells"][0]
        lo2 = m(collate(SCHEMA, [it2], legal=[lg], actions=ACTIONS)[0])["logits"]["pick"][0]
        assert torch.allclose(lo2[0], lo2[1], atol=1e-6)


def test_validation():
    rng = np.random.default_rng(2)
    it, _ = item(rng, 3, 3, 2, 2)
    validate_item(SCHEMA, it)
    bad = dict(it, cand_cells=it["cand_cells"].copy())
    bad["cand_cells"][0, 0] = [3, 0]                       # row 3 outside h=3
    with pytest.raises(SchemaError, match="row index out of"):
        validate_item(SCHEMA, bad)
    with pytest.raises(SchemaError, match="integer dtype"):
        TensorSchema(axes=SCHEMA.axes, tensors=SCHEMA.tensors[:2] + (
            TensorSpec("c", ("cand", K, 2), "float32", role="grid_index:board"),))
    orphan = TensorSchema(axes=SCHEMA.axes, tensors=(
        SCHEMA.tensors[2], TensorSpec("c", ("cand", K, 2), "int32", role="grid_index:nope"),
        SCHEMA.tensors[6]))
    with pytest.raises(SchemaError, match="not a grid stream"):
        build_model(orphan, ACTIONS, STREAMS, CFG)

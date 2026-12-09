"""HexConv2d, GridBlock(geometry='hex'), ModelConfig.grid_geometry and the
'cellmask:<grid>' role, including mixed board shapes / sizes in one batch."""

import numpy as np
import pytest
import torch

from bgrl.core import hexgrid as H
from bgrl.core.batching import collate
from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.game import StreamSpec
from bgrl.core.schema import ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec
from bgrl.nn.builders import GridBlock, HexConv2d
from bgrl.nn.model import ModelConfig, build_model, check_outputs

torch.set_num_threads(4)
STREAMS = (StreamSpec("win", "prob"),)


# ---------------------------------------------------------------- HexConv2d
@pytest.mark.parametrize("bad", [(3, 3), [3, 3], (3, 5), 2, 0, True])
def test_kernel_size_is_one_odd_int(bad):
    with pytest.raises(ConfigError):
        HexConv2d(2, 2, bad)


def test_dead_taps_are_zero_and_stay_dead():
    torch.manual_seed(0)
    conv = HexConv2d(3, 4, 3)
    dead = torch.as_tensor(~H.tap_mask(3))
    assert (conv.weight[..., dead] == 0).all() and (conv.weight[..., ~dead] != 0).all()
    assert set(dict(conv.named_parameters())) == {"weight", "bias"}
    assert "tap" not in conv.state_dict()
    x = torch.randn(2, 3, 6, 7)
    y0 = conv(x)
    with torch.no_grad():
        conv.weight[..., dead] = 100.0          # e.g. a square-conv state_dict load
    assert torch.equal(conv(x), y0)
    conv(x).square().sum().backward()
    assert (conv.weight.grad[..., dead] == 0).all()
    assert (conv.weight.grad[..., ~dead] != 0).any()


@pytest.mark.parametrize("k", [3, 5, 7])
def test_receptive_field_is_the_hex_disk(k):
    conv = HexConv2d(1, 1, k, bias=False)
    with torch.no_grad():
        conv.weight.fill_(1.0)
    x = torch.zeros(1, 1, 11, 11)
    x[0, 0, 5, 5] = 1.0
    hit = conv(x)[0, 0] != 0
    c = (k - 1) // 2
    for i in range(11):
        for j in range(11):
            assert bool(hit[i, j]) == (H.distance((5, 5), (i, j)) <= c)


def test_init_counts_live_taps():
    torch.manual_seed(0)
    w = HexConv2d(64, 64, 3).weight
    live = w[..., torch.as_tensor(H.tap_mask(3))]
    assert live.abs().max() <= 1 / (64 * 7) ** 0.5 + 1e-7


def test_gridblock_hex_geometry():
    blk = GridBlock(8, 5, geometry="hex")
    assert isinstance(blk.conv1, HexConv2d) and blk.conv1.kernel_size == (5, 5)
    with pytest.raises(ConfigError):
        GridBlock(8, (3, 3), geometry="hex")
    with pytest.raises(ConfigError, match="geometry"):
        GridBlock(8, 3, geometry="triangle")
    assert type(GridBlock(8, 3).conv1) is torch.nn.Conv2d


# ---------------------------------------------------------------- trunk
SCHEMA = TensorSchema(
    axes=(AxisSpec("hr"), AxisSpec("hq")),
    tensors=(TensorSpec("hex_x", ("hr", "hq", 4), "float32", role="grid:board"),
             TensorSpec("on_board", ("hr", "hq"), "bool", role="cellmask:board"),
             TensorSpec("g", (3,), "float32", role="global")))
ACTIONS = ActionSchema(heads=(HeadSpec("place", "grid", ("hr", "hq"), source="board"),
                              HeadSpec("pass", "fixed", (1,), source="global")))
CFG = ModelConfig(dim=16, blocks=2, heads=2, grid_geometry={"board": "hex"})

BOARDS = [H.HexBoard(H.disk(2)),                                         # hexagon, 5 x 5
          H.HexBoard([(r, c) for r in range(3) for c in range(4 - r % 2)], "odd-r"),
          H.HexBoard([(r, c) for r in range(4) for c in range(3)], "odd-q"),  # flat-top
          H.HexBoard([(0, 0)])]


def item(board, rng, garbage=0.0):
    on = board.on_board_mask()
    x = board.to_array(rng.normal(size=(len(board), 4)).astype(np.float32))
    x[~on] = garbage                                   # off-board content must not matter
    legal = {"place": on.copy(), "pass": np.ones(1, bool)}
    return {"hex_x": x, "on_board": on,
            "g": rng.normal(size=3).astype(np.float32)}, legal


def test_trunk_uses_hex_convs():
    m = build_model(SCHEMA, ACTIONS, STREAMS, CFG)
    assert isinstance(m.blocks[0]["grids"]["board"].conv1, HexConv2d)
    sq = build_model(SCHEMA, ACTIONS, STREAMS, ModelConfig(dim=16, blocks=1, heads=2))
    assert type(sq.blocks[0]["grids"]["board"].conv1) is torch.nn.Conv2d


def test_mixed_board_shapes_in_one_batch_and_off_board_cells_are_inert():
    torch.manual_seed(0)
    m = build_model(SCHEMA, ACTIONS, STREAMS, CFG).eval()
    rng = np.random.default_rng(0)
    its, legs = zip(*(item(b, rng) for b in BOARDS))
    batch, sizes = collate(SCHEMA, list(its), legal=list(legs), actions=ACTIONS)
    assert batch["hex_x"].shape[1:3] == (5, 5)
    with torch.no_grad():
        out = m(batch)
        check_outputs(out, batch, ACTIONS, ("win",))
        for i, (it, lg, b) in enumerate(zip(its, legs, BOARDS)):
            h, w = b.shape
            one, _ = collate(SCHEMA, [it], legal=[lg], actions=ACTIONS)
            alone = m(one)
            on = torch.as_tensor(b.on_board_mask())
            got = out["logits"]["place"][i, :h, :w][on]
            assert torch.allclose(alone["logits"]["place"][0][on], got, atol=1e-5)
            assert torch.allclose(alone["value_logits"]["win"][0],
                                  out["value_logits"]["win"][i], atol=1e-5)
            # garbage in off-board cells changes nothing
            it2 = dict(it)
            it2["hex_x"] = item(b, np.random.default_rng(0), garbage=1e3)[0]["hex_x"]
            it2["hex_x"][b.on_board_mask()] = it["hex_x"][b.on_board_mask()]
            two, _ = collate(SCHEMA, [it2], legal=[lg], actions=ACTIONS)
            assert torch.allclose(m(two)["logits"]["place"][0][on],
                                  alone["logits"]["place"][0][on], atol=1e-5)


def test_without_cellmask_off_board_cells_leak():
    # the reason the role exists: same model maths, no cellmask -> padding
    # inside the item's array changes on-board outputs
    schema = TensorSchema(axes=SCHEMA.axes, tensors=(SCHEMA.tensors[0], SCHEMA.tensors[2]))
    torch.manual_seed(0)
    m = build_model(schema, ACTIONS, STREAMS, CFG).eval()
    b = BOARDS[0]
    it, lg = item(b, np.random.default_rng(1))
    it = {k: v for k, v in it.items() if k != "on_board"}
    it2 = dict(it, hex_x=it["hex_x"].copy())
    it2["hex_x"][~b.on_board_mask()] = 5.0
    on = torch.as_tensor(b.on_board_mask())
    with torch.no_grad():
        a = m(collate(schema, [it], legal=[lg], actions=ACTIONS)[0])["logits"]["place"][0]
        c = m(collate(schema, [it2], legal=[lg], actions=ACTIONS)[0])["logits"]["place"][0]
    assert not torch.allclose(a[on], c[on])


def test_config_and_schema_errors():
    with pytest.raises(ConfigError, match="ONE odd kernel size"):
        ModelConfig(grid_geometry={"board": "hex"}, grid_kernel={"board": [3, 3]})
    with pytest.raises(ConfigError, match="grid_geometry"):
        ModelConfig(grid_geometry={"board": "octagon"})
    ModelConfig(grid_geometry={"board": "hex"}, grid_kernel={"board": 5})
    with pytest.raises(ConfigError, match="not grid streams"):
        build_model(SCHEMA, ACTIONS, STREAMS, ModelConfig(grid_geometry={"nope": "hex"}))
    with pytest.raises(SchemaError, match="must be bool"):
        TensorSpec_bad = TensorSpec("m", ("hr", "hq"), "float32", role="cellmask:board")
        TensorSchema(axes=SCHEMA.axes, tensors=SCHEMA.tensors[:1] + (TensorSpec_bad,))
    wrong = TensorSchema(axes=SCHEMA.axes, tensors=(
        SCHEMA.tensors[0], TensorSpec("m", ("hr", "hq", 1), "bool", role="cellmask:board"),
        SCHEMA.tensors[2]))
    with pytest.raises(SchemaError, match="exactly the grid's dims"):
        build_model(wrong, ACTIONS, STREAMS, CFG)
    orphan = TensorSchema(axes=SCHEMA.axes, tensors=SCHEMA.tensors[1:])
    with pytest.raises(SchemaError, match="not a grid stream"):
        build_model(orphan, ActionSchema(heads=(ACTIONS.heads[1],)), STREAMS, CFG)

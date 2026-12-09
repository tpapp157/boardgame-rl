"""Generic ragged batching, on the example schema of fixtures.schemas."""

import numpy as np
import pytest

from bgrl.core.batching import (MIN_WIDTH, batch_widths, cell_to_padded_flat,
                                collate, collate_legal, slice_back, sizes_of,
                                unbatch)
from bgrl.core.errors import SchemaError
from bgrl.core.schema import (ActionSchema, AxisSpec, HeadSpec, TensorSchema,
                              TensorSpec, flat_index)
from fixtures.schemas import ACTIONS, ITEM_A, ITEM_B, SCHEMA, make_item


def _o2_pair():
    return [make_item(**ITEM_A, seed=1), make_item(**ITEM_B, seed=2)]


def _o2_legal(rng, items):
    out = []
    for it in items:
        out.append({"claim": rng.random(len(it["edge_x"])) < 0.5,
                    "discard": rng.random(len(it["hand_x"])) < 0.5,
                    "draw": rng.random(6) < 0.5})
    return out


def test_collate_example_schema():
    a, b = _o2_pair()
    batch, sizes = collate(SCHEMA, [a, b])
    assert batch["node_x"].shape == (2, 44, 12)
    assert batch["edge_x"].shape == (2, 95, 8)
    assert batch["edge_ends"].shape == (2, 95, 2)
    assert batch["adj"].shape == (2, 44, 44)
    assert batch["hand_x"].shape == (2, 7, 9)
    assert batch["global"].shape == (2, 20)
    assert "opp_x" not in batch and "opp_card_mask" not in batch  # infoset view
    nm = batch["node_mask"]
    assert nm.shape == (2, 44) and nm.dtype == bool
    assert nm[0, :36].all() and not nm[0, 36:].any() and nm[1].all()
    assert batch["edge_mask"].shape == (2, 95)
    assert batch["edge_mask"][0].sum() == 78
    assert (batch["edge_ends"][0, 78:] == 0).all()
    assert batch["hand_mask"].shape == (2, 7)
    assert batch["hand_mask"][0].all() and not batch["hand_mask"][1].any()
    assert sizes == {"node": [36, 44], "edge": [78, 95], "hand": [7, 0]}
    # copied into the leading corner, zeros elsewhere
    np.testing.assert_array_equal(batch["node_x"][0, :36], a["node_x"])
    assert not batch["node_x"][0, 36:].any()
    np.testing.assert_array_equal(batch["adj"][0, :36, :36], a["adj"])
    assert not batch["adj"][0, 36:].any() and not batch["adj"][0, :, 36:].any()
    assert batch["node_x"].dtype == np.float32 and batch["adj"].dtype == np.uint8


def test_collate_privileged_view():
    items = [make_item(**ITEM_A, n_opp=3, seed=1), make_item(**ITEM_B, n_opp=5, seed=2)]
    batch, sizes = collate(SCHEMA, items, view="privileged")
    assert batch["opp_x"].shape == (2, 5, 9)
    assert sizes["opp_card"] == [3, 5]
    with pytest.raises(SchemaError, match="opp_x"):
        collate(SCHEMA, _o2_pair(), view="privileged")


def test_width_floor():
    items = [make_item(5, 4, 0, seed=s) for s in range(3)]
    batch, sizes = collate(SCHEMA, items)
    assert batch["hand_x"].shape == (3, MIN_WIDTH, 9)
    assert batch["hand_mask"].shape == (3, 1) and not batch["hand_mask"].any()
    assert sizes["hand"] == [0, 0, 0]
    assert batch_widths(SCHEMA, [{"hand": 0}, {"hand": 0}]) == {"hand": 1}
    rng = np.random.default_rng(0)
    batch, _ = collate(SCHEMA, items, legal=_o2_legal(rng, items), actions=ACTIONS)
    assert batch["legal:discard"].shape == (3, 1) and not batch["legal:discard"].any()


def _random_case(rng):
    n_axes = int(rng.integers(1, 4))
    axes = tuple(AxisSpec(f"a{k}") for k in range(n_axes))
    tensors = []
    for k in range(int(rng.integers(1, 5))):
        ndim = int(rng.integers(0, 4))
        shape = tuple(f"a{int(rng.integers(n_axes))}" if rng.random() < 0.5
                      else int(rng.integers(1, 4)) for _ in range(ndim))
        dtype = str(rng.choice(["float32", "int32", "uint8", "bool", "float64"]))
        tensors.append(TensorSpec(f"t{k}", shape, dtype))
    schema = TensorSchema(tensors=tuple(tensors), axes=axes)
    items = []
    for _ in range(int(rng.integers(1, 6))):
        sz = {a.name: int(rng.integers(0, 5)) for a in axes}
        item = {}
        for t in tensors:
            shp = tuple(sz[d] if isinstance(d, str) else d for d in t.shape)
            item[t.name] = (rng.random(shp) * 100).astype(t.dtype)
        items.append(item)
    if rng.random() < 0.2:           # an all-empty axis -> width 1
        for item in items:
            for t in tensors:
                if "a0" in t.shape:
                    shp = tuple(0 if d == "a0" else s
                                for d, s in zip(t.shape, item[t.name].shape))
                    item[t.name] = np.zeros(shp, dtype=t.dtype)
    return schema, items


def test_roundtrip():
    rng = np.random.default_rng(1234)
    for _ in range(200):
        schema, items = _random_case(rng)
        batch, sizes = collate(schema, items)
        back = unbatch(schema, batch, sizes)
        assert len(back) == len(items)
        for x, y in zip(items, back):
            assert set(x) == set(y)
            for k in x:
                assert y[k].dtype == x[k].dtype and y[k].shape == x[k].shape
                np.testing.assert_array_equal(y[k], x[k])
        for a, w in batch_widths(schema, [sizes_of(sizes, i)
                                          for i in range(len(items))]).items():
            assert batch[f"{a}_mask"].shape == (len(items), w) and w >= MIN_WIDTH


def test_single_item_padding_invariance():
    a = make_item(**ITEM_A, seed=3)
    batch, sizes = collate(SCHEMA, [a])
    (back,) = unbatch(SCHEMA, batch, sizes)
    for k, v in back.items():
        np.testing.assert_array_equal(v, a[k])


def test_slice_back():
    items = _o2_pair()
    batch, sizes = collate(SCHEMA, items)
    B, W = batch["edge_mask"].shape
    rng = np.random.default_rng(7)
    logits = {"claim": rng.random((B, W)), "discard": rng.random((B, 7)),
              "draw": rng.random((B, 6))}
    for i, it in enumerate(items):
        out = slice_back(ACTIONS, logits, sizes, i)
        assert out["claim"].shape == (len(it["edge_x"]),)
        np.testing.assert_array_equal(out["claim"], logits["claim"][i, :len(it["edge_x"])])
        assert out["discard"].shape == (len(it["hand_x"]),)
        np.testing.assert_array_equal(out["draw"], logits["draw"][i])
    with pytest.raises(SchemaError):
        slice_back(ACTIONS, {"claim": logits["claim"][:, :50]}, sizes, 1)


GRID_SCHEMA = TensorSchema(
    axes=(AxisSpec("H"), AxisSpec("W"), AxisSpec("hand")),
    tensors=(TensorSpec("planes", ("H", "W", 3)),
             TensorSpec("hand_x", ("hand", 2))))
GRID_ACTIONS = ActionSchema(heads=(HeadSpec("move", "grid", ("H", "W", 5)),
                                   HeadSpec("card", "pointer", ("hand", 2)),
                                   HeadSpec("pass", "fixed", (1,)),
                                   HeadSpec("target", "seat")), max_seats=4)


def _grid_item(h, w, n):
    return {"planes": np.ones((h, w, 3), np.float32), "hand_x": np.ones((n, 2), np.float32)}


def test_slice_back_grid_and_cell_remap():
    shapes = [(3, 4, 2), (5, 2, 0), (4, 6, 3)]
    items = [_grid_item(*s) for s in shapes]
    batch, sizes = collate(GRID_SCHEMA, items)
    widths = {"H": 5, "W": 6, "hand": 3}
    assert batch["planes"].shape == (3, 5, 6, 3)
    rng = np.random.default_rng(0)
    out = {"move": rng.random((3, 5, 6, 5)), "card": rng.random((3, 3, 2)),
           "pass": rng.random((3, 1)), "target": rng.random((3, 3))}
    flat_out = {k: v.reshape(3, -1) for k, v in out.items()}
    for i, (h, w, n) in enumerate(shapes):
        own = sizes_of(sizes, i)
        sl = slice_back(GRID_ACTIONS, out, sizes, i)
        np.testing.assert_array_equal(sl["move"], out["move"][i, :h, :w].ravel())
        assert sl["card"].shape == (n * 2,) and sl["target"].shape == (3,)
        for hi, head in enumerate(GRID_ACTIONS.heads):
            for flat in range(GRID_ACTIONS.head_size(hi, own)):
                pf = cell_to_padded_flat((hi, flat), own, widths, GRID_ACTIONS)
                # the padded position holds the same value slice_back returns
                assert flat_out[head.name][i, pf] == sl[head.name][flat]
    own = sizes_of(sizes, 0)
    assert cell_to_padded_flat((0, flat_index((3, 4, 5), (2, 3, 4))), own, widths,
                               GRID_ACTIONS) == flat_index((5, 6, 5), (2, 3, 4))
    with pytest.raises(SchemaError):
        cell_to_padded_flat((1, 4), own, widths, GRID_ACTIONS)   # 2 cards * 2 = 4


def test_legal_padding():
    items = _o2_pair()
    rng = np.random.default_rng(5)
    legal = _o2_legal(rng, items)
    batch, sizes = collate(SCHEMA, items, legal=legal, actions=ACTIONS)
    assert batch["legal:claim"].shape == (2, 95)
    assert batch["legal:discard"].shape == (2, 7)
    assert batch["legal:draw"].shape == (2, 6)
    assert not batch["legal:claim"][0, 78:].any()
    assert not batch["legal:discard"][1].any()
    for i in range(2):
        for h in ("claim", "discard", "draw"):
            sl = slice_back(ACTIONS, {h: batch[f"legal:{h}"]}, sizes, i)[h]
            np.testing.assert_array_equal(sl, legal[i][h])
    # padded cells are never legal, and legal never exceeds existence
    assert not (batch["legal:claim"] & ~batch["edge_mask"]).any()
    # grid head: head-shaped and flat inputs agree; padding False
    gi = [_grid_item(2, 3, 1), _grid_item(4, 1, 0)]
    g_sizes = [{"H": 2, "W": 3, "hand": 1}, {"H": 4, "W": 1, "hand": 0}]
    gl = [{"move": np.ones((2, 3, 5), bool)}, {"move": np.ones(4 * 1 * 5, bool)}]
    lb = collate_legal(GRID_ACTIONS, gl, g_sizes, {"H": 4, "W": 3, "hand": 1})
    assert lb["legal:move"].shape == (2, 4, 3, 5)
    assert lb["legal:move"][0].sum() == 30 and lb["legal:move"][1].sum() == 20
    assert not lb["legal:move"][0, 2:].any() and not lb["legal:move"][1, :, 1:].any()
    assert not lb["legal:pass"].any() and lb["legal:target"].shape == (2, 3)
    gb, _ = collate(GRID_SCHEMA, gi, legal=gl, actions=GRID_ACTIONS)
    np.testing.assert_array_equal(gb["legal:move"], lb["legal:move"])


def test_errors():
    a, b = _o2_pair()
    with pytest.raises(SchemaError):
        collate(SCHEMA, [a, b], legal=[{}, {}])                      # no actions
    with pytest.raises(SchemaError):
        collate(SCHEMA, [a], legal=[{"claim": np.ones(3, bool)}], actions=ACTIONS)
    bad = dict(a)
    bad["node_x"] = np.zeros((36, 11), np.float32)
    with pytest.raises(SchemaError, match="node_x"):
        collate(SCHEMA, [bad])
    del bad["node_x"]
    with pytest.raises(SchemaError, match="node_x"):
        collate(SCHEMA, [bad])


def test_empty_batch():
    batch, sizes = collate(SCHEMA, [])
    assert batch["node_x"].shape == (0, 1, 12) and batch["node_mask"].shape == (0, 1)
    assert unbatch(SCHEMA, batch, sizes) == []

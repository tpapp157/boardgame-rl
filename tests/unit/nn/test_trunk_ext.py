"""Reference trunk relations, index_into, grids and the privileged branch
on the full worked example (node / edge / hand / opp_card, edge_ends index_into node, adj relation,
opp_x privileged), plus a grid schema with a grid head and a rectangular
relation."""

import time

import numpy as np
import pytest
import torch

from bgrl.core.batching import collate
from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.game import StreamSpec
from bgrl.core.schema import ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec
from bgrl.nn.model import ModelConfig, build_model, check_outputs, param_count
from bgrl.nn.trunk import ReferenceTrunk
from bgrl.nn.wrap import PolicyValue

SMALL = ModelConfig(dim=32, blocks=2, heads=4)
VARIANTS = {
    "default": SMALL,
    "plain": ModelConfig(dim=16, blocks=1, heads=2, sum_pool=False,
                         self_attention=False, head_layers=1, priv_blocks=0),
    "deep_priv": ModelConfig(dim=16, blocks=1, heads=2, priv_blocks=2),
}
STREAMS = (StreamSpec("win", "prob"), StreamSpec("score", "real"))

FULL_SCHEMA = TensorSchema(
    axes=(AxisSpec("node"), AxisSpec("edge"), AxisSpec("hand"), AxisSpec("opp_card")),
    tensors=(
        TensorSpec("node_x", ("node", 12), "float32", store_dtype="float16",
                   role="entities:node"),
        TensorSpec("edge_x", ("edge", 8), "float32", role="entities:edge"),
        TensorSpec("edge_ends", ("edge", 2), "int32", static=True, role="index_into:node"),
        TensorSpec("adj", ("node", "node"), "uint8", static=True,
                   role="relation:node->node"),
        TensorSpec("hand_x", ("hand", 9), "float32", role="entities:hand"),
        TensorSpec("global", (20,), "float32", role="global"),
        TensorSpec("opp_x", ("opp_card", 9), "float32", role="privileged"),
    ))
FULL_ACTIONS = ActionSchema(heads=(
    HeadSpec("claim", "pointer", ("edge",), source="edge"),
    HeadSpec("discard", "pointer", ("hand",), source="hand"),
    HeadSpec("draw", "fixed", (6,), source="global")))

# grids (ragged H / W), a grid head, a rectangular relation, a privileged vector
GRID_SCHEMA = TensorSchema(
    axes=(AxisSpec("H"), AxisSpec("W"), AxisSpec("unit"), AxisSpec("hex")),
    tensors=(
        TensorSpec("planes", ("H", "W", 5), "float32", role="grid:board"),
        TensorSpec("terrain", ("H", "W"), "float32", role="grid:board"),
        TensorSpec("unit_x", ("unit", 4), "float32", role="entities:unit"),
        TensorSpec("hex_x", ("hex", 3), "float32", role="entities:hex"),
        TensorSpec("unit_on", ("unit", "hex"), "bool", role="relation:unit->hex"),
        TensorSpec("g", (7,), "float32", role="global"),
        TensorSpec("hidden", (5,), "float32", role="privileged"),
    ))
GRID_ACTIONS = ActionSchema(heads=(
    HeadSpec("place", "grid", ("H", "W", 2), source="board"),
    HeadSpec("pick", "pointer", ("unit",), source="unit"),
    HeadSpec("pass", "fixed", (1,), source="global")))

CASES = {
    "full": (FULL_SCHEMA, FULL_ACTIONS,
             [{"node": 6, "edge": 7, "hand": 3, "opp_card": 2},
              {"node": 9, "edge": 4, "hand": 0, "opp_card": 4},
              {"node": 2, "edge": 1, "hand": 2, "opp_card": 0}]),
    "grid": (GRID_SCHEMA, GRID_ACTIONS,
             [{"H": 3, "W": 4, "unit": 2, "hex": 5},
              {"H": 2, "W": 2, "unit": 0, "hex": 3},
              {"H": 1, "W": 3, "unit": 3, "hex": 1}]),
}


def _items(schema, actions, sizes_list, seed=0):
    rng = np.random.default_rng(seed)
    items, legal = [], []
    for sizes in sizes_list:
        item = {}
        for t in schema.tensors_for("privileged"):
            shape = tuple(sizes[d] if isinstance(d, str) else d for d in t.shape)
            if t.role and t.role.startswith("index_into:"):
                n = sizes[t.role.split(":", 1)[1]]
                item[t.name] = rng.integers(0, max(n, 1), size=shape).astype(t.dtype)
            elif t.dtype == "bool":
                item[t.name] = rng.random(shape) < 0.4
            elif np.issubdtype(np.dtype(t.dtype), np.integer):
                item[t.name] = rng.integers(0, 4, size=shape).astype(t.dtype)
            else:
                item[t.name] = rng.normal(size=shape).astype(t.dtype)
        items.append(item)
        leg = {h.name: rng.random(actions.head_shape(hi, sizes)) < 0.6
               for hi, h in enumerate(actions.heads)}
        last = actions.heads[-1].name
        leg[last].reshape(-1)[0] = True
        legal.append(leg)
    return items, legal


def _batch(case, seed=0, view="privileged"):
    schema, actions, sizes_list = CASES[case] if isinstance(case, str) else case
    items, legal = _items(schema, actions, sizes_list, seed)
    if view == "infoset":
        priv = {t.name for t in schema.tensors if t.role == "privileged"}
        items = [{k: v for k, v in it.items() if k not in priv} for it in items]
    batch, sizes = collate(schema, items, view=view, legal=legal, actions=actions)
    return items, legal, batch, sizes


def _build(case, cfg=SMALL, seed=0, streams=STREAMS):
    schema, actions, _ = CASES[case]
    torch.manual_seed(seed)
    return build_model(schema, actions, streams, cfg).eval()


def _dirty(schema, batch):
    """Garbage in every padded position (NaN floats, huge ints, set bits)."""
    out = dict(batch)
    for t in schema.tensors:
        if t.name not in batch:
            continue
        axes = [(p, d) for p, d in enumerate(t.shape) if isinstance(d, str)]
        if not axes:
            continue
        arr = np.array(batch[t.name], copy=True)
        valid = np.ones(arr.shape[:2 + max(p for p, _ in axes)], dtype=bool)
        for p, d in axes:
            m = batch[f"{d}_mask"]
            shape = [m.shape[0]] + [1] * (valid.ndim - 1)
            shape[1 + p] = m.shape[1]
            valid = valid & m.reshape(shape)
        pad = ~valid
        if arr.dtype.kind == "f":
            arr[pad] = np.nan
        elif arr.dtype == bool:
            arr[pad] = True
        else:
            arr[pad] = 77 if (t.role or "").startswith("index_into:") else 3
        out[t.name] = arr
    return out


def _own(actions, hi, sizes, i):
    return actions.head_shape(hi, {a: v[i] for a, v in sizes.items()})


# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", sorted(CASES))
def test_shapes_and_contract(case):
    schema, actions, _ = CASES[case]
    m = _build(case)
    assert isinstance(m, ReferenceTrunk)
    _, _, batch, _ = _batch(case)
    with torch.no_grad():
        out = m(batch, embeddings=True)
    check_outputs(out, batch, actions, m.streams, m.value_family, m.value_params)
    B = len(CASES[case][2])
    assert set(out["privileged_value_logits"]) == {"win", "score"}
    assert out["embeddings"]["privileged"].shape == (B, 32)
    pv = PolicyValue(m, actions, STREAMS).eval()
    with torch.no_grad():
        o = pv(batch)
    assert torch.allclose(o["flat_probs"].sum(1), torch.ones(B), atol=1e-5)
    if case == "grid":
        assert out["logits"]["place"].shape == (B, 3, 4, 2)
        assert out["embeddings"]["board"].shape == (B, 3, 4, 32)
        assert m.rect_rel == (("unit_on", "unit", "hex", 1),)
    else:
        assert m.index_into == (("edge_ends", "edge", "node", 2),)
        assert m.square_rel["node"] == (("adj", "node", "node", 8),)
    print(f"{case}: {param_count(m)} parameters")
    # infoset view: no privileged outputs, same logits
    _, _, ib, _ = _batch(case, view="infoset")
    with torch.no_grad():
        oi = m(ib)
    assert "privileged_value_logits" not in oi
    for h in out["logits"]:
        assert torch.equal(out["logits"][h], oi["logits"][h])


@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("case", sorted(CASES))
def test_padding_invariance(case, variant):
    """item alone == the item inside a padded batch for every head, value
    and privileged value; garbage in padded rows / index rows / relation
    cells changes nothing."""
    schema, actions, _ = CASES[case]
    m = _build(case, VARIANTS[variant])
    with torch.no_grad():                       # make relation tables non-trivial
        for n, p in m.named_parameters():
            if "rel" in n and "table" in n:
                p.normal_()
    items, legal, batch, sizes = _batch(case, seed=1)
    dirty = _dirty(schema, batch)
    with torch.no_grad():
        full, full_dirty = m(batch), m(dirty)
        for i, item in enumerate(items):
            one, _ = collate(schema, [item], view="privileged", legal=[legal[i]],
                             actions=actions)
            alone = m(one)
            for hi, h in enumerate(actions.heads):
                own = _own(actions, hi, sizes, i)
                sl = (i,) + tuple(slice(0, n) for n in own)
                ref = alone["logits"][h.name][(0,) + tuple(slice(0, n) for n in own)]
                assert torch.allclose(full["logits"][h.name][sl], ref, atol=1e-5), h.name
                assert torch.allclose(full_dirty["logits"][h.name][sl], ref, atol=1e-5)
            for key in ("value_logits", "privileged_value_logits"):
                for s in m.streams:
                    v = alone[key][s][0]
                    assert torch.allclose(full[key][s][i], v, atol=1e-5), (key, s)
                    assert torch.allclose(full_dirty[key][s][i], v, atol=1e-5)
    for h in actions.heads:
        assert torch.isfinite(full_dirty["logits"][h.name]).all()


def test_zero_size_items():
    """Empty hand everywhere (width 1, all False), no opponent cards, an item
    with no edges (index_into over nothing): finite, padded cells 0."""
    case = (FULL_SCHEMA, FULL_ACTIONS,
            [{"node": 5, "edge": 0, "hand": 0, "opp_card": 0},
             {"node": 2, "edge": 3, "hand": 0, "opp_card": 0}])
    _, _, batch, _ = _batch(case, seed=3)
    assert not batch["hand_mask"].any() and not batch["opp_card_mask"].any()
    torch.manual_seed(0)
    m = build_model(FULL_SCHEMA, FULL_ACTIONS, STREAMS, SMALL).eval()
    with torch.no_grad():
        out = m(batch)
        o = PolicyValue(m, FULL_ACTIONS, STREAMS)(batch)
    check_outputs(out, batch, FULL_ACTIONS, m.streams, m.value_family, m.value_params)
    assert (out["logits"]["discard"] == 0).all()
    assert (out["logits"]["claim"][0] == 0).all()
    assert torch.isfinite(o["flat_logp"]).all()
    for s in m.streams:
        assert torch.isfinite(out["privileged_value_logits"][s]).all()


@pytest.mark.parametrize("case", sorted(CASES))
def test_privileged_permutation_leaves_logits_identical(case):
    """T13 model part: permute / rescale the privileged inputs -> policy
    logits and values bit-identical, privileged values change."""
    schema, actions, _ = CASES[case]
    m = _build(case)
    _, _, batch, _ = _batch(case, seed=4)
    perm = dict(batch)
    for name in m.privileged_tensors:
        perm[name] = batch[name][::-1].copy() * 7.0 + 1.0
    with torch.no_grad():
        a, b = m(batch), m(perm)
    for h in a["logits"]:
        assert torch.equal(a["logits"][h], b["logits"][h])
    for s in m.streams:
        assert torch.equal(a["value_logits"][s], b["value_logits"][s])
        assert not torch.equal(a["privileged_value_logits"][s],
                               b["privileged_value_logits"][s])


def test_privileged_gradients():
    """A privileged loss trains the critic AND the trunk (no detach); policy
    logits never depend on a privileged tensor (zero grad w.r.t. it)."""
    m = _build("full").train()
    _, _, batch, _ = _batch("full", seed=5)
    tb = {k: torch.as_tensor(v) for k, v in batch.items()}
    opp = tb["opp_x"].clone().requires_grad_(True)
    tb["opp_x"] = opp
    out = m(tb)
    lp = sum(z.sum() for z in out["logits"].values())
    (g_opp,) = torch.autograd.grad(lp, opp, allow_unused=True, retain_graph=True)
    assert g_opp is None or not g_opp.abs().any()
    m.zero_grad()
    out["privileged_value_logits"]["win"].sum().backward()
    names = {n for n, p in m.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    assert any(n.startswith("priv_stem.") for n in names)
    assert any(n.startswith("critic_in.") for n in names)
    assert any(n.startswith("stem.") for n in names)        # flows into the trunk
    assert not any(n.startswith("readout.policy") for n in names)


def test_relation_and_index_change_outputs():
    """The roles are wired: with non-zero relation tables, changing adj (or
    unit_on) changes the logits; changing edge_ends changes them too."""
    for case, keys in (("full", ("adj", "edge_ends")), ("grid", ("unit_on",))):
        m = _build(case)
        with torch.no_grad():
            for n, p in m.named_parameters():
                if "rel" in n and "table" in n:
                    p.normal_()
        _, _, batch, _ = _batch(case, seed=6)
        with torch.no_grad():
            base = m(batch)
            for k in keys:
                alt = dict(batch)
                arr = np.array(batch[k], copy=True)
                if arr.dtype == bool:
                    arr = ~arr
                elif k == "edge_ends":
                    arr = arr[:, :, ::-1].copy()
                    arr[0, 0] = (arr[0, 0] + 1) % 6
                else:
                    arr = (arr + 1) % 4
                alt[k] = arr
                o = m(alt)
                assert any(not torch.allclose(base["logits"][h], o["logits"][h])
                           for h in base["logits"]), (case, k)


def test_schema_errors():
    def schema(*extra, base=FULL_SCHEMA.tensors[:2]):
        return TensorSchema(axes=FULL_SCHEMA.axes, tensors=tuple(base) + tuple(extra))
    acts = ActionSchema(heads=(HeadSpec("draw", "fixed", (2,), source="global"),))
    with pytest.raises(SchemaError, match="not an entity set"):
        build_model(schema(TensorSpec("r", ("node", "hand"), "uint8",
                                      role="relation:node->hand")), acts, STREAMS, SMALL)
    with pytest.raises(SchemaError, match="expected"):
        build_model(schema(TensorSpec("r", ("edge", "node"), "uint8",
                                      role="relation:node->edge")), acts, STREAMS, SMALL)
    with pytest.raises(SchemaError, match="exactly one entity set"):
        build_model(schema(TensorSpec("i", ("edge", 2), "int32", role="index_into:hand")),
                    acts, STREAMS, SMALL)
    two = (TensorSpec("a", ("node", 2), role="entities:a"),
           TensorSpec("b", ("node", 2), role="entities:b"),
           TensorSpec("i", ("edge", 2), "int32", role="index_into:node"),
           TensorSpec("e", ("edge", 2), role="entities:e"))
    with pytest.raises(SchemaError, match="exactly one entity set"):
        build_model(schema(base=two), acts, STREAMS, SMALL)
    with pytest.raises(SchemaError, match="clash"):
        build_model(TensorSchema(axes=(AxisSpec("H"), AxisSpec("W")), tensors=(
            TensorSpec("p", ("H", "W", 2), role="grid:x"),
            TensorSpec("q", ("H", 2), role="entities:x"))), acts, STREAMS, SMALL)
    bad_grid = ActionSchema(heads=(HeadSpec("g", "grid", ("W", "H"), source="board"),))
    with pytest.raises(SchemaError, match="spans"):
        build_model(GRID_SCHEMA, bad_grid, STREAMS, SMALL)
    not_grid = ActionSchema(heads=(HeadSpec("g", "grid", ("unit", 2), source="unit"),))
    with pytest.raises(SchemaError, match="not a grid"):
        build_model(GRID_SCHEMA, not_grid, STREAMS, SMALL)
    m = _build("full")
    _, _, batch, _ = _batch("full")
    part = {k: v for k, v in batch.items() if k != "opp_x"}
    part.pop("opp_card_mask")
    assert not m.has_privileged(part)
    m.privileged_tensors = ("opp_x", "other")             # a partial view is refused
    with pytest.raises(SchemaError, match="part of the privileged view"):
        m.has_privileged(batch)


def test_int_dim_grid_and_relation_forces_attention():
    """A grid with fixed int dims (no axis masks) works; a square relation
    uses a SetBlock even with self_attention=False."""
    schema = TensorSchema(axes=(AxisSpec("node"),), tensors=(
        TensorSpec("board", (3, 4, 2), role="grid:board"),
        TensorSpec("n", ("node", 2), role="entities:node"),
        TensorSpec("adj", ("node", "node"), "bool", role="relation:node->node")))
    acts = ActionSchema(heads=(HeadSpec("p", "pointer", ("node",), source="node"),))
    torch.manual_seed(0)
    m = build_model(schema, acts, STREAMS, ModelConfig(dim=8, heads=2, blocks=1,
                                                       self_attention=False)).eval()
    assert type(m.blocks[0]["sets"]["node"]).__name__ == "SetBlock"
    rng = np.random.default_rng(0)
    items = [{"board": rng.normal(size=(3, 4, 2)).astype("float32"),
              "n": rng.normal(size=(k, 2)).astype("float32"),
              "adj": rng.random((k, k)) < 0.5} for k in (2, 3)]
    batch, _ = collate(schema, items)
    with torch.no_grad():
        out = m(batch, embeddings=True)
    assert out["embeddings"]["board"].shape == (2, 3, 4, 8)
    assert out["logits"]["p"].shape == (2, 3)


def test_float_relation_rejected():
    schema = TensorSchema(axes=(AxisSpec("node"),), tensors=(
        TensorSpec("n", ("node", 2), role="entities:node"),
        TensorSpec("r", ("node", "node"), "float32", role="relation:node->node")))
    acts = ActionSchema(heads=(HeadSpec("p", "pointer", ("node",), source="node"),))
    with pytest.raises(SchemaError, match="bit codes"):
        build_model(schema, acts, STREAMS, SMALL)


@pytest.mark.parametrize("case", list(CASES))
def test_block_stats_cover_relations_and_grids(case):
    m = _build(case)
    _, _, batch, _ = _batch(case)
    with torch.no_grad():
        clean = m(batch, token_streams=True)["trunk_stats"]
        dirty = m(_dirty(CASES[case][0], batch), token_streams=True)["trunk_stats"]
    assert list(clean) == ["1", "2"]
    related = {s for _, a, b, _ in m.rect_rel for s in (a, b)}
    assert related == ({"unit", "hex"} if case == "grid" else set())
    for blk, streams in clean.items():
        assert set(streams) == {"global", *m.set_names, *m.grid_names}
        for s, d in streams.items():
            want = {"resid", "bridge_entropy"}
            for kind, has in (("bridge", s != "global"), ("self", s in m.set_names),
                              ("relation", s in related)):
                want |= {f"{kind}_entropy", f"{kind}_query_diff"} if has else set()
            assert set(d) == want, s
            for k, v in d.items():                     # padding changes nothing
                assert v.shape == (3,)
                assert torch.allclose(v, dirty[blk][s][k], atol=1e-5, equal_nan=True), (s, k)


@pytest.mark.slow
def test_forward_budget_full_worked_example():
    """CPU forward of batch 256 on the FULL worked example (relations,
    index_into, privileged): recorded, not asserted."""
    rng = np.random.default_rng(0)
    sizes = [{"node": int(rng.integers(30, 45)), "edge": int(rng.integers(70, 96)),
              "hand": int(rng.integers(0, 8)), "opp_card": int(rng.integers(0, 8))}
             for _ in range(256)]
    _, _, batch, _ = _batch((FULL_SCHEMA, FULL_ACTIONS, sizes))
    torch.manual_seed(0)
    m = build_model(FULL_SCHEMA, FULL_ACTIONS, STREAMS).eval()
    tb = {k: torch.as_tensor(v) for k, v in batch.items()}
    with torch.no_grad():
        m(tb)
        t0 = time.perf_counter()
        for _ in range(3):
            m(tb)
        ms = (time.perf_counter() - t0) / 3 * 1000
    print(f"full worked example B=256 forward: {ms:.1f} ms, {param_count(m)} params")

"""Reference trunk + build_model.

Schemas: the real Goofspiel encoder (fixed and pointer actions), Kuhn- and
Leduc-like schemas built inline (streams win/chips), and a worked example
(nodes, edges, a hand) without relations, grids or privileged tensors
(test_trunk_ext.py covers those)."""

import json
import sys
import time

import numpy as np
import pytest
import torch
from torch import nn

from bgrl.core.batching import collate
from bgrl.core.config import from_dict, to_dict
from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.game import StreamSpec
from bgrl.core.schema import ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec
from bgrl.core.schema import schema_hash as core_schema_hash
from bgrl.games import goofspiel as G
from bgrl.nn.model import (ModelConfig, build_for_game, build_model, check_outputs,
                           param_count)
from bgrl.nn.trunk import ReferenceTrunk, build_reference_model
from bgrl.nn.wrap import PolicyValue

SMALL = ModelConfig(dim=32, blocks=2, heads=4)
VARIANTS = {
    "default": SMALL,
    "plain": ModelConfig(dim=16, blocks=1, heads=2, sum_pool=False,
                         self_attention=False, head_layers=1),
}

WIN_CHIPS = (StreamSpec("win", "prob"), StreamSpec("chips", "real"))

KUHN_SCHEMA = TensorSchema(tensors=(TensorSpec("obs", (11,), role="global"),))
KUHN_ACTIONS = ActionSchema(heads=(HeadSpec("act", "fixed", (2,), source="global"),))

LEDUC_SCHEMA = TensorSchema(tensors=(
    TensorSpec("obs", (30,), role="global"),
    TensorSpec("rules", (2,), static=True, role="global"),
))
LEDUC_ACTIONS = ActionSchema(heads=(HeadSpec("act", "fixed", (3,), source="global"),))

WORKED_SCHEMA = TensorSchema(
    axes=(AxisSpec("node"), AxisSpec("edge"), AxisSpec("hand")),
    tensors=(
        TensorSpec("node_x", ("node", 12), "float32", store_dtype="float16",
                   role="entities:node"),
        TensorSpec("edge_x", ("edge", 8), "float32", role="entities:edge"),
        TensorSpec("hand_x", ("hand", 9), "float32", role="entities:hand"),
        TensorSpec("global", (20,), "float32", role="global"),
    ))
WORKED_ACTIONS = ActionSchema(heads=(
    HeadSpec("claim", "pointer", ("edge",), source="edge"),
    HeadSpec("discard", "pointer", ("hand",), source="hand"),
    HeadSpec("draw", "fixed", (6,), source="global")))
WORKED_STREAMS = (StreamSpec("win", "prob"),)

# the full worked example (relations, index_into, privileged)
FULL_SCHEMA = TensorSchema(
    axes=(AxisSpec("node"), AxisSpec("edge"), AxisSpec("hand"), AxisSpec("opp_card")),
    tensors=WORKED_SCHEMA.tensors + (
        TensorSpec("edge_ends", ("edge", 2), "int32", static=True, role="index_into:node"),
        TensorSpec("adj", ("node", "node"), "uint8", static=True,
                   role="relation:node->node"),
        TensorSpec("opp_x", ("opp_card", 9), "float32", role="privileged"),
    ))
PRIV_SCHEMA = TensorSchema(
    axes=WORKED_SCHEMA.axes + (AxisSpec("opp_card"),),
    tensors=WORKED_SCHEMA.tensors + (
        TensorSpec("opp_x", ("opp_card", 9), "float32", role="privileged"),))

# no global tensor: the global token is a learned constant
ENT_SCHEMA = TensorSchema(axes=(AxisSpec("hand"),), tensors=(
    TensorSpec("hand_x", ("hand", 3), role="entities:hand"),
    TensorSpec("hand_y", ("hand", 2, 2), role="entities:hand"),   # concatenated on features
))
ENT_ACTIONS = ActionSchema(heads=(HeadSpec("play", "pointer", ("hand",), source="hand"),))

CASES = {
    # name: (schema, actions, streams, per-item axis sizes)
    "goofspiel": (G.SCHEMA, G.ACTIONS_FIXED, G.GOOFSPIEL.streams,
                  [{"hand": n} for n in (6, 3, 1, 0)]),
    "goofspiel_ptr": (G.SCHEMA, G.ACTIONS_PTR, G.GOOFSPIEL.streams,
                      [{"hand": n} for n in (6, 3, 1, 2)]),
    "kuhn": (KUHN_SCHEMA, KUHN_ACTIONS, WIN_CHIPS, [{}, {}, {}]),
    "leduc": (LEDUC_SCHEMA, LEDUC_ACTIONS, WIN_CHIPS, [{}, {}, {}]),
    "worked": (WORKED_SCHEMA, WORKED_ACTIONS, WORKED_STREAMS,
               [{"node": 36, "edge": 78, "hand": 7}, {"node": 44, "edge": 95, "hand": 0},
                {"node": 3, "edge": 1, "hand": 2}]),
    "entities_only": (ENT_SCHEMA, ENT_ACTIONS, WORKED_STREAMS,
                      [{"hand": 4}, {"hand": 1}, {"hand": 2}]),
}


# ---------------------------------------------------------------------------
# helpers
def _items(schema, actions, sizes_list, seed=0, view="infoset"):
    rng = np.random.default_rng(seed)
    items, legal = [], []
    for sizes in sizes_list:
        item = {}
        for t in schema.tensors_for(view):
            shape = tuple(sizes[d] if isinstance(d, str) else d for d in t.shape)
            if np.issubdtype(np.dtype(t.dtype), np.integer):
                item[t.name] = rng.integers(0, 2, size=shape).astype(t.dtype)
            else:
                item[t.name] = rng.normal(size=shape).astype(t.dtype)
        items.append(item)
        leg = {}
        for hi, h in enumerate(actions.heads):
            m = rng.random(actions.head_shape(hi, sizes)) < 0.6
            leg[h.name] = m
        if not any(m.any() for m in leg.values()):
            first = actions.heads[-1].name
            leg[first].reshape(-1)[0] = True
        legal.append(leg)
    return items, legal


def _batch(case, seed=0, view="infoset"):
    schema, actions, _, sizes_list = CASES[case] if isinstance(case, str) else case
    items, legal = _items(schema, actions, sizes_list, seed, view)
    batch, sizes = collate(schema, items, view=view, legal=legal, actions=actions)
    return items, legal, batch, sizes


def _build(case, cfg=SMALL, seed=0):
    schema, actions, streams, _ = CASES[case]
    torch.manual_seed(seed)
    m = build_model(schema, actions, streams, cfg)
    return m.eval()


def _own(actions, hi, sizes, i):
    return actions.head_shape(hi, {a: v[i] for a, v in sizes.items()})


# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", sorted(CASES))
def test_shapes_and_contract(case):
    schema, actions, streams, _ = CASES[case]
    m = _build(case)
    assert isinstance(m, ReferenceTrunk)
    _, _, batch, _ = _batch(case)
    with torch.no_grad():
        out = m(batch)
    check_outputs(out, batch, actions, m.streams, m.value_family)
    m.check_outputs(out, batch)
    B = len(CASES[case][3])
    for hi, h in enumerate(actions.heads):
        assert out["logits"][h.name].shape[0] == B
    for s in m.streams:
        assert out["value_logits"][s].shape == (B,)
    # end to end through the wrapper: one joint distribution per row
    pv = PolicyValue(m, actions, streams).eval()
    with torch.no_grad():
        o = pv(batch)
    tot = o["flat_probs"].sum(dim=1)
    assert torch.allclose(tot, torch.ones_like(tot), atol=1e-5)
    print(f"{case}: {param_count(m)} parameters")


@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("case", sorted(CASES))
def test_padding_invariance(case, variant):
    """item alone == the item inside a padded batch, for every head and value;
    garbage (NaN / huge) in padded rows changes nothing."""
    schema, actions, streams, _ = CASES[case]
    m = _build(case, VARIANTS[variant])
    items, legal, batch, sizes = _batch(case, seed=1)
    dirty = dict(batch)
    for t in schema.tensors_for("infoset"):
        axes = [d for d in t.shape if isinstance(d, str)]
        if not axes:
            continue
        arr = np.array(batch[t.name], copy=True)
        pad = ~batch[f"{axes[0]}_mask"]
        arr[pad] = np.nan if arr.dtype.kind == "f" else 1
        dirty[t.name] = arr
    with torch.no_grad():
        full = m(batch)
        full_dirty = m(dirty)
        for i, item in enumerate(items):
            one, _ = collate(schema, [item], legal=[legal[i]], actions=actions)
            alone = m(one)
            for hi, h in enumerate(actions.heads):
                own = _own(actions, hi, sizes, i)
                sl = (i,) + tuple(slice(0, n) for n in own)
                ref = alone["logits"][h.name][(0,) + tuple(slice(0, n) for n in own)]
                assert torch.allclose(full["logits"][h.name][sl], ref, atol=1e-5), h.name
                assert torch.allclose(full_dirty["logits"][h.name][sl], ref, atol=1e-5)
            for s in m.streams:
                v = alone["value_logits"][s][0]
                assert torch.allclose(full["value_logits"][s][i], v, atol=1e-5), s
                assert torch.allclose(full_dirty["value_logits"][s][i], v, atol=1e-5)
    for h in actions.heads:
        assert torch.isfinite(full_dirty["logits"][h.name]).all()


def test_zero_size_items():
    """Every hand empty (width padded to 1, mask all False), one item with no
    edges at all: finite outputs, padded pointer cells exactly 0, and the
    wrapper puts no mass there."""
    case = (WORKED_SCHEMA, WORKED_ACTIONS, WORKED_STREAMS,
            [{"node": 5, "edge": 0, "hand": 0}, {"node": 2, "edge": 3, "hand": 0}])
    items, legal, batch, _ = _batch(case, seed=3)
    assert batch["hand_x"].shape[1] == 1 and not batch["hand_mask"].any()
    torch.manual_seed(0)
    m = build_model(WORKED_SCHEMA, WORKED_ACTIONS, WORKED_STREAMS, SMALL).eval()
    with torch.no_grad():
        out = m(batch)
        o = PolicyValue(m, WORKED_ACTIONS, WORKED_STREAMS)(batch)
    check_outputs(out, batch, WORKED_ACTIONS, m.streams, m.value_family)
    assert (out["logits"]["discard"] == 0).all()
    assert (out["logits"]["claim"][0] == 0).all()
    assert (o["probs"]["discard"] == 0).all()
    assert torch.isfinite(o["flat_logp"]).all()


def test_privileged_never_read_and_full_example_builds():
    torch.manual_seed(0)
    m = build_model(PRIV_SCHEMA, WORKED_ACTIONS, WORKED_STREAMS, SMALL).eval()
    assert m.privileged_tensors == ("opp_x",)
    case = (PRIV_SCHEMA, WORKED_ACTIONS, WORKED_STREAMS,
            [{"node": 4, "edge": 5, "hand": 2, "opp_card": 3},
             {"node": 2, "edge": 1, "hand": 0, "opp_card": 1}])
    _, _, batch, _ = _batch(case, seed=4, view="privileged")
    perm = dict(batch)
    perm["opp_x"] = batch["opp_x"][::-1, ::-1].copy() * 7.0
    with torch.no_grad():
        a, b = m(batch), m(perm)
    for h in a["logits"]:
        assert torch.equal(a["logits"][h], b["logits"][h])
    # the full worked example builds (tests in test_trunk_ext.py);
    # a grid head needs a grid stream
    assert build_model(FULL_SCHEMA, WORKED_ACTIONS, WORKED_STREAMS, SMALL).index_into
    grid_actions = ActionSchema(heads=(HeadSpec("move", "grid", ("hand", 2), source="hand"),))
    with pytest.raises(SchemaError, match="not a grid"):
        build_model(WORKED_SCHEMA, grid_actions, WORKED_STREAMS, SMALL)


def test_head_validation():
    bad_src = ActionSchema(heads=(HeadSpec("p", "pointer", ("hand",), source="edge"),))
    with pytest.raises(SchemaError, match="axis"):
        build_model(WORKED_SCHEMA, bad_src, WORKED_STREAMS, SMALL)
    no_set = ActionSchema(heads=(HeadSpec("p", "pointer", ("hand",), source="cards"),))
    with pytest.raises(SchemaError, match="not an entity set"):
        build_model(WORKED_SCHEMA, no_set, WORKED_STREAMS, SMALL)
    with pytest.raises(ConfigError, match="unknown value family"):
        build_model(KUHN_SCHEMA, KUHN_ACTIONS, WIN_CHIPS,
                    ModelConfig(dim=8, heads=2, value_family={"chips": "gaussian"}))
    with pytest.raises(ConfigError, match="unknown streams"):
        build_model(KUHN_SCHEMA, KUHN_ACTIONS, WIN_CHIPS,
                    ModelConfig(dim=8, heads=2, value_family={"nope": "real_scalar"}))


def test_seat_head_on_global():
    actions = ActionSchema(heads=(HeadSpec("act", "fixed", (2,), source="global"),
                                  HeadSpec("target", "seat")), max_seats=4)
    torch.manual_seed(0)
    m = build_model(KUHN_SCHEMA, actions, WIN_CHIPS, SMALL).eval()
    _, _, batch, _ = _batch((KUHN_SCHEMA, actions, WIN_CHIPS, [{}, {}]))
    with torch.no_grad():
        out = m(batch)
    assert out["logits"]["target"].shape == (2, 3)
    check_outputs(out, batch, actions, m.streams, m.value_family)


def test_build_for_game_metadata():
    m = build_for_game(G.GOOFSPIEL, SMALL)
    enc = G.GOOFSPIEL.encoder
    assert m.schema_hash == core_schema_hash(enc.schema, enc.actions, enc.encoder_version)
    assert m.builder == "bgrl.nn.trunk:build_reference_model"
    cfg = json.loads(m.builder_config)
    assert cfg["dim"] == 32 and cfg["blocks"] == 2
    assert from_dict(ModelConfig, cfg) == SMALL
    assert m.heads == ("bid",)
    assert m.streams == ("win", "margin")
    assert m.value_family == {"win": "sigmoid_scalar", "margin": "real_scalar"}
    assert m.privileged_tensors == ("opp_bids",)
    assert set(m.global_tensors) == {"global", "rules"}
    pv = PolicyValue(m, enc.actions, G.GOOFSPIEL.streams)
    assert pv.value_family == m.value_family
    # build_model without encoder_version: no guessed hash
    assert build_model(enc.schema, enc.actions, G.GOOFSPIEL.streams, SMALL).schema_hash is None


def _custom_builder(schema, actions, streams, cfg):
    return nn.Linear(1, 1)


def test_builder_resolution():
    m = build_model(KUHN_SCHEMA, KUHN_ACTIONS, WIN_CHIPS,
                    ModelConfig(builder=f"{__name__}:_custom_builder"))
    assert m.builder.endswith(":_custom_builder")
    assert m.heads == ("act",) and m.streams == ("win", "chips")
    assert m.value_family == {"win": "sigmoid_scalar", "chips": "real_scalar"}
    with pytest.raises(ConfigError):
        build_model(KUHN_SCHEMA, KUHN_ACTIONS, WIN_CHIPS,
                    ModelConfig(builder="bgrl.nn.nope:fn"))
    with pytest.raises(ConfigError):
        build_model(KUHN_SCHEMA, KUHN_ACTIONS, WIN_CHIPS,
                    ModelConfig(builder="bgrl.nn.trunk:missing"))
    assert sys.modules[__name__]._custom_builder is _custom_builder


def test_model_config():
    cfg = ModelConfig()
    assert (cfg.dim, cfg.blocks, cfg.head_layers, cfg.heads) == (128, 3, 2, 4)
    assert from_dict(ModelConfig, to_dict(cfg)) == cfg
    with pytest.raises(ConfigError):
        ModelConfig(dim=30, heads=4)
    with pytest.raises(ConfigError):
        ModelConfig(builder="no_colon")
    with pytest.raises(ConfigError, match="unknown keys"):          # AuxSpec
        ModelConfig(dim=8, heads=2, aux=[{"name": "x", "colour": 1}])
    with pytest.raises(ConfigError, match="source"):
        build_reference_model(KUHN_SCHEMA, KUHN_ACTIONS, WIN_CHIPS,
                              ModelConfig(dim=8, heads=2, aux=[{"name": "x", "source": "hand"}]))


def test_self_attn_max_guard_and_embeddings():
    torch.manual_seed(0)
    m = build_model(WORKED_SCHEMA, WORKED_ACTIONS, WORKED_STREAMS,
                    ModelConfig(dim=16, blocks=1, heads=2, self_attn_max=10)).eval()
    _, _, small, _ = _batch((WORKED_SCHEMA, WORKED_ACTIONS, WORKED_STREAMS,
                             [{"node": 3, "edge": 4, "hand": 2}]))
    with torch.no_grad():
        out = m(small, embeddings=True)
    emb = out["embeddings"]
    assert set(emb) == {"global", "node", "edge", "hand"}
    assert emb["global"].shape == (1, 16) and emb["edge"].shape == (1, 4, 16)
    assert "embeddings" not in m(small)
    _, _, wide, _ = _batch((WORKED_SCHEMA, WORKED_ACTIONS, WORKED_STREAMS,
                            [{"node": 11, "edge": 4, "hand": 2}]))
    with pytest.raises(ConfigError, match="self_attn_max"):
        m(wide)


def test_gradients_reach_every_parameter():
    torch.manual_seed(0)
    """With embeddings in the loss every parameter gets a finite gradient.
    (Without them, the last block's writes to a set no head reads, 'node'
    here, and its out_norm get none.)"""
    m = build_model(WORKED_SCHEMA, WORKED_ACTIONS, WORKED_STREAMS, SMALL).train()
    m.emit_embeddings = True
    _, _, batch, _ = _batch("worked", seed=5)
    o = PolicyValue(m, WORKED_ACTIONS, WORKED_STREAMS)(batch)
    # Random weights on the legal moves' log-probabilities. With weights p
    # (the policy itself) the gradient on the logits, p * (1 - sum p), is
    # zero up to rounding.
    w = o["flat_probs"].detach() * torch.rand(o["flat_probs"].shape)
    loss = -(o["flat_logp"] * w).sum() + o["value_raw"]["win"].pow(2).sum()
    for t in o["embeddings"].values():
        loss = loss + (t * torch.linspace(-1, 1, t.shape[-1])).sum()
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing, missing
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
    zero = [n for n, p in m.named_parameters() if not p.grad.abs().sum() > 0]
    assert not zero, zero


def _goofspiel_real_batch(seed=0):
    """Real encoder items from mid-game states (3 seats, 6 cards)."""
    enc = G.ENCODER
    items, legal, chosen = [], [], []
    rng = np.random.default_rng(seed)
    for k in range(12):
        st = G.new_state({"num_players": 3, "n_cards": 6}, seed + k)
        for _ in range(int(rng.integers(0, 8))):
            if st.is_terminal():
                break
            st.apply(int(rng.choice(st.legal_moves())))
        if st.is_terminal():
            continue
        p = st.current_player
        items.append(enc.encode(st, p))
        head, flat = enc.legal_cells(st, p)
        m = np.zeros(G.K_MAX, dtype=bool)
        m[flat] = True
        legal.append({"bid": m})
        chosen.append(int(rng.choice(flat)))
    batch, _ = collate(enc.schema, items, legal=legal, actions=enc.actions)
    return batch, np.asarray(chosen)


def test_goofspiel_trains():
    """Small-scale training check: a few Adam steps on fixed rows
    fit value targets and push pi(chosen) up."""
    torch.manual_seed(0)
    cfg = ModelConfig(dim=32, blocks=1, heads=4)
    m = build_for_game(G.GOOFSPIEL, cfg).train()
    pv = PolicyValue(m, G.GOOFSPIEL.encoder.actions, G.GOOFSPIEL.streams)
    batch, chosen = _goofspiel_real_batch()
    B = len(chosen)
    y = torch.as_tensor(np.random.default_rng(1).integers(0, 2, B), dtype=torch.float32)
    idx = torch.as_tensor(chosen)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    bce = nn.BCEWithLogitsLoss()
    first = last = None
    for _ in range(80):
        o = pv(batch)
        lp = o["logp"]["bid"].gather(1, idx[:, None]).squeeze(1)
        loss = bce(o["value_raw"]["win"], y) - lp.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = loss.item() if first is None else first
        last = loss.item()
    with torch.no_grad():
        o = pv(batch)
    p_chosen = o["probs"]["bid"].gather(1, idx[:, None]).squeeze(1)
    assert last < 0.25 * first
    assert float(p_chosen.min()) > 0.8
    assert float(bce(o["value_raw"]["win"], y)) < 0.1


@pytest.mark.slow
def test_forward_budget_worked_example():
    """CPU forward of batch 256 on the worked example: budget 50 ms at the
    default config (recorded, not asserted on slow machines)."""
    rng = np.random.default_rng(0)
    sizes = [{"node": int(rng.integers(30, 45)), "edge": int(rng.integers(70, 96)),
              "hand": int(rng.integers(0, 8))} for _ in range(256)]
    _, _, batch, _ = _batch((WORKED_SCHEMA, WORKED_ACTIONS, WORKED_STREAMS, sizes))
    torch.manual_seed(0)
    m = build_model(WORKED_SCHEMA, WORKED_ACTIONS, WORKED_STREAMS).eval()
    tb = {k: torch.as_tensor(v) for k, v in batch.items()}
    with torch.no_grad():
        m(tb)
        t0 = time.perf_counter()
        for _ in range(3):
            m(tb)
        ms = (time.perf_counter() - t0) / 3 * 1000
    print(f"worked example B=256 forward: {ms:.1f} ms, {param_count(m)} params")

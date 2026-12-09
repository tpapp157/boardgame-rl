"""The framework wrapper PolicyValue."""

import numpy as np
import pytest
import torch
from torch import nn

from bgrl.core.batching import cell_to_padded_flat, collate, sizes_of, slice_back
from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.game import StreamSpec
from bgrl.core.policy import joint_softmax_np
from bgrl.core.schema import ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec
from bgrl.nn import builders
from bgrl.nn import heads as Hd
from bgrl.nn.wrap import PolicyValue, flat_cell_index, joint_softmax

SCHEMA = TensorSchema(
    axes=(AxisSpec("H"), AxisSpec("W"), AxisSpec("hand"), AxisSpec("edge")),
    tensors=(TensorSpec("planes", ("H", "W", 3)),
             TensorSpec("hand_x", ("hand", 2)),
             TensorSpec("edge_x", ("edge", 4)),
             TensorSpec("global", (5,), role="global")))
ACTIONS = ActionSchema(heads=(
    HeadSpec("move", "grid", ("H", "W", 5), source="board"),
    HeadSpec("card", "pointer", ("hand", 2), source="hand"),
    HeadSpec("claim", "pointer", ("edge",), source="edge"),
    HeadSpec("pass", "fixed", (2,)),
    HeadSpec("target", "seat"),
), max_seats=4)
STREAMS = (StreamSpec("win", "prob"), StreamSpec("score", "real", scale=10.0))

# (H, W, hand, edge) per item; item 1 has an empty hand, item 3 is all-illegal
SIZES = [(3, 4, 2, 5), (5, 2, 0, 1), (4, 6, 3, 7), (2, 2, 1, 2)]


class Stub(nn.Module):
    """A 'model' returning preset raw outputs (the wrapper is what's tested)."""

    def __init__(self, out):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(()))
        self.out = out

    def forward(self, batch):
        return self.out


def _items(seed=0, p_legal=0.3):
    rng = np.random.default_rng(seed)
    items, legal = [], []
    for i, (h, w, n, e) in enumerate(SIZES):
        items.append({"planes": rng.random((h, w, 3), dtype=np.float32),
                      "hand_x": rng.random((n, 2), dtype=np.float32),
                      "edge_x": rng.random((e, 4), dtype=np.float32),
                      "global": rng.random(5, dtype=np.float32)})
        own = {"H": h, "W": w, "hand": n, "edge": e}
        leg = {hd.name: rng.random(ACTIONS.head_shape(hi, own)) < p_legal
               for hi, hd in enumerate(ACTIONS.heads)}
        if i == 3:
            leg = {k: np.zeros_like(v) for k, v in leg.items()}
        else:
            leg["pass"][0] = True                    # at least one legal cell
        legal.append(leg)
    return items, legal


def _setup(dtype=torch.float64, seed=0, scale=3.0):
    items, legal = _items(seed)
    nb, sizes = collate(SCHEMA, items, legal=legal, actions=ACTIONS)
    widths = {a: nb[f"{a}_mask"].shape[1] for a in sizes}
    g = torch.Generator().manual_seed(seed)
    B = len(items)
    logits = {hd.name: (torch.randn(B, *ACTIONS.head_shape(hi, widths), generator=g)
                        * scale).to(dtype)
              for hi, hd in enumerate(ACTIONS.heads)}
    # garbage in padded cells must never matter
    for hi, hd in enumerate(ACTIONS.heads):
        if hd.kind in ("grid", "pointer"):
            ex = torch.ones(logits[hd.name].shape, dtype=torch.bool)
            for pos, d in enumerate(hd.shape):
                if isinstance(d, str):
                    m = torch.as_tensor(nb[f"{d}_mask"])
                    view = [B] + [1] * (logits[hd.name].dim() - 1)
                    view[1 + pos] = m.shape[1]
                    ex = ex & m.reshape(view)
            logits[hd.name] = torch.where(ex, logits[hd.name],
                                          torch.full_like(logits[hd.name], 1e6))
    vals = {"win": torch.randn(B, generator=g).to(dtype),
            "score": torch.randn(B, generator=g).to(dtype)}
    batch = {k: torch.as_tensor(v) for k, v in nb.items()}
    return items, legal, batch, sizes, widths, logits, vals


def _wrap(logits, vals, **extra):
    return PolicyValue(Stub({"logits": logits, "value_logits": vals, **extra}),
                       ACTIONS, STREAMS)


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 1e-6)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_numpy_joint_softmax_per_item(dtype, tol, seed):
    items, legal, batch, sizes, _, logits, vals = _setup(dtype, seed)
    out = _wrap(logits, vals)(batch)
    probs_np = {k: v.numpy() for k, v in out["probs"].items()}
    lg_np = {k: v.double().numpy() for k, v in logits.items()}
    for i in range(len(items)):
        got = slice_back(ACTIONS, probs_np, sizes, i)
        own_logits = slice_back(ACTIONS, lg_np, sizes, i)
        own_legal = {k: np.asarray(v).reshape(-1) for k, v in legal[i].items()}
        want = joint_softmax_np(own_logits, own_legal)
        for name in want:
            np.testing.assert_allclose(got[name], want[name], atol=tol, rtol=0)
        total = sum(v.sum() for v in got.values())
        assert total == pytest.approx(0.0 if i == 3 else 1.0, abs=1e-6)
    # the whole padded batch against numpy's batched mode (legal incl. existence)
    leg_np = {k: v.numpy() for k, v in out["legal"].items()}
    want_b = joint_softmax_np(lg_np, leg_np, batched=True)
    for name in want_b:
        np.testing.assert_allclose(probs_np[name], want_b[name], atol=tol, rtol=0)


def test_logp_finite_probs_zero_off_legal_and_padding_never_legal():
    items, legal, batch, sizes, widths, logits, vals = _setup(torch.float32, 3)
    # a buggy legal mask marks padded cells legal: the wrapper must ignore them
    buggy = dict(batch)
    buggy["legal:card"] = torch.ones_like(batch["legal:card"])
    buggy["legal:move"] = torch.ones_like(batch["legal:move"])
    out = _wrap(logits, vals)(buggy)
    hm = batch["hand_mask"]
    assert not out["legal"]["card"][~hm].any()
    gm = builders.grid_mask(batch["H_mask"], batch["W_mask"])
    assert not out["legal"]["move"][~gm].any()
    assert (out["probs"]["card"][~hm] == 0).all()
    for name in out["probs"]:
        lp, p, lg = out["logp"][name], out["probs"][name], out["legal"][name]
        assert torch.isfinite(lp).all()
        assert (p[~lg] == 0).all()
        assert (out["masked_logits"][name][~lg] == builders.NEG).all()
        torch.testing.assert_close(lp[lg].exp(), p[lg], atol=1e-6, rtol=1e-5)
    assert torch.isfinite(out["flat_logp"]).all()
    assert out["flat_logits"].shape == out["flat_legal"].shape == out["flat_probs"].shape
    offs = out["head_offsets"]
    assert offs[0] == 0 and offs[-1] == out["flat_logits"].shape[1]
    assert len(offs) == len(ACTIONS.heads) + 1
    for hi, hd in enumerate(ACTIONS.heads):
        torch.testing.assert_close(
            out["flat_probs"][:, offs[hi]:offs[hi + 1]],
            out["probs"][hd.name].reshape(len(items), -1))


def test_all_illegal_row_zeros_not_nan():
    _, _, batch, _, _, logits, vals = _setup(torch.float32, 0)
    out = _wrap(logits, vals)(batch)
    assert out["all_illegal"].tolist() == [False, False, False, True]
    assert int(out["n_all_illegal"]) == 1
    assert (out["flat_probs"][3] == 0).all()
    assert torch.isfinite(out["flat_logp"][3]).all()
    # whole batch illegal (missing legal keys = all illegal, as in numpy)
    bare = {k: v for k, v in batch.items() if not k.startswith("legal:")}
    out = _wrap(logits, vals)(bare)
    assert int(out["n_all_illegal"]) == 4
    assert not torch.isnan(out["flat_probs"]).any() and (out["flat_probs"] == 0).all()


def test_extreme_logits_and_gradients():
    _, _, batch, _, _, logits, vals = _setup(torch.float32, 1, scale=1e4)
    logits = {k: v.clone().requires_grad_(True) for k, v in logits.items()}
    out = _wrap(logits, vals)(batch)
    assert torch.isfinite(out["flat_probs"]).all()
    assert torch.isfinite(out["flat_logp"]).all()
    # a loss over the legal support: gradients finite and 0 on illegal cells
    loss = -(out["flat_logp"] * out["flat_legal"] * out["flat_probs"].detach()).sum()
    loss.backward()
    for name, z in logits.items():
        assert torch.isfinite(z.grad).all()
        assert (z.grad[~out["legal"][name]] == 0).all()


def test_value_transforms_per_family():
    _, _, batch, _, _, logits, vals = _setup(torch.float32, 0)
    pv = _wrap(logits, vals)                      # kind defaults
    assert pv.value_family == {"win": "sigmoid_scalar", "score": "real_scalar"}
    out = pv(batch)
    torch.testing.assert_close(out["value"]["win"], torch.sigmoid(vals["win"]))
    torch.testing.assert_close(out["value"]["score"], vals["score"])
    assert out["value_raw"]["win"] is vals["win"]
    pv = PolicyValue(Stub({"logits": logits, "value_logits": vals}), ACTIONS, STREAMS,
                     value_family={"score": "sigmoid_scalar"})
    torch.testing.assert_close(pv(batch)["value"]["score"], torch.sigmoid(vals["score"]))
    for fam in ("hlgauss", "nope"):                 # hlgauss needs value_params
        with pytest.raises(ConfigError):
            PolicyValue(Stub({}), ACTIONS, STREAMS, value_family={"win": fam})
    # seat_vector has default params (test_value_family covers it)
    PolicyValue(Stub({}), ACTIONS, STREAMS, value_family={"win": "seat_vector"})
    with pytest.raises(ConfigError):
        PolicyValue(Stub({}), ACTIONS, STREAMS, value_family={"other": "real_scalar"})
    with pytest.raises(SchemaError):                # (B, bins) on a scalar family
        _wrap(logits, {"win": vals["win"], "score": torch.zeros(4, 3)})(batch)
    with pytest.raises(SchemaError):
        _wrap(logits, {"win": vals["win"]})(batch)


def test_value_family_from_reference_heads():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = Hd.Heads(ActionSchema(heads=(HeadSpec("pass", "fixed", (2,)),)),
                                  ["win", "score"], 8, value_family={"win": "real_scalar"})

    pv = PolicyValue(M(), ACTIONS, STREAMS)
    # explicit Heads families win over kind defaults (Heads defaults sigmoid)
    assert pv.value_family == {"win": "real_scalar", "score": "sigmoid_scalar"}


def test_pass_through_and_logit_checks():
    _, _, batch, _, _, logits, vals = _setup(torch.float32, 0)
    emb = {"global": torch.zeros(4, 3)}
    out = _wrap(logits, vals, embeddings=emb)(batch)
    assert out["embeddings"] is emb
    with pytest.raises(SchemaError):
        _wrap({k: v for k, v in logits.items() if k != "pass"}, vals)(batch)
    with pytest.raises(SchemaError):
        _wrap({**logits, "bogus": logits["pass"]}, vals)(batch)
    with pytest.raises(SchemaError):
        _wrap({**logits, "pass": torch.zeros(4, 3)}, vals)(batch)
    with pytest.raises(SchemaError):
        _wrap(logits, vals)({k: v for k, v in batch.items() if k != "hand_mask"})


def test_train_refuses_baked_model():
    _, _, batch, _, _, logits, vals = _setup(torch.float32, 0)
    pv = _wrap(logits, vals)
    pv.train()
    pv.eval()
    builders.mark_baked(pv.model)
    with pytest.raises(ConfigError, match="PolicyValue.train"):
        pv.train()
    pv.eval()                                    # inference use stays fine
    pv(batch)
    baked = builders.bake_copy(_wrap(logits, vals))
    with pytest.raises(ConfigError):
        baked.train()


def test_flat_cell_index():
    items, legal, batch, sizes, widths, logits, vals = _setup(torch.float64, 0)
    out = _wrap(logits, vals)(batch)
    offs = out["head_offsets"]
    rng = np.random.default_rng(5)
    chosen = []
    acts = {f"act:{hd.name}": torch.zeros_like(batch[f"legal:{hd.name}"])
            for hd in ACTIONS.heads}
    for i in range(3):                           # row 3 (all illegal) has no action
        own = sizes_of(sizes, i)
        cells = [(hi, f) for hi, hd in enumerate(ACTIONS.heads)
                 for f in np.flatnonzero(np.asarray(legal[i][hd.name]).reshape(-1))]
        hi, f = cells[int(rng.integers(len(cells)))]
        pf = cell_to_padded_flat((hi, int(f)), own, widths, ACTIONS)
        name = ACTIONS.heads[hi].name
        acts[f"act:{name}"][i].view(-1)[pf] = True
        chosen.append((hi, int(f), offs[hi] + pf))
    b2 = {**batch, **acts}
    idx = flat_cell_index(b2, offs, ACTIONS)
    assert idx.dtype == torch.long
    assert idx.tolist() == [c[2] for c in chosen] + [-1]
    probs_np = {k: v.numpy() for k, v in out["probs"].items()}
    for i, (hi, f, _) in enumerate(chosen):
        p_item = slice_back(ACTIONS, probs_np, sizes, i)[ACTIONS.heads[hi].name][f]
        assert float(out["flat_probs"][i, idx[i]]) == pytest.approx(p_item, abs=1e-12)
        assert float(out["flat_logp"][i, idx[i]].exp()) == pytest.approx(p_item, rel=1e-9)
    # names instead of the schema; two chosen cells in a row; bad offsets
    assert flat_cell_index(b2, offs, [h.name for h in ACTIONS.heads]).tolist() == idx.tolist()
    bad = {**b2, "act:pass": torch.ones_like(b2["act:pass"])}
    with pytest.raises(SchemaError):
        flat_cell_index(bad, offs, ACTIONS)
    with pytest.raises(SchemaError):
        flat_cell_index(b2, offs[:-1], ACTIONS)
    with pytest.raises(SchemaError):
        flat_cell_index(batch, offs, ACTIONS)


def test_joint_softmax_empty_support():
    z, p, lp, lz = joint_softmax(torch.zeros(2, 0), torch.zeros(2, 0, dtype=torch.bool))
    assert p.shape == (2, 0) and lz.shape == (2,)


@pytest.mark.gpu
def test_cuda_matches_cpu():
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(0.05)
    try:
        _, _, batch, _, _, logits, vals = _setup(torch.float32, 0)
        cpu = _wrap(logits, vals)(batch)
        dev = torch.device("cuda")
        gb = {k: v.to(dev) for k, v in batch.items()}
        out = _wrap({k: v.to(dev) for k, v in logits.items()},
                    {k: v.to(dev) for k, v in vals.items()})(gb)
        torch.testing.assert_close(out["flat_probs"].cpu(), cpu["flat_probs"],
                                   atol=1e-6, rtol=0)
        del out, gb
    finally:
        torch.cuda.empty_cache()

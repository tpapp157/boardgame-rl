"""Policy heads and scalar value heads."""

import pytest
import torch
from torch import nn

from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.schema import ActionSchema, HeadSpec
from bgrl.nn import heads as Hd
from bgrl.nn.builders import grid_mask

D = 16

ACTIONS = ActionSchema(heads=(
    HeadSpec("claim", "pointer", ("edge",), source="edge"),
    HeadSpec("play", "pointer", ("hand", 2), source="hand"),
    HeadSpec("draw", "fixed", (2, 3), source="global"),
    HeadSpec("move", "grid", ("row", "col"), source="board"),
    HeadSpec("dir", "grid", ("row", "col", 6), source="board"),
    HeadSpec("target", "seat"),
), max_seats=4)


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    nan = float("nan")
    e_sizes, h_sizes, grid_sizes = [5, 2, 0], [3, 0, 1], [(3, 4), (2, 2), (1, 3)]
    edge = torch.randn(3, 5, D, generator=g)
    hand = torch.randn(3, 3, D, generator=g)
    board = torch.randn(3, 3, 4, D, generator=g)
    em = torch.zeros(3, 5, dtype=torch.bool)
    hm = torch.zeros(3, 3, dtype=torch.bool)
    rm = torch.zeros(3, 3, dtype=torch.bool)
    cm = torch.zeros(3, 4, dtype=torch.bool)
    for i in range(3):
        em[i, :e_sizes[i]] = True
        hm[i, :h_sizes[i]] = True
        rm[i, :grid_sizes[i][0]] = True
        cm[i, :grid_sizes[i][1]] = True
    bm = grid_mask(rm, cm)
    sources = {"global": torch.randn(3, D, generator=g),
               "edge": torch.where(em[..., None], edge, nan),
               "hand": torch.where(hm[..., None], hand, nan),
               "board": torch.where(bm[..., None], board, nan)}
    masks = {"edge": em, "hand": hm, "board": bm}
    return sources, masks, (e_sizes, h_sizes, grid_sizes)


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_shapes_per_kind_with_ragged_inputs(layers):
    torch.manual_seed(0)
    heads = Hd.Heads(ACTIONS, ["win", "score"], D,
                     value_family={"score": "real_scalar"}, layers=layers)
    sources, masks, _ = _batch()
    out = heads(sources, masks)
    lg = out["logits"]
    assert list(lg) == [h.name for h in ACTIONS.heads]       # ActionSchema order
    assert lg["claim"].shape == (3, 5)
    assert lg["play"].shape == (3, 3, 2)
    assert lg["draw"].shape == (3, 2, 3)
    assert lg["move"].shape == (3, 3, 4)
    assert lg["dir"].shape == (3, 3, 4, 6)
    assert lg["target"].shape == (3, ACTIONS.max_seats - 1)
    for v in lg.values():
        assert torch.isfinite(v).all()
    assert set(out["value_logits"]) == {"win", "score"}
    for v in out["value_logits"].values():
        assert v.shape == (3,)
    assert heads.value["score"].family == "real_scalar"
    assert heads.value["win"].family == "sigmoid_scalar"
    if layers == 1:
        assert [type(m) for m in heads.policy["draw"].proj] == [nn.Linear]


def test_masked_rows_are_zero_pre_wrapper():
    heads = Hd.Heads(ACTIONS, ["win"], D)
    sources, masks, _ = _batch(1)
    lg = heads(sources, masks)["logits"]
    em, hm, bm = masks["edge"], masks["hand"], masks["board"]
    assert torch.equal(lg["claim"][~em], torch.zeros_like(lg["claim"][~em]))
    assert torch.equal(lg["play"][~hm], torch.zeros_like(lg["play"][~hm]))
    assert torch.equal(lg["move"][~bm], torch.zeros_like(lg["move"][~bm]))
    assert torch.equal(lg["dir"][~bm], torch.zeros_like(lg["dir"][~bm]))


def test_padding_invariance():
    heads = Hd.Heads(ACTIONS, ["win"], D)
    sources, masks, (es, hs, gs) = _batch(2)
    full = heads(sources, masks)
    for i in range(3):
        (r, c) = gs[i]
        one_s = {"global": sources["global"][i:i + 1],
                 "edge": sources["edge"][i:i + 1, :es[i]],
                 "hand": sources["hand"][i:i + 1, :hs[i]],
                 "board": sources["board"][i:i + 1, :r, :c]}
        one_m = {"edge": masks["edge"][i:i + 1, :es[i]],
                 "hand": masks["hand"][i:i + 1, :hs[i]],
                 "board": masks["board"][i:i + 1, :r, :c]}
        alone = heads(one_s, one_m)
        a, f = alone["logits"], full["logits"]
        assert torch.allclose(a["claim"][0], f["claim"][i, :es[i]], atol=1e-6)
        assert torch.allclose(a["play"][0], f["play"][i, :hs[i]], atol=1e-6)
        assert torch.allclose(a["dir"][0], f["dir"][i, :r, :c], atol=1e-6)
        assert torch.allclose(a["draw"][0], f["draw"][i], atol=1e-6)
        assert torch.allclose(alone["value_logits"]["win"][0],
                              full["value_logits"]["win"][i], atol=1e-6)


def test_parameter_names():
    heads = Hd.Heads(ACTIONS, ["win"], D)
    names = {n for n, _ in heads.named_parameters()}
    assert "policy.claim.proj.1.weight" in names
    assert "value.win.proj.3.bias" in names


def test_errors():
    with pytest.raises(ConfigError):
        Hd.ValueHead("hlgauss", D)                       # needs value_params
    with pytest.raises(ConfigError):
        Hd.ValueHead("banana", D)
    with pytest.raises(ConfigError):
        Hd.Heads(ACTIONS, ["win"], D, value_family={"lose": "real_scalar"})
    with pytest.raises(SchemaError):
        Hd.PolicyHead(HeadSpec("g", "grid", (3, "row"), source="board"), ACTIONS, D)
    with pytest.raises(SchemaError):
        Hd.PolicyHead(HeadSpec("f", "fixed", (3,), source="hand"), ACTIONS, D)
    heads = Hd.Heads(ACTIONS, ["win"], D)
    sources, masks, _ = _batch()
    del sources["board"]
    with pytest.raises(SchemaError):
        heads(sources, masks)

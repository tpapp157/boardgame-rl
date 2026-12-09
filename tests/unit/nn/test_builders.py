"""Standard-module builders and the bake-hook contract."""

import copy

import pytest
import torch
from torch import nn

from bgrl.core.errors import ConfigError, SchemaError
from bgrl.nn import builders as B

D, H = 16, 4
ATOL = 1e-5


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


def _ragged(sizes, n_max, d=D, seed=0, garbage=0.0):
    """(B, n_max, d) with garbage in padded rows, and the (B, n_max) mask."""
    g = _gen(seed)
    x = torch.randn(len(sizes), n_max, d, generator=g)
    mask = torch.zeros(len(sizes), n_max, dtype=torch.bool)
    for i, n in enumerate(sizes):
        mask[i, :n] = True
    x = torch.where(mask[..., None], x, torch.full_like(x, garbage))
    return x, mask


def _modes():
    # both the grad path and the no-grad eval path (TransformerEncoderLayer
    # may take its fast path under no_grad)
    return [torch.enable_grad, torch.no_grad]


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


# --- helpers ----------------------------------------------------------------

def test_mlp_structure_and_shapes():
    m = B.mlp(8, 3)
    assert [type(x) for x in m] == [nn.LayerNorm, nn.Linear, nn.GELU, nn.Linear]
    assert m(torch.randn(5, 7, 8)).shape == (5, 7, 3)
    one = B.mlp(8, 3, layers=1, norm=None)
    assert [type(x) for x in one] == [nn.Linear]
    deep = B.mlp(8, 2, hidden=32, layers=3)
    assert [x.out_features for x in deep if isinstance(x, nn.Linear)] == [32, 32, 2]
    with pytest.raises(ConfigError):
        B.mlp(8, 2, layers=0)
    with pytest.raises(ConfigError):
        B.mlp(8, 2, act="swish9")


def test_masked_removes_nan_garbage():
    x = torch.tensor([[[1.0], [float("nan")]]])
    out = B.masked(x, torch.tensor([[True, False]]))
    assert out.tolist() == [[[1.0], [0.0]]]


def test_masked_pool_kinds():
    x = torch.tensor([[[1.0, -2.0], [3.0, -4.0], [99.0, 99.0]],
                      [[5.0, 5.0], [0.0, 0.0], [0.0, 0.0]],
                      [[7.0, 7.0], [7.0, 7.0], [7.0, 7.0]]])
    mask = torch.tensor([[True, True, False], [True, False, False], [False, False, False]])
    assert torch.allclose(B.masked_pool(x, mask, "sum"),
                          torch.tensor([[4.0, -6.0], [5.0, 5.0], [0.0, 0.0]]) / B.SUM_SCALE)
    assert torch.allclose(B.masked_pool(x, mask, "mean"),
                          torch.tensor([[2.0, -3.0], [5.0, 5.0], [0.0, 0.0]]))
    assert torch.equal(B.masked_pool(x, mask, "max"),
                       torch.tensor([[3.0, -2.0], [5.0, 5.0], [0.0, 0.0]]))
    assert B.masked_pool(torch.zeros(2, 0, 3), torch.zeros(2, 0, dtype=torch.bool),
                         "max").shape == (2, 3)
    with pytest.raises(ConfigError):
        B.masked_pool(x, mask, "median")


def test_gather_index_and_padding():
    y = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    idx = torch.tensor([[[1, 2], [3, 0], [77, -5]],
                        [[0, 0], [2, 1], [3, 3]]])
    idx_mask = torch.tensor([[True, True, False], [True, True, True]])
    out = B.gather_index(y, idx, idx_mask)
    assert out.shape == (2, 3, 6)
    assert torch.equal(out[0, 0], torch.cat([y[0, 1], y[0, 2]]))
    assert torch.equal(out[1, 1], torch.cat([y[1, 2], y[1, 1]]))
    assert torch.equal(out[0, 2], torch.zeros(6))        # padded row, bad idx ok


# --- blocks: shapes, padding invariance, garbage, zero-size -----------------

def _set_case(attn_mask_fn=None):
    blk = B.SetBlock(D, H)
    sizes, n_max = [5, 3, 0], 6
    x, mask = _ragged(sizes, n_max, garbage=float("nan"))
    g = torch.randn(3, D, generator=_gen(1))
    am = attn_mask_fn(3, n_max) if attn_mask_fn else None
    return blk, sizes, x, mask, g, am


@pytest.mark.parametrize("mode", _modes())
@pytest.mark.parametrize("with_bias", [False, True])
def test_setblock_padding_invariance(mode, with_bias):
    rb = B.RelationBias(2, H)
    nn.init.normal_(rb.table.weight)
    codes = torch.randint(0, 4, (3, 6, 6), generator=_gen(2), dtype=torch.uint8)
    blk, sizes, x, mask, g, _ = _set_case()
    with mode():
        am = rb(codes) if with_bias else None
        out = blk(x, mask, g, attn_mask=am)
        assert out.shape == x.shape
        assert torch.isfinite(out).all()
        assert torch.equal(out[~mask], torch.zeros_like(out[~mask]))
        for i, n in enumerate(sizes):
            ami = rb(codes[i:i + 1, :n, :n]) if with_bias else None
            alone = blk(x[i:i + 1, :n], mask[i:i + 1, :n], g[i:i + 1], attn_mask=ami)
            assert torch.allclose(alone[0], out[i, :n], atol=ATOL)


def test_setblock_zero_width_set_is_finite():
    blk = B.SetBlock(D, H)
    out = blk(torch.zeros(2, 0, D), torch.zeros(2, 0, dtype=torch.bool), torch.randn(2, D))
    assert out.shape == (2, 0, D)
    x = torch.full((2, 1, D), float("nan"))
    out = blk(x, torch.zeros(2, 1, dtype=torch.bool), torch.randn(2, D))
    assert torch.equal(out, torch.zeros(2, 1, D))


def test_setblock_garbage_never_changes_outputs():
    blk = B.SetBlock(D, H)
    x, mask = _ragged([4, 2], 5, garbage=0.0)
    g = torch.randn(2, D)
    ref = blk(x, mask, g)
    x2 = torch.where(mask[..., None], x, torch.randn_like(x) * 1e3)
    assert torch.allclose(blk(x2, mask, g), ref, atol=ATOL)


@pytest.mark.parametrize("mode", _modes())
def test_crossblock_padding_invariance_and_garbage(mode):
    blk = B.CrossBlock(D, H)
    q, qm = _ragged([3, 2, 0], 4, seed=3, garbage=float("nan"))
    k1, m1 = _ragged([2, 0, 0], 3, seed=4, garbage=float("nan"))
    k2, m2 = _ragged([4, 1, 0], 5, seed=5, garbage=float("nan"))
    g = torch.randn(3, D, generator=_gen(6))
    with mode():
        out = blk(q, qm, [k1, k2], [m1, m2], g)
        assert out.shape == q.shape and torch.isfinite(out).all()
        assert torch.equal(out[~qm], torch.zeros_like(out[~qm]))
        for i, (a, n1, n2) in enumerate([(3, 2, 4), (2, 0, 1), (0, 0, 0)]):
            alone = blk(q[i:i + 1, :a], qm[i:i + 1, :a], [k1[i:i + 1, :n1], k2[i:i + 1, :n2]],
                        [m1[i:i + 1, :n1], m2[i:i + 1, :n2]], g[i:i + 1])
            assert torch.allclose(alone[0], out[i, :a], atol=ATOL)
        # all keys padded (zero-size streams) still finite: global key is valid
        assert torch.isfinite(out[1:2]).all()


def test_crossblock_with_attn_mask_matches_alone():
    blk = B.CrossBlock(D, H)
    rb = B.RelationBias(1, H)
    nn.init.normal_(rb.table.weight)
    q, qm = _ragged([3, 1], 4, seed=7)
    kv, km = _ragged([2, 5], 5, seed=8, garbage=float("nan"))
    codes = torch.randint(0, 2, (2, 4, 5), generator=_gen(9)).bool()
    g = torch.randn(2, D)
    out = blk(q, qm, kv, km, g, attn_mask=rb(codes))
    for i, (a, k) in enumerate([(3, 2), (1, 5)]):
        alone = blk(q[i:i + 1, :a], qm[i:i + 1, :a], kv[i:i + 1, :k], km[i:i + 1, :k],
                    g[i:i + 1], attn_mask=rb(codes[i:i + 1, :a, :k]))
        assert torch.allclose(alone[0], out[i, :a], atol=ATOL)


def test_writes_into_sets_are_centred():
    x, mask = _ragged([6, 2, 0], 6, garbage=float("nan"))
    kv, km = _ragged([4, 4, 4], 4, seed=2)
    g = torch.randn(3, D, generator=_gen(1))
    for out in (B.SetBlock(D, H)(x, mask, g), B.CrossBlock(D, H)(x, mask, kv, km, g)):
        delta = torch.where(mask[..., None], out - x, 0.0)
        assert delta[mask].abs().max() > 0.1 and delta.sum(1).abs().max() < 1e-4


def test_attn_bias_honoured_at_inference():
    """SetBlock / CrossBlock with a relation bias must give the same output in eval/no_grad as in train/grad, and the bias
    must matter at inference."""
    rb = B.RelationBias(2, H)
    nn.init.normal_(rb.table.weight)
    codes = torch.randint(0, 4, (3, 6, 6), generator=_gen(12), dtype=torch.uint8)
    for blk in (B.SetBlock(D, H), B.CrossBlock(D, H)):
        x, mask = _ragged([5, 3, 0], 6, seed=13)
        g = torch.randn(3, D, generator=_gen(14))

        def run(am):
            if isinstance(blk, B.SetBlock):
                return blk(x, mask, g, attn_mask=am)
            return blk(x, mask, x.clone(), mask, g, attn_mask=am)
        blk.train()
        ref = run(rb(codes)).detach()
        blk.eval()
        with torch.no_grad():
            got = run(rb(codes))
            other = run(rb((codes + 1) % 4))
        assert torch.allclose(got, ref, atol=ATOL), type(blk).__name__
        assert not torch.allclose(got[mask], other[mask], atol=1e-3), type(blk).__name__


def test_relation_bias_equals_loop_reference():
    r, heads = 3, H
    rb = B.RelationBias(r, heads)
    assert torch.equal(rb.table.weight, torch.zeros(2 ** r, heads))   # zero init
    nn.init.normal_(rb.table.weight)
    codes = torch.randint(0, 2 ** r, (2, 5, 6), generator=_gen(10), dtype=torch.uint8)
    out = rb(codes)
    assert out.shape == (2 * heads, 5, 6)
    ref = torch.zeros(2, heads, 5, 6)
    for c in range(2 ** r):                         # per-relation-code loop
        sel = codes == c
        for h in range(heads):
            ref[:, h][sel] = rb.table.weight[c, h]
    assert torch.allclose(out, ref.reshape(2 * heads, 5, 6))
    with pytest.raises(SchemaError):
        rb(torch.full((1, 2, 2), 2 ** r, dtype=torch.uint8))
    with pytest.raises(ConfigError):
        B.RelationBias(9, heads)
    hard = B.RelationBias(1, heads, hard_mask=True)
    hb = hard(torch.tensor([[[True, False]]]))
    assert (hb[:, 0, 1] == B.NEG).all() and (hb[:, 0, 0] == 0).all()


@pytest.mark.parametrize("mode", _modes())
def test_gridblock_padding_invariance(mode):
    blk = B.GridBlock(D, kernel=3)
    sizes = [(4, 5), (2, 3), (0, 0)]
    hm = torch.zeros(3, 4, dtype=torch.bool)
    wm = torch.zeros(3, 5, dtype=torch.bool)
    for i, (h, w) in enumerate(sizes):
        hm[i, :h] = True
        wm[i, :w] = True
    mask = B.grid_mask(hm, wm)
    x = torch.randn(3, 4, 5, D, generator=_gen(11))
    x = torch.where(mask[..., None], x, torch.full_like(x, float("nan")))
    with mode():
        out = blk(x, mask)
        assert out.shape == x.shape and torch.isfinite(out).all()
        assert torch.equal(out[~mask], torch.zeros_like(out[~mask]))
        for i, (h, w) in enumerate(sizes[:2]):
            alone = blk(x[i:i + 1, :h, :w], mask[i:i + 1, :h, :w])
            assert torch.allclose(alone[0], out[i, :h, :w], atol=ATOL)
    with pytest.raises(ConfigError):
        B.GridBlock(D, kernel=2)


# --- parameter-name snapshot (BUILDERS_VERSION guards changes) -------------

PARAM_SNAPSHOT = {
    "mlp": [("0.weight", (8,)), ("0.bias", (8,)), ("1.weight", (8, 8)), ("1.bias", (8,)),
            ("3.weight", (2, 8)), ("3.bias", (2,))],
    "set": [("norm1.weight", (8,)), ("norm1.bias", (8,)),
            ("norm2.weight", (8,)), ("norm2.bias", (8,)),
            ("attn.q_proj.weight", (8, 8)), ("attn.q_proj.bias", (8,)),
            ("attn.kv_proj.weight", (16, 8)), ("attn.kv_proj.bias", (16,)),
            ("attn.out_proj.weight", (8, 8)), ("attn.out_proj.bias", (8,)),
            ("attn.q_norm.weight", (4,)), ("attn.q_norm.bias", (4,)),
            ("attn.k_norm.weight", (4,)), ("attn.k_norm.bias", (4,)),
            ("linear1.weight", (32, 8)), ("linear1.bias", (32,)),
            ("linear2.weight", (8, 32)), ("linear2.bias", (8,)),
            ("post1.weight", (8,)), ("post1.bias", (8,)),
            ("post2.weight", (8,)), ("post2.bias", (8,))],
    "cross": [("norm_q.weight", (8,)), ("norm_q.bias", (8,)),
            ("norm_kv.weight", (8,)), ("norm_kv.bias", (8,)),
            ("attn.q_proj.weight", (8, 8)), ("attn.q_proj.bias", (8,)),
            ("attn.kv_proj.weight", (16, 8)), ("attn.kv_proj.bias", (16,)),
            ("attn.out_proj.weight", (8, 8)), ("attn.out_proj.bias", (8,)),
            ("attn.q_norm.weight", (4,)), ("attn.q_norm.bias", (4,)),
            ("attn.k_norm.weight", (4,)), ("attn.k_norm.bias", (4,)),
            ("ff.0.weight", (8,)), ("ff.0.bias", (8,)),
            ("ff.1.weight", (32, 8)), ("ff.1.bias", (32,)),
            ("ff.3.weight", (8, 32)), ("ff.3.bias", (8,)),
            ("post1.weight", (8,)), ("post1.bias", (8,)),
            ("post2.weight", (8,)), ("post2.bias", (8,))],
    "rel": [("table.weight", (4, 2))],
    "grid": [("norm.weight", (8,)), ("norm.bias", (8,)),
             ("conv1.weight", (8, 8, 3, 3)), ("conv1.bias", (8,)),
             ("conv2.weight", (8, 8, 3, 3)), ("conv2.bias", (8,))],
}


def test_parameter_name_snapshot():
    assert B.BUILDERS_VERSION == "3"
    mods = {"mlp": B.mlp(8, 2), "set": B.SetBlock(8, 2), "cross": B.CrossBlock(8, 2),
            "rel": B.RelationBias(2, 2), "grid": B.GridBlock(8, 3)}
    for key, m in mods.items():
        got = [(n, tuple(p.shape)) for n, p in m.named_parameters()]
        assert got == PARAM_SNAPSHOT[key], key


# --- bake hook ---------------------------------------------------------------

class _Gain(nn.Module):
    """Toy game model: y = g * (W x); bake() folds g into W."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 3, bias=False)
        self.g = nn.Parameter(torch.full((3,), 2.0))

    def forward(self, x):
        return self.g * self.lin(x)

    def bake(self):
        lin = nn.Linear(4, 3, bias=False)
        with torch.no_grad():
            lin.weight.copy_(self.lin.weight * self.g[:, None])
        return lin


def test_bake_copy_is_equivalent_and_original_untouched():
    model = _Gain()
    before = copy.deepcopy(model.state_dict())
    baked = B.bake_copy(model)
    x = torch.randn(5, 4)
    assert isinstance(baked, nn.Linear)
    assert torch.allclose(baked(x), model(x), atol=1e-6)
    assert B.is_baked(baked) and not B.is_baked(model)
    assert all(not p.requires_grad for p in baked.parameters())
    assert all(p.requires_grad for p in model.parameters())
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])
    model.train()                                          # original still trainable


def test_baked_module_refuses_training():
    baked = B.bake_copy(_Gain())
    with pytest.raises(ConfigError):
        baked.train()
    baked.eval()                                           # eval is fine
    wrapper = nn.ModuleDict({"model": baked})              # stands in for PolicyValue
    with pytest.raises(ConfigError):
        wrapper.train()
    with pytest.raises(ConfigError):
        B.assert_not_baked(wrapper, "checkpoint.save")    # learner / save guard
    B.assert_not_baked(_Gain(), "checkpoint.save")
    again = copy.deepcopy(baked)                           # deepcopy keeps the guard
    with pytest.raises(ConfigError):
        again.train()


def test_bake_copy_without_bake_hook():
    m = B.mlp(4, 2)
    baked = B.bake_copy(m)
    assert baked is not m and B.is_baked(baked)
    assert torch.allclose(baked(torch.ones(1, 4)), m(torch.ones(1, 4)))

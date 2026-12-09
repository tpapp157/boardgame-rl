"""Helper model builders made from STANDARD torch modules only.

The framework has no custom layers (no weight norm, no gains). Every block
here only wires nn.Linear, nn.LayerNorm, nn.GELU, nn.Conv2d and nn.Embedding
around torch's scaled_dot_product_attention, so parameter names are the
standard ones. The one exception is HexConv2d, an nn.Conv2d subclass with the
same parameters ('weight', 'bias') that zeroes the non-hex taps in its
forward.

Conventions: masks are bool, True = the row / cell exists. Inputs may hold
garbage (even NaN) in padded rows; every block zeroes padded rows on entry
and on exit, so real outputs never depend on padding.

Also defines the BAKE HOOK contract: a game model MAY expose
bake() -> nn.Module (an inference-only equivalent). The framework only ever
bakes a deepcopy (bake_copy) in inference processes; the learner, the
wrapper's .train() and checkpoint.save refuse a baked module
(assert_not_baked).
"""

from __future__ import annotations

import copy
import math
import types
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from bgrl.core.errors import ConfigError, SchemaError

BUILDERS_VERSION = "3"
"""Bumped on any change to a builder's parameter names or maths; recorded in
checkpoint meta as builders_version."""

SUM_SCALE = 100.0
"""masked_pool('sum') divides by this fixed constant so set sizes survive
pooling (a mean would remove them)."""

NEG = -1e9
"""Finite 'masked' logit / bias value (outputs never hold -inf)."""

_ACTS = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}


# --------------------------------------------------------------------------
# plain helpers

def mlp(in_dim: int, out_dim: int, hidden: int | None = None, layers: int = 2,
        act: str = "gelu", norm: str | None = "layer") -> nn.Sequential:
    """[LayerNorm(in)] -> Linear -> act -> ... -> Linear(out).

    `layers` counts Linear layers; hidden defaults to in_dim; with layers=1
    the final Linear is the only Linear. norm 'layer' | None."""
    if layers < 1:
        raise ConfigError(f"mlp needs layers >= 1, got {layers}")
    if act not in _ACTS:
        raise ConfigError(f"mlp act {act!r} not in {sorted(_ACTS)}")
    if norm not in ("layer", None, "none"):
        raise ConfigError(f"mlp norm {norm!r} not in ('layer', None)")
    hidden = in_dim if hidden is None else hidden
    mods: list[nn.Module] = []
    if norm == "layer":
        mods.append(nn.LayerNorm(in_dim))
    d = in_dim
    for _ in range(layers - 1):
        mods += [nn.Linear(d, hidden), _ACTS[act]()]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


def masked(x: Tensor, mask: Tensor | None) -> Tensor:
    """Zero the rows where mask is False (mask has x's leading dims).

    Re-zero padded rows after any op that writes into them: LayerNorm adds
    its bias to zero rows. torch.where, not a multiply, so NaN garbage in
    padded rows is removed too."""
    if mask is None:
        return x
    return torch.where(mask[..., None], x, torch.zeros((), dtype=x.dtype, device=x.device))


def masked_pool(x: Tensor, mask: Tensor, kind: str = "sum") -> Tensor:
    """(B, N, C), (B, N) -> (B, C). 'sum' / SUM_SCALE, 'mean' over
    max(count, 1), 'max' with empty sets -> 0."""
    x = masked(x, mask)
    if kind == "sum":
        return x.sum(dim=1) / SUM_SCALE
    if kind == "mean":
        count = mask.sum(dim=1, keepdim=True).clamp(min=1).to(x.dtype)
        return x.sum(dim=1) / count
    if kind == "max":
        if x.shape[1] == 0:
            return x.new_zeros(x.shape[0], x.shape[2])
        filled = x.masked_fill(~mask[..., None], NEG)
        out = filled.max(dim=1).values
        return torch.where(mask.any(dim=1, keepdim=True), out, torch.zeros_like(out))
    raise ConfigError(f"masked_pool kind {kind!r} not in ('sum', 'mean', 'max')")


def grid_mask(h_mask: Tensor, w_mask: Tensor) -> Tensor:
    """(B, H), (B, W) existence masks -> (B, H, W) = outer(H_mask, W_mask)."""
    return h_mask[:, :, None] & w_mask[:, None, :]


def gather_index(y: Tensor, idx: Tensor, idx_mask: Tensor) -> Tensor:
    """Gather (B, Y, C) rows by (B, X, k) indices -> (B, X, k * C).

    Padded index rows (idx_mask False) are redirected to index 0 (always a
    valid position) and zeroed in the result."""
    b, x_len, k = idx.shape
    c = y.shape[-1]
    idx = torch.where(idx_mask[..., None], idx.long(), torch.zeros((), dtype=torch.long,
                                                                     device=idx.device))
    if y.shape[1] == 0:
        return y.new_zeros(b, x_len, k * c)
    flat = idx.reshape(b, x_len * k, 1).expand(b, x_len * k, c)
    out = torch.gather(y, 1, flat).reshape(b, x_len, k * c)
    return masked(out, idx_mask)


def gather_rows(y: Tensor, idx: Tensor, valid: Tensor) -> Tensor:
    """Gather (B, N, C) rows by (B, M, k) indices -> (B, M, k * C), with a
    per-ENTRY validity mask (B, M, k): invalid entries (index < 0 = 'none',
    padded rows) read row 0 and are zeroed. The grid-gather roles use it;
    gather_index is the per-row-masked form for index_into on sets."""
    b, m, k = idx.shape
    c = y.shape[-1]
    if y.shape[1] == 0 or m == 0:
        return y.new_zeros(b, m, k * c)
    valid = valid & (idx >= 0) & (idx < y.shape[1])
    safe = torch.where(valid, idx.long(), torch.zeros((), dtype=torch.long, device=idx.device))
    out = torch.gather(y, 1, safe.reshape(b, m * k, 1).expand(b, m * k, c)).reshape(b, m, k, c)
    out = torch.where(valid[..., None], out, torch.zeros((), dtype=out.dtype, device=out.device))
    return out.reshape(b, m, k * c)


def _key_bias(key_valid: Tensor, heads: int, n_query: int, dtype: torch.dtype) -> Tensor:
    """(B, K) bool -> additive (B * heads, n_query, K): 0 valid, -inf padded."""
    bias = torch.zeros(key_valid.shape, dtype=dtype, device=key_valid.device)
    bias = bias.masked_fill(~key_valid, float("-inf"))
    b, k = key_valid.shape
    return bias[:, None, None, :].expand(b, heads, n_query, k).reshape(b * heads, n_query, k)


def _expand_attn_mask(attn_mask: Tensor, batch: int, heads: int) -> Tensor:
    """Accept (L, S), (B, L, S) or (B * heads, L, S) float masks."""
    if attn_mask.dim() == 2:
        return attn_mask.expand(batch * heads, *attn_mask.shape)
    if attn_mask.shape[0] == batch * heads:
        return attn_mask
    if attn_mask.shape[0] == batch:
        return attn_mask.repeat_interleave(heads, dim=0)
    raise SchemaError(f"attn_mask leading dim {attn_mask.shape[0]} is neither B={batch} "
                      f"nor B*heads={batch * heads}")


# --------------------------------------------------------------------------
# blocks

def _centred(delta: Tensor, mask: Tensor) -> Tensor:
    """delta (B, N, C) minus its mean over the valid tokens of each item."""
    w = mask[..., None].to(delta.dtype)
    return delta - (delta * w).sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp_min(1.0)


def attention_stats(w: Tensor, keys: Tensor, queries: Tensor) -> dict[str, Tensor]:
    """Per item (B,), from attention weights w (B, heads, Q, K), the open keys
    (B, heads, Q, K) and the live queries (B, Q), averaged over heads and live
    queries:
      entropy      entropy / log(open keys): 1 = uniform, 0 = one key. Queries
                   with fewer than two open keys do not count
      query_diff   total variation distance between a query's weights and the
                   mean over the item's live queries: 0 = every query reads the
                   same mix. Needs two live queries
    NaN where an item has nothing to measure."""
    w = w.float()
    live = queries[:, None, :].expand(w.shape[:3])
    n = keys.sum(dim=-1)
    ok = live & (n >= 2)
    ent = -torch.xlogy(w, w).sum(dim=-1) / torch.log(n.clamp(min=2).to(w.dtype))
    count = ok.sum(dim=(1, 2))
    entropy = torch.where(ok, ent, 0.0).sum(dim=(1, 2)) / count           # 0 / 0 = NaN
    lw = live[..., None].to(w.dtype)
    nq = lw.sum(dim=2, keepdim=True)
    mean = (w * lw).sum(dim=2, keepdim=True) / nq.clamp(min=1.0)
    tv = 0.5 * ((w - mean).abs() * lw).sum(dim=(1, 2, 3)) / lw.sum(dim=(1, 2, 3)).clamp(min=1.0)
    tv = torch.where(queries.sum(dim=1) >= 2, tv, torch.nan)
    return {"entropy": entropy, "query_diff": tv}


class QKNormAttention(nn.Module):
    """Multi-head attention with a LayerNorm on the queries and keys of each
    head, which bounds the attention logits (nn.MultiheadAttention has no such
    option). Standard modules only; initialised like nn.MultiheadAttention."""

    def __init__(self, d_model: int, nhead: int):
        super().__init__()
        self.nhead, self.head_dim = nhead, d_model // nhead
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        w = torch.empty(3 * d_model, d_model)
        nn.init.xavier_uniform_(w)
        with torch.no_grad():
            self.q_proj.weight.copy_(w[:d_model])
            self.kv_proj.weight.copy_(w[d_model:])
        for lin in (self.q_proj, self.kv_proj, self.out_proj):
            nn.init.zeros_(lin.bias)
        self.q_norm, self.k_norm = nn.LayerNorm(self.head_dim), nn.LayerNorm(self.head_dim)

    def _split(self, x: Tensor) -> Tensor:
        return x.reshape(x.shape[0], x.shape[1], self.nhead, self.head_dim).transpose(1, 2)

    def forward(self, q: Tensor, kv: Tensor, bias: Tensor) -> Tensor:
        """q (B, Q, C), kv (B, K, C), bias additive float (B * heads, Q, K)."""
        b, n_q, c = q.shape
        k, v = self.kv_proj(kv).chunk(2, dim=-1)
        out = F.scaled_dot_product_attention(
            self.q_norm(self._split(self.q_proj(q))), self.k_norm(self._split(k)),
            self._split(v), attn_mask=bias.reshape(b, self.nhead, n_q, kv.shape[1]))
        return self.out_proj(out.transpose(1, 2).reshape(b, n_q, c))

    def stats(self, q: Tensor, kv: Tensor, bias: Tensor, queries: Tensor) -> dict[str, Tensor]:
        """attention_stats of forward(q, kv, bias), whose weights the fused
        kernel does not return. For measurements only."""
        bias = bias.reshape(q.shape[0], self.nhead, q.shape[1], kv.shape[1])
        k = self.k_norm(self._split(self.kv_proj(kv).chunk(2, dim=-1)[0]))
        z = self.q_norm(self._split(self.q_proj(q))) @ k.transpose(-2, -1)
        w = torch.softmax(z.float() / math.sqrt(self.head_dim) + bias.float(), dim=-1)
        return attention_stats(w, bias > NEG / 2, queries)


class SetBlock(nn.Module):
    """Residual self-attention block over a token set. Three measures keep the
    tokens distinct and the residual bounded over long training. They belong
    TOGETHER (centring alone trained worse than none of them):
      * QKNormAttention;
      * a LayerNorm before AND after each branch (norm1 / post1, norm2 /
        post2), so one block's write is bounded;
      * the write into the set is centred over its valid tokens, so a block
        cannot add the same vector to every token.

    NaN SAFETY: attention returns NaN for a query whose keys are all masked
    (empty hand, zero-size set padded to width 1). The stream's global token
    is PREPENDED as an always-valid key/query and stripped from the output,
    so no row is ever fully masked.

    probe=True: forward also leaves the set tokens' attention_stats in
    attn_stats."""

    def __init__(self, d_model: int, nhead: int):
        super().__init__()
        self.nhead = nhead
        self.probe, self.attn_stats = False, None
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = QKNormAttention(d_model, nhead)
        self.linear1 = nn.Linear(d_model, 4 * d_model)
        self.linear2 = nn.Linear(4 * d_model, d_model)
        self.post1, self.post2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, x: Tensor, mask: Tensor, global_token: Tensor,
                attn_mask: Tensor | None = None) -> Tensor:
        """x (B, N, C), mask (B, N), global_token (B, C), attn_mask optional
        additive float over the set ((N, N), (B, N, N) or (B*heads, N, N))."""
        b = x.shape[0]
        x = masked(x, mask)
        seq = torch.cat([global_token[:, None, :], x], dim=1)
        valid = torch.cat([mask.new_ones(b, 1), mask], dim=1)
        bias = _key_bias(valid, self.nhead, seq.shape[1], seq.dtype)
        if attn_mask is not None:
            bias = bias + F.pad(_expand_attn_mask(attn_mask.to(seq.dtype), b, self.nhead),
                                (1, 0, 1, 0))
        h = self.norm1(seq)
        if self.probe:
            b3 = bias.reshape(b, self.nhead, *bias.shape[1:])[:, :, 1:]
            self.attn_stats = self.attn.stats(h[:, 1:], h, b3, mask)
        seq = seq + self.post1(self.attn(h, h, bias))
        seq = seq + self.post2(self.linear2(F.gelu(self.linear1(self.norm2(seq)))))
        return masked(x + _centred(seq[:, 1:] - x, mask), mask)


class CrossBlock(nn.Module):
    """Residual cross-attention block, normalised and centred like SetBlock.
    Keys = the given streams concatenated PLUS the global token (always valid:
    same NaN-safety rule as SetBlock). center=False for a single query (the
    global token), whose centred write would always be 0. probe as in
    SetBlock."""

    def __init__(self, d_model: int, nhead: int, center: bool = True):
        super().__init__()
        self.nhead, self.center = nhead, center
        self.probe, self.attn_stats = False, None
        self.norm_q, self.norm_kv = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = QKNormAttention(d_model, nhead)
        self.ff = mlp(d_model, d_model, hidden=4 * d_model, layers=2)
        self.post1, self.post2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, q: Tensor, q_mask: Tensor, kv: Tensor | Sequence[Tensor],
                kv_mask: Tensor | Sequence[Tensor], global_token: Tensor,
                attn_mask: Tensor | None = None) -> Tensor:
        """q (B, A, C) / q_mask (B, A); kv one (B, K, C) tensor or a list of
        streams with matching masks; attn_mask optional additive float over
        (A, K_total) in the (B,) or (B*heads,) layouts."""
        if not isinstance(kv, Tensor):
            kv, kv_mask = torch.cat(list(kv), dim=1), torch.cat(list(kv_mask), dim=1)
        b = q.shape[0]
        q = masked(q, q_mask)
        keys = torch.cat([global_token[:, None, :], masked(kv, kv_mask)], dim=1)
        valid = torch.cat([kv_mask.new_ones(b, 1), kv_mask], dim=1)
        bias = _key_bias(valid, self.nhead, q.shape[1], q.dtype)
        if attn_mask is not None:
            bias = bias + F.pad(_expand_attn_mask(attn_mask.to(q.dtype), b, self.nhead), (1, 0))
        nq, nk = self.norm_q(q), self.norm_kv(keys)
        if self.probe:
            self.attn_stats = self.attn.stats(nq, nk, bias, q_mask)
        h = q + self.post1(self.attn(nq, nk, bias))
        h = h + self.post2(self.ff(h))
        if self.center:
            h = q + _centred(h - q, q_mask)
        return masked(h, q_mask)


class RelationBias(nn.Module):
    """Relation codes -> additive attention bias via ONE table gather.
    codes (B, A, B') uint8 bit codes (n_relations <= 8) or bool ->
    (B * heads, A, B'). The table nn.Embedding(2 ** n_relations, heads)
    starts at zero; code 0 ('no relation') is learned too unless hard_mask,
    which forces bias NEG where code == 0. Padding is still masked by the
    attention block's key padding."""

    def __init__(self, n_relations: int, heads: int, hard_mask: bool = False):
        super().__init__()
        if not 1 <= n_relations <= 8:
            raise ConfigError(f"n_relations must be in 1..8, got {n_relations}")
        self.n_relations = n_relations
        self.heads = heads
        self.hard_mask = hard_mask
        self.table = nn.Embedding(2 ** n_relations, heads)
        nn.init.zeros_(self.table.weight)

    def forward(self, codes: Tensor) -> Tensor:
        codes = codes.long()
        if codes.numel() and (int(codes.max()) >= 2 ** self.n_relations or int(codes.min()) < 0):
            raise SchemaError(f"relation code out of range for {self.n_relations} bits")
        b, a, k = codes.shape
        bias = self.table(codes)                               # (B, A, B', H)
        if self.hard_mask:
            bias = bias.masked_fill((codes == 0)[..., None], NEG)
        return bias.permute(0, 3, 1, 2).reshape(b * self.heads, a, k)


def kernel_hw(kernel: int | Sequence[int]) -> tuple[int, int]:
    """An int k or a pair (kh, kw) -> (kh, kw); every size odd and >= 1."""
    k = (int(kernel), int(kernel)) if isinstance(kernel, int) else tuple(int(x) for x in kernel)
    if len(k) != 2 or any(x < 1 or x % 2 != 1 for x in k):
        raise ConfigError(f"GridBlock kernel must be an odd int or a pair of odd ints, "
                          f"got {kernel!r}")
    return k


class HexConv2d(nn.Conv2d):
    """nn.Conv2d over a hex board stored as an AXIAL ARRAY
    (bgrl.core.hexgrid): the kernel covers the hex disk of radius
    (k - 1) // 2, i.e. the taps of hexgrid.tap_mask(k); the other taps are
    dead. They are zeroed in EVERY forward (weight * tap mask), so they stay
    dead under training, weight decay and state_dict loads; their gradient
    is exactly 0. Parameters are the standard 'weight' / 'bias'; the mask is
    a non-persistent buffer.

    kernel_size: ONE odd int; a (kh, kw) tuple raises ConfigError (no hex
    meaning). Stride 1 and zero 'same' padding are fixed: reflect / circular
    padding would copy real hexes into the border. Callers zero off-board
    cells before the conv (GridBlock does, from the grid mask), so array
    edge, batch padding and off-board hexes are one case. Initialised like
    nn.Conv2d with the fan-in counted over the LIVE taps."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 bias: bool = True, groups: int = 1, dilation: int = 1,
                 device: Any = None, dtype: Any = None):
        from bgrl.core.hexgrid import tap_mask
        tap = tap_mask(kernel_size)                    # validates: one odd int
        if isinstance(dilation, bool) or not isinstance(dilation, int) or dilation < 1:
            raise ConfigError(f"HexConv2d dilation must be an int >= 1, got {dilation!r}")
        super().__init__(in_channels, out_channels, int(kernel_size), stride=1,
                         padding="same", dilation=dilation, groups=groups, bias=bias,
                         padding_mode="zeros", device=device, dtype=dtype)
        self.register_buffer("tap", torch.as_tensor(tap, dtype=self.weight.dtype,
                                                     device=self.weight.device),
                             persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        tap = getattr(self, "tap", None)
        if tap is None:                                # called by nn.Conv2d.__init__
            super().reset_parameters()
            return
        fan_in = self.in_channels // self.groups * int(tap.sum().item())
        bound = 1.0 / math.sqrt(fan_in)
        with torch.no_grad():
            nn.init.uniform_(self.weight, -bound, bound)
            self.weight.mul_(tap)
            if self.bias is not None:
                nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        return self._conv_forward(x, self.weight * self.tap.to(self.weight.dtype), self.bias)

    def extra_repr(self) -> str:
        return super().extra_repr() + f", hex taps={int(self.tap.sum().item())}"


GEOMETRIES = ("square", "hex")


class GridBlock(nn.Module):
    """Pre-LN residual conv block on channels-last grids:
    LayerNorm(C) -> conv('same') -> GELU -> conv -> residual, re-masked by
    the grid existence mask after every op that writes into padded cells,
    so an item alone equals the item inside a padded batch (ragged H / W
    and per-cell masks alike).
    geometry 'square' (default): nn.Conv2d; kernel an odd int (k x k) or a
    pair (kh, kw); a size of 1 on an axis means no mixing along it (an
    axis whose order means nothing, e.g. the cards of a hand).
    geometry 'hex': the grid is an axial array (bgrl.core.hexgrid) and the
    convs are HexConv2d; kernel must be ONE odd int (hex disk of radius
    (k - 1) // 2)."""

    def __init__(self, channels: int, kernel: int | Sequence[int] = 3,
                 geometry: str = "square"):
        super().__init__()
        if geometry not in GEOMETRIES:
            raise ConfigError(f"GridBlock geometry {geometry!r} not in {GEOMETRIES}")
        self.geometry = geometry
        self.norm = nn.LayerNorm(channels)
        self.act = nn.GELU()
        if geometry == "hex":
            self.conv1 = HexConv2d(channels, channels, kernel)
            self.conv2 = HexConv2d(channels, channels, kernel)
        else:
            kernel = kernel_hw(kernel)
            self.conv1 = nn.Conv2d(channels, channels, kernel, padding="same")
            self.conv2 = nn.Conv2d(channels, channels, kernel, padding="same")

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        """x (B, H, W, C), mask (B, H, W) bool (see grid_mask)."""
        x = masked(x, mask)
        cm = mask[:, None]                                     # (B, 1, H, W)
        y = masked(self.norm(x), mask).permute(0, 3, 1, 2)
        y = self.act(self.conv1(y)) * cm
        y = (self.conv2(y) * cm).permute(0, 2, 3, 1)
        return masked(x + y, mask)


# --------------------------------------------------------------------------
# bake hook contract

def _baked_train(self: nn.Module, mode: bool = True) -> nn.Module:
    if mode:
        raise ConfigError("this module is baked (inference-only); it cannot be trained")
    return nn.Module.train(self, False)


def mark_baked(module: nn.Module) -> nn.Module:
    """Mark `module` inference-only: _bgrl_baked = True, no grads, eval mode,
    and .train(True) raises (also when reached through a parent's .train)."""
    module.eval()
    module.requires_grad_(False)
    module._bgrl_baked = True
    module.train = types.MethodType(_baked_train, module)
    return module


def is_baked(module: nn.Module) -> bool:
    return any(getattr(m, "_bgrl_baked", False) for m in module.modules())


def assert_not_baked(module: nn.Module, what: str = "this operation") -> None:
    """Raise ConfigError if `module` (or any submodule) is baked. Called by
    the Learner, PolicyValue.train() and checkpoint.save."""
    if is_baked(module):
        raise ConfigError(f"{what} refuses a baked (inference-only) module")


def bake_copy(model: nn.Module) -> nn.Module:
    """Inference copy: deepcopy, then model.bake() if the model defines it,
    marked baked. The original is never touched (no in-place bake)."""
    if is_baked(model):
        return model
    clone = copy.deepcopy(model)
    bake = getattr(clone, "bake", None)
    out = bake() if callable(bake) else clone
    if not isinstance(out, nn.Module):
        raise ConfigError(f"{type(model).__name__}.bake() must return an nn.Module")
    return mark_baked(out)

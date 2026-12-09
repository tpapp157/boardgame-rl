"""Policy, value and aux heads.

Every head is builders.mlp (LayerNorm -> Linear -> GELU -> Linear by
default; head_layers=1 gives a single nn.Linear) applied over the last axis
and re-masked for ragged inputs. No custom layers. Heads emit RAW logits:
legal masking, the joint softmax and value transforms are the wrapper's job
(nn/wrap.py).

Shapes (B = batch, C = model width):
  fixed    source 'global' (B, C)          -> (B, *shape)
  pointer  source tokens (B, N, C) + mask  -> (B, N) or (B, N, *extra)
  grid     source cells (B, *grid, C) + mask -> (B, *grid) or (B, *grid, *extra)
  seat     source 'global' (B, C)          -> (B, max_seats - 1); live-seat
           masking is the legal mask's job
  pair     sources A (B, N, C), B (B, M, C) + masks [+ pair features
           (B, N, M, F)] -> (B, N, M) or (B, N, M, *extra): per pair
           h = Wa a + Wb b + Wab (a * b) [+ Wf f], then GELU -> mlp; the
           a * b term makes it bilinear, so the score of (a, b) is not a
           sum of separate a and b scores
  value    one per stream on 'global' (or the privileged critic token):
             sigmoid_scalar (default) (B,) logit | real_scalar (B,) value |
             hlgauss (B, bins) logits over [lo, hi] | seat_vector
             (B, max_seats) logits in RELATIVE seat order (slot 0 = acting)
  aux      AuxHead per AuxSpec (model_config.AuxSpec): mlp on its source;
           (B,) / (B, out_dim), or per token (B, N[, out_dim]) re-masked.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from torch import Tensor, nn

from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.schema import ActionSchema, HeadSpec
from bgrl.nn.builders import masked, mlp
from bgrl.nn.model_config import AuxSpec

SCALAR_FAMILIES = ("sigmoid_scalar", "real_scalar")
VALUE_FAMILIES = SCALAR_FAMILIES + ("hlgauss", "seat_vector")
"""Every value family a ValueHead can have."""


def _proj(dim: int, out: int, layers: int) -> nn.Sequential:
    if layers == 1:
        return mlp(dim, out, layers=1, norm=None)        # a single nn.Linear
    return mlp(dim, out, hidden=dim, layers=layers)


def _split_shape(head: HeadSpec) -> tuple[int, tuple[int, ...]]:
    """(number of leading axis names, trailing int dims) of a head shape."""
    n_axes = 0
    for d in head.shape:
        if isinstance(d, str):
            n_axes += 1
        else:
            break
    extra = head.shape[n_axes:]
    if any(isinstance(d, str) for d in extra):
        raise SchemaError(f"head {head.name!r}: axis names must precede int dims, "
                          f"got {head.shape}")
    return n_axes, tuple(int(d) for d in extra)


class PairHead(nn.Module):
    """A 'pair' HeadSpec: logits over the product of two entity sets."""

    def __init__(self, head: HeadSpec, dim: int, layers: int = 2, pair_dim: int = 0):
        super().__init__()
        self.name, self.kind = head.name, "pair"
        self.sources = tuple(head.source.split(","))
        self.source = head.source
        self.extra = tuple(int(d) for d in head.shape[2:])
        out = math.prod(self.extra) if self.extra else 1
        width = out if layers == 1 else dim
        self.a = nn.Linear(dim, width)
        self.b = nn.Linear(dim, width, bias=False)
        self.ab = nn.Linear(dim, width, bias=False)
        self.f = nn.Linear(pair_dim, width, bias=False) if pair_dim else None
        self.out = None if layers == 1 else nn.Sequential(
            nn.GELU(), mlp(dim, out, hidden=dim, layers=layers - 1, norm=None))

    def forward(self, a: Tensor, b: Tensor, mask_a: Tensor, mask_b: Tensor,
                feats: Tensor | None = None) -> Tensor:
        """a (B, N, C), b (B, M, C), masks (B, N) / (B, M), feats (B, N, M, F)
        -> (B, N, M[, *extra]); padded pairs exactly 0."""
        a, b = masked(a, mask_a), masked(b, mask_b)
        mask = mask_a[:, :, None] & mask_b[:, None, :]
        h = self.a(a)[:, :, None] + self.b(b)[:, None, :] + self.ab(a[:, :, None] * b[:, None])
        if self.f is not None:
            if feats is None:
                raise SchemaError(f"pair head {self.name!r}: pair features missing")
            h = h + self.f(masked(feats, mask))
        y = h if self.out is None else self.out(h)
        y = masked(y, mask)
        lead = y.shape[:-1]
        return y.reshape(*lead, *self.extra) if self.extra else y.reshape(lead)


class PolicyHead(nn.Module):
    """One HeadSpec's raw-logit projection."""

    def __init__(self, head: HeadSpec, actions: ActionSchema, dim: int, layers: int = 2):
        super().__init__()
        self.name, self.kind, self.source = head.name, head.kind, head.source or "global"
        if head.kind == "fixed":
            self.n_axes, self.extra = 0, tuple(int(d) for d in head.shape)
        elif head.kind == "seat":
            self.n_axes, self.extra = 0, (actions.max_seats - 1,)
        elif head.kind in ("pointer", "grid"):
            self.n_axes, self.extra = _split_shape(head)
            if head.kind == "pointer" and self.n_axes != 1:
                raise SchemaError(f"pointer head {head.name!r} needs exactly one axis")
        else:                                        # HeadSpec validates kinds
            raise SchemaError(f"head {head.name!r}: unknown kind {head.kind!r}")
        if head.kind in ("fixed", "seat") and self.source != "global":
            raise SchemaError(f"{head.kind} head {head.name!r} reads 'global', "
                              f"not {self.source!r}")
        self.proj = _proj(dim, math.prod(self.extra) if self.extra else 1, layers)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """x: (B, C) for fixed / seat; (B, *axes, C) for pointer / grid with
        an existence mask (B, *axes). Padded positions come out exactly 0."""
        if self.kind in ("fixed", "seat"):
            return self.proj(x).reshape(x.shape[0], *self.extra)
        if x.dim() != self.n_axes + 2:
            raise SchemaError(f"head {self.name!r}: source has rank {x.dim()}, expected "
                              f"(B, {self.n_axes} axes, C)")
        y = self.proj(masked(x, mask))
        y = masked(y, mask)
        lead = y.shape[:-1]
        return y.reshape(*lead, *self.extra) if self.extra else y.reshape(lead)


def value_width(family: str, params: Mapping[str, Any] | None = None) -> int | None:
    """Output width of a value head: None for the scalar families (B,),
    bins for hlgauss, max_seats for seat_vector."""
    params = params or {}
    if family in SCALAR_FAMILIES:
        return None
    if family == "hlgauss":
        if "bins" not in params:
            raise ConfigError("hlgauss value head needs params {lo, hi, bins}")
        return int(params["bins"])
    if family == "seat_vector":
        if "max_seats" not in params:
            raise ConfigError("seat_vector value head needs params {max_seats}")
        return int(params["max_seats"])
    raise ConfigError(f"value family {family!r} not in {VALUE_FAMILIES}")


class ValueHead(nn.Module):
    """(B, C) -> raw value logits: (B,) for sigmoid_scalar / real_scalar,
    (B, bins) for hlgauss, (B, max_seats) for seat_vector. The transform
    (sigmoid, hlgauss mean, seat softmax ...) lives in the wrapper."""

    def __init__(self, family: str, dim: int, layers: int = 2,
                 params: Mapping[str, Any] | None = None):
        super().__init__()
        if family not in VALUE_FAMILIES:
            raise ConfigError(f"value family {family!r} not in {VALUE_FAMILIES}")
        self.family = family
        self.width = value_width(family, params)
        self.proj = _proj(dim, self.width or 1, layers)

    def forward(self, g: Tensor) -> Tensor:
        y = self.proj(g)
        return y.squeeze(-1) if self.width is None else y


class AuxHead(nn.Module):
    """An AuxSpec's mlp (spec.layers Linear layers, hidden = dim) on its
    source: (B, C) -> (B,) or (B, out_dim); tokens (B, *axes, C) + mask ->
    (B, *axes) or (B, *axes, out_dim), padded positions exactly 0."""

    def __init__(self, spec: AuxSpec, dim: int):
        super().__init__()
        self.spec = spec
        self.proj = _proj(dim, int(spec.out_dim), int(spec.layers))

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        if mask is not None:
            x = masked(x, mask)
        y = self.proj(x)
        if mask is not None:
            y = masked(y, mask)
        return y.squeeze(-1) if int(self.spec.out_dim) == 1 else y


def _key(name: str, what: str) -> str:
    if "." in name or not name:
        raise ConfigError(f"{what} name {name!r} cannot be a module key ('.' or empty)")
    return name


def value_heads(streams: Iterable[str], dim: int, value_family: Mapping[str, str],
                layers: int = 2, value_params: Mapping[str, Mapping] | None = None
                ) -> nn.ModuleDict:
    """{stream: ValueHead} -- used for the policy-side values (Heads.value)
    and the privileged critic (the trunk's 'priv_value')."""
    value_params = value_params or {}
    return nn.ModuleDict({
        _key(s, "stream"): ValueHead(value_family.get(s, "sigmoid_scalar"), dim, layers,
                                     value_params.get(s))
        for s in streams})


class Heads(nn.Module):
    """All policy heads (ActionSchema order) and one value head per stream.

    Parameters live under 'policy.<head>.' and 'value.<stream>.'."""

    def __init__(self, actions: ActionSchema, streams: Iterable[str], dim: int,
                 value_family: dict[str, str] | None = None, layers: int = 2,
                 value_params: Mapping[str, Mapping] | None = None,
                 pair_dims: Mapping[str, int] | None = None):
        super().__init__()
        streams = tuple(streams)
        value_family = dict(value_family or {})
        unknown = set(value_family) - set(streams)
        if unknown:
            raise ConfigError(f"value_family names unknown streams {sorted(unknown)}")
        self.head_names = tuple(h.name for h in actions.heads)
        self.stream_names = streams
        pair_dims = dict(pair_dims or {})
        self.policy = nn.ModuleDict({
            _key(h.name, "head"): (PairHead(h, dim, layers, pair_dims.get(h.name, 0))
                                   if h.kind == "pair" else PolicyHead(h, actions, dim, layers))
            for h in actions.heads})
        self.value = value_heads(streams, dim, value_family, layers, value_params)

    def forward(self, sources: dict[str, Tensor],
                masks: dict[str, Tensor] | None = None,
                pair_features: Mapping[str, Tensor] | None = None
                ) -> dict[str, dict[str, Tensor]]:
        """sources: {'global': (B, C), <set>: (B, N, C), <grid>: (B, H, W, C)};
        masks: existence masks for the non-global sources; pair_features:
        {pair head: (B, N, M, F)} for pair heads that take them.
        Returns {'logits': {head: ...}, 'value_logits': {stream: ...}}."""
        masks = masks or {}
        logits = {}
        for name in self.head_names:
            head = self.policy[name]
            if isinstance(head, PairHead):
                sa, sb = head.sources
                for s in (sa, sb):
                    if s not in sources:
                        raise SchemaError(f"head {name!r}: source {s!r} not provided")
                logits[name] = head(sources[sa], sources[sb], masks[sa], masks[sb],
                                    (pair_features or {}).get(name))
                continue
            if head.source not in sources:
                raise SchemaError(f"head {name!r}: source {head.source!r} not provided")
            logits[name] = head(sources[head.source], masks.get(head.source))
        g = sources["global"]
        return {"logits": logits,
                "value_logits": {s: self.value[s](g) for s in self.stream_names}}


__all__ = ["PolicyHead", "PairHead", "ValueHead", "AuxHead", "Heads", "value_heads", "value_width",
           "VALUE_FAMILIES", "SCALAR_FAMILIES"]

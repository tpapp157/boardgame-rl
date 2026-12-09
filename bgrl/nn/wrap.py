"""The framework wrapper PolicyValue.

A model emits RAW logits ({'logits': {head}, 'value_logits': {stream}}); the
wrapper alone applies legal masks, the ONE joint softmax across all heads and
the value transforms, so custom models cannot get the masking invariants
wrong. Torch twin of core.policy.joint_softmax_np (same NEG fill, max shift,
TINY partition floor and final legal multiply): an all-illegal row gives
probs 0, never NaN or uniform.

Every cross-head reduction (centering, KL, entropy, the chosen cell) uses the
flat concatenation of the heads in ActionSchema order: 'flat_*' plus
'head_offsets' (len(heads) + 1 cumulative offsets).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.schema import ActionSchema
from bgrl.nn.builders import NEG, assert_not_baked

TINY = 1e-30                     # partition-function floor (core.policy.TINY)

SCALAR_TRANSFORMS = ("sigmoid_scalar", "real_scalar")
VALUE_TRANSFORMS = SCALAR_TRANSFORMS + ("hlgauss", "seat_vector")
"""Value families transformed here (scalars, hlgauss and seat_vector)."""
SEAT_MODES = ("softmax", "sigmoid", "identity")
HLGAUSS_SIGMA = 0.75             # sigma = 0.75 * bin width

PASS_THROUGH = ("embeddings", "token_streams", "trunk_stats", "aux",
                "privileged_value_logits")


# ----------------------------------------------------------------------------
# value-family maths (shared with nn/loss.py)
def hlgauss_centers(lo: float, hi: float, bins: int, like: Tensor) -> Tensor:
    """(bins,) bin centres of the uniform grid over [lo, hi]."""
    w = (hi - lo) / bins
    return lo + w * (torch.arange(bins, dtype=like.dtype, device=like.device) + 0.5)


def hlgauss_target(y: Tensor, lo: float, hi: float, bins: int,
                   sigma_ratio: float = HLGAUSS_SIGMA) -> Tensor:
    """(B,) targets -> (B, bins) HL-Gauss distributions: the mass of
    N(y, sigma) in each bin, sigma = sigma_ratio * bin width, renormalised
    over [lo, hi] (y is clamped into [lo, hi] first)."""
    w = (hi - lo) / bins
    sigma = sigma_ratio * w
    y = torch.clamp(y, lo, hi)
    edges = lo + w * torch.arange(bins + 1, dtype=y.dtype, device=y.device)
    cdf = 0.5 * (1.0 + torch.erf((edges[None, :] - y[:, None]) / (sigma * 2.0 ** 0.5)))
    t = cdf[:, 1:] - cdf[:, :-1]
    return t / torch.clamp(t.sum(dim=1, keepdim=True), min=TINY)


def seat_live(batch: Mapping[str, Any], B: int, S: int, device: torch.device) -> Tensor:
    """(B, S) live-seat mask in relative order: slot j < batch['player_count']
    (learn.rows and nn.forward provide it). Without 'player_count' (a model
    called directly, as the test tools do) all S slots are live -- correct
    only when the game is played at max_seats."""
    if "player_count" not in batch:
        return torch.ones(B, S, dtype=torch.bool, device=device)
    pc = torch.as_tensor(batch["player_count"], device=device).reshape(-1).to(torch.long)
    if pc.shape[0] != B:
        raise SchemaError(f"player_count has {pc.shape[0]} rows, batch has {B}")
    return torch.arange(S, device=device)[None, :] < pc.clamp(min=1)[:, None]


def seat_log_softmax(logits: Tensor, live: Tensor) -> Tensor:
    """log softmax over the live seats; NEG - logZ on dead seats (finite)."""
    z = torch.where(live, logits, torch.full_like(logits, NEG))
    return torch.log_softmax(z, dim=-1)


def value_transform(family: str, params: Mapping[str, Any], logits: Tensor,
                    batch: Mapping[str, Any]) -> tuple[Tensor, Tensor | None]:
    """(value (B,) normalised units, per-seat values (B, S) or None).
    sigmoid_scalar: sigmoid; real_scalar: identity; hlgauss: softmax mean
    over the bin centres; seat_vector (relative seat order, slot 0 = the
    acting seat): 'softmax' -> softmax over live seats, 'sigmoid' ->
    per-seat sigmoid, 'identity' -> per-seat value; value = slot 0."""
    if family == "sigmoid_scalar":
        return torch.sigmoid(logits), None
    if family == "real_scalar":
        return logits, None
    if family == "hlgauss":
        c = hlgauss_centers(float(params["lo"]), float(params["hi"]), int(params["bins"]),
                            logits)
        return (torch.softmax(logits, dim=-1) * c).sum(dim=-1), None
    if family == "seat_vector":
        mode = params.get("mode", "softmax")
        live = seat_live(batch, logits.shape[0], logits.shape[1], logits.device)
        if mode == "softmax":
            seats = torch.exp(seat_log_softmax(logits, live)) * live
        elif mode == "sigmoid":
            seats = torch.sigmoid(logits) * live
        else:
            seats = logits * live
        return seats[:, 0], seats
    raise ConfigError(f"unknown value family {family!r}")

Outputs = dict
"""PolicyValue.forward's result: a plain dict (see PolicyValue.forward)."""


def _stream_name_kind(s: Any) -> tuple[str, str | None]:
    if isinstance(s, str):
        return s, None
    return s.name, getattr(s, "kind", None)


def _model_families(model: nn.Module) -> dict[str, str]:
    """value families declared by the model: a `value_family` dict attribute,
    else those of an nn.heads.Heads submodule (lazy import keeps wrap free of
    a hard dependency on the reference heads)."""
    fam = getattr(model, "value_family", None)
    if isinstance(fam, Mapping):
        return dict(fam)
    from bgrl.nn.heads import Heads
    for m in model.modules():
        if isinstance(m, Heads):
            return {s: m.value[s].family for s in m.stream_names}
    return {}


def _family_params(fam: str, name: str, kind: str | None, given: Mapping | None,
                   actions: ActionSchema) -> dict:
    """Validated value params of one stream (see PolicyValue)."""
    p = dict(given or {})
    if fam == "hlgauss":
        if not {"lo", "hi", "bins"} <= set(p):
            raise ConfigError(f"hlgauss stream {name!r} needs value_params {{lo, hi, bins}} "
                              f"(from the model or the value_params argument)")
        p = {"lo": float(p["lo"]), "hi": float(p["hi"]), "bins": int(p["bins"])}
        if not p["hi"] > p["lo"] or p["bins"] < 2:
            raise ConfigError(f"hlgauss stream {name!r}: need hi > lo, bins >= 2, got {p}")
    elif fam == "seat_vector":
        from bgrl.nn.model import seat_vector_mode     # lazy: wrap stays model-free
        p.setdefault("max_seats", actions.max_seats)
        p.setdefault("mode", seat_vector_mode(name, kind))
        if int(p["max_seats"]) < 1 or p["mode"] not in SEAT_MODES:
            raise ConfigError(f"seat_vector stream {name!r}: need max_seats >= 1 and mode in "
                              f"{SEAT_MODES}, got {p}")
        p["max_seats"] = int(p["max_seats"])
    return p


def head_exists(actions: ActionSchema, hi: int, batch: Mapping[str, Tensor],
                shape: torch.Size) -> Tensor | None:
    """(B, *head_shape) bool existence of each cell from the '<axis>_mask'
    of every ragged axis the head spans; None for a head with no axis."""
    h = actions.heads[hi]
    if h.kind == "seat":
        return None
    ex = None
    nd = len(shape) - 1
    for pos, d in enumerate(h.shape):
        if not isinstance(d, str):
            continue
        key = f"{d}_mask"
        if key not in batch:
            raise SchemaError(f"head {h.name!r}: batch lacks existence mask {key!r}")
        m = torch.as_tensor(batch[key]).to(torch.bool)
        if m.dim() != 2 or m.shape[0] != shape[0] or m.shape[1] != shape[1 + pos]:
            raise SchemaError(f"head {h.name!r}: {key} {tuple(m.shape)} does not match "
                              f"logits {tuple(shape)} at axis {pos}")
        view = [shape[0]] + [1] * nd
        view[1 + pos] = shape[1 + pos]
        m = m.reshape(view)
        ex = m if ex is None else ex & m
    return None if ex is None else ex.expand(shape)


def joint_softmax(flat_z: Tensor, flat_legal: Tensor
                  ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Joint masked softmax over (B, C) flat logits. Returns (masked z,
    probs, logp, logZ (B,)). z is NEG off legal; probs exactly 0 off legal;
    logp = z - m - logZ on legal and NEG - logZ off legal (finite)."""
    z = torch.where(flat_legal, flat_z, torch.full_like(flat_z, NEG))
    if z.shape[1] == 0:
        m = z.new_zeros(z.shape[0])
    else:
        m = z.max(dim=1).values.detach()
    e = torch.exp(z - m[:, None]) * flat_legal
    tot = torch.clamp(e.sum(dim=1), min=TINY)
    probs = e / tot[:, None]
    logz = torch.log(tot)
    logp = torch.where(flat_legal, z - m[:, None] - logz[:, None],
                       NEG - logz[:, None].expand_as(z))
    return z, probs, logp, logz


class PolicyValue(nn.Module):
    """Wraps a raw-logit model. forward(batch) -> Outputs (plain dict):

      'logp' / 'probs' / 'masked_logits' / 'legal'  {head: (B, *head_shape)}
      'flat_logits' (masked z), 'flat_legal', 'flat_logp', 'flat_probs'
                    (B, C_total), heads flattened in ActionSchema order
      'head_offsets' list[int], len(heads) + 1 (cumulative, starts at 0)
      'all_illegal' (B,) bool; 'n_all_illegal' 0-d long (metric)
      'value'       {stream: (B,)} normalised units (game units / scale):
                    sigmoid (sigmoid_scalar) | identity (real_scalar) |
                    hlgauss mean | seat_vector slot 0 (see value_transform)
      'value_raw'   {stream: raw value logits} (for the loss)
      'value_seats' {stream: (B, max_seats)} per-seat values, relative seat
                    order, seat_vector streams only (0 on dead seats)
      'privileged_value' / 'privileged_value_raw'  the same for the model's
                    'privileged_value_logits' when it returns them
      plus pass-through 'embeddings', 'token_streams',
      'trunk_stats', 'aux', 'privileged_value_logits' when the model returns them.

    legal = batch['legal:<head>'] AND every ragged-axis existence mask the
    head spans; a head missing 'legal:<head>' is all illegal (as in
    core.policy.joint_softmax_np). value_family resolution: the argument,
    else the model's (value_family attribute or its Heads), else
    'sigmoid_scalar' for 'prob' streams and 'real_scalar' for 'real'.
    value_params ({stream: {lo, hi, bins}} hlgauss, {max_seats, mode}
    seat_vector): the argument, else the model's `value_params`; a
    seat_vector stream defaults to ActionSchema.max_seats and the mode of
    nn.model.seat_vector_mode; hlgauss has no default (ConfigError)."""

    def __init__(self, model: nn.Module, actions: ActionSchema,
                 streams: Iterable[Any], *, value_family: Mapping[str, str] | None = None,
                 value_params: Mapping[str, Mapping[str, Any]] | None = None):
        super().__init__()
        self.model = model
        self.actions = actions
        self.head_names = tuple(h.name for h in actions.heads)
        pairs = [_stream_name_kind(s) for s in streams]
        self.stream_names = tuple(n for n, _ in pairs)
        fam = dict(value_family) if value_family is not None else _model_families(model)
        unknown = set(fam) - set(self.stream_names)
        if value_family is not None and unknown:
            raise ConfigError(f"value_family names unknown streams {sorted(unknown)}")
        given = value_params if value_params is not None else getattr(model, "value_params",
                                                                       None)
        given = dict(given) if isinstance(given, Mapping) else {}
        self.value_family: dict[str, str] = {}
        self.value_params: dict[str, dict] = {}
        for name, kind in pairs:
            f = fam.get(name) or ("real_scalar" if kind == "real" else "sigmoid_scalar")
            if f not in VALUE_TRANSFORMS:
                raise ConfigError(f"stream {name!r}: unknown value family {f!r}")
            self.value_family[name] = f
            self.value_params[name] = _family_params(f, name, kind, given.get(name), actions)

    def train(self, mode: bool = True) -> PolicyValue:
        if mode:
            assert_not_baked(self, "PolicyValue.train()")
        return super().train(mode)

    def forward(self, batch: Mapping[str, Tensor]) -> Outputs:
        raw = self.model(batch)
        logits = raw.get("logits")
        if not isinstance(logits, Mapping):
            raise SchemaError("model output lacks 'logits' {head: tensor}")
        missing = [h for h in self.head_names if h not in logits]
        extra = sorted(set(logits) - set(self.head_names))
        if missing or extra:
            raise SchemaError(f"model logits: missing heads {missing}, unknown {extra}")
        out: Outputs = self._policy(batch, logits)
        value, vraw, seats = self._values(raw.get("value_logits") or {}, batch, "value_logits")
        out.update({"value": value, "value_raw": vraw})
        if seats:
            out["value_seats"] = seats
        if raw.get("privileged_value_logits"):
            pv, praw, _ = self._values(raw["privileged_value_logits"], batch,
                                       "privileged_value_logits")
            out.update({"privileged_value": pv, "privileged_value_raw": praw})
        for k in PASS_THROUGH:
            if k in raw:
                out[k] = raw[k]
        return out

    # ------------------------------------------------------------------
    def _policy(self, batch: Mapping[str, Tensor], logits: Mapping[str, Tensor]) -> Outputs:
        flat_z, flat_l, shapes, offsets = [], [], [], [0]
        B = None
        for hi, name in enumerate(self.head_names):
            z = logits[name]
            if B is None:
                B = z.shape[0]
            if z.shape[0] != B:
                raise SchemaError(f"head {name!r}: batch dim {z.shape[0]}, expected {B}")
            key = f"legal:{name}"
            if key in batch:
                leg = torch.as_tensor(batch[key], device=z.device).to(torch.bool)
                if tuple(leg.shape) != tuple(z.shape):
                    raise SchemaError(f"head {name!r}: logits {tuple(z.shape)} vs "
                                      f"{key} {tuple(leg.shape)}")
            else:
                leg = torch.zeros(z.shape, dtype=torch.bool, device=z.device)
            ex = head_exists(self.actions, hi, batch, z.shape)
            if ex is not None:
                leg = leg & ex.to(leg.device)
            shapes.append(tuple(z.shape))
            flat_z.append(z.reshape(B, -1))
            flat_l.append(leg.reshape(B, -1))
            offsets.append(offsets[-1] + flat_z[-1].shape[1])
        fz = torch.cat(flat_z, dim=1)
        fl = torch.cat(flat_l, dim=1)
        z, probs, logp, _ = joint_softmax(fz, fl)
        all_illegal = ~fl.any(dim=1)

        def split(t: Tensor) -> dict[str, Tensor]:
            return {n: t[:, offsets[i]:offsets[i + 1]].reshape(shapes[i])
                    for i, n in enumerate(self.head_names)}

        return {"logp": split(logp), "probs": split(probs), "masked_logits": split(z),
                "legal": split(fl), "flat_logits": z, "flat_legal": fl,
                "flat_logp": logp, "flat_probs": probs, "head_offsets": offsets,
                "all_illegal": all_illegal, "n_all_illegal": all_illegal.sum()}

    def _values(self, value_logits: Mapping[str, Tensor], batch: Mapping[str, Any],
                key: str) -> tuple[dict, dict, dict]:
        missing = [s for s in self.stream_names if s not in value_logits]
        if missing:
            raise SchemaError(f"model {key} lack streams {missing}")
        value, raw, seats = {}, {}, {}
        for s in self.stream_names:
            v = value_logits[s]
            fam, p = self.value_family[s], self.value_params[s]
            want = {"hlgauss": p.get("bins"), "seat_vector": p.get("max_seats")}.get(fam)
            if (want is None and v.dim() != 1) or (want is not None and (
                    v.dim() != 2 or v.shape[1] != want)):
                exp = "(B,)" if want is None else f"(B, {want})"
                raise SchemaError(f"stream {s!r}: {fam} {key} must be {exp}, got "
                                  f"{tuple(v.shape)}")
            raw[s] = v
            value[s], sv = value_transform(fam, p, v, batch)
            if sv is not None:
                seats[s] = sv
        return value, raw, seats


def flat_cell_index(batch: Mapping[str, Tensor], head_offsets: Sequence[int],
                    actions: ActionSchema | Sequence[str]) -> Tensor:
    """(B,) long index of the chosen cell in the flat (B, C_total) support,
    from the one-hot 'act:<head>' masks at PADDED positions; -1 for a row
    with no chosen cell (value-only rows). More than one chosen cell in a
    row raises SchemaError."""
    names = ([h.name for h in actions.heads] if isinstance(actions, ActionSchema)
             else list(actions))
    if len(head_offsets) != len(names) + 1:
        raise SchemaError(f"head_offsets has {len(head_offsets)} entries for "
                          f"{len(names)} heads")
    idx = None
    count = None
    for i, name in enumerate(names):
        act = batch.get(f"act:{name}")
        if act is None:
            continue
        a = torch.as_tensor(act).to(torch.bool)
        a = a.reshape(a.shape[0], -1)
        width = head_offsets[i + 1] - head_offsets[i]
        if a.shape[1] != width:
            raise SchemaError(f"act:{name} has {a.shape[1]} cells per row, the "
                              f"head has {width}")
        hit = a.any(dim=1)
        pos = a.to(torch.uint8).argmax(dim=1) + head_offsets[i]
        n = a.sum(dim=1)
        if idx is None:
            idx = torch.full(hit.shape, -1, dtype=torch.long, device=a.device)
            count = torch.zeros(hit.shape, dtype=torch.long, device=a.device)
        idx = torch.where(hit, pos.to(torch.long), idx)
        count = count + n
    if idx is None:
        raise SchemaError("flat_cell_index: batch has no 'act:<head>' entry")
    if bool((count > 1).any()):
        raise SchemaError("flat_cell_index: a row has more than one chosen cell")
    return idx


__all__ = ["PolicyValue", "Outputs", "joint_softmax", "head_exists",
           "flat_cell_index", "VALUE_TRANSFORMS", "TINY",
           "hlgauss_centers", "hlgauss_target", "seat_live", "seat_log_softmax",
           "value_transform", "SEAT_MODES", "HLGAUSS_SIGMA"]

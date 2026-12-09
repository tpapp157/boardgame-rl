"""BGRLModel base, build_model and the model-contract checks.

Contract: forward(batch: dict[str, Tensor]) -> {
    'logits':       {head: (B, *padded head shape)}   RAW
    'value_logits': {stream: (B,)}                     RAW (scalar families)
    optional 'embeddings', 'privileged_value_logits', 'aux',
    'token_streams', 'trunk_stats'}.
A model with an attribute emit_token_streams (False) is switched to True for
the epoch-end probe and then returns 'token_streams' and 'trunk_stats'
(ReferenceTrunk.forward); what a model does not return is not reported.
Legal masking, the joint softmax and value transforms are the wrapper's
(nn/wrap.py). Every model returned by build_model carries the metadata the
checkpoint meta needs (nn/checkpoint.py): schema_hash, heads (ActionSchema order),
streams, builder ('module:fn'), builder_config (canonical JSON) and
value_family.
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import nn

from bgrl.core.config import to_dict
from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.schema import ActionSchema, TensorSchema, canonical_json, schema_hash
from bgrl.nn.model_config import DEFAULT_BUILDER, HLGAUSS_BINS, ModelConfig

SCALAR_FAMILIES = ("sigmoid_scalar", "real_scalar")
VALUE_FAMILIES = SCALAR_FAMILIES + ("hlgauss", "seat_vector")


def seat_vector_mode(name: str, kind: str | None) -> str:
    """'softmax' for the constant-sum 'win' stream (one distribution over the
    live seats), 'sigmoid' for other prob streams (per-seat BCE), 'identity'
    for real streams (per-seat regression)."""
    if kind == "real":
        return "identity"
    return "softmax" if name == "win" else "sigmoid"


def resolve_value_params(streams: Iterable[Any], value_family: Mapping[str, str],
                         cfg: ModelConfig, max_seats: int = 0) -> dict[str, dict]:
    """{stream: params} for the non-scalar families: hlgauss {lo, hi, bins}
    (normalised units; cfg.hlgauss global keys and/or per-stream dicts),
    seat_vector {max_seats, mode}. Scalar families get {}."""
    out: dict[str, dict] = {}
    hl = dict(cfg.hlgauss or {})
    glob = {k: v for k, v in hl.items() if k in ("lo", "hi", "bins")}
    per = {k: v for k, v in hl.items() if k not in ("lo", "hi", "bins")}
    names = {n for n, _ in stream_names_kinds(streams)}
    bad = sorted(k for k, v in per.items() if k not in names or not isinstance(v, Mapping))
    if bad:
        raise ConfigError(f"ModelConfig.hlgauss: keys {bad} are neither lo/hi/bins nor "
                          f"a stream name with a {{lo, hi, bins}} dict")
    for n, k in stream_names_kinds(streams):
        fam = value_family[n]
        if fam not in VALUE_FAMILIES:
            raise ConfigError(f"stream {n!r}: unknown value family {fam!r} "
                              f"(one of {VALUE_FAMILIES})")
        if fam == "hlgauss":
            p = {"lo": 0.0 if k != "real" else -1.0, "hi": 1.0, "bins": HLGAUSS_BINS}
            p.update(glob)
            p.update(per.get(n, {}))
            extra = sorted(set(p) - {"lo", "hi", "bins"})
            if extra:
                raise ConfigError(f"hlgauss params for {n!r}: unknown keys {extra}")
            p = {"lo": float(p["lo"]), "hi": float(p["hi"]), "bins": int(p["bins"])}
            if not p["hi"] > p["lo"] or p["bins"] < 2:
                raise ConfigError(f"hlgauss params for {n!r} need hi > lo and bins >= 2, "
                                  f"got {p}")
            out[n] = p
        elif fam == "seat_vector":
            ms = int(cfg.max_seats or max_seats)
            if ms < 1:
                raise ConfigError(f"seat_vector stream {n!r} needs ModelConfig.max_seats "
                                  f"(or ActionSchema.max_seats) >= 1")
            out[n] = {"max_seats": ms, "mode": seat_vector_mode(n, k)}
        else:
            out[n] = {}
    return out


def stream_names_kinds(streams: Iterable[Any]) -> list[tuple[str, str | None]]:
    """[(name, kind)] from StreamSpecs or plain names (kind None)."""
    out = []
    for s in streams:
        if isinstance(s, str):
            out.append((s, None))
        else:
            out.append((s.name, getattr(s, "kind", None)))
    if not out:
        raise ConfigError("a model needs at least one value stream")
    return out


def resolve_value_family(streams: Iterable[Any], cfg: ModelConfig) -> dict[str, str]:
    """{stream: family}: cfg.value_family, else sigmoid_scalar for 'prob'
    (and unknown) streams, real_scalar for 'real' streams (as the wrapper)."""
    pairs = stream_names_kinds(streams)
    names = {n for n, _ in pairs}
    unknown = sorted(set(cfg.value_family) - names)
    if unknown:
        raise ConfigError(f"ModelConfig.value_family names unknown streams {unknown}")
    return {n: cfg.value_family.get(n) or ("real_scalar" if k == "real" else "sigmoid_scalar")
            for n, k in pairs}


class BGRLModel(nn.Module):
    """Base for framework models: metadata attributes + check_outputs.

    Subclasses set heads / streams / value_family in __init__; build_model
    stamps builder, builder_config and schema_hash."""

    schema_hash: str | None = None
    builder: str = ""
    builder_config: str = "{}"

    def __init__(self, actions: ActionSchema, streams: Iterable[Any],
                 value_family: Mapping[str, str],
                 value_params: Mapping[str, Mapping[str, Any]] | None = None):
        super().__init__()
        self.actions = actions
        self.heads = tuple(h.name for h in actions.heads)
        self.streams = tuple(n for n, _ in stream_names_kinds(streams))
        self.value_family = dict(value_family)
        self.value_params = {s: dict((value_params or {}).get(s, {})) for s in self.streams}

    def check_outputs(self, out: Mapping[str, Any], batch: Mapping[str, Any]) -> None:
        check_outputs(out, batch, self.actions, self.streams, self.value_family,
                      self.value_params)


def _batch_size(batch: Mapping[str, Any]) -> int:
    for v in batch.values():
        if hasattr(v, "shape") and len(v.shape) >= 1:
            return int(v.shape[0])
    raise SchemaError("batch holds no array")


def padded_head_shape(actions: ActionSchema, i: int, batch: Mapping[str, Any]
                      ) -> tuple[int, ...]:
    """Head i's shape at the batch's padded widths ('<axis>_mask' widths)."""
    widths = {}
    for d in actions.heads[i].shape:
        if isinstance(d, str):
            key = f"{d}_mask"
            if key not in batch:
                raise SchemaError(f"head {actions.heads[i].name!r}: batch lacks {key!r}")
            widths[d] = int(batch[key].shape[1])
    return actions.head_shape(i, widths)


def _value_shape(fam: str, params: Mapping[str, Any], B: int) -> tuple[int, ...] | None:
    if fam in SCALAR_FAMILIES:
        return (B,)
    if fam == "hlgauss" and "bins" in params:
        return (B, int(params["bins"]))
    if fam == "seat_vector" and "max_seats" in params:
        return (B, int(params["max_seats"]))
    return None


def check_outputs(out: Mapping[str, Any], batch: Mapping[str, Any], actions: ActionSchema,
                  streams: Iterable[str], value_family: Mapping[str, str] | None = None,
                  value_params: Mapping[str, Mapping[str, Any]] | None = None) -> None:
    """Raise SchemaError unless `out` honours the model contract for `batch`:
    exactly the ActionSchema heads, each (B, *padded head shape); one value
    logit per stream, (B,) for scalar families, (B, bins) hlgauss, (B,
    max_seats) seat_vector (when value_params give the width); the same for
    'privileged_value_logits' when present; every tensor finite."""
    B = _batch_size(batch)
    logits = out.get("logits")
    if not isinstance(logits, Mapping):
        raise SchemaError("model output lacks 'logits' {head: tensor}")
    names = [h.name for h in actions.heads]
    if set(logits) != set(names):
        raise SchemaError(f"model logits heads {sorted(logits)} != {names}")
    for i, name in enumerate(names):
        z = logits[name]
        want = (B, *padded_head_shape(actions, i, batch))
        if tuple(z.shape) != want:
            raise SchemaError(f"logits[{name!r}] shape {tuple(z.shape)}, expected {want}")
        if not bool(torch.isfinite(z).all()):
            raise SchemaError(f"logits[{name!r}] has non-finite values")
    streams = list(streams)
    fam = dict(value_family or {})
    params = dict(value_params or {})
    keys = ["value_logits"] + (["privileged_value_logits"]
                               if "privileged_value_logits" in out else [])
    for key in keys:
        vl = out.get(key)
        if not isinstance(vl, Mapping):
            raise SchemaError(f"model output lacks {key!r} {{stream: tensor}}")
        if set(vl) != set(streams):
            raise SchemaError(f"{key} streams {sorted(vl)} != {sorted(streams)}")
        for s in streams:
            v = vl[s]
            want = _value_shape(fam.get(s, "sigmoid_scalar"), params.get(s, {}), B)
            if want is not None and tuple(v.shape) != want:
                raise SchemaError(f"{key}[{s!r}] shape {tuple(v.shape)}, expected {want}")
            if v.shape[0] != B:
                raise SchemaError(f"{key}[{s!r}] batch dim {v.shape[0]} != {B}")
            if not bool(torch.isfinite(v).all()):
                raise SchemaError(f"{key}[{s!r}] has non-finite values")


def resolve_builder(path: str):
    """'module:function' -> the callable."""
    mod_name, _, fn_name = path.partition(":")
    if not mod_name or not fn_name:
        raise ConfigError(f"builder {path!r} is not 'module:function'")
    try:
        mod = importlib.import_module(mod_name)
    except ImportError as e:
        raise ConfigError(f"builder {path!r}: cannot import {mod_name!r}: {e}") from None
    fn = getattr(mod, fn_name, None)
    if not callable(fn):
        raise ConfigError(f"builder {path!r}: {fn_name!r} is not a callable in {mod_name}")
    return fn


def build_model(schema: TensorSchema, actions: ActionSchema, streams: Iterable[Any],
                cfg: ModelConfig | None = None, *, encoder_version: str | None = None
                ) -> nn.Module:
    """Build cfg.builder(schema, actions, streams, cfg) and stamp the
    metadata attributes. schema_hash is set only when encoder_version is
    given (it is part of the hash; a guessed one would be wrong) -- pass
    gm.encoder.encoder_version, or use build_for_game."""
    cfg = ModelConfig() if cfg is None else cfg
    if not isinstance(cfg, ModelConfig):
        raise ConfigError(f"build_model needs a ModelConfig, got {type(cfg).__name__}")
    streams = tuple(streams)
    model = resolve_builder(cfg.builder)(schema, actions, streams, cfg)
    if not isinstance(model, nn.Module):
        raise ConfigError(f"builder {cfg.builder!r} returned {type(model).__name__}, "
                          f"not an nn.Module")
    model.builder = cfg.builder
    model.builder_config = canonical_json(to_dict(cfg))
    model.schema_hash = (None if encoder_version is None
                         else schema_hash(schema, actions, encoder_version))
    if not isinstance(model, BGRLModel):          # custom models get the names too
        model.heads = tuple(h.name for h in actions.heads)
        model.streams = tuple(n for n, _ in stream_names_kinds(streams))
        if not isinstance(getattr(model, "value_family", None), Mapping):
            model.value_family = resolve_value_family(streams, cfg)
        if not isinstance(getattr(model, "value_params", None), Mapping):
            model.value_params = resolve_value_params(streams, model.value_family, cfg,
                                                      actions.max_seats)
    return model


def build_for_game(gm: Any, cfg: ModelConfig | None = None) -> nn.Module:
    """build_model for a GameModule: its encoder's schema, actions and
    encoder_version (so schema_hash is set) and its streams. A seat_vector
    model with cfg.max_seats == 0 gets GameModule.max_seats (recorded in
    builder_config, so the checkpoint rebuilds the same width)."""
    enc = gm.encoder
    cfg = ModelConfig() if cfg is None else cfg
    if (isinstance(cfg, ModelConfig) and not cfg.max_seats
            and "seat_vector" in dict(cfg.value_family).values()):
        cfg = dataclasses.replace(cfg, max_seats=int(gm.max_seats))
    return build_model(enc.schema, enc.actions, gm.streams, cfg,
                       encoder_version=enc.encoder_version)


def param_count(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad or not trainable_only)


__all__ = ["BGRLModel", "ModelConfig", "DEFAULT_BUILDER", "build_model", "build_for_game",
           "check_outputs", "padded_head_shape", "resolve_builder",
           "resolve_value_family", "resolve_value_params", "seat_vector_mode",
           "stream_names_kinds", "param_count", "SCALAR_FAMILIES",
           "VALUE_FAMILIES"]

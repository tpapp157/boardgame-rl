"""Forwarder: the ONE collate -> forward -> slice path shared by the
inference server and LocalInference.

A reply is the wire dict {'priors': {head: float32 flat array at the
ITEM's unpadded head shape} | None, 'values': {stream: float}} (values in
normalised units, as PolicyValue['value']; core.play scales bootstraps to
game units), plus 'seat': {stream: float32 (max_seats,)} when the model has
seat_vector value streams: every seat's value as the ENCODED seat's
information set sees it, in RELATIVE seat order (slot 0 = the encoded
seat, so values[s] == seat[s][0]; 0 on dead slots). Callers rotate it to
absolute seats with core.seats (play.analyzer does). Replies of models
without seat_vector streams carry no 'seat' key. Legal masks travel with the
observation and the wrapper applies them, so replies never put mass on an
illegal cell.

InferRequest.player_count becomes batch['player_count'], as in learner
batches; one batch may mix counts. A softmax seat_vector stream shares
probability between seats, so a request without a count is refused there:
guessing max_seats would give empty seats a share.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from bgrl.core.agents import InferRequest
from bgrl.core.batching import collate, slice_back
from bgrl.core.errors import ConfigError, InfraError, SchemaError
from bgrl.core.metrics import PERF
from bgrl.nn.builders import bake_copy, is_baked
from bgrl.nn.gpu import CachePolicy, clear_cache
from bgrl.nn.wrap import PolicyValue


@dataclass
class ServedModel:
    model: PolicyValue            # baked (inference-only) unless bake=False
    schema: Any                   # TensorSchema used to collate requests
    meta: dict


def _as_request(r: Any, model_id: str) -> InferRequest:
    if isinstance(r, InferRequest):
        return r
    if isinstance(r, Mapping):                    # a bare enc dict (no masks, no count)
        return InferRequest(model_id, dict(r))
    raise SchemaError(f"Forwarder: cannot serve a {type(r).__name__}")


def _player_counts(pv: PolicyValue, reqs: Sequence[InferRequest], model_id: str
                   ) -> np.ndarray | None:
    """(B,) int8 batch['player_count'], or None when no request has a count.
    In a partly counted batch the others count as full tables, which is what
    a batch without the key means."""
    counts = [r.player_count for r in reqs]
    if any(c is None for c in counts):
        shared = [s for s, f in pv.value_family.items()
                  if f == "seat_vector" and pv.value_params[s]["mode"] == "softmax"]
        if shared:
            raise SchemaError(f"model {model_id!r}: a request has no player_count, which the "
                              f"softmax seat_vector stream(s) {shared} need to leave out "
                              f"empty seats; pass InferRequest(..., "
                              f"player_count=obs.num_players)")
        if all(c is None for c in counts):
            return None
    full = max(int(pv.actions.max_seats), 1)
    return np.asarray([full if c is None else int(c) for c in counts], dtype=np.int8)


class Forwarder:
    """Holds served models by id and answers lists of requests for one model
    with one batched forward."""

    def __init__(self, device: str | torch.device = "cpu",
                 cache_policy: CachePolicy | None = None, *, bake: bool = True):
        self.device = torch.device(device)
        self.cache_policy = cache_policy or CachePolicy()
        self.bake = bool(bake)
        self.models: dict[str, ServedModel] = {}

    def add_model(self, model_id: str, src: str | os.PathLike | PolicyValue, *,
                  schema: Any = None, gm: Any = None, meta: dict | None = None) -> ServedModel:
        """src: a checkpoint directory (nn.checkpoint.load_model) or a
        PolicyValue (a baked COPY is served; the original is never touched).
        The collate schema comes from gm, `schema`, or the checkpoint's game."""
        if isinstance(src, PolicyValue):
            pv = src
            if self.bake:
                pv = bake_copy(pv)
            elif not is_baked(pv):
                pv.eval()
            pv.to(self.device)
            m = dict(meta or {})
        elif isinstance(src, (str, os.PathLike)):
            from bgrl.nn.checkpoint import load_model
            # the game (gm, else meta['game']) supplies schema / actions / streams
            pv, m = load_model(src, self.device, gm=gm, baked=self.bake)
            if gm is None and schema is None and m.get("game"):
                from bgrl.core.game import load_game
                gm = load_game(m["game"])
        else:
            raise ConfigError(f"add_model({model_id!r}): src must be a checkpoint dir or a "
                              f"PolicyValue, got {type(src).__name__}")
        if schema is None and gm is not None:
            schema = gm.encoder.schema
        if schema is None:
            raise ConfigError(f"add_model({model_id!r}): no TensorSchema (pass gm or schema)")
        sm = ServedModel(pv, schema, m)
        self.models[model_id] = sm
        return sm

    def remove_model(self, model_id: str) -> None:
        self.models.pop(model_id, None)
        clear_cache(self.device)

    def run(self, model_id: str, requests: Sequence[Any]) -> list[dict]:
        """One collate + forward for all requests of one model; replies in
        request order."""
        sm = self.models.get(model_id)
        if sm is None:
            raise InfraError(f"Forwarder: model {model_id!r} is not loaded")
        reqs = [_as_request(r, model_id) for r in requests]
        if not reqs:
            return []
        pv = sm.model
        actions = pv.actions
        # core.batching.collate times itself as 'collate' (one count per forward)
        batch_np, sizes = collate(sm.schema, [r.enc for r in reqs],
                                  legal=[r.legal or {} for r in reqs], actions=actions)
        counts = _player_counts(pv, reqs, model_id)
        if counts is not None:
            batch_np["player_count"] = counts
        nb = self.device.type == "cuda"
        with torch.inference_mode():
            batch = {k: torch.from_numpy(np.ascontiguousarray(v)).to(self.device,
                                                                      non_blocking=nb)
                     for k, v in batch_np.items()}
            with PERF.timer(f"forward:{model_id}"):
                out = pv(batch)
            probs = {h: t.float().cpu().numpy() for h, t in out["probs"].items()}
            values = {s: t.float().cpu().numpy() for s, t in out["value"].items()}
            seats = {s: t.float().cpu().numpy()
                     for s, t in (out.get("value_seats") or {}).items()}
        del out, batch
        if self.cache_policy.check(self.device):        # outside the timed forward
            clear_cache(self.device)
        replies = []
        for i, r in enumerate(reqs):
            vals = {s: float(v[i]) for s, v in values.items()}
            rep: dict = {"priors": None, "values": vals}
            if seats:                                   # seat_vector streams only
                rep["seat"] = {s: np.array(v[i], dtype=np.float32) for s, v in seats.items()}
            if r.want != "value":
                rep["priors"] = {h: a.astype(np.float32, copy=False)
                                 for h, a in slice_back(actions, probs, sizes, i).items()}
            replies.append(rep)
        return replies


__all__ = ["Forwarder", "ServedModel"]

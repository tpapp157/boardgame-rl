"""LocalInference: the in-process server substitute for run_sync drivers,
interactive sessions, the bench and analysis.

CPU by default, so it leaves the GPU to training jobs. Models live in an LRU
with pins; unknown ids can be loaded on demand through `resolver`
(model_id -> checkpoint dir or PolicyValue).

PROVIDERS. `providers` maps a model-id prefix (e.g. 'other:') to an object serving non-torch models
in-process -- or a 'module:attr' naming one (a class is instantiated):
    load(model_id, src, device) -> handle      # src: what add_model got
                                               # (None on demand: the id
                                               # names the model)
    forward(handle, requests) -> [reply dict]  # one batch, request order;
                                               # see nn/forward.py
    unload(handle) -> None                     # optional
Provider models share the LRU / pins and the CachePolicy (empty_cache after
forwards and unloads). nn never imports a provider's package: the caller
passes it in.
"""

from __future__ import annotations

import importlib
import os
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import torch

from bgrl.core.errors import ConfigError, InfraError
from bgrl.nn.forward import Forwarder
from bgrl.nn.gpu import CachePolicy, clear_cache
from bgrl.nn.wrap import PolicyValue


class ModelProvider(Protocol):
    def load(self, model_id: str, src: Any, device: torch.device) -> Any: ...
    def forward(self, handle: Any, requests: Sequence[Any]) -> list[dict]: ...


def _load_provider(ref: Any) -> Any:
    obj = ref
    if isinstance(ref, str):
        if ref.count(":") != 1:
            raise ConfigError(f"provider ref must be 'module:attr', got {ref!r}")
        mod_name, attr = ref.split(":")
        try:
            obj = importlib.import_module(mod_name)
            for part in attr.split("."):
                obj = getattr(obj, part)
        except (ImportError, AttributeError) as e:
            raise ConfigError(f"cannot load provider {ref!r}: {e}") from e
    if isinstance(obj, type):
        obj = obj()
    if not (callable(getattr(obj, "load", None)) and callable(getattr(obj, "forward", None))):
        raise ConfigError(f"provider {ref!r} lacks load() / forward()")
    return obj


class LocalInference:
    """__call__(requests) -> replies (any mix of model ids, request order
    kept); forward(model_id, requests) is the core.play Forward signature,
    so `run_sync(gens, local.forward)` works."""

    def __init__(self, device: str | torch.device = "cpu", *, max_models: int = 8,
                 cache_policy: CachePolicy | None = None, bake: bool = True, gm: Any = None,
                 schema: Any = None,
                 resolver: Callable[[str], str | os.PathLike | PolicyValue] | None = None,
                 providers: Mapping[str, Any] | None = None):
        if max_models < 1:
            raise ConfigError(f"LocalInference.max_models must be >= 1, got {max_models}")
        self.fwd = Forwarder(device, cache_policy, bake=bake)
        self.max_models = int(max_models)
        self.gm = gm
        self.schema = schema                   # default collate schema (else gm's)
        self.resolver = resolver
        for pre in providers or {}:
            if not isinstance(pre, str) or not pre:
                raise ConfigError(f"provider prefix must be a non-empty str, got {pre!r}")
        self.providers: dict[str, Any] = dict(providers or {})     # prefix -> provider | ref
        self._foreign: dict[str, tuple[Any, Any]] = {}           # id -> (provider, handle)
        self._lru: OrderedDict[str, bool] = OrderedDict()     # id -> pinned

    # ------------------------------------------------------------------
    def provider_for(self, model_id: str) -> Any:
        """The provider serving model_id (longest matching prefix), loaded
        on first use; None for torch checkpoints."""
        best = max((p for p in self.providers if model_id.startswith(p)), key=len, default=None)
        if best is None:
            return None
        prov = self.providers[best]
        if isinstance(prov, str) or isinstance(prov, type):
            prov = self.providers[best] = _load_provider(prov)
        return prov

    def knows(self, model_id: str) -> bool:
        """Loaded, or loadable on demand (resolver / provider)."""
        return (model_id in self._lru or self.resolver is not None
                or self.provider_for(model_id) is not None)

    def add_model(self, model_id: str, src: str | os.PathLike | PolicyValue | None, *,
                  pinned: bool = False, gm: Any = None, schema: Any = None) -> None:
        prov = self.provider_for(model_id)
        if prov is not None:
            if model_id in self._foreign:
                self._unload_foreign(model_id)
            self._foreign[model_id] = (prov, prov.load(model_id, src, self.fwd.device))
        else:
            self.fwd.add_model(model_id, src, gm=gm if gm is not None else self.gm,
                               schema=schema if schema is not None else self.schema)
        self._lru[model_id] = bool(pinned)
        self._lru.move_to_end(model_id)
        self._evict()

    def _evict(self) -> None:
        while len(self._lru) > self.max_models:
            # never the most recent entry (it is about to be used)
            victim = next((k for k, pinned in list(self._lru.items())[:-1] if not pinned),
                          None)
            if victim is None:
                return                          # all pinned: over budget, keep them
            del self._lru[victim]
            self._remove(victim)

    def _unload_foreign(self, model_id: str) -> None:
        prov, handle = self._foreign.pop(model_id)
        unload = getattr(prov, "unload", None)
        if callable(unload):
            unload(handle)
        del handle
        clear_cache(self.fwd.device)

    def _remove(self, model_id: str) -> None:
        if model_id in self._foreign:
            self._unload_foreign(model_id)
        else:
            self.fwd.remove_model(model_id)

    def remove_model(self, model_id: str) -> None:
        self._lru.pop(model_id, None)
        self._remove(model_id)

    def pin(self, model_id: str, pinned: bool = True) -> None:
        if model_id not in self._lru:
            raise InfraError(f"LocalInference: model {model_id!r} is not loaded")
        self._lru[model_id] = bool(pinned)
        self._evict()

    @property
    def loaded(self) -> list[str]:
        """Model ids, least recently used first."""
        return list(self._lru)

    def _ensure(self, model_id: str) -> None:
        if model_id in self._lru:
            self._lru.move_to_end(model_id)
            return
        if self.provider_for(model_id) is not None:
            self.add_model(model_id, None)          # the provider reads the id
            return
        if self.resolver is None:
            raise InfraError(f"LocalInference: unknown model {model_id!r} and no resolver")
        self.add_model(model_id, self.resolver(model_id))

    # ------------------------------------------------------------------
    def forward(self, model_id: str, requests: Sequence[Any]) -> list[dict]:
        self._ensure(model_id)
        foreign = self._foreign.get(model_id)
        if foreign is None:
            return self.fwd.run(model_id, requests)
        prov, handle = foreign
        replies = prov.forward(handle, list(requests))
        if len(replies) != len(requests):
            raise InfraError(f"provider for {model_id!r} returned {len(replies)} replies for "
                             f"{len(requests)} requests")
        if self.fwd.cache_policy.check(self.fwd.device):     # same rule as Forwarder.run
            clear_cache(self.fwd.device)
        return replies

    def __call__(self, requests: Sequence[Any]) -> list[dict]:
        groups: dict[str, list[int]] = {}
        for i, r in enumerate(requests):
            groups.setdefault(r.model_id, []).append(i)
        out: list[Any] = [None] * len(requests)
        for mid, idx in groups.items():
            for i, rep in zip(idx, self.forward(mid, [requests[i] for i in idx])):
                out[i] = rep
        return out


__all__ = ["LocalInference", "ModelProvider"]

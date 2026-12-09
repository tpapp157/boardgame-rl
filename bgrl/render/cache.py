"""Render cache: an LRU keyed (session_id, version, principal_id,
viewspec_hash, layer). Thread-safe (HTTP handlers render concurrently)."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any

DEFAULT_SIZE = 256


class RenderCache:
    def __init__(self, size: int = DEFAULT_SIZE):
        if size < 1:
            raise ValueError("RenderCache size must be >= 1")
        self.size = int(size)
        self._d: OrderedDict[Hashable, Any] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: Hashable, make: Callable[[], Any]) -> Any:
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                self.hits += 1
                return self._d[key]
            self.misses += 1
        val = make()                       # outside the lock: renders can be slow
        with self._lock:
            self._d[key] = val
            self._d.move_to_end(key)
            while len(self._d) > self.size:
                self._d.popitem(last=False)
        return val

    def drop(self, pred: Callable[[Hashable], bool]) -> int:
        """Remove keys matching pred (e.g. a closed session)."""
        with self._lock:
            ks = [k for k in self._d if pred(k)]
            for k in ks:
                del self._d[k]
            return len(ks)

    def __len__(self) -> int:
        return len(self._d)

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "size": len(self._d)}


__all__ = ["RenderCache", "DEFAULT_SIZE"]

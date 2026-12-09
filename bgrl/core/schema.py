"""TensorSchema and ActionSchema.

One frozen declaration of every tensor an encoder emits and every policy
head, read by batching, storage, the reference trunk, hashing and the
conformance kit. Ragged dimensions are NAMED AXES; batching pads each to the
batch maximum. There are no derived axes ('a+b'): a concatenated set gets
its own axis and the encoder asserts its size.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from bgrl.core.errors import SchemaError

_ROLE_RES = (re.compile(r"entities:\w+"), re.compile(r"grid:\w+"),
             re.compile(r"relation:\w+->\w+"), re.compile(r"index_into:\w+"),
             re.compile(r"pair:\w+->\w+"), re.compile(r"cellmask:\w+"),
             re.compile(r"grid_index:\w+"))
_ROLE_WORDS = ("global", "privileged")
STORE_MODES = (None, "dedup")


@dataclass(frozen=True)
class AxisSpec:
    name: str


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int | str, ...]
    dtype: str = "float32"
    store_dtype: str | None = None   # on-disk dtype; None = dtype
    static: bool = False             # constant for the whole game, all seats
    role: str | None = None
    store: str | None = None         # 'dedup': stored only when changed

    @property
    def disk_dtype(self) -> str:
        return self.store_dtype or self.dtype


def _role_ok(role: str | None) -> bool:
    return role is None or role in _ROLE_WORDS or any(r.fullmatch(role) for r in _ROLE_RES)


@dataclass(frozen=True)
class TensorSchema:
    tensors: tuple[TensorSpec, ...]
    axes: tuple[AxisSpec, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "tensors", tuple(self.tensors))
        object.__setattr__(self, "axes", tuple(self.axes))
        axis_names = [a.name for a in self.axes]
        _unique(axis_names, "axis")
        _unique([t.name for t in self.tensors], "tensor")
        declared = set(axis_names)
        for t in self.tensors:
            if not isinstance(t.shape, tuple):
                raise SchemaError(f"tensor {t.name!r}: shape must be a tuple")
            for d in t.shape:
                if isinstance(d, str):
                    if "+" in d:
                        raise SchemaError(f"tensor {t.name!r}: derived axis {d!r} is "
                                          f"not allowed; declare a separate axis")
                    if d not in declared:
                        raise SchemaError(f"tensor {t.name!r}: axis {d!r} is not declared")
                elif not (isinstance(d, int) and d >= 0):
                    raise SchemaError(f"tensor {t.name!r}: bad dimension {d!r}")
            for dt in (t.dtype, t.disk_dtype):
                try:
                    np.dtype(dt)
                except TypeError as exc:
                    raise SchemaError(f"tensor {t.name!r}: bad dtype {dt!r}") from exc
            if not _role_ok(t.role):
                raise SchemaError(f"tensor {t.name!r}: bad role {t.role!r}")
            if t.store not in STORE_MODES:
                raise SchemaError(f"tensor {t.name!r}: bad store mode {t.store!r}")
            if t.role and t.role.startswith("index_into:"):
                target = t.role.split(":", 1)[1]
                if target not in declared:
                    raise SchemaError(f"tensor {t.name!r}: index_into target "
                                      f"{target!r} is not a declared axis")
                if not np.issubdtype(np.dtype(t.dtype), np.integer):
                    raise SchemaError(f"tensor {t.name!r}: index_into needs an "
                                      f"integer dtype, got {t.dtype}")
            if t.role and t.role.startswith("grid_index:") \
                    and not np.issubdtype(np.dtype(t.dtype), np.integer):
                raise SchemaError(f"tensor {t.name!r}: grid_index needs an integer dtype "
                                  f"((row, col) pairs, -1 = none), got {t.dtype}")
            if t.role and t.role.startswith("cellmask:") and t.dtype != "bool":
                raise SchemaError(f"tensor {t.name!r}: a cellmask tensor must be bool "
                                  f"(True = the cell exists), got {t.dtype}")
            if t.role == "privileged" and t.static:
                raise SchemaError(f"tensor {t.name!r}: a privileged tensor cannot be static")

    def tensor(self, name: str) -> TensorSpec:
        for t in self.tensors:
            if t.name == name:
                return t
        raise SchemaError(f"no tensor {name!r} in schema")

    @property
    def axis_names(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.axes)

    def ragged_axes(self, tensor: str | TensorSpec) -> tuple[str, ...]:
        t = self.tensor(tensor) if isinstance(tensor, str) else tensor
        return tuple(d for d in t.shape if isinstance(d, str))

    def is_ragged(self, tensor: str | TensorSpec) -> bool:
        return bool(self.ragged_axes(tensor))

    def tensors_for(self, view: str = "infoset") -> tuple[TensorSpec, ...]:
        if view not in ("infoset", "privileged"):
            raise SchemaError(f"unknown view {view!r}")
        return tuple(t for t in self.tensors
                     if view == "privileged" or t.role != "privileged")


def _unique(names: list[str], what: str) -> None:
    seen = set()
    for n in names:
        if n in seen:
            raise SchemaError(f"duplicate {what} name {n!r}")
        seen.add(n)


HEAD_KINDS = ("fixed", "pointer", "grid", "seat", "pair")
"""fixed: int dims, reads 'global'. pointer: one axis of an entity set.
grid: the axes of a grid stream. seat: (max_seats - 1,). pair: the PRODUCT
of two entity sets, shape (axis_A, axis_B[, ints]) with source 'A,B' (the
two set names): one logit per (a, b) scored from both sets' tokens."""


@dataclass(frozen=True)
class HeadSpec:
    name: str
    kind: str
    shape: tuple[int | str, ...] = ()
    source: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))
        k, s = self.kind, self.shape
        axes = [d for d in s if isinstance(d, str)]
        if k not in HEAD_KINDS:
            raise SchemaError(f"head {self.name!r}: kind {k!r} not in {HEAD_KINDS}")
        if any(isinstance(d, str) and "+" in d for d in s):
            raise SchemaError(f"head {self.name!r}: derived axes are not allowed")
        if k == "fixed" and (axes or not s):
            raise SchemaError(f"head {self.name!r}: a fixed head has int dims only")
        if k == "pointer" and (len(axes) != 1 or not isinstance(s[0], str)):
            raise SchemaError(f"head {self.name!r}: a pointer head names exactly one "
                              f"axis, first")
        if k == "grid" and not axes:
            raise SchemaError(f"head {self.name!r}: a grid head names grid axes")
        if k == "pair":
            if len(s) < 2 or not (isinstance(s[0], str) and isinstance(s[1], str)) \
                    or len(axes) != 2:
                raise SchemaError(f"head {self.name!r}: a pair head's shape is (axis_A, "
                                  f"axis_B[, ints]), got {s}")
            src = [x for x in self.source.split(",") if x]
            if len(src) != 2:
                raise SchemaError(f"head {self.name!r}: a pair head's source names its two "
                                  f"entity sets as 'A,B', got {self.source!r}")
        if k == "seat" and s:
            raise SchemaError(f"head {self.name!r}: a seat head has shape (); it is "
                              f"resolved to (max_seats - 1,)")


Cell = tuple[int, int]          # (head_index, flat); stored int8 / int32


@dataclass(frozen=True)
class ActionSchema:
    heads: tuple[HeadSpec, ...]
    max_seats: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "heads", tuple(self.heads))
        if not self.heads:
            raise SchemaError("an ActionSchema needs at least one head")
        if len(self.heads) > 127:
            raise SchemaError("at most 127 heads (head index is int8)")
        _unique([h.name for h in self.heads], "head")
        if any(h.kind == "seat" for h in self.heads) and self.max_seats < 2:
            raise SchemaError("a seat head needs max_seats >= 2")

    def index(self, name: str) -> int:
        for i, h in enumerate(self.heads):
            if h.name == name:
                return i
        raise SchemaError(f"no head {name!r}")

    def head_shape(self, i: int, sizes: dict[str, int] | None = None) -> tuple[int, ...]:
        h = self.heads[i]
        if h.kind == "seat":
            return (self.max_seats - 1,)
        out = []
        for d in h.shape:
            if isinstance(d, str):
                if sizes is None or d not in sizes:
                    raise SchemaError(f"head {h.name!r}: size of axis {d!r} unknown")
                out.append(int(sizes[d]))
            else:
                out.append(d)
        return tuple(out)

    def head_size(self, i: int, sizes: dict[str, int] | None = None) -> int:
        return int(np.prod(self.head_shape(i, sizes), dtype=np.int64))

    def validate_against(self, schema: TensorSchema) -> None:
        declared = set(schema.axis_names)
        for h in self.heads:
            for d in h.shape:
                if isinstance(d, str) and d not in declared:
                    raise SchemaError(f"head {h.name!r}: axis {d!r} not in schema")


def flat_index(shape: tuple[int, ...], idx: tuple[int, ...]) -> int:
    return int(np.ravel_multi_index(tuple(idx), tuple(shape)))


def unflat(shape: tuple[int, ...], flat: int) -> tuple[int, ...]:
    return tuple(int(x) for x in np.unravel_index(int(flat), tuple(shape)))


def _plain(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.dtype):
        return obj.name
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def canonical_json(obj: Any) -> str:
    """Sorted keys, no whitespace, tuples as lists, dtypes as names."""
    return json.dumps(_plain(obj), sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def schema_hash(schema: TensorSchema, actions: ActionSchema, encoder_version: str) -> str:
    """Full sha256 hex digest; headers show the first 16 characters."""
    payload = canonical_json({"schema": schema, "actions": actions,
                              "encoder_version": encoder_version})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def short_hash(h: str) -> str:
    return h[:16]


def item_sizes(schema: TensorSchema, item: dict[str, np.ndarray]) -> dict[str, int]:
    """Each ragged axis's size for one unbatched item, read from the
    tensors that carry it; tensors that disagree raise SchemaError."""
    sizes: dict[str, int] = {}
    origin: dict[str, str] = {}
    for t in schema.tensors:
        if t.name not in item:
            continue
        arr = np.asarray(item[t.name])
        if arr.ndim != len(t.shape):
            raise SchemaError(f"tensor {t.name!r}: ndim {arr.ndim}, schema "
                              f"{len(t.shape)} {t.shape}")
        for pos, d in enumerate(t.shape):
            if isinstance(d, str):
                n = int(arr.shape[pos])
                if d in sizes and sizes[d] != n:
                    raise SchemaError(f"axis {d!r}: {origin[d]} says {sizes[d]}, "
                                      f"{t.name!r} says {n}")
                sizes.setdefault(d, n)
                origin.setdefault(d, repr(t.name))
    return sizes


def validate_item(schema: TensorSchema, item: dict[str, np.ndarray], *,
                  view: str = "infoset") -> dict[str, int]:
    """Check one encoder output against the schema; returns its sizes."""
    want = {t.name: t for t in schema.tensors_for(view)}
    missing = sorted(set(want) - set(item))
    if missing:
        raise SchemaError(f"item lacks tensors {missing} (view {view!r})")
    allowed = set(want) if view == "privileged" else set(want)
    extra = sorted(set(item) - allowed)
    if extra:
        raise SchemaError(f"item has undeclared tensors {extra} (view {view!r})")
    sub = {k: item[k] for k in want}
    sizes = item_sizes(schema, sub)
    for t in want.values():
        arr = np.asarray(sub[t.name])
        if not np.can_cast(arr.dtype, np.dtype(t.dtype), casting="same_kind"):
            raise SchemaError(f"tensor {t.name!r}: dtype {arr.dtype} not castable "
                              f"to {t.dtype}")
        for pos, d in enumerate(t.shape):
            if isinstance(d, int) and arr.shape[pos] != d:
                raise SchemaError(f"tensor {t.name!r}: dim {pos} is {arr.shape[pos]}, "
                                  f"schema says {d}")
        if t.role and t.role.startswith("index_into:"):
            target = t.role.split(":", 1)[1]
            n = sizes.get(target)
            if n is None:
                raise SchemaError(f"tensor {t.name!r}: size of target axis "
                                  f"{target!r} unknown in this item")
            if arr.size and (arr.min() < -1 or arr.max() >= n):
                raise SchemaError(f"tensor {t.name!r}: index out of [-1, {n}) (-1 = none)")
        elif t.role and t.role.startswith("grid_index:"):
            g = t.role.split(":", 1)[1]
            grid = next((u for u in schema.tensors if u.role == f"grid:{g}"), None)
            if grid is None or arr.ndim != 3 or arr.shape[-1] != 2:
                raise SchemaError(f"tensor {t.name!r}: grid_index needs a 'grid:{g}' tensor and "
                                  f"shape (axis, k, 2)")
            hw = [sizes.get(d) if isinstance(d, str) else int(d) for d in grid.shape[:2]]
            for c, lim in enumerate(hw):
                col = arr[..., c]
                if lim is not None and col.size and (col.min() < -1 or col.max() >= lim):
                    raise SchemaError(f"tensor {t.name!r}: grid {'row' if c == 0 else 'col'} "
                                      f"index out of [-1, {lim}) (-1 = none)")
    return sizes


__all__ = ["AxisSpec", "TensorSpec", "TensorSchema", "HEAD_KINDS", "HeadSpec",
           "ActionSchema", "Cell", "flat_index", "unflat", "canonical_json",
           "schema_hash", "short_hash", "item_sizes", "validate_item", "STORE_MODES"]

"""Generic ragged batching.

Every ragged (named) axis is padded to the batch maximum; each axis gets an
EXISTENCE mask '<axis>_mask' (B, W) -- not a legal mask: an entry can exist
without being a legal choice. Padding is a batch property only: per-item
sizes come back so replies can be sliced to each item's own, unpadded shapes.
Cell.flat of a ragged head is the index in the ITEM's head shape;
cell_to_padded_flat maps it into the batch's.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bgrl.core.errors import SchemaError
from bgrl.core.metrics import PERF
from bgrl.core.schema import ActionSchema, Cell, TensorSchema, item_sizes

# Never zero-wide: an axis that is empty in every item of the batch (all hands
# empty) would make the joint softmax NaN.
MIN_WIDTH = 1


def _view_axes(schema: TensorSchema, view: str) -> list[str]:
    seen: list[str] = []
    for t in schema.tensors_for(view):
        for d in t.shape:
            if isinstance(d, str) and d not in seen:
                seen.append(d)
    return seen


def batch_widths(schema: TensorSchema, sizes_list: list[dict[str, int]],
                 axes: list[str] | None = None) -> dict[str, int]:
    """Per-axis batch width: max over items, floored at MIN_WIDTH. Axes are
    those in `axes` plus any item's sizes, in schema declaration order."""
    names = set(axes or ())
    for s in sizes_list:
        names.update(s)
    order = [a for a in schema.axis_names if a in names]
    order += sorted(names - set(order))
    return {a: max([MIN_WIDTH] + [int(s[a]) for s in sizes_list if a in s])
            for a in order}


def sizes_of(sizes: dict[str, list[int]], i: int) -> dict[str, int]:
    """Item i's own axis sizes from collate's per-axis size lists."""
    return {a: int(v[i]) for a, v in sizes.items()}


def _resolve(shape: tuple[int | str, ...], widths: dict[str, int]) -> tuple[int, ...]:
    return tuple(widths[d] if isinstance(d, str) else d for d in shape)


def _corner(arr: np.ndarray) -> tuple[Any, ...]:
    return tuple(slice(0, n) for n in arr.shape)


def collate(schema: TensorSchema, items: list[dict[str, np.ndarray]], *,
            view: str = "infoset", legal: list[dict[str, np.ndarray]] | None = None,
            actions: ActionSchema | None = None
            ) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """Pad and stack unbatched items. Returns (batch, sizes): batch holds
    each view tensor (B, *padded), '<axis>_mask' (B, W) bool and, if `legal`
    is given, 'legal:<head>' (B, *padded head shape) bool padded False;
    sizes[axis] = [n_1..n_B]. index_into padding is 0 (a valid index)."""
    with PERF.timer("collate"):
        specs = schema.tensors_for(view)
        if legal is not None:
            if actions is None:
                raise SchemaError("collate: legal masks need the ActionSchema")
            if len(legal) != len(items):
                raise SchemaError(f"collate: {len(legal)} legal dicts for "
                                  f"{len(items)} items")
        sizes_list = []
        for i, item in enumerate(items):
            missing = [t.name for t in specs if t.name not in item]
            if missing:
                raise SchemaError(f"collate: item {i} lacks tensors {missing} "
                                  f"(view {view!r})")
            s = item_sizes(schema, {t.name: item[t.name] for t in specs})
            if legal is not None:
                _legal_sizes(actions, legal[i], s, i)
            sizes_list.append(s)
        widths = batch_widths(schema, sizes_list, _view_axes(schema, view))
        B = len(items)
        batch: dict[str, np.ndarray] = {}
        for t in specs:
            out = np.zeros((B, *_resolve(t.shape, widths)), dtype=np.dtype(t.dtype))
            fixed = [(p, d) for p, d in enumerate(t.shape) if isinstance(d, int)]
            for i, item in enumerate(items):
                arr = np.asarray(item[t.name])    # ndim already checked by item_sizes
                if any(arr.shape[p] != d for p, d in fixed):
                    raise SchemaError(f"collate: tensor {t.name!r} item {i} shape "
                                      f"{arr.shape} does not match {t.shape}")
                out[(i, *_corner(arr))] = arr
            batch[t.name] = out
        sizes = {a: [int(s.get(a, 0)) for s in sizes_list] for a in widths}
        for a, w in widths.items():
            key = f"{a}_mask"
            if key in batch:
                raise SchemaError(f"collate: tensor name {key!r} collides with "
                                  f"the existence mask of axis {a!r}")
            n = np.asarray(sizes[a], dtype=np.int64).reshape(B, 1)
            batch[key] = np.arange(w, dtype=np.int64)[None, :] < n
        if legal is not None:
            batch.update(collate_legal(actions, legal, sizes_list, widths))
        return batch, sizes


def _legal_sizes(actions: ActionSchema, leg: dict[str, np.ndarray],
                 sizes: dict[str, int], i: int) -> None:
    """Take sizes of head axes no tensor carries from head-shaped legal
    masks (a pointer may point over any declared axis)."""
    for h in actions.heads:
        if h.name not in leg or h.kind == "seat":
            continue
        arr = np.asarray(leg[h.name])
        if arr.ndim != len(h.shape):
            continue                      # flat mask: checked in collate_legal
        for pos, d in enumerate(h.shape):
            if isinstance(d, str):
                n = int(arr.shape[pos])
                if sizes.setdefault(d, n) != n:
                    raise SchemaError(f"item {i}: legal:{h.name} says axis {d!r} "
                                      f"is {n}, the tensors say {sizes[d]}")


def collate_legal(actions: ActionSchema, legal_items: list[dict[str, np.ndarray]],
                  sizes_list: list[dict[str, int]], widths: dict[str, int]
                  ) -> dict[str, np.ndarray]:
    """'legal:<head>' (B, *head_shape(widths)) bool, False in padding. Each
    item's mask is head-shaped or flat over its own head size; a head
    missing from an item's dict is all False."""
    B = len(legal_items)
    out: dict[str, np.ndarray] = {}
    for hi, h in enumerate(actions.heads):
        pad = np.zeros((B, *actions.head_shape(hi, widths)), dtype=bool)
        for i, leg in enumerate(legal_items):
            if h.name not in leg:
                continue
            own = actions.head_shape(hi, sizes_list[i])
            arr = np.asarray(leg[h.name], dtype=bool)
            if arr.size != int(np.prod(own, dtype=np.int64)):
                raise SchemaError(f"item {i}: legal:{h.name} has {arr.size} cells, "
                                  f"head shape {own} needs {int(np.prod(own))}")
            arr = arr.reshape(own)
            pad[(i, *_corner(arr))] = arr
        out[f"legal:{h.name}"] = pad
    return out


def slice_back(actions: ActionSchema, head_out: dict[str, np.ndarray],
               sizes: dict[str, list[int]], i: int) -> dict[str, np.ndarray]:
    """Item i's per-head outputs cropped to its own head shapes and ravelled:
    flat arrays in the same order as its legal masks / Cell.flat."""
    own_sizes = sizes_of(sizes, i)
    res: dict[str, np.ndarray] = {}
    for hi, h in enumerate(actions.heads):
        if h.name not in head_out:
            continue
        own = actions.head_shape(hi, own_sizes)
        arr = np.asarray(head_out[h.name])[i]
        if arr.ndim != len(own) or any(a < b for a, b in zip(arr.shape, own)):
            raise SchemaError(f"slice_back: head {h.name!r} output {arr.shape} "
                              f"cannot hold item shape {own}")
        res[h.name] = arr[tuple(slice(0, n) for n in own)].reshape(-1)
    return res


def cell_to_padded_flat(cell: Cell, item_sizes_: dict[str, int],
                        widths: dict[str, int], actions: ActionSchema) -> int:
    """Map a Cell's unpadded per-item flat index into the batch's padded
    head shape."""
    hi, flat = int(cell[0]), int(cell[1])
    own = actions.head_shape(hi, item_sizes_)
    padded = actions.head_shape(hi, widths)
    if not 0 <= flat < int(np.prod(own, dtype=np.int64)):
        raise SchemaError(f"cell {cell}: flat out of range for head shape {own}")
    return int(np.ravel_multi_index(np.unravel_index(flat, own), padded))


def unbatch(schema: TensorSchema, batch: dict[str, np.ndarray],
            sizes: dict[str, list[int]]) -> list[dict[str, np.ndarray]]:
    """Inverse of collate for the tensors present in `batch` (used by tests
    and conformance check T7)."""
    present = [t for t in schema.tensors if t.name in batch]
    B = next((int(batch[t.name].shape[0]) for t in present), 0)
    out = []
    for i in range(B):
        own = sizes_of(sizes, i)
        item = {}
        for t in present:
            idx = tuple(slice(0, own[d]) if isinstance(d, str) else slice(None)
                        for d in t.shape)
            item[t.name] = batch[t.name][i][idx].copy()
        out.append(item)
    return out


__all__ = ["MIN_WIDTH", "batch_widths", "sizes_of", "collate", "collate_legal",
           "slice_back", "cell_to_padded_flat", "unbatch"]

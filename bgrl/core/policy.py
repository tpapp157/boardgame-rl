"""Cells, legal masks, the observation assembly site and the ONE behaviour
distribution.

Per decision the framework derives, from the engine's legal_moves() order:
cells -> legal masks per head -> (model priors, post joint softmax) ->
decode (gather in legal order, no renorm) -> infoset_policy (clip, p^(1/T),
renorm, uniform fallback). Self-play samples from, and the learner scores,
exactly this distribution, so mu is exact.

Cell.flat is the UNPADDED per-item index in the head's own shape;
core.batching maps it into padded batch positions. A pointer head may point
over any declared axis; an axis no tensor carries takes its size from
the encoder's optional axis_sizes(state, player).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from bgrl.core.errors import EngineError, NoLegalMovesError, SchemaError
from bgrl.core.metrics import PERF
from bgrl.core.schema import ActionSchema, Cell, validate_item

NEG = -1e9          # masked logit; never -inf (inf - inf = NaN downstream)
TINY = 1e-30        # partition-function floor of the joint softmax
CLIP = 1e-12        # infoset_policy floor

_INJECTIVE_MSG = ("move_to_cell not injective: moves {i} and {j} ({mi!r}, {mj!r}) "
                  "both map to cell {cell}; offer only one of several equivalent "
                  "moves, and choose subsets in one canonical order")


@dataclass
class Observation:
    """The output of observe(). Unbatched and unpadded; cells
    are aligned with `moves` (the engine's legal_moves() order)."""

    enc: dict[str, np.ndarray]
    sizes: dict[str, int]
    moves: list
    cell_head: np.ndarray            # int8 (L,)
    cell_flat: np.ndarray            # int32 (L,)
    legal: dict[str, np.ndarray]     # head name -> bool, head-shaped
    sym_id: int = -1
    num_players: int | None = None   # seats in THIS game (<= max_seats); observe() sets it

    def cell(self, i: int) -> Cell:
        """The Cell of legal move i."""
        return (int(self.cell_head[i]), int(self.cell_flat[i]))


# ---------------------------------------------------------------------------
# cells and masks
# ---------------------------------------------------------------------------
def _as_cells(head: Any, flat: Any, n: int) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(head).reshape(-1)
    f = np.asarray(flat).reshape(-1)
    if h.shape != (n,) or f.shape != (n,):
        raise SchemaError(f"cells: {h.size} heads / {f.size} flats for {n} legal moves")
    if n and (not np.issubdtype(h.dtype, np.integer) or not np.issubdtype(f.dtype, np.integer)):
        raise SchemaError(f"cells must be integers, got {h.dtype} / {f.dtype}")
    if n and (h.min() < -128 or h.max() > 127 or f.min() < 0 or f.max() > np.iinfo(np.int32).max):
        raise SchemaError("cells out of int8 head / int32 flat range")
    return h.astype(np.int8), f.astype(np.int32)


def check_injective(cell_head: np.ndarray, cell_flat: np.ndarray, moves: Sequence) -> None:
    """EngineError if two legal moves share a cell."""
    n = len(cell_head)
    if n < 2:
        return
    key = cell_head.astype(np.int64) * (1 << 32) + cell_flat.astype(np.int64)
    order = np.argsort(key, kind="stable")
    dup = np.flatnonzero(key[order][1:] == key[order][:-1])
    if dup.size:
        i, j = int(order[dup[0]]), int(order[dup[0] + 1])
        raise EngineError(_INJECTIVE_MSG.format(
            i=i, j=j, mi=moves[i] if i < len(moves) else None,
            mj=moves[j] if j < len(moves) else None,
            cell=(int(cell_head[i]), int(cell_flat[i]))))


def cells_for(encoder: Any, state: Any, player: int, moves: Sequence
              ) -> tuple[np.ndarray, np.ndarray]:
    """(head int8 (L,), flat int32 (L,)) via encoder.move_to_cell, in `moves`
    order; EngineError if two moves share a cell."""
    pairs = [encoder.move_to_cell(state, player, m) for m in moves]
    n = len(pairs)
    head = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=n)
    flat = np.fromiter((p[1] for p in pairs), dtype=np.int64, count=n)
    head, flat = _as_cells(head, flat, n)
    check_injective(head, flat, moves)
    return head, flat


def _check_range(actions: ActionSchema, sizes: Mapping[str, int],
                 cell_head: np.ndarray, cell_flat: np.ndarray) -> list[tuple[int, ...]]:
    nh = len(actions.heads)
    if cell_head.size and (cell_head.min() < 0 or cell_head.max() >= nh):
        raise SchemaError(f"cell head index out of [0, {nh})")
    shapes = []
    for hi in range(nh):
        sel = cell_head == hi
        if not sel.any():
            shapes.append(None)
            continue
        shape = actions.head_shape(hi, dict(sizes))
        n = int(np.prod(shape, dtype=np.int64))
        if cell_flat[sel].max() >= n:
            raise SchemaError(f"cell flat {int(cell_flat[sel].max())} out of range for "
                              f"head {actions.heads[hi].name!r} shape {shape}")
        shapes.append(shape)
    return shapes


def legal_masks(actions: ActionSchema, sizes: Mapping[str, int],
                cell_head: np.ndarray, cell_flat: np.ndarray) -> dict[str, np.ndarray]:
    """{head name: bool head-shaped mask} for EVERY head (all False when it
    has no legal cell). A head whose axis size is unknown and has no legal
    cell gets a zero-length mask along that axis."""
    cell_head = np.asarray(cell_head)
    cell_flat = np.asarray(cell_flat)
    shapes = _check_range(actions, sizes, cell_head, cell_flat)
    out: dict[str, np.ndarray] = {}
    for hi, h in enumerate(actions.heads):
        shape = shapes[hi]
        if shape is None:
            shape = tuple(int(sizes.get(d, 0)) if isinstance(d, str) else d
                          for d in h.shape) if h.kind != "seat" else actions.head_shape(hi)
        m = np.zeros(int(np.prod(shape, dtype=np.int64)), dtype=bool)
        m[cell_flat[cell_head == hi]] = True
        out[h.name] = m.reshape(shape)
    return out


def onehot(actions: ActionSchema, sizes: Mapping[str, int], cell: Cell
           ) -> dict[str, np.ndarray]:
    """legal_masks of the single chosen cell."""
    return legal_masks(actions, sizes, np.array([cell[0]], dtype=np.int8),
                       np.array([cell[1]], dtype=np.int32))


# ---------------------------------------------------------------------------
# observe: the only place that builds an Observation from a state
# ---------------------------------------------------------------------------
def observe(gm: Any, state: Any, player: int, view: str = "infoset", *,
            with_moves: bool = True) -> Observation:
    """encode + validate + cells + legal masks, once per decision. NEVER
    cached on the state. with_moves=False (value-only bootstrap
    requests for a seat that is not to move) skips legal_moves() and returns
    no cells and all-False masks."""
    encoder = gm.encoder
    actions: ActionSchema = encoder.actions
    phase = getattr(state, "phase", None)
    t0 = time.perf_counter_ns()
    with PERF.timer("encode"):
        enc = encoder.encode(state, player, view)
    PERF.add(f"encode@{phase}", time.perf_counter_ns() - t0)      # per phase
    sizes = validate_item(encoder.schema, enc, view=view)
    extra = getattr(encoder, "axis_sizes", None)
    if extra is not None:
        for a, n in extra(state, player).items():
            if sizes.setdefault(a, int(n)) != int(n):
                raise SchemaError(f"axis {a!r}: axis_sizes says {n}, the tensors "
                                  f"say {sizes[a]}")
    t1 = time.perf_counter_ns()
    with PERF.timer("cells"):
        if with_moves:
            moves = list(state.legal_moves())
            if not moves:
                raise NoLegalMovesError(f"no legal moves for player {player} at a "
                                        f"non-terminal decision",
                                        context={"phase": getattr(state, "phase", None),
                                                 "player": player})
            fast = getattr(encoder, "legal_cells", None)
            if fast is not None:
                head, flat = fast(state, player)
                head, flat = _as_cells(head, flat, len(moves))
                check_injective(head, flat, moves)
            else:
                head, flat = cells_for(encoder, state, player, moves)
        else:
            moves = []
            head = np.zeros(0, dtype=np.int8)
            flat = np.zeros(0, dtype=np.int32)
        for hi in np.unique(head).tolist():
            h = actions.heads[hi] if 0 <= hi < len(actions.heads) else None
            missing = [d for d in (h.shape if h else ()) if isinstance(d, str)
                       and d not in sizes]
            if missing:
                raise SchemaError(f"head {h.name!r}: no tensor carries axis "
                                  f"{missing[0]!r}; give the encoder "
                                  f"axis_sizes(state, player)")
        legal = legal_masks(actions, sizes, head, flat)
    PERF.add(f"cells@{phase}", time.perf_counter_ns() - t1)
    return Observation(enc=enc, sizes=sizes, moves=moves, cell_head=head,
                       cell_flat=flat, legal=legal, num_players=int(state.num_players))


# ---------------------------------------------------------------------------
# joint softmax, decode, infoset policy, sampling
# ---------------------------------------------------------------------------
def joint_softmax_np(logits: Mapping[str, np.ndarray], legal: Mapping[str, np.ndarray],
                     *, batched: bool = False) -> dict[str, np.ndarray]:
    """One softmax over ALL heads' legal cells (the numpy twin of the
    model's joint softmax). Float64. The final legal multiply
    keeps an all-illegal item at zero, not uniform. batched=True: axis 0 is
    the batch and each row is normalised on its own."""
    z: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for name, lg in logits.items():
        x = np.asarray(lg, dtype=np.float64)
        m = legal.get(name)
        m = np.zeros(x.shape, dtype=bool) if m is None else np.asarray(m, dtype=bool)
        if m.shape != x.shape:
            raise SchemaError(f"joint_softmax: head {name!r} logits {x.shape} vs "
                              f"legal {m.shape}")
        masks[name] = m
        z[name] = np.where(m, x, NEG)
    for name, m in legal.items():
        if name not in logits and np.asarray(m).any():
            raise SchemaError(f"joint_softmax: head {name!r} has legal cells but no logits")

    def red(a: np.ndarray, fn) -> np.ndarray:
        if not batched:
            return fn(a) if a.size else np.float64(-np.inf if fn is np.max else 0.0)
        flat = a.reshape(a.shape[0], -1)
        if flat.shape[1] == 0:
            return np.full(a.shape[0], -np.inf if fn is np.max else 0.0)
        return fn(flat, axis=1)

    def bc(v: np.ndarray, a: np.ndarray) -> np.ndarray:
        return v if not batched else v.reshape((-1,) + (1,) * (a.ndim - 1))

    if not z:
        return {}
    mx = np.maximum.reduce([red(a, np.max) for a in z.values()])
    mx = np.where(np.isfinite(mx), mx, 0.0)
    e = {n: np.exp(a - bc(mx, a)) * masks[n] for n, a in z.items()}
    tot = np.maximum(sum(red(a, np.sum) for a in e.values()), TINY)
    return {n: a / bc(tot, a) for n, a in e.items()}


def _head_names(actions: ActionSchema | Sequence[str] | None) -> list | None:
    if actions is None:
        return None
    if isinstance(actions, ActionSchema):
        return [h.name for h in actions.heads]
    return list(actions)


def decode(priors: Mapping[str, np.ndarray] | Sequence[np.ndarray],
           cell_head: np.ndarray, cell_flat: np.ndarray, *,
           actions: ActionSchema | Sequence[str] | None = None) -> np.ndarray:
    """Gather per-head flat priors at each legal cell, in legal-move order.
    NO renormalisation. `priors` is keyed by head name (then `actions`, or
    the head names in index order, maps head index -> name) or indexed by
    head index (a sequence, or a dict with int keys)."""
    cell_head = np.asarray(cell_head)
    cell_flat = np.asarray(cell_flat)
    names = _head_names(actions)
    out = np.zeros(cell_head.shape[0], dtype=np.float64)
    for hi in np.unique(cell_head):
        hi = int(hi)
        if names is not None:
            if not 0 <= hi < len(names):
                raise SchemaError(f"decode: head index {hi} out of range")
            key: Any = names[hi]
        else:
            if isinstance(priors, Mapping) and priors and not all(
                    isinstance(k, (int, np.integer)) for k in priors):
                raise SchemaError("decode: priors keyed by head name need `actions`")
            key = hi
        try:
            src = np.asarray(priors[key], dtype=np.float64).reshape(-1)
        except (KeyError, IndexError) as exc:
            raise SchemaError(f"decode: no priors for head {key!r}") from exc
        sel = cell_head == hi
        idx = cell_flat[sel]
        if idx.size and idx.max() >= src.size:
            raise SchemaError(f"decode: cell flat {int(idx.max())} out of range for "
                              f"head {key!r} ({src.size} priors)")
        out[sel] = src[idx]
    return out


def infoset_policy(priors: Mapping[str, np.ndarray] | Sequence[np.ndarray],
                   cell_head: np.ndarray, cell_flat: np.ndarray, T: float = 1.0, *,
                   actions: ActionSchema | Sequence[str] | None = None) -> np.ndarray:
    """THE single behaviour distribution pi(.|s) over legal moves:
    decode, clip at 1e-12, p ** (1/T), renormalise; uniform if the sum is
    not finite and positive. Float64, sums to 1."""
    p = decode(priors, cell_head, cell_flat, actions=actions)
    if p.size == 0:
        return p
    p = np.clip(p, CLIP, None)
    if T != 1.0:
        p = p ** (1.0 / T)
    s = p.sum()
    if not np.isfinite(s) or s <= 0:
        return np.full(p.shape, 1.0 / p.size, dtype=np.float64)
    return (p / s).astype(np.float64)


# ---------------------------------------------------------------------------
# encode-time symmetry
# ---------------------------------------------------------------------------
SYM_ID_MAX = int(np.iinfo(np.int8).max)      # records store sym_id as int8


@dataclass(frozen=True)
class Symmetry:
    """One exact transform of a game. enc_fn(enc) ->
    enc' (a new dict; never mutate the input); cell_fn(cell) -> cell';
    inv_cell_fn(cell') -> cell. state_fn(state) -> state' is optional and
    test-only (conformance T12). Encoders may also return plain 3- / 4-
    tuples in this order (sym_parts accepts both). A symmetry's sym_id is
    its index in encoder.symmetries(spec)."""

    enc_fn: Callable[[dict], dict]
    cell_fn: Callable[[Cell], Cell]
    inv_cell_fn: Callable[[Cell], Cell]
    state_fn: Callable[[Any], Any] | None = None


def sym_parts(sym: Any) -> tuple[Callable, Callable, Callable, Callable | None]:
    """(enc_fn, cell_fn, inv_cell_fn, state_fn | None) of a Symmetry-like
    object or a 3- / 4-tuple; SchemaError otherwise."""
    if all(hasattr(sym, a) for a in ("enc_fn", "cell_fn", "inv_cell_fn")):
        return sym.enc_fn, sym.cell_fn, sym.inv_cell_fn, getattr(sym, "state_fn", None)
    try:
        t = tuple(sym)
    except TypeError:
        t = ()
    if len(t) not in (3, 4):
        raise SchemaError(f"a Symmetry is (enc_fn, cell_fn, inv_cell_fn[, state_fn]), "
                          f"got {sym!r}")
    return t[0], t[1], t[2], (t[3] if len(t) == 4 else None)


def apply_symmetry(obs: Observation, sym: Any, actions: ActionSchema, *, sym_id: int,
                   schema: Any = None) -> Observation:
    """The Observation as seen through `sym`: enc' = enc_fn(enc);
    cells' = cell_fn per legal cell (same legal-move order, so move i of
    `moves` is still cell i); legal' rebuilt from cells'; moves unchanged;
    sym_id set. With `schema`, enc' is validated and its axis sizes merged
    over obs.sizes. SchemaError if inv_cell_fn does not undo cell_fn on a
    legal cell; EngineError if cells' collide."""
    if not 0 <= int(sym_id) <= SYM_ID_MAX:
        raise SchemaError(f"sym_id {sym_id} out of [0, {SYM_ID_MAX}] (int8 in records)")
    enc_fn, cell_fn, inv_fn, _ = sym_parts(sym)
    enc2 = enc_fn({k: np.array(v, copy=True) for k, v in obs.enc.items()})
    if not isinstance(enc2, Mapping):
        raise SchemaError(f"symmetry {sym_id}: enc_fn returned {type(enc2).__name__}, "
                          f"not a dict")
    enc2 = dict(enc2)
    sizes = dict(obs.sizes)
    if schema is not None:
        sizes.update(validate_item(schema, enc2))
        for t in schema.tensors:
            # a static tensor is stored ONCE per record (core.records), so a
            # transform must leave it unchanged or the logged pair is wrong
            if t.static and t.name in obs.enc and not np.array_equal(
                    np.asarray(enc2.get(t.name)), np.asarray(obs.enc[t.name])):
                raise SchemaError(f"symmetry {sym_id}: enc_fn changed static tensor "
                                  f"{t.name!r}; static tensors are stored once per game, "
                                  f"so a symmetry must leave them unchanged")
    L = len(obs.cell_head)
    head = np.empty(L, dtype=np.int64)
    flat = np.empty(L, dtype=np.int64)
    for i in range(L):
        c = obs.cell(i)
        h2, f2 = cell_fn(c)
        back = inv_fn((int(h2), int(f2)))
        if (int(back[0]), int(back[1])) != c:
            raise SchemaError(f"symmetry {sym_id}: inv_cell_fn(cell_fn({c})) = "
                              f"{tuple(int(x) for x in back)} != {c} "
                              f"(see conformance check T12)")
        head[i], flat[i] = int(h2), int(f2)
    head8, flat32 = _as_cells(head, flat, L)
    check_injective(head8, flat32, obs.moves)
    legal = legal_masks(actions, sizes, head8, flat32)
    return Observation(enc=enc2, sizes=sizes, moves=obs.moves, cell_head=head8,
                       cell_flat=flat32, legal=legal, sym_id=int(sym_id),
                       num_players=obs.num_players)


def sample(probs: np.ndarray, rng: np.random.Generator, greedy: bool = False) -> int:
    """Index of the chosen move: argmax (lowest index on ties) if greedy,
    else a draw from `probs` with `rng`."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.size == 0:
        raise EngineError("sample: empty distribution")
    if greedy:
        return int(np.argmax(probs))
    return int(rng.choice(probs.size, p=probs))


__all__ = ["NEG", "TINY", "CLIP", "Observation", "observe", "cells_for",
           "check_injective", "legal_masks", "onehot", "joint_softmax_np",
           "decode", "infoset_policy", "sample", "Symmetry", "sym_parts",
           "apply_symmetry", "SYM_ID_MAX"]

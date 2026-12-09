"""Rows -> padded numpy batch.

A Row is a small record naming one drawn step of one game plus its targets;
it holds no tensors -- the encodings stay in the record arrays and are read
back with core.records.step_view at collate time. collate_rows returns ONE
named dict of numpy arrays; nn converts it to torch.

Numpy only (no torch).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from bgrl.core.batching import cell_to_padded_flat, collate, sizes_of
from bgrl.core.errors import SchemaError
from bgrl.core.records import RecordIndex, step_view
from bgrl.core.schema import ActionSchema, TensorSchema

GameRef = tuple  # (shard_idx, game_idx)


@dataclass(frozen=True)
class Row:
    """One training row. `extra` holds aux targets by name: an array (mask =
    all ones) or a (target, mask) pair, as learn.aux_targets returns them."""
    game: GameRef
    step: int
    adv: float = 0.0
    v_hat: Mapping[str, float] = field(default_factory=dict)
    policy_w: float = 1.0
    value_w: float = 0.0
    row_w: float = 1.0
    phase: int = 0
    role: int = 0
    extra: Mapping[str, Any] = field(default_factory=dict)
    balance_w: float | None = None       # None: balance off


def _names(streams: Sequence[Any]) -> list[str]:
    return [s if isinstance(s, str) else s.name for s in streams]


def rows_from_draws(plan: Any, records: Mapping[GameRef, Any],
                    adv: Mapping[GameRef, np.ndarray],
                    v_hat: Mapping[GameRef, Mapping[str, np.ndarray]], *,
                    mask: Mapping[GameRef, np.ndarray] | None = None,
                    extra: Mapping[GameRef, Mapping[str, Any]] | None = None,
                    outcome_aux: Any = ()) -> dict[GameRef, list[Row]]:
    """Rows of a sampling.DrawPlan, grouped by game for TrajectoryPool.

    adv[ref]     (T,) combined advantage (targets.combine_streams output).
    v_hat[ref]   {stream: (T,)} value targets (StreamTargets.v_hat).
    mask[ref]    optional (T,) bool (StreamTargets.mask): a False step keeps
                 its value row but loses policy_w (excluded tempered rows).
    extra[ref]   optional {aux name: (T, ...) target or ((T, ...), (T, ...))
                 (target, mask)} sliced per step (aux_targets.build_aux).
    outcome_aux  names of OUTCOME-like aux targets (aux_targets.outcome_names):
                 their mask is zeroed on rows with value_w == 0, so they
                 share the value label's budget of rows per seat and game.
    With balanced draws the aux masks carry the importance weight: value_w for
    outcome-like targets, balance_w for the others.
    A drawn position that ends with policy_w == value_w == 0 is dropped.
    Repeated steps (draws with replacement) give repeated Rows."""
    out: dict[GameRef, list[Row]] = {}
    for d in plan.draws:
        ref = tuple(d.game)
        st = records[ref]["steps"]
        a = np.asarray(adv[ref], dtype=np.float32)
        vh = {s: np.asarray(v, dtype=np.float32) for s, v in v_hat[ref].items()}
        m = None if mask is None or ref not in mask else np.asarray(mask[ref], bool)
        ex = (extra or {}).get(ref, {})
        rows = []
        for j, t in enumerate(np.asarray(d.steps).tolist()):
            pw = float(d.policy_w[j])
            if m is not None and not m[t]:
                pw = 0.0
            vw = float(d.value_w[j])
            if pw == 0.0 and vw == 0.0:
                continue
            bw = None if d.balance_w is None else float(d.balance_w[j])
            e = {}
            for name, val in ex.items():
                if isinstance(val, tuple):
                    tg, mk = np.asarray(val[0])[t], np.asarray(val[1], np.float32)[t]
                else:
                    tg = np.asarray(val)[t]
                    mk = np.ones(np.shape(tg), np.float32)
                if name in outcome_aux and vw == 0.0:
                    mk = np.zeros_like(mk)
                elif bw is not None:
                    mk = mk * np.float32(vw if name in outcome_aux else bw)
                e[name] = (tg, mk)
            rows.append(Row(game=ref, step=int(t), adv=float(a[t]),
                            v_hat={s: float(v[t]) for s, v in vh.items()},
                            policy_w=pw, value_w=vw, row_w=float(d.row_w[j]),
                            phase=int(st["phase"][t]), role=int(st["role"][t]), extra=e,
                            balance_w=bw))
        if rows:
            out[ref] = rows
    return out


def _sparse_dense(steps: Mapping[str, np.ndarray], prefix: str, t: int, actions: ActionSchema,
                  own: dict, widths: dict, out: dict[str, np.ndarray], i: int) -> bool:
    off = steps[f"{prefix}:offsets"]
    a, b = int(off[t]), int(off[t + 1])
    for h, f, p in zip(steps[f"{prefix}:head"][a:b], steps[f"{prefix}:flat"][a:b],
                       steps[f"{prefix}:prob"][a:b]):
        name = actions.heads[int(h)].name
        out[name].reshape(out[name].shape[0], -1)[
            i, cell_to_padded_flat((int(h), int(f)), own, widths, actions)] += float(p)
    return b > a


def collate_rows(rows: Sequence[Row], records: Mapping[GameRef, Any], schema: TensorSchema,
                 actions: ActionSchema, streams: Sequence[Any], *, view: str = "infoset",
                 indices: dict | None = None) -> dict[str, np.ndarray]:
    """Rows -> one padded numpy batch.

    Keys: every `view` tensor (B, *padded), '<axis>_mask' (B, W) bool,
    'size:<axis>' (B,) int32, 'legal:<head>' (B, *padded head) bool,
    'act:<head>' (B, *padded head) bool one-hot at the chosen cell's PADDED
    position (core.batching.cell_to_padded_flat; all False in other heads),
    'mu' f32 (NaN allowed: value-only rows), 'temperature' f32, 'adv' f32,
    'v_hat:<s>' f32 (NaN where a row has none), 'policy_w', 'value_w',
    'row_w' f32, 'phase', 'role', 'player', 'player_count' int8.
    Optional, present when any row / record has them:
    'balance_w' (B,) f32, the importance weight of balanced draws;
    'target_policy:<head>' f32 dense + 'target_policy_mask' (B,) bool;
    'target_value:<s>' f32 (NaN = none); 'aux:<name>' + 'aux_mask:<name>'.
    `indices` is an optional {GameRef: RecordIndex} cache reused across
    batches (filled lazily)."""
    names = _names(streams)
    idx = indices if indices is not None else {}
    B = len(rows)
    views, items, legal = [], [], []
    tensor_names = [t.name for t in schema.tensors_for(view)]
    for r in rows:
        ref = tuple(r.game)
        rec = records[ref]
        if ref not in idx:
            idx[ref] = RecordIndex(rec)
        v = step_view(rec, int(r.step), schema=schema, actions=actions, index=idx[ref])
        views.append(v)
        items.append({n: v["enc"][n] for n in tensor_names if n in v["enc"]})
        legal.append(v["legal"])
    batch, sizes = collate(schema, items, view=view, legal=legal, actions=actions)
    widths = {a: int(batch[f"{a}_mask"].shape[1]) for a in sizes}
    for a, s in sizes.items():
        batch[f"size:{a}"] = np.asarray(s, dtype=np.int32).reshape(B)
    own_sizes = [sizes_of(sizes, i) for i in range(B)]

    # chosen cell -> one-hot at the padded flat index
    acts = {h.name: np.zeros((B, *actions.head_shape(hi, widths)), dtype=bool)
            for hi, h in enumerate(actions.heads)}
    for i, v in enumerate(views):
        hi, flat = int(v["cell"][0]), int(v["cell"][1])
        name = actions.heads[hi].name
        acts[name].reshape(B, -1)[i, cell_to_padded_flat((hi, flat), own_sizes[i], widths,
                                                         actions)] = True
    for name, a in acts.items():
        batch[f"act:{name}"] = a

    def col(key: str, dtype) -> np.ndarray:
        return np.asarray([v[key] for v in views], dtype=dtype).reshape(B)

    batch["mu"] = col("behavior_prob", np.float32)
    batch["temperature"] = col("temperature", np.float32)
    batch["player"] = col("player", np.int8)
    batch["phase"] = np.asarray([r.phase for r in rows], dtype=np.int8).reshape(B)
    batch["role"] = np.asarray([r.role for r in rows], dtype=np.int8).reshape(B)
    pc = []
    for r in rows:
        meta = records[tuple(r.game)].get("meta", {})
        n = meta.get("num_players")
        if n is None:
            n = len(next(iter(records[tuple(r.game)].get("returns", {}).values()), ()))
        pc.append(int(n))
    batch["player_count"] = np.asarray(pc, dtype=np.int8).reshape(B)
    batch["adv"] = np.asarray([r.adv for r in rows], dtype=np.float32).reshape(B)
    for s in names:
        batch[f"v_hat:{s}"] = np.asarray([r.v_hat.get(s, np.nan) for r in rows],
                                         dtype=np.float32).reshape(B)
    for k in ("policy_w", "value_w", "row_w"):
        batch[k] = np.asarray([getattr(r, k) for r in rows], dtype=np.float32).reshape(B)
    if any(r.balance_w is not None for r in rows):
        batch["balance_w"] = np.asarray([1.0 if r.balance_w is None else r.balance_w
                                         for r in rows], dtype=np.float32).reshape(B)

    # optional: target_policy (sparse cells -> dense, padded)
    recs = [records[tuple(r.game)] for r in rows]
    if any("tp:offsets" in rec["steps"] for rec in recs):
        tp = {h.name: np.zeros((B, *actions.head_shape(hi, widths)), dtype=np.float32)
              for hi, h in enumerate(actions.heads)}
        has = np.zeros(B, dtype=bool)
        for i, (r, rec) in enumerate(zip(rows, recs)):
            if "tp:offsets" in rec["steps"]:
                has[i] = _sparse_dense(rec["steps"], "tp", int(r.step), actions,
                                       own_sizes[i], widths, tp, i)
        for name, a in tp.items():
            batch[f"target_policy:{name}"] = a
        batch["target_policy_mask"] = has
    # optional: teacher policies 'ref_policy:<name>' -> dense, padded,
    # 'ref_policy:<name>:<head>' + 'ref_policy_mask:<name>' (nn.refs teacher)
    ref_names = sorted({k.split(":")[1] for rec in recs for k in rec["steps"]
                        if k.startswith("ref_policy:") and k.endswith(":offsets")})
    for nm in ref_names:
        prefix = f"ref_policy:{nm}"
        dense = {h.name: np.zeros((B, *actions.head_shape(hi, widths)), dtype=np.float32)
                 for hi, h in enumerate(actions.heads)}
        has = np.zeros(B, dtype=bool)
        for i, (r, rec) in enumerate(zip(rows, recs)):
            if f"{prefix}:offsets" in rec["steps"]:
                has[i] = _sparse_dense(rec["steps"], prefix, int(r.step), actions,
                                       own_sizes[i], widths, dense, i)
        for name, a in dense.items():
            batch[f"{prefix}:{name}"] = a
        batch[f"ref_policy_mask:{nm}"] = has
    for s in names:
        key = f"target_value:{s}"
        if any(key in rec["steps"] for rec in recs):
            batch[key] = np.asarray([float(rec["steps"][key][r.step]) if key in rec["steps"]
                                     else np.nan for r, rec in zip(rows, recs)],
                                    dtype=np.float32).reshape(B)

    # optional: aux targets
    aux_names = sorted({n for r in rows for n in r.extra})
    for n in aux_names:
        proto = next(r.extra[n] for r in rows if n in r.extra)
        # the mask keeps its own shape: per element, or per row for vector
        # targets (the loss averages vector elements before masking)
        t0 = np.asarray(proto[0] if isinstance(proto, tuple) else proto)
        m0 = np.shape(proto[1]) if isinstance(proto, tuple) else t0.shape
        tgt = np.zeros((B, *t0.shape), dtype=t0.dtype)
        msk = np.zeros((B, *m0), dtype=np.float32)
        for i, r in enumerate(rows):
            if n not in r.extra:
                continue
            val = r.extra[n]
            t, m = (val if isinstance(val, tuple) else (val, np.ones(m0, np.float32)))
            t = np.asarray(t)
            if t.shape != t0.shape or np.shape(m) != m0:
                raise SchemaError(f"aux {n!r}: row {i} target / mask shape {t.shape} / "
                                  f"{np.shape(m)}, first row {t0.shape} / {m0}")
            tgt[i] = t
            msk[i] = np.asarray(m, dtype=np.float32)
        batch[f"aux:{n}"] = tgt
        batch[f"aux_mask:{n}"] = msk
    return batch


__all__ = ["Row", "rows_from_draws", "collate_rows", "GameRef"]

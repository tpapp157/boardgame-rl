"""Read-time relations between checkpoints from their probe records. Pure
numpy over analysis.probe.PolicyRecord; nothing here runs a model.

  grid(steps)        the checkpoints a view shows: every computed one, thinned
                     to at most MAX_GRID by a fixed stride counted from the
                     newest (so the newest is always in)
  matrix(recs)       checkpoint x checkpoint mean policy distance on the probe
                     set (TV, symmetric, default; or KL(row || column)); one
                     phase or all. DRIFT reads as a smooth gradient away from
                     the diagonal; CYCLING as bands / a checkerboard (t closer
                     to t+2 than to t+1).
  return_ratio(recs) KL(pi_t || pi_t-2) / KL(pi_t || pi_t-1) along consecutive
                     checkpoints of one stride (a point is left out where the
                     step gaps differ). < 1: the policy RETURNS towards where it
                     was two checkpoints ago (cycling); ~1 or more: it keeps
                     moving away (drift; a straight drift in logits gives ~4).
  contested(recs)    the probe items whose policy the last W checkpoints
                     disagree on most (max pairwise TV of the joint policy):
                     what an oscillation is about, frozen for the Gallery.
LOADING            records(store, index, inputs_hash) loads the stored results
                     of the checkpoints that have one (an LRU keyed by weights
                     hash + inputs hash).
"""

from __future__ import annotations

from collections import OrderedDict
from itertools import combinations
from typing import Any, Mapping, Sequence

import numpy as np

from bgrl.analysis.probe import PolicyRecord, item_distances
from bgrl.dash import computed

MAX_GRID = 48
CONTESTED_W = 8
CONTESTED_K = 20
METRICS = ("tv", "kl")
JOB = "probe"
_LRU: "OrderedDict[tuple[str, str], PolicyRecord]" = OrderedDict()
_LRU_MAX = 256


# ---- loading ------------------------------------------------------------------------------
def load_record(store: Any, weights_hash: str, inputs_hash: str) -> PolicyRecord | None:
    key = (weights_hash, inputs_hash)
    hit = _LRU.get(key)
    if hit is not None:
        _LRU.move_to_end(key)
        return hit
    got = computed.load_result(store, weights_hash, JOB, inputs_hash)
    if got is None or not got[1]:
        return None
    rec = PolicyRecord.from_arrays(got[1], f"probe result {weights_hash[:12]}")
    _LRU[key] = rec
    while len(_LRU) > _LRU_MAX:
        _LRU.popitem(last=False)
    return rec


def records(store: Any, index: Mapping[int, Mapping[str, Any]], inputs_hash: str
            ) -> dict[int, PolicyRecord]:
    """{step: record} of the index's checkpoints that have a probe result."""
    out = {}
    for step in sorted(index):
        wh = index[step].get("weights_hash")
        if not wh:
            continue
        try:
            r = load_record(store, wh, inputs_hash)
        except ValueError:
            continue
        if r is not None:
            out[int(step)] = r
    return out


# ---- selection ------------------------------------------------------------------------------
def grid(steps: Sequence[int], max_n: int = MAX_GRID) -> list[int]:
    """At most max_n of the steps: every k-th counted back from the newest."""
    s = sorted(int(x) for x in steps)
    if len(s) <= max_n:
        return s
    k = -(-len(s) // max_n)
    return s[::-1][::k][::-1]


def _phase_mask(rec: PolicyRecord, phase: str | None) -> np.ndarray:
    if phase in (None, "", "all"):
        return np.ones(len(rec), bool)
    if phase not in rec.phase_names:
        return np.zeros(len(rec), bool)
    return rec.phase == rec.phase_names.index(phase)


def mean_distance(a: PolicyRecord, b: PolicyRecord, *, metric: str = "tv",
                  phase: str | None = None) -> float | None:
    d = item_distances(a, b, metric=metric)["joint"]
    m = _phase_mask(a, phase)
    return float(np.mean(d[m])) if m.any() else None


# ---- relations ------------------------------------------------------------------------------
def matrix(recs: Mapping[int, PolicyRecord], steps: Sequence[int], *, metric: str = "tv",
           phase: str | None = None) -> list[list[float | None]]:
    """[row][col] mean distance; None where either checkpoint has no record.
    TV is computed once per pair (symmetric); KL is row || column."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    n = len(steps)
    out: list[list[float | None]] = [[None] * n for _ in range(n)]
    for i in range(n):
        a = recs.get(steps[i])
        if a is None:
            continue
        out[i][i] = 0.0
        for j in range(n):
            b = recs.get(steps[j])
            if b is None or i == j or (metric == "tv" and j < i):
                continue
            v = mean_distance(a, b, metric=metric, phase=phase)
            out[i][j] = v
            if metric == "tv":
                out[j][i] = v
    return out


def return_ratio(recs: Mapping[int, PolicyRecord], steps: Sequence[int], *,
                 phase: str | None = None) -> list[dict[str, Any]]:
    """One point per checkpoint t whose two predecessors in `steps` are at
    the same stride and have records: {step, ratio, kl1, kl2, stride}."""
    s = [x for x in sorted(steps) if x in recs]
    out = []
    for i in range(2, len(s)):
        t, p1, p2 = s[i], s[i - 1], s[i - 2]
        if t - p1 != p1 - p2:
            continue
        k1 = mean_distance(recs[t], recs[p1], metric="kl", phase=phase)
        k2 = mean_distance(recs[t], recs[p2], metric="kl", phase=phase)
        if k1 is None or k2 is None or k1 <= 0:
            continue
        out.append({"step": t, "ratio": k2 / k1, "kl1": k1, "kl2": k2, "stride": t - p1})
    return out


def contested(recs: Mapping[int, PolicyRecord], steps: Sequence[int], *,
              w: int = CONTESTED_W, k: int = CONTESTED_K) -> dict[str, Any]:
    """The k probe items with the largest max pairwise TV (joint policy)
    over the last w checkpoints with records."""
    last = [x for x in sorted(steps) if x in recs][-w:]
    if len(last) < 2:
        return {"steps": last, "items": []}
    acc = None
    pair = None
    for a, b in combinations(last, 2):
        d = item_distances(recs[a], recs[b], metric="tv")["joint"]
        code = last.index(a) * len(last) + last.index(b)
        if acc is None:
            acc = d.copy()
            pair = np.full(len(d), code, np.int64)
            continue
        better = d > acc
        acc = np.where(better, d, acc)
        pair = np.where(better, code, pair)
    rec0 = recs[last[-1]]
    order = np.argsort(-acc, kind="stable")[:k]
    items = []
    for i in order:
        pa, pb = divmod(int(pair[i]), len(last))
        ph = int(rec0.phase[i])
        items.append({"item": int(i), "tv": float(acc[i]),
                      "phase": rec0.phase_names[ph] if 0 <= ph < len(rec0.phase_names)
                      else str(ph), "between": [last[pa], last[pb]]})
    return {"steps": last, "items": items, "mean_tv": float(np.mean(acc))}


__all__ = ["records", "load_record", "grid", "matrix", "return_ratio", "contested",
           "mean_distance", "MAX_GRID", "METRICS", "CONTESTED_W", "CONTESTED_K"]

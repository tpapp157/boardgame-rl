"""Series access: the model layer the views read a run's tables through.
Torch-free.

Points are (cycle, x, value) tuples, x = the training step of the key's
source event, or the cycle (x="cycle"):
  key_pts(v, key, x)         a dimensionless key (tables["cycles"] column)
  dim_pts(v, key, dim, x)    {level: points} of a key split by ONE dimension
                             (rows that carry other dimensions too are left
                             out), each level sorted
  multi_pts(v, key, dims, x) {(level, ...): points} of a key logged with
                             exactly those dimensions
  family_n(v)                {spec family: num_players} from the run config
  by_n(levels, fam_n, w)     family levels merged into table sizes ('3p'),
                             games-weighted when w (per_family.games) is given
  ok(x)                      a finite int / float (not a bool)
  cycle_x(v, x)              {cycle: x} of the run's cycles
  episode_spans(v, pre, x)   alarm episodes as x spans (Health tints)
  x_range(ctx, x)            THE x range of a page over its runs
  SPLIT_DIM                  a declared split_by -> the dimension name
`v` is anything with .tables (a RunView snapshot; tests pass stand-ins),
plus .episodes / .meta.config where named.

SeriesIndex. The long `dims` table can hold a few hundred rows per cycle
(~250k for a 1,000-cycle run), too many to scan for every key on every
call. So each tables object gets ONE index, built once per run version (the
server builds it when the tables change; index_of() builds it on first use
otherwise): {key: {dims string: numpy arrays (cycle, step, has_step,
value)}} over the finite rows, and the catalogue's key -> source. key_pts /
dim_pts / cycle_x are lookups, and their answers are memoised on the index
(it is immutable with its tables). They return fresh lists, so a caller may
modify what it gets.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from bgrl.dash.tables import parse_dims

# a declared panel's split_by -> the logged dimension (GameHooks.dash). 'role' is
# the game's role (round.per_role), 'row_role' learner vs other rows; there is no
# 'seat'. A split_by naming a declared fanout dim maps to itself
SPLIT_DIM = {"family": "family", "phase": "phase", "role": "role", "row_role": "row_role",
             "seating_entry": "entry"}


def ok(x: Any) -> bool:
    """A finite number (int / float, not bool)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


class SeriesIndex:
    """The per-tables index (see the module doc). Immutable once built,
    apart from the memo of answers."""

    def __init__(self, tables: Mapping[str, Any] | None):
        self.tables = tables
        t = tables or {}
        cat = t.get("keys") or {}
        self.source: dict[str, str] = {}
        for k, s in zip(cat.get("key") or [], cat.get("source") or []):
            self.source.setdefault(k, s)            # the first entry wins (wide before dims)
        self._cyc = t.get("cycles") or {}
        rows: dict[str, dict[str, list]] = {}
        d = t.get("dims") or {}
        for k, ds, c, s, val in zip(d.get("key", []), d.get("dims", []), d.get("cycle", []),
                                    d.get("step", []), d.get("value", [])):
            if ok(val):
                rows.setdefault(k, {}).setdefault(ds, []).append((c, s, val))
        self.dims: dict[str, dict[str, tuple[np.ndarray, ...]]] = {}
        for k, groups in rows.items():
            g = self.dims[k] = {}
            for ds, rs in groups.items():
                g[ds] = (np.array([r[0] for r in rs], dtype=np.int64),
                         np.array([r[1] if r[1] is not None else 0 for r in rs], dtype=np.int64),
                         np.array([r[1] is not None for r in rs], dtype=bool),
                         np.array([r[2] for r in rs], dtype=np.float64))
        self._parsed: dict[str, dict[str, str]] = {}
        self._memo: dict[tuple, Any] = {}

    # ---- lookups -------------------------------------------------------------------
    def key_pts(self, key: str, x: str = "step") -> list[tuple]:
        m = self._memo.get(("k", key, x))
        if m is None:
            m = self._memo[("k", key, x)] = self._key_pts(key, x)
        return list(m)

    def _key_pts(self, key: str, x: str) -> list[tuple]:
        cyc = self._cyc
        if key not in cyc:
            return []
        col = "step_epoch" if self.source.get(key, "round") == "epoch" else "step_round"
        xs = cyc["cycle"] if x == "cycle" else [a if a is not None else b for a, b in
                                                zip(cyc.get(col) or cyc["step"], cyc["step"])]
        return [(c, xv, float(val)) for c, xv, val in zip(cyc["cycle"], xs, cyc[key])
                if ok(val) and xv is not None]

    def dim_pts(self, key: str, dim: str, x: str = "step") -> dict[str, list[tuple]]:
        m = self._memo.get(("d", key, dim, x))
        if m is None:
            m = self._memo[("d", key, dim, x)] = self._dim_pts(key, dim, x)
        return {lv: list(p) for lv, p in m.items()}

    def _dim_pts(self, key: str, dim: str, x: str) -> dict[str, list[tuple]]:
        out: dict[str, list[tuple]] = {}
        for ds, (c, s, has, val) in (self.dims.get(key) or {}).items():
            dd = self._parsed.get(ds)
            if dd is None:
                dd = self._parsed[ds] = parse_dims(ds)
            if set(dd) != {dim}:
                continue
            cs, vs = c.tolist(), val.tolist()
            if x == "cycle":
                pts = list(zip(cs, cs, vs))
            else:
                pts = [(ci, si, vi) for ci, si, hi, vi in zip(cs, s.tolist(), has.tolist(), vs)
                       if hi]
            if pts:
                out.setdefault(dd[dim], []).extend(pts)
        return {lv: sorted(p) for lv, p in sorted(out.items())}

    def multi_pts(self, key: str, dims: tuple[str, ...], x: str = "step"
                  ) -> dict[tuple[str, ...], list[tuple]]:
        """{(level per dim, ...): points} of a key logged with EXACTLY these
        dimensions (e.g. role x family)."""
        m = self._memo.get(("m", key, dims, x))
        if m is None:
            m = self._memo[("m", key, dims, x)] = self._multi_pts(key, dims, x)
        return {lv: list(p) for lv, p in m.items()}

    def _multi_pts(self, key: str, dims: tuple[str, ...], x: str
                   ) -> dict[tuple[str, ...], list[tuple]]:
        out: dict[tuple[str, ...], list[tuple]] = {}
        for ds, (c, s, has, val) in (self.dims.get(key) or {}).items():
            dd = self._parsed.get(ds)
            if dd is None:
                dd = self._parsed[ds] = parse_dims(ds)
            if set(dd) != set(dims):
                continue
            cs, vs = c.tolist(), val.tolist()
            pts = list(zip(cs, cs, vs)) if x == "cycle" else \
                [(ci, si, vi) for ci, si, hi, vi in zip(cs, s.tolist(), has.tolist(), vs) if hi]
            if pts:
                out.setdefault(tuple(dd[d] for d in dims), []).extend(pts)
        return {lv: sorted(p) for lv, p in sorted(out.items())}

    def cycle_x(self, x: str) -> dict[int, Any]:
        m = self._memo.get(("x", x))
        if m is None:
            cyc = self._cyc
            m = self._memo[("x", x)] = {c: (c if x == "cycle" else s) for c, s in zip(
                cyc.get("cycle", []), cyc.get("step", [])) if s is not None}
        return dict(m)


def index_of(v: Any) -> SeriesIndex:
    """The SeriesIndex of a run view's tables: the one stored on the view
    (RunView.series) when it was built for these tables, else built now and
    stored when the view allows it."""
    t = getattr(v, "tables", None)
    idx = getattr(v, "series", None)
    if isinstance(idx, SeriesIndex) and idx.tables is t:
        return idx
    idx = SeriesIndex(t)
    try:
        v.series = idx
    except (AttributeError, TypeError):
        pass
    return idx


# ---- the public accessors ----------------------------------------------------------
def key_pts(v: Any, key: str, x: str = "step") -> list[tuple[int, float, float]]:
    """A dimensionless key's (cycle, x, value) points (x = the step of the
    key's source event, or the cycle)."""
    return index_of(v).key_pts(key, x)


def dim_pts(v: Any, key: str, dim: str, x: str = "step") -> dict[str, list[tuple]]:
    """{level: points} of a key split by ONE dimension (rows with other
    dimensions too are skipped)."""
    return index_of(v).dim_pts(key, dim, x)


def multi_pts(v: Any, key: str, dims: Sequence[str], x: str = "step"
              ) -> dict[tuple[str, ...], list[tuple]]:
    """{(level, ...): points} of a key logged with exactly `dims`."""
    f = getattr(index_of(v), "multi_pts", None)     # a stand-in index may lack it
    return f(key, tuple(dims), x) if f is not None else {}


def cycle_x(v: Any, x: str) -> dict[int, float]:
    """{cycle: x} over the run's cycles with a known step."""
    return index_of(v).cycle_x(x)


def family_n(v: Any) -> dict[str, int]:
    """{spec family: num_players} from the run's config (selfplay.specs.<i>.
    family and .params.num_players); families without a declared table size
    are left out."""
    conf = v.meta.config or {}
    out = {}
    for k, fam in conf.items():
        m = re.match(r"^selfplay\.specs\.(\d+)\.family$", k)
        if m and isinstance(fam, str):
            n = conf.get(f"selfplay.specs.{m.group(1)}.params.num_players")
            if isinstance(n, int) and not isinstance(n, bool):
                out[fam] = n
    return out


def by_n(levels: Mapping[str, list[tuple]], fam_n: Mapping[str, int],
         weights: Mapping[str, list[tuple]] | None = None) -> dict[str, list[tuple]]:
    """Merge family levels into table sizes (every family with N players ->
    'Np'), games-weighted when weights (per_family.games) are given."""
    acc: dict[str, dict[int, list]] = {}
    for fam, pts in levels.items():
        if fam not in fam_n:
            continue
        n = f"{fam_n[fam]}p"
        w = {c: val for c, _x, val in (weights or {}).get(fam, [])}
        for c, xv, val in pts:
            acc.setdefault(n, {}).setdefault(c, [xv, 0.0, 0.0])
            ww = w.get(c, 1.0) or 0.0
            acc[n][c][1] += ww * val
            acc[n][c][2] += ww
    return {n: [(c, a[0], a[1] / a[2]) for c, a in sorted(d.items()) if a[2] > 0]
            for n, d in sorted(acc.items())}


def episode_spans(v: Any, prefixes: Sequence[str], x: str) -> list[dict]:
    """Alarm episodes of the given alarm prefixes as x spans (onset cycle's
    predecessor .. last firing cycle)."""
    cx = cycle_x(v, x)
    cs = sorted(cx)
    out = []
    for e in v.episodes:
        if not any(e.alarm.startswith(p) for p in prefixes):
            continue
        if e.onset_cycle not in cx or e.last_cycle not in cx:
            continue
        i = cs.index(e.onset_cycle)
        x0 = cx[cs[i - 1]] if i > 0 else cx[e.onset_cycle]
        x1 = cx[e.last_cycle]
        if x1 <= x0:
            gap = np.median(np.diff([cx[c] for c in cs])) if len(cs) > 1 else 1.0
            x0, x1 = x0 - gap / 2, x1 + gap / 2
        out.append({"x0": x0, "x1": x1, "tier": e.tier, "alarm": e.alarm})
    return out


def x_range(ctx: Any, x: str) -> list[float] | None:
    """THE x range of a page over the shown runs (every Health cell, the
    Strength charts and the promoted game panel use it)."""
    from bgrl.dash.figures import layout as lay
    xs: list[float] = []
    for run in ctx.runs:
        xs += list(cycle_x(ctx.views[run], x).values())
    return lay.pad_range(xs)


__all__ = ["SeriesIndex", "index_of", "key_pts", "dim_pts", "multi_pts", "cycle_x", "family_n", "by_n",
           "ok", "episode_spans", "x_range", "SPLIT_DIM"]

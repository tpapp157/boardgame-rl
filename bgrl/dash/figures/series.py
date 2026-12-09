"""Series builders: lines, dots with error bars, rolling median + band,
threshold out-of-bounds bands, alarm-episode tints.

Every builder takes a figure from base.figure() and a RunStyle, enforces
the scale rule through base.add, and formats hover values in Python
(customdata strings + fmt.hover). Marks: 2 px lines, 8 px
markers with a 2 px surface ring (base.thin_marks shrinks them past 2 runs),
10% washes, hairlines.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from bgrl.dash import fmt, theme
from bgrl.dash.figures import base
from bgrl.dash.figures.downsample import THRESHOLD, lttb


def _custom(customdata: Sequence[Sequence[str]] | None, idx: np.ndarray | None) -> Any:
    if customdata is None:
        return None
    rows = list(customdata)
    return rows if idx is None else [rows[int(i)] for i in idx]


def line(fig: dict, *, style: base.RunStyle, x: Sequence[float], y: Sequence[float],
         name: str | None = None, scale: str | None = None,
         hover_rows: Sequence[str] = (), customdata: Sequence[Sequence[str]] | None = None,
         fork_x: float | None = None, parent_colour: str | None = None, gl: bool = False,
         axis: str = "y") -> dict:
    """A run's line. Points at x <= fork_x are the PARENT's history (a fork
    stitched onto its parent): drawn in parent_colour at 40% opacity
    without a legend entry. Above downsample.THRESHOLD points the series is LTTB-
    downsampled; gl=True asks for WebGL (granted to at most base.GL_MAX
    traces per figure, else SVG)."""
    t = theme.tokens(fig["meta"].get("mode", "light"))
    xa, ya = np.asarray(x, np.float64), np.asarray(y, np.float64)
    idx = lttb(xa, ya, THRESHOLD) if len(xa) > THRESHOLD else None
    if idx is not None:
        xa, ya = xa[idx], ya[idx]
    cd = _custom(customdata, idx)
    n_gl = sum(1 for tr in fig["data"] if tr.get("type") == "scattergl")
    kind = "scattergl" if gl and n_gl < base.GL_MAX else "scatter"
    name = name or style.run
    common = {"type": kind, "mode": "lines", "name": name, "legendgroup": style.run}
    if hover_rows:
        common["hovertemplate"] = fmt.hover(hover_rows)
    if fork_x is not None and (xa <= fork_x).any():
        pre = xa <= fork_x
        # the prefix ends at the fork point; the run's own line starts there too
        k = int(np.flatnonzero(pre)[-1])
        tr = {**common, "x": base.as_list(xa[:k + 1]), "y": base.as_list(ya[:k + 1]),
              "showlegend": False, "opacity": t["fork_prefix_opacity"],
              "line": {"color": parent_colour or style.colour, "width": style.width}}
        if cd is not None:
            tr["customdata"] = cd[:k + 1]
        base.add(fig, tr, scale=scale, axis=axis, run=style.run, role="prefix")
        xa, ya = xa[k:], ya[k:]
        cd = cd[k:] if cd is not None else None
    tr = {**common, "x": base.as_list(xa), "y": base.as_list(ya),
          "line": {"color": style.colour, "width": style.width, "shape": "linear"},
          "showlegend": style.highlighted}
    if cd is not None:
        tr["customdata"] = cd
    return base.add(fig, tr, scale=scale, axis=axis, run=style.run, role="series")


def dots_ci(fig: dict, *, style: base.RunStyle, x: Sequence[float], y: Sequence[float],
            lo: Sequence[float] | None = None, hi: Sequence[float] | None = None,
            name: str | None = None, scale: str | None = None,
            hover_rows: Sequence[str] = (),
            customdata: Sequence[Sequence[str]] | None = None, axis: str = "y") -> dict:
    """Independent estimates (one per eval): dots with asymmetric error bars,
    never joined by a line and never smoothed."""
    t = theme.tokens(fig["meta"].get("mode", "light"))
    ya = np.asarray(y, np.float64)
    tr: dict[str, Any] = {
        "type": "scatter", "mode": "markers", "name": name or style.run,
        "legendgroup": style.run, "showlegend": style.highlighted,
        "x": base.as_list(x), "y": base.as_list(ya),
        "marker": {"color": style.colour, "size": t["marker_size"],
                   "line": {"color": t["surface"], "width": 2}}}
    if lo is not None and hi is not None:
        la, ha = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        tr["error_y"] = {"type": "data", "symmetric": False,
                         "array": base.as_list(np.where(np.isfinite(ha), ha - ya, np.nan)),
                         "arrayminus": base.as_list(np.where(np.isfinite(la), ya - la, np.nan)),
                         "color": style.colour, "thickness": 1, "width": 0}
    if hover_rows:
        tr["hovertemplate"] = fmt.hover(hover_rows)
    if customdata is not None:
        tr["customdata"] = list(customdata)
    from bgrl.dash.figures import layout as lay
    lay.add_key(fig, "dot", "checkpoint (bar = 95% CI)" if lo is not None else "checkpoint")
    return base.add(fig, tr, scale=scale, axis=axis, run=style.run, role="dots",
                    no_smooth=True)


def rolling(y: Sequence[float], window: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trailing rolling (median, q25, q75) over the last `window` finite
    values (fewer at the start); NaN where no finite value is in reach."""
    ya = np.asarray(y, np.float64)
    med, q1, q3 = (np.full(len(ya), np.nan) for _ in range(3))
    for i in range(len(ya)):
        w = ya[max(0, i - window + 1):i + 1]
        w = w[np.isfinite(w)]
        if w.size:
            med[i], q1[i], q3[i] = np.median(w), np.quantile(w, 0.25), np.quantile(w, 0.75)
    return med, q1, q3


def rolling_band(fig: dict, *, style: base.RunStyle, x: Sequence[float], y: Sequence[float],
                 window: int = 5, scale: str | None = None, axis: str = "y") -> list[dict]:
    """Rolling median line over an IQR wash: the trend of a noisy series
    (e.g. refit Elo). Both are derived, so both are no_smooth."""
    from bgrl.dash.figures import layout as lay
    t = theme.tokens(fig["meta"].get("mode", "light"))
    lay.add_key(fig, "line", f"rolling median ({window})")
    lay.add_key(fig, "band", f"checkpoint spread (rolling IQR, {window})")
    med, q1, q3 = rolling(y, window)
    xs = base.as_list(x)
    upper = {"type": "scatter", "mode": "lines", "x": xs, "y": base.as_list(q3),
             "line": {"width": 0, "color": style.colour}, "showlegend": False,
             "hoverinfo": "skip", "legendgroup": style.run}
    lower = {"type": "scatter", "mode": "lines", "x": xs, "y": base.as_list(q1),
             "line": {"width": 0, "color": style.colour}, "fill": "tonexty",
             "fillcolor": theme.rgba(style.colour, t["area_opacity"]), "showlegend": False,
             "hoverinfo": "skip", "legendgroup": style.run}
    mline = {"type": "scatter", "mode": "lines", "x": xs, "y": base.as_list(med),
             "name": f"{style.run} (median of {window})", "showlegend": False,
             "legendgroup": style.run, "hoverinfo": "skip",
             "line": {"color": style.colour, "width": style.width}}
    return [base.add(fig, upper, scale=scale, axis=axis, run=style.run, role="band",
                     no_smooth=True),
            base.add(fig, lower, scale=scale, axis=axis, run=style.run, role="band",
                     no_smooth=True),
            base.add(fig, mline, scale=scale, axis=axis, run=style.run, role="median",
                     no_smooth=True)]


def _y_extent(fig: Mapping[str, Any], axis: str) -> tuple[float, float] | None:
    vals = []
    for tr in fig["data"]:
        if tr.get("yaxis", "y") != axis:
            continue
        ys = np.asarray([v for v in (tr.get("y") or []) if v is not None], np.float64)
        if ys.size:
            vals.extend([float(ys.min()), float(ys.max())])
    return (min(vals), max(vals)) if vals else None


MOSTLY_OUT = 0.8             # out of bounds on more than this share: line only


def _out_points(fig: Mapping[str, Any], axis: str, threshold: float,
                op: str) -> tuple[np.ndarray, np.ndarray]:
    """(x sorted, out-of-bounds flag) over the axis' drawn series points."""
    pts = []
    for tr in fig["data"]:
        m = tr.get("meta") or {}
        if tr.get("yaxis", "y") != axis or m.get("role") not in ("series", "dots"):
            continue
        for xv, yv in zip(tr.get("x") or [], tr.get("y") or []):
            if xv is not None and yv is not None and np.isfinite(yv):
                pts.append((float(xv), float(yv)))
    if not pts:
        return np.zeros(0), np.zeros(0, bool)
    pts.sort()
    xs = np.asarray([p[0] for p in pts])
    ys = np.asarray([p[1] for p in pts])
    out = {">": ys > threshold, ">=": ys >= threshold,
           "<": ys < threshold, "<=": ys <= threshold}[op]
    return xs, out


def out_segments(xs: np.ndarray, out: np.ndarray) -> list[tuple[float, float]]:
    """x spans of consecutive out-of-bounds points, each widened by half the
    spacing to its neighbours (a lone point gets a visible span)."""
    segs = []
    n = len(xs)
    i = 0
    while i < n:
        if not out[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and out[j + 1]:
            j += 1
        left = (xs[i] - xs[i - 1]) / 2 if i > 0 else ((xs[1] - xs[0]) / 2 if n > 1 else 0.5)
        right = (xs[j + 1] - xs[j]) / 2 if j + 1 < n else \
            ((xs[j] - xs[j - 1]) / 2 if j > 0 else 0.5)
        segs.append((float(xs[i] - left), float(xs[j] + right)))
        i = j + 1
    return segs


def threshold_band(fig: dict, *, threshold: float, op: str, tier: str = "soft",
                   label: str = "", axis: str = "y") -> dict:
    """An alarm threshold: a hairline at the threshold plus a light tint over
    the x-ranges where the series is out of bounds (op '>' / '>=': above,
    '<' / '<=': below). When it is out of bounds on more than MOSTLY_OUT of
    its points the tint would cover the whole chart, so only the line is
    drawn and the answer carries a note ("above limit on 92% of points").
    The label goes to the right margin (layout.queue_label). Call after
    adding the series. Returns {frac_out, note}."""
    from bgrl.dash.figures import layout as lay
    if op not in (">", ">=", "<", "<="):
        raise base.ConfigError(f"threshold op must be one of > >= < <=, got {op!r}")
    t = theme.tokens(fig["meta"].get("mode", "light"))
    colour = t["alarm_hard"] if tier == "hard" else t["alarm_soft"]
    xs, out = _out_points(fig, axis, threshold, op)
    frac = float(out.mean()) if out.size else 0.0
    ext = _y_extent(fig, axis)
    lo, hi = ext if ext else (threshold, threshold)
    pad = 0.05 * max(hi - lo, abs(threshold), 1e-12)
    y0, y1 = ((threshold, max(hi, threshold) + pad) if op in (">", ">=")
              else (min(lo, threshold) - pad, threshold))
    if (fig["layout"].get("yaxis" + axis[1:]) or {}).get("type") == "log":
        pos = [v for v in (lo, hi) if v > 0] or [threshold]
        y0, y1 = ((threshold, max(max(pos), threshold) * 2) if op in (">", ">=")
                  else (min(min(pos), threshold) / 2, threshold))
    note = None
    xref = "x" if axis == "y" else "x" + axis[1:]
    if frac > MOSTLY_OUT:
        word = "above" if op in (">", ">=") else "below"
        note = f"{word} limit on {round(100 * frac)}% of points"
        fig["meta"].setdefault("notes", []).append(note)
    else:
        for x0, x1 in out_segments(xs, out):
            fig["layout"]["shapes"].append({
                "type": "rect", "xref": xref, "x0": x0, "x1": x1, "yref": axis,
                "y0": y0, "y1": y1, "fillcolor": theme.rgba(colour, t["alarm_tint"]),
                "line": {"width": 0}, "layer": "below", "name": "out-of-bounds"})
    fig["layout"]["shapes"].append({
        "type": "line", "xref": "paper", "x0": 0, "x1": 1, "yref": axis, "y0": threshold,
        "y1": threshold, "line": {"color": colour, "width": 1, "dash": "dash"},
        "layer": "below", "name": "threshold"})
    if label:
        lay.queue_label(fig, threshold, label, axis)
    lay.add_key(fig, "dashed", "alarm threshold")
    if frac and frac <= MOSTLY_OUT:
        lay.add_key(fig, "tint", "out of bounds")
    return {"frac_out": frac, "note": note}


def span_union(spans: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Overlapping x spans [{x0, x1, tier}] as disjoint pieces, each tinted
    once with the worst tier covering it (hard over soft): per-run tints
    never stack."""
    cuts = sorted({float(v) for s in spans for v in (s["x0"], s["x1"])})
    out: list[dict] = []
    for a, b in zip(cuts, cuts[1:]):
        cover = [s for s in spans if s["x0"] <= a and s["x1"] >= b]
        if not cover:
            continue
        tier = "hard" if any(s.get("tier") == "hard" for s in cover) else "soft"
        if out and out[-1]["x1"] == a and out[-1]["tier"] == tier:
            out[-1]["x1"] = b
        else:
            out.append({"x0": a, "x1": b, "tier": tier})
    return out


def episode_tints(fig: dict, episodes: Sequence[Mapping[str, Any]],
                  x_range: Sequence[float] | None = None) -> dict:
    """Vertical tints over x spans [{x0, x1, tier: 'hard'|'soft'}], drawn
    once over their union. When the union covers more than MOSTLY_OUT of
    the visible x range (x_range, else the spans' and series' extent) the
    tint would fill the panel: nothing is tinted and the answer carries a
    note. Returns {frac, note}."""
    from bgrl.dash.figures import layout as lay
    t = theme.tokens(fig["meta"].get("mode", "light"))
    pieces = span_union([e for e in episodes if e["x1"] > e["x0"]])
    if not pieces:
        return {"frac": 0.0, "note": None}
    if x_range is not None:
        lo, hi = float(x_range[0]), float(x_range[1])
    else:
        xs = [float(v) for tr in fig["data"] for v in tr.get("x") or []
              if isinstance(v, (int, float))]
        xs += [p["x0"] for p in pieces] + [p["x1"] for p in pieces]
        lo, hi = min(xs), max(xs)
    covered = sum(max(0.0, min(p["x1"], hi) - max(p["x0"], lo)) for p in pieces)
    frac = covered / (hi - lo) if hi > lo else 1.0
    if frac > MOSTLY_OUT:
        note = f"alarm episode over {round(100 * min(frac, 1.0))}% of the range"
        notes = fig["meta"].setdefault("notes", [])
        if not any(n.startswith(("above limit", "below limit")) for n in notes):
            notes.append(note)
        return {"frac": frac, "note": note}
    for e in pieces:
        colour = t["alarm_hard"] if e.get("tier") == "hard" else t["alarm_soft"]
        fig["layout"]["shapes"].append({
            "type": "rect", "xref": "x", "x0": e["x0"], "x1": e["x1"], "yref": "paper",
            "y0": 0, "y1": 1, "fillcolor": theme.rgba(colour, t["alarm_tint"]),
            "line": {"width": 0}, "layer": "below", "name": "episode"})
    lay.add_key(fig, "tint", "alarm episode")
    return {"frac": frac, "note": None}


__all__ = ["line", "dots_ci", "rolling", "rolling_band", "threshold_band", "out_segments",
           "episode_tints", "span_union", "MOSTLY_OUT"]

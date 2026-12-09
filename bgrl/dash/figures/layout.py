"""Figure layout rules.

SIZE HINTS. A figure never sends layout.height: it carries meta.size and the
page sets the height from the chart's width (static/lib.js figHeight(),
which mirrors height_for() below):
  single  {kind, aspect, min_h, max_h}          h = clamp(w / aspect)
  grid    {kind, rows, cols, panel_aspect, panel_min_h, panel_max_h, chrome_h}
          h = rows * clamp(w / cols / panel_aspect) + chrome_h
  rows    {kind, rows, row_h, chrome_h}         h = rows * row_h + chrome_h

LABELS. ONE placement pass per panel axis (place_gutter)
puts the run end labels AND the reference / threshold / anchor labels in
the right gutter, stacked at least LABEL_GAP_PX apart with a leader back to
the value. Positions are computed for the panel's minimum plot height (or
meta.plot_px, which multiples sets), so they never collide at any taller
size. There are no mid-plot labels: a run whose series ends before the x
max (a fork parent, a run that stopped) is labelled in the gutter only if
its value's slot is free; otherwise the run bar is its key. The gutter
(margin.r; the column gap of a grid) is sized from the longest label
(gutter_for: chars x LABEL_CHAR_PX at 13 px). An end label is only the run:
split values go to the panel title, and a 1-run view has no end labels.

SPLITS. Dash is never assigned by order. When a split must share a
panel, dash_map keys the dash by the split VALUE (natural order of the
values, so a value gets the same dash in every run of that panel), for at
most MAX_DASH_VALUES values; above that the split becomes facets
(needs_facets). Runs never get a legend entry.

TITLES. wrap_title puts a title on at most 2 lines (breaking at ' · ' or a
space), then middle-ellipsises it; the full title goes to the annotation's
hovertext. The varying part comes first ("3p · bot:greedy").

SHARED X. pad_range is the one x range every stacked chart of a page
gets from the same inputs.

RANGES. A constant or near-constant series gets a tight range around its
value (tight_range) instead of Plotly's autorange (which turns a constant
100% into 0..200%).

ENCODING KEY. meta.encoding = [{mark, label}] says what the marks mean
(dot = checkpoint, line = rolling median, band = spread, dashed =
threshold / anchor, ...). The page draws it once in the card header; run
identity comes from the run bar and direct end labels, never a legend.
Torch-free.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SINGLE = {"kind": "single", "aspect": 2.4, "min_h": 220, "max_h": 420}
PANEL = {"panel_aspect": 3.6, "panel_min_h": 120, "panel_max_h": 240}
CHROME_H = 64                 # x axis + its title + top padding (grid / rows)
PLOT_CHROME = 70              # single chart: margins around the plot area
LABEL_GAP_PX = 17             # labels closer than this stack (13 px text, ~16 px box)
LABEL_FONT_PX = 13            # gutter labels are sized at this font size
LABEL_CHAR_PX = 7.0           # average width of one 13 px label character
LEADER_PX = 14                # leader from the plot edge to the label
GUTTER_PAD_PX = 10            # slack right of the longest label
EARLY_END = 0.02              # a series ending this share of the x span before x max ends early
DASH_STYLES = ("solid", "dash", "dot")
MAX_DASH_VALUES = 3           # dash style only for <= 3 levels; facets above
MARKS = ("dot", "line", "band", "dashed", "dotted", "tint", "ring", "faint")


# ---- size hints -------------------------------------------------------------------
def size_single(fig: dict, *, aspect: float | None = None, min_h: int | None = None,
                max_h: int | None = None) -> dict:
    s = dict(SINGLE)
    if aspect:
        s["aspect"] = float(aspect)
    if min_h:
        s["min_h"] = int(min_h)
        s["max_h"] = max(s["max_h"], s["min_h"])
    if max_h:
        s["max_h"] = max(int(max_h), s["min_h"])
    fig["meta"]["size"] = s
    fig["layout"].pop("height", None)
    return fig


def size_grid(fig: dict, rows: int, cols: int, *, panel_min_h: int | None = None,
              panel_aspect: float | None = None) -> dict:
    s = {"kind": "grid", "rows": int(rows), "cols": int(cols), **PANEL, "chrome_h": CHROME_H}
    if panel_min_h:
        s["panel_min_h"] = int(panel_min_h)
        s["panel_max_h"] = max(s["panel_max_h"], s["panel_min_h"])
    if panel_aspect:
        s["panel_aspect"] = float(panel_aspect)
    fig["meta"]["size"] = s
    fig["layout"].pop("height", None)
    return fig


def size_rows(fig: dict, rows: int, row_h: int = 40) -> dict:
    fig["meta"]["size"] = {"kind": "rows", "rows": max(1, int(rows)), "row_h": int(row_h),
                           "chrome_h": CHROME_H}
    fig["layout"].pop("height", None)
    return fig


def height_for(size: Mapping[str, Any], width: float) -> int:
    """The chart height for a container `width` px wide (lib.js figHeight);
    lane_h (the event lane row) is added at any width."""
    def clamp(v: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, v))
    k = size.get("kind", "single")
    lane = int(size.get("lane_h") or 0)
    if k == "grid":
        cols = max(1, int(size["cols"]))
        ph = clamp(width / cols / size["panel_aspect"], size["panel_min_h"], size["panel_max_h"])
        return int(round(size["rows"] * ph + size["chrome_h"])) + lane
    if k == "rows":
        return int(size["rows"] * size["row_h"] + size["chrome_h"]) + lane
    return int(round(clamp(width / size["aspect"], size["min_h"], size["max_h"]))) + lane


def min_plot_px(size: Mapping[str, Any] | None) -> float:
    """The smallest plot-area height of one panel under this hint."""
    size = size or SINGLE
    if size.get("kind") == "grid":
        return float(size["panel_min_h"]) - 24          # panel title strip
    if size.get("kind") == "rows":
        return float(size["row_h"])
    return float(size["min_h"]) - PLOT_CHROME


# ---- ranges -----------------------------------------------------------------------
def finite(values: Iterable[Any]) -> np.ndarray:
    a = np.asarray([v for v in values if v is not None], np.float64)
    return a[np.isfinite(a)]


def tight_range(values: Iterable[Any], *, rel: float = 1e-3) -> tuple[list[float], float] | None:
    """[lo, hi] around a constant or near-constant series and its value, or
    None when the series varies. Pad max(10% of |v|, eps)."""
    a = finite(values)
    if not a.size:
        return None
    lo, hi = float(a.min()), float(a.max())
    v = (lo + hi) / 2
    if hi - lo > max(rel * abs(v), 1e-12):
        return None
    pad = max(0.1 * abs(v), 1e-3)
    return [v - pad, v + pad], v


def axis_values(fig: Mapping[str, Any], axis: str = "y",
                roles: Sequence[str] = ("series", "dots", "median", "raw")) -> np.ndarray:
    vals: list[Any] = []
    for tr in fig["data"]:
        if tr.get("yaxis", "y") != axis or (tr.get("meta") or {}).get("role") not in roles:
            continue
        vals += list(tr.get("y") or [])
    return finite(vals)


def constant_ranges(fig: dict, fmt_value=None) -> list[str]:
    """Tight ranges on every y axis whose drawn series are constant; returns
    notes like 'constant at 100%' (fmt_value formats the value)."""
    notes = []
    axes = {tr.get("yaxis", "y") for tr in fig["data"]}
    for ax in sorted(axes):
        if (fig["layout"].get("yaxis" + ax[1:]) or {}).get("type") == "log":
            continue
        tr = tight_range(axis_values(fig, ax))
        if tr is None:
            continue
        rng, v = tr
        key = "yaxis" + ax[1:]
        yl = fig["layout"].setdefault(key, {})
        yl["range"] = rng
        yl["autorange"] = False
        notes.append(f"constant at {fmt_value(v) if fmt_value else _g(v)}")
    return notes


def _g(v: float) -> str:
    return f"{v:.3g}"


# ---- labels -----------------------------------------------------------------------
def place_labels(ys: Sequence[float], lo: float, hi: float, plot_px: float,
                 gap_px: float = LABEL_GAP_PX) -> list[float]:
    """Label positions (data units, same order as ys) at least gap_px apart
    for a plot area plot_px tall showing lo..hi: a sweep up from the lowest
    label, then the whole stack shifted down if it leaves the range, keeping
    each group as close to its values as the gaps allow."""
    if not ys:
        return []
    span = (hi - lo) if hi > lo else (abs(hi) or 1.0)
    gap = gap_px * span / max(plot_px, 1.0)
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [float(ys[i]) for i in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + gap)
    over = pos[-1] - hi
    if over > 0:                         # push the stack back inside, top first
        pos[-1] -= over
        for k in range(len(pos) - 2, -1, -1):
            pos[k] = min(pos[k], pos[k + 1] - gap)
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def _plain(text: Any) -> str:
    return re.sub(r"<[^>]+>", "", str(text))


def label_px(text: Any, size: float = LABEL_FONT_PX) -> float:
    """Estimated width of a label: chars x LABEL_CHAR_PX at 13 px."""
    return len(_plain(text)) * LABEL_CHAR_PX * size / LABEL_FONT_PX


def gutter_for(texts: Iterable[Any]) -> int:
    """The right gutter (px) that holds the longest of these labels plus
    its leader; 0 without labels."""
    ws = [label_px(t) for t in texts]
    return int(math.ceil(LEADER_PX + GUTTER_PAD_PX + max(ws))) if ws else 0


def _y_axis(fig: Mapping[str, Any], axis: str) -> Mapping[str, Any]:
    return fig["layout"].get("yaxis" + axis[1:]) or {}


def _x_max(fig: Mapping[str, Any], axis: str) -> tuple[float, float] | None:
    """(x max, x span) of the drawn series on this y axis (the x range when set)."""
    xs: list[float] = []
    for tr in fig["data"]:
        if tr.get("yaxis", "y") != axis or (tr.get("meta") or {}).get("role") not in (
                "series", "dots", "median", "raw", "prefix", "stack"):
            continue
        xs += [float(v) for v in tr.get("x") or [] if isinstance(v, (int, float))]
    if not xs:
        return None
    # the latest data x (a padded shared range is not the data's end); the
    # span from the range when one is set
    rng = (fig["layout"].get("xaxis" + axis[1:]) or {}).get("range")
    if rng and all(isinstance(v, (int, float)) for v in rng):
        return max(xs), float(rng[1] - rng[0]) or 1.0
    return max(xs), (max(xs) - min(xs)) or 1.0


def place_gutter(fig: dict, axis: str, refs: Sequence[tuple[float, str]],
                 runs: Sequence[tuple[str, float, float]], *,
                 plot_px: float | None = None) -> list[str]:
    """THE label pass of one panel axis: reference labels [(y, text)] and
    run end labels [(text, x, y)] placed together in the right gutter, each
    with a leader from the plot edge to its value. A run ending before the
    x max (by more than EARLY_END of the x span) gets a label only when its
    value's slot is free. Returns the run labels left out (the run bar is
    their key). Widens margin.r to the gutter and records meta.gutter_px."""
    from bgrl.dash import theme
    t = theme.tokens(fig["meta"].get("mode", "light"))
    log = _y_axis(fig, axis).get("type") == "log"

    def tf(v: Any) -> float | None:
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            return None
        if log:
            return math.log10(v) if v > 0 else None
        return float(v)

    vals = [tf(v) for v in axis_values(fig, axis, roles=("series", "dots", "median", "band",
                                                         "raw", "prefix", "stack"))]
    vals += [tf(y) for y, _ in refs] + [tf(y) for _, _, y in runs]
    vals = [v for v in vals if v is not None]
    lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
    pad = 0.05 * (hi - lo if hi > lo else abs(hi) or 1.0)
    lo, hi = lo - pad, hi + pad
    rng = _y_axis(fig, axis).get("range") or (fig["meta"].get("label_range")
                                               if axis == "y" and not log else None)
    if rng:                                 # Plotly ranges of a log axis are in log units
        lo, hi = float(rng[0]), float(rng[1])
    px = plot_px if plot_px is not None else fig["meta"].get("plot_px") or \
        min_plot_px(fig["meta"].get("size"))
    gap = LABEL_GAP_PX * (hi - lo if hi > lo else 1.0) / max(px, 1.0)
    xm = _x_max(fig, axis)
    fixed: list[tuple[float, str, str]] = [(v, txt, "ref") for v, txt in
                                           ((tf(y), txt) for y, txt in refs) if v is not None]
    early: list[tuple[float, str]] = []
    for text, x, y in runs:
        v = tf(y)
        if v is None:
            continue
        if xm is not None and isinstance(x, (int, float)) and x < xm[0] - EARLY_END * xm[1]:
            early.append((v, text))
        else:
            fixed.append((v, text, "run"))
    placed = list(zip(place_labels([f[0] for f in fixed], lo, hi, px), fixed))
    dropped = []
    for v, text in sorted(early):
        free = lo <= v <= hi and all(abs(v - ly) >= gap for ly, _ in placed)
        if free:
            placed.append((v, (v, text, "run")))
        else:
            dropped.append(text)
    for ly, (v, text, kind) in placed:
        run = kind == "run"
        fig["layout"]["annotations"].append({
            "xref": "paper", "x": 1, "yref": axis, "y": v, "text": text,
            "showarrow": True, "arrowhead": 0, "arrowwidth": 1,
            "arrowcolor": t["axis"] if run else t["text2"],
            "axref": "pixel", "ax": LEADER_PX, "ayref": axis, "ay": ly,
            "xanchor": "left", "yanchor": "middle", "align": "left",
            "font": {"color": t["text2"], "size": t["annot_size"] if run else t["annot_size_small"]},
            "name": "end-label" if run else "margin-label"})
    g = gutter_for(text for _, (_, text, _) in placed)
    if g:
        fig["meta"]["gutter_px"] = max(int(fig["meta"].get("gutter_px") or 0), g)
        m = fig["layout"].setdefault("margin", {})
        m["r"] = max(int(m.get("r") or 0), g)
    if dropped:
        fig["meta"].setdefault("unlabelled", []).extend(dropped)
    return dropped


def queue_label(fig: dict, y: float, text: str, axis: str = "y") -> None:
    """Ask for a right-margin label at y; flush_labels() places all queued
    labels of a figure together (and with the run end labels) so they avoid
    each other."""
    fig["meta"].setdefault("labels_pending", []).append([float(y), str(text), axis])


def flush_labels(fig: dict, ends: Sequence[tuple[str, float, float, str]] = ()) -> dict:
    """Place the queued reference labels and the run end labels (text, x,
    y, yaxis) of a figure, one pass per axis (base.finalize and combine()
    call this; a view that sends a bare figure calls it last)."""
    pending = fig["meta"].pop("labels_pending", None) or []
    fig["meta"].pop("defer_labels", None)
    ends = list(ends) + [tuple(e) for e in fig["meta"].pop("ends_pending", None) or []]
    by_axis: dict[str, tuple[list, list]] = {}
    for y, text, ax in pending:
        by_axis.setdefault(ax, ([], []))[0].append((y, text))
    for text, x, y, ax in ends:
        by_axis.setdefault(ax, ([], []))[1].append((text, x, y))
    for ax, (refs, runs) in by_axis.items():
        place_gutter(fig, ax, refs, runs)
    return fig


# ---- splits: dash by value, facets above 3 --------------------------------------------
def natural_key(v: Any) -> tuple:
    """'3p' < '4p' < '10p'; numbers before words."""
    parts = re.split(r"(\d+(?:\.\d+)?)", str(v))
    return tuple((0, float(p), "") if re.fullmatch(r"\d+(?:\.\d+)?", p) else (1, 0.0, p)
                 for p in parts if p != "")


def needs_facets(values: Iterable[Any]) -> bool:
    """More split values than dash styles."""
    return len({str(v) for v in values if v not in (None, "")}) > MAX_DASH_VALUES


def dash_map(values: Iterable[Any]) -> dict[str, str]:
    """{value: dash} for at most MAX_DASH_VALUES split values sharing a panel,
    keyed by the VALUE in natural order (never by a series' position in a
    run), so every run of the panel draws a value the same way. Raises past
    MAX_DASH_VALUES: the caller facets instead."""
    vs = sorted({str(v) for v in values if v not in (None, "")}, key=natural_key)
    if len(vs) > MAX_DASH_VALUES:
        raise ValueError(f"{len(vs)} split values share a panel; facet above "
                         f"{MAX_DASH_VALUES} (needs_facets)")
    return {v: DASH_STYLES[i] for i, v in enumerate(vs)}


DASH_MARK = {"solid": "line", "dash": "dashed", "dot": "dotted"}


def key_dashes(fig: dict, dmap: Mapping[str, str], what: str = "",
               label: Any = None) -> None:
    """The encoding key for a dash map (only when it holds 2+ values);
    label(value) names a value (default '<what> <value>')."""
    if len(dmap) < 2:
        return
    for v, d in dmap.items():
        add_key(fig, DASH_MARK.get(d, "dashed"),
                label(v) if label is not None else f"{what} {v}".strip())


# ---- titles -----------------------------------------------------------------------
def middle_ellipsis(s: str, n: int) -> str:
    """s cut to n chars in the middle, keeping its distinctive tail."""
    if len(s) <= n:
        return s
    n = max(n, 5)
    head = (n - 1) // 2
    tail = n - 1 - head
    return s[:head].rstrip() + "…" + s[len(s) - tail:].lstrip()


def _break(s: str, fit: int) -> tuple[str, str]:
    """s split into a first line of at most fit chars and the rest, at the
    last ' · ' (else space) that fits."""
    for sep in (" · ", " "):
        cut = s.rfind(sep, 0, fit + 1)
        if cut > 0:
            return s[:cut], s[cut + len(sep):]
    return s[:fit], s[fit:]


def wrap_title(title: str, fit: int) -> tuple[str, int, str | None]:
    """(text with '<br>', number of lines, full title when shortened):
    one line if it fits, else 2 lines, else middle-ellipsised to 2 lines.
    Never tail-truncated."""
    fit = max(8, int(fit))
    if len(title) <= fit:
        return title, 1, None
    # a break where both lines fit: at ' · ' when one works, else at a space
    for sep in (" · ", " "):
        cuts = [i for i in range(len(title)) if title.startswith(sep, i) and 0 < i <= fit
                and len(title) - i - len(sep) <= fit]
        if cuts:
            i = cuts[-1]
            return f"{title[:i]}<br>{title[i + len(sep):]}", 2, None
    # a ' · ' break where one side fits: shorten only the other side, in the
    # middle (one ellipsis, both parts still recognisable)
    seps = [i for i in range(len(title)) if title.startswith(" · ", i) and i > 0]
    for i in reversed(seps):                       # the longest head whose tail fits
        if len(title) - i - 3 <= fit:
            return f"{middle_ellipsis(title[:i], fit)}<br>{title[i + 3:]}", 2, title
    for i in seps:                                 # the longest tail whose head fits
        if i <= fit:
            return f"{title[:i]}<br>{middle_ellipsis(title[i + 3:], fit)}", 2, title
    short = middle_ellipsis(title, 2 * fit - 2)
    first, rest = _break(short, fit)
    rest = middle_ellipsis(rest, fit)
    return f"{first}<br>{rest}", 2, title


# ---- shared x ---------------------------------------------------------------------
def pad_range(xs: Iterable[Any], pad: float = 0.03) -> list[float] | None:
    """[lo, hi] over xs widened by pad of the span (1.0 when flat): the x
    range every stacked chart of a page gets."""
    a = finite(xs)
    if not a.size:
        return None
    lo, hi = float(a.min()), float(a.max())
    p = pad * (hi - lo) if hi > lo else 1.0
    return [lo - p, hi + p]


# ---- log y ticks ------------------------------------------------------------------
LOG_MANTISSAS = ((1,), (1, 2, 5), (1, 1.5, 2, 3, 5, 7), (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8))
LOG_TICKS_MIN, LOG_TICKS_MAX = 3, 6


def log_ticks(values: Iterable[Any]) -> list[float] | None:
    """Labelled ticks for a log y axis over these values: the
    densest 'nice' set (decades, 1-2-5, 1-1.5-2-3-5-7, ...) that labels
    at most LOG_TICKS_MAX values in range, finer only until at least
    LOG_TICKS_MIN are. Plotly's own D1 / D2 ticks label a single value
    over a range inside one decade (a ratio p95 of 1.3 .. 3.5). None
    without positive values."""
    a = finite(values)
    a = a[a > 0]
    if not a.size:
        return None
    lo, hi = float(a.min()), float(a.max())
    best: list[float] = []
    for ms in LOG_MANTISSAS:
        ticks = [float(f"{m * 10.0 ** e:.6g}")
                 for e in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1)
                 for m in ms if lo <= m * 10.0 ** e <= hi]
        if len(ticks) > LOG_TICKS_MAX and best:
            break
        best = ticks
        if len(ticks) >= LOG_TICKS_MIN:
            break
    return best or [float(f"{lo:.2g}")]


# ---- encoding key -----------------------------------------------------------------
def add_key(fig: dict, mark: str, label: str) -> None:
    """Record what a mark means (once per label) for the card's key."""
    if mark not in MARKS:
        raise ValueError(f"mark must be one of {MARKS}, got {mark!r}")
    enc = fig["meta"].setdefault("encoding", [])
    if not any(e["label"] == label for e in enc):
        enc.append({"mark": mark, "label": label})


def merge_keys(figs: Sequence[Mapping[str, Any]]) -> list[dict]:
    out: list[dict] = []
    for f in figs:
        for e in f["meta"].get("encoding") or []:
            if not any(o["label"] == e["label"] for o in out):
                out.append(dict(e))
    return out


def grid_shape(n: int, cols: int | None = None) -> tuple[int, int]:
    """(rows, cols): a single column up to 4 panels, else 2 (<= 6) or 3 columns."""
    if cols is None:
        cols = 1 if n <= 4 else (2 if n <= 6 else 3)
    cols = max(1, min(int(cols), n))
    return int(math.ceil(n / cols)), cols


__all__ = ["SINGLE", "PANEL", "CHROME_H", "LABEL_GAP_PX", "MARKS", "size_single", "size_grid",
           "size_rows", "height_for", "min_plot_px", "tight_range", "axis_values",
           "constant_ranges", "place_labels", "add_key",
           "merge_keys", "grid_shape", "finite", "queue_label", "flush_labels", "place_gutter",
           "gutter_for", "label_px", "dash_map", "needs_facets", "natural_key", "key_dashes",
           "wrap_title", "middle_ellipsis", "pad_range", "DASH_STYLES", "MAX_DASH_VALUES",
           "DASH_MARK", "log_ticks"]

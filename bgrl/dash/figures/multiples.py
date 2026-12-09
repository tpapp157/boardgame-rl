"""Shared-x small multiples: several single-axis figures in one, each panel
keeping its own y axis and scale (the answer to "two measures of different
scale": never a second y axis on one panel).

combine(figs) lays the panels out top to bottom in one column (<= 4 panels)
or as a GRID (rows x cols, layout.grid_shape) for more. Panel i lives on
x<i+1> / y<i+1>; every x axis matches the first, so zoom and pan are shared,
and only the bottom panel of each column shows x tick labels. Y axes are
shared across the grid when every panel has the same scale id (shared_y
'auto' or 'all'), per row ('row') or per y_groups label, but only if the
RANGE GUARD passes (_share_ok): a scale id names a unit, not a range, so a
group whose panels differ in magnitude (one panel's data would fill less
than SHARE_MIN_FRAC of the shared span) keeps one y per panel and the grid
gets the note "y scales differ per panel". Panels with an explicit y range
always share. Each panel's title is a small annotation above it (no rotated
y title repeating it), or HTML drawn by the page with an info icon
(html_titles, the Health areas). There is NO Plotly legend: the marks'
meaning is meta.encoding (merged from the panels) and runs are named by the
view's run bar. The height is a grid size hint (layout.size_grid).
"""

from __future__ import annotations

import contextvars
import copy
import math
from typing import Any, Sequence

from bgrl.dash import theme
from bgrl.dash.figures import base
from bgrl.dash.figures import layout as lay

ROW_GAP_PX = 34              # gap between rows at the minimum height (panel title strip)
COL_GAP = 0.05               # horizontal gap between columns without labels
MIN_GRID_PX = 900            # narrowest plot width a grid is laid out for (labels, titles)
TITLE_CHAR_PX = 7.3          # average width of a 13 px (annot_size) title character
Y_TICKS_PX = 48              # the next column's y tick labels, right of a gutter
MIN_PANEL_PX = 220           # a narrower panel: fewer columns (auto cols only)
# Set by panels.build for ?narrow=1 (the page is under 1000 px wide; lib.js):
# an auto-column grid becomes ONE column. Explicit cols stay.
NARROW: contextvars.ContextVar[bool] = contextvars.ContextVar("dash_narrow", default=False)
TITLE_LINE_PX = 16           # one more title line


def panel_plot_px(panel_h: float) -> float:
    """The plot-area height of a panel at its minimum height (labels are
    placed for it, so they never collide when the panel is taller)."""
    return float(panel_h) - ROW_GAP_PX - 8


SHARE_MIN_FRAC = 0.25        # range guard: a panel's data must fill >= this share of the
                             # group's span, else the group keeps separate y axes
Y_SPLIT_NOTE = "y scales differ per panel"


def _y_values(f: dict) -> list[float]:
    """A panel's y values as label placement sees them: its marks plus its
    queued reference labels and pending run end labels."""
    vals = list(lay.axis_values(f, "y", roles=("series", "dots", "median", "band", "raw",
                                                "prefix")))
    vals += [p[0] for p in f["meta"].get("labels_pending") or [] if p[2] == "y"]
    vals += [e[2] for e in f["meta"].get("ends_pending") or []]
    return [float(v) for v in vals if v is not None and math.isfinite(float(v))]


def _share_ok(members: Sequence[dict]) -> bool:
    """The range guard: may these panels share one y?
    Panels with an explicit y range (e.g. a fixed 0..1 probability) share as
    declared. Otherwise every panel whose data has a spread must fill at
    least SHARE_MIN_FRAC of the group's union span, or its line would be
    flattened by a panel of the same unit but another magnitude. A flat
    (constant) panel is not tested itself but counts toward the union. Log
    axes compare spans in log10 space (positive values only)."""
    if any((f["layout"].get("yaxis") or {}).get("range") for f in members):
        return True
    log = any((f["layout"].get("yaxis") or {}).get("type") == "log" for f in members)
    spans = []
    for f in members:
        vs = _y_values(f)
        if log:
            vs = [math.log10(v) for v in vs if v > 0]
        if vs:
            spans.append((min(vs), max(vs)))
    if len(spans) < 2:
        return True
    union = max(h for _l, h in spans) - min(lo for lo, _h in spans)
    if union <= 0:
        return True
    return all(h - lo <= 0 or (h - lo) / union >= SHARE_MIN_FRAC for lo, h in spans)


def _n(i: int) -> str:
    return "" if i == 0 else str(i + 1)


def _ref(prefix: str, i: int) -> str:
    return prefix + _n(i)


def combine(figs: Sequence[dict | None], *, titles: Sequence[str] | None = None,
            uirevision: str = "", panel_height: int | None = None, cols: int | None = None,
            shared_y: str = "auto", y_groups: Sequence[str] | None = None,
            mode: str = "light", html_titles: bool = False) -> dict:
    """One figure with len(figs) panels (reading order: left to right, top
    to bottom). panel_height is the minimum panel height (px). A None entry
    is an EMPTY SLOT of the grid (e.g. an anchor x N cell with no series).
    y_groups (one label per slot) shares y within each group (e.g. one y
    per design) and overrides shared_y. html_titles: the panel titles go to
    meta.panel_titles [{x, y, text, full}] for the page to draw as HTML
    (lib.js), their annotations stay in the layout but hidden."""
    present = [(i, f) for i, f in enumerate(figs) if f is not None]
    if not present:
        raise base.ConfigError("combine needs at least one panel")
    pf = [f for _, f in present]
    i0 = present[0][0]
    xs = {f["meta"].get("x", "step") for f in pf}
    if len(xs) != 1:
        raise base.ConfigError(f"panels must share one x quantity, got {sorted(xs)}")
    if shared_y not in ("auto", "none", "row", "all"):
        raise base.ConfigError(f"shared_y must be auto, none, row or all, got {shared_y!r}")
    t = theme.tokens(mode)
    ph = panel_height or lay.PANEL["panel_min_h"]
    # y sharing groups: y_groups, else one group when shared_y is 'all' or
    # 'auto' with one scale id ('row' groups are formed below, once the
    # columns are known). A scale id is a UNIT, not a range: the range guard
    # splits a group whose panels' data would be flattened (_share_ok).
    sids0 = [f["meta"]["scale"].get("y") for f in pf]
    one_y = shared_y == "all" or (shared_y == "auto" and len(pf) > 1 and None not in sids0
                                   and len(set(sids0)) == 1)
    gkey: dict[int, Any] = {i: (y_groups[i] if y_groups is not None else ("all" if one_y else i))
                            for i, _f in present}
    split_groups = False
    for g in set(gkey.values()):
        idx = [i for i, _f in present if gkey[i] == g]
        if len(idx) > 1 and not _share_ok([figs[i] for i in idx]):
            for i in idx:
                gkey[i] = ("own", i)
            split_groups = True
    if split_groups and one_y and shared_y == "auto":
        shared_y = "none"
    # panels that share one y axis place their labels on the group's range,
    # not their own (else two labels collide on the shared scale)
    for g in set(gkey.values()):
        members = [f for i, f in present if gkey[i] == g]
        if len(members) < 2 or any(f["layout"]["yaxis"].get("range") for f in members):
            continue
        vals = [v for f in members for v in _y_values(f)]
        if vals and all(f["layout"]["yaxis"].get("type") != "log" for f in members):
            lo, hi = float(min(vals)), float(max(vals))
            pad = 0.05 * (hi - lo if hi > lo else abs(hi) or 1.0)
            for f in members:
                f["meta"]["label_range"] = [lo - pad, hi + pad]
    for f in pf:                       # each panel's labels, at the panel's own height
        f["meta"].setdefault("plot_px", panel_plot_px(ph))
        lay.flush_labels(f)
    n = len(figs)
    auto_cols = cols is None
    if auto_cols and NARROW.get():
        cols = 1                       # a narrow page: one column
    rows, cols = lay.grid_shape(n, cols)
    x_q = xs.pop()
    out = base.figure(x=x_q, uirevision=uirevision, mode=mode,
                      x_title=(pf[0]["layout"].get("xaxis") or {}).get("title", {}).get("text"))
    x_title = out["layout"]["xaxis"]["title"]["text"]
    # the column gap holds the widest panel gutter (end + reference labels,
    # layout.gutter_for) plus the next column's y ticks; when that leaves
    # panels too narrow, fewer columns
    gutter = max([int(f["meta"].get("gutter_px") or 0) for f in pf] + [0])
    gap_px = gutter + Y_TICKS_PX if gutter else COL_GAP * MIN_GRID_PX
    while auto_cols and cols > 1 and \
            (1.0 - gap_px / MIN_GRID_PX * (cols - 1)) / cols * MIN_GRID_PX < MIN_PANEL_PX:
        cols -= 1
        rows = -(-n // cols)
    cgap = gap_px / MIN_GRID_PX if cols > 1 else 0.0
    w = (1.0 - cgap * (cols - 1)) / cols
    # titles: never cut at the tail; 2 lines, then a middle ellipsis
    fit = int(w * MIN_GRID_PX / TITLE_CHAR_PX) if cols > 1 else 10 ** 6
    wrapped: dict[int, tuple[str, int, str | None]] = {}
    for i, f in present:
        given = (titles[i] if titles is not None and i < len(titles) else
                 (f["layout"].get("title") or {}).get("text", ""))
        y_title = ((f["layout"].get("yaxis") or {}).get("title") or {}).get("text", "")
        wrapped[i] = lay.wrap_title(given or y_title, fit) if (given or y_title) else ("", 1, None)
    lines = max((v[1] for v in wrapped.values()), default=1)
    # ~ROW_GAP_PX between rows (room for the next panel's title) at the minimum
    # height; the fraction stays fixed as the page makes the chart taller
    extra = TITLE_LINE_PX * (lines - 1)
    est_h = rows * (ph + extra) + lay.CHROME_H
    vgap = min(0.25, (ROW_GAP_PX + extra) / est_h) if rows > 1 else 0.0
    h = (1.0 - vgap * (rows - 1)) / rows
    sids = [f["meta"]["scale"].get("y") for f in pf]
    y_titles = {((f["layout"].get("yaxis") or {}).get("title") or {}).get("text", "") for f in pf}
    same_y_title = len(y_titles) == 1
    if shared_y == "auto":
        shared_y = "all" if len(pf) > 1 and None not in sids and len(set(sids)) == 1 else "none"
    present_at = {i for i, _ in present}
    group_head: dict[Any, int] = {}
    for i, _f in present:
        group_head.setdefault(gkey[i], i)
    row_head: dict[int, int] = {}
    if shared_y == "row":
        for r in {i // cols for i, _f in present}:
            idx = [i for i, _f in present if i // cols == r]
            if len(idx) > 1 and not _share_ok([figs[i] for i in idx]):
                split_groups = True              # this row's panels keep their own y
                continue
            row_head[r] = idx[0]
    # x unified per panel with a spike; the page draws the same x
    # on the grid's other panels (lib.js)
    out["layout"]["hovermode"] = "x unified"
    if cols == 1:
        out["layout"]["hoversubplots"] = "axis"
    scales: dict[str, Any] = {}
    margin = {"l": 52, "r": 16, "t": 28 + extra, "b": 48}
    if i0:                                   # slot 0 is empty: hide the base axes
        out["layout"]["xaxis"] = {"visible": False}
        out["layout"]["yaxis"] = {"visible": False}
    for i, f in present:
        r, c = divmod(i, cols)
        xa, ya = _ref("x", i), _ref("y", i)
        left = c * (w + cgap)
        top = 1.0 - r * (h + vgap)
        bottom_of_col = not any(j in present_at for j in range(i + cols, n, cols))
        # x axis: shared range, ticks only at the bottom of each column
        xl: dict[str, Any] = {"domain": [round(left, 6), round(left + w, 6)], "anchor": ya,
                              "showticklabels": bottom_of_col, "title": {"text": ""}}
        if i != i0:
            xl["matches"] = _ref("x", i0)
        if bottom_of_col and cols == 1:
            xl["title"] = {"text": x_title}
        for k in ("range", "autorange", "type"):
            if k in (f["layout"].get("xaxis") or {}):
                xl[k] = f["layout"]["xaxis"][k]
        # the unified hover box names the panel's metric
        given = (titles[i] if titles is not None and i < len(titles) else
                 (f["layout"].get("title") or {}).get("text", ""))
        yl = copy.deepcopy(f["layout"].get("yaxis", {}))
        y_title = (yl.pop("title", None) or {}).get("text", "")
        title = given or y_title
        xl["unifiedhovertitle"] = {"text": base.unified_title(
            lay.middle_ellipsis(lay._plain(title), 48) if title else None, x_q)}
        out["layout"]["xaxis" + _n(i)] = xl
        # y axis: the panel's own, its title moved into the panel title
        yl.update({"domain": [round(top - h, 6), round(top, 6)], "anchor": xa})
        # the y title stays only as units: not when it became / repeats the
        # panel title, nor when every panel of a grid has the same one
        if y_title and given and y_title not in given and not (cols > 1 and same_y_title):
            yl["title"] = {"text": y_title}
        if y_groups is not None or shared_y == "all":
            if group_head[gkey[i]] != i:
                yl["matches"] = _ref("y", group_head[gkey[i]])
        elif shared_y == "row" and r in row_head and row_head[r] != i:
            yl["matches"] = _ref("y", row_head[r])
        if "range" not in yl:
            # explicit: plotly.js 4 leaves a matched y group at its empty
            # default range (-1..4) when the x axes carry a range
            yl.setdefault("autorange", True)
        out["layout"]["yaxis" + _n(i)] = yl
        if title:
            text, _nl, full = wrapped[i]
            ann = {"xref": f"{xa} domain", "x": 0, "xanchor": "left",
                   "yref": f"{ya} domain", "y": 1, "yanchor": "bottom", "yshift": 2,
                   "text": text, "showarrow": False, "align": "left",
                   "font": {"color": t["text"], "size": t["annot_size"]}, "name": "panel-title"}
            if full:                                    # shortened: the full title on hover
                ann["hovertext"] = full
            if html_titles:
                # the page draws the title as HTML (with its info icon); the
                # hidden annotation keeps the layout and the PNG download
                ann["visible"] = False
                out["meta"].setdefault("panel_titles", []).append(
                    {"i": i, "x": xa, "y": ya, "text": text, "full": full})
            out["layout"]["annotations"].append(ann)
        if f["meta"]["scale"].get("y"):
            scales[ya] = f["meta"]["scale"]["y"]
        for tr in f["data"]:
            t2 = copy.deepcopy(tr)
            if t2.get("yaxis", "y") != "y":
                raise base.ConfigError("combine takes single-axis panels")
            t2["yaxis"], t2["xaxis"] = ya, xa
            t2["showlegend"] = False
            out["data"].append(t2)
        for key in ("shapes", "annotations"):
            for s in f["layout"].get(key) or []:
                s2 = copy.deepcopy(s)
                for ax_key, own, letter in (("yref", ya, "y"), ("xref", xa, "x")):
                    ref = s2.get(ax_key)
                    if ref == letter:
                        s2[ax_key] = own
                    elif ref == "paper":                  # span this panel only
                        s2[ax_key] = f"{own} domain"
                    elif ref == f"{letter} domain":
                        s2[ax_key] = f"{own} domain"
                if s2.get("ayref") == "y":
                    s2["ayref"] = ya
                if s2.get("axref") == "x":
                    s2["axref"] = xa
                out["layout"][key].append(s2)
        fm = f["layout"].get("margin") or {}
        margin["r"] = max(margin["r"], int(fm.get("r") or 0))
    if cols > 1:                                   # one x title under the grid
        out["layout"]["annotations"].append({
            "xref": "paper", "x": 0.5, "xanchor": "center", "yref": "paper", "y": 0,
            "yanchor": "top", "yshift": -30, "text": x_title, "showarrow": False,
            "font": {"color": t["text2"], "size": t["font_size"]}, "name": "x-title"})
    out["layout"]["margin"] = margin
    out["layout"]["showlegend"] = False
    out["meta"]["scale"] = scales
    out["meta"]["grid"] = {"rows": rows, "cols": cols,
                           "shared_y": "groups" if y_groups is not None else shared_y,
                           "slots": [f is not None for f in figs]}
    out["meta"]["encoding"] = lay.merge_keys(pf)
    notes = [nt for f in pf for nt in f["meta"].get("notes") or []]
    if split_groups:
        out["meta"]["grid"]["y_split"] = True
        if len({s for s in sids0 if s}) < len(pf) or y_groups is not None:
            notes.append(Y_SPLIT_NOTE)       # same unit, different ranges
    if notes:
        out["meta"]["notes"] = notes
    unl = [u for f in pf for u in f["meta"].get("unlabelled") or []]
    if unl:
        out["meta"]["unlabelled"] = list(dict.fromkeys(unl))
    if gutter:
        out["meta"]["gutter_px"] = gutter
    lay.size_grid(out, rows, cols,
                  panel_min_h=(ph + extra) if (panel_height or extra) else None)
    return out


__all__ = ["combine", "panel_plot_px", "ROW_GAP_PX", "COL_GAP", "MIN_GRID_PX", "MIN_PANEL_PX",
           "SHARE_MIN_FRAC", "Y_SPLIT_NOTE"]

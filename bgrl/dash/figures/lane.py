"""The event lane: one row per run, one glyph per lifecycle event, and the
vertical guides other charts draw for the few events that matter there.

Input events are resolved by the collector: {run, kind, x[, lines][, diff]}
with x on the figure's x quantity (step by default). A config_change's
hover is runtime.configchange.format_diff of its diff. Glyphs are shapes
in text ink (events are not series); a stage_fail is also red and says so
in words. Guides: config_change and fork of HIGHLIGHTED runs only, so a
chart is not striped by every resume.

attach() / add_lane() put the lane as a thin TOP
ROW on every grid that shares the x axis (Health, Curves, Strength,
Compare's Health charts): glyphs in the run's colour, alarm episode spans
as thin bars, guides for config_change / fork / rollback through every
panel, unplaced events (no step, no cycle) counted above the lane.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from bgrl.dash import theme
from bgrl.dash.figures import base, layout

# kind -> (Plotly marker symbol, word for the legend)
GLYPHS: dict[str, tuple[str, str]] = {
    "fresh": ("star", "fresh start"),
    "resume": ("triangle-right", "resume"),
    "paused": ("hourglass", "paused"),
    "config_change": ("diamond", "config change"),
    "segment_start": ("line-ns", "new config segment"),
    "fork": ("triangle-up", "fork"),
    "rollback": ("x", "rollback"),
    "code_change": ("square", "code change"),
    "stage_fail": ("circle", "stage failed"),
}
GUIDE_KINDS = ("config_change", "fork")


def _hover_lines(ev: Mapping[str, Any]) -> list[str]:
    lines = [str(x) for x in ev.get("lines") or []]
    if not lines and ev.get("diff"):
        from bgrl.runtime.configchange import format_diff
        lines = [ln.strip() for ln in format_diff(ev["diff"])]
    return lines


def event_lane(events: Sequence[Mapping[str, Any]], runs: Sequence[str], *,
               x: str = "step", uirevision: str = "", mode: str = "light") -> dict:
    """The lane figure: y = run (categorical, in `runs` order), one trace
    per event kind (legend = kinds), hover = kind, run, x and detail."""
    t = theme.tokens(mode)
    fig = base.figure(x=x, y_title="", uirevision=uirevision, mode=mode)
    layout.size_rows(fig, len(runs))
    fig["layout"]["yaxis"].update({"type": "category", "categoryorder": "array",
                                   "categoryarray": list(reversed(list(runs))),
                                   "showgrid": False})
    fig["layout"]["showlegend"] = True
    known = set(runs)
    for kind, (symbol, word) in GLYPHS.items():
        evs = [e for e in events if e.get("kind") == kind and e.get("run") in known
               and e.get("x") is not None]
        if not evs:
            continue
        colour = t["bad"] if kind == "stage_fail" else t["text2"]
        texts = []
        for e in evs:
            body = "<br>".join(_hover_lines(e)[:12])
            texts.append(f"<b>{word}</b> ({e['run']})" + (f"<br>{body}" if body else ""))
        tr = {"type": "scatter", "mode": "markers", "name": word,
              "x": [e["x"] for e in evs], "y": [e["run"] for e in evs],
              "marker": {"symbol": symbol, "size": 10, "color": colour,
                         "line": {"color": colour, "width": 1.5}},
              "text": texts, "hovertemplate": "%{text}<br>x: %{x}<extra></extra>"}
        base.add(fig, tr, run=None, role="event")
    return fig


def guides(events: Sequence[Mapping[str, Any]],
           styles: Mapping[str, base.RunStyle]) -> list[dict]:
    """Vertical hairlines (shapes, full height) at config changes and forks
    of highlighted runs, in the run's colour at half opacity."""
    out = []
    for e in events:
        st = styles.get(e.get("run"))
        if e.get("kind") not in GUIDE_KINDS or st is None or not st.highlighted \
                or e.get("x") is None:
            continue
        out.append({"type": "line", "xref": "x", "x0": e["x"], "x1": e["x"], "yref": "paper",
                    "y0": 0, "y1": 1, "layer": "below",
                    "line": {"color": theme.rgba(st.colour, 0.5), "width": 1}})
    return out


# ---------------------------------------------------------------------------
# The lane as a thin top row of every grid that shares the x axis (Health
# areas, Curves, the Strength grids, Compare's Health charts), with faint
# guides through every panel.
LANE_KINDS = ("config_change", "fork", "rollback", "resume", "stage_fail", "code_change")
GRID_GUIDE_KINDS = ("config_change", "fork", "rollback")
LANE_ROW_PX = 14             # one run's row of the lane
LANE_PAD_PX = 6              # above + below the rows
LANE_GAP_PX = 10             # lane -> first panel row (no panel titles)
LANE_TITLE_GAP_PX = 30       # ... when the top panels carry a title above them
TITLE_LINE_PX = 16           # one more title line
SPAN_WIDTH_PX = 3            # an episode span: a thin bar in the run's row
GUIDE_OPACITY = 0.45


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def lane_events(views: Mapping[str, Any], runs: Sequence[str], x: str, *,
                place: Any = None) -> tuple[list[dict], list[dict]]:
    """(placed, unplaced) lane events of the runs, from each view's events
    table (tables.py: name, cycle, step, ts, detail), so answers memoised
    on the run version stay right.

    x = step: the event's step; an event with no step (a stage_fail "c- ·
    step -") goes to its cycle's step when the cycle is known. x = cycle:
    the event's cycle. Other x quantities: place(run, cycle, step) -> x or
    None. An event that cannot be placed is UNPLACED (listed under the lane)."""
    from bgrl.dash.series import cycle_x
    placed: list[dict] = []
    unplaced: list[dict] = []
    for run in runs:
        v = views[run]
        ev = (getattr(v, "tables", None) or {}).get("events") or {}
        names = ev.get("name") or []
        cx = cycle_x(v, "step") if x in ("step", "cycle") else {}

        def col(c: str, i: int) -> Any:
            vals = ev.get(c) or []
            return vals[i] if i < len(vals) else None
        for i, kind in enumerate(names):
            if kind not in LANE_KINDS:
                continue
            cyc, step = col("cycle", i), col("step", i)
            detail = col("detail", i) or ""
            by_cycle = False
            if not _num(step) and _num(cyc) and cyc in cx:
                step, by_cycle = cx[cyc], True
            if x == "step":
                xv = step if _num(step) else None
            elif x == "cycle":
                xv = cyc if _num(cyc) else None
            else:
                xv = place(run, cyc, step) if place is not None else None
            e = {"run": run, "kind": kind, "cycle": cyc, "step": step, "detail": detail,
                 "by_cycle": by_cycle, "x": xv if _num(xv) else None}
            (placed if e["x"] is not None else unplaced).append(e)
    return placed, unplaced


def _where(e: Mapping[str, Any]) -> str:
    from bgrl.dash import fmt
    c = f"c{e['cycle']}" if _num(e.get("cycle")) else "c-"
    s = fmt.step(e["step"]) if _num(e.get("step")) else "-"
    return f"{c} · step {s}" + (" (the cycle's step)" if e.get("by_cycle") else "")


def _event_text(e: Mapping[str, Any]) -> str:
    word = GLYPHS.get(e["kind"], ("", e["kind"]))[1]
    keys = "changed: " if e["kind"] == "config_change" and e.get("detail") else ""
    body = f"<br>{keys}{e['detail']}" if e.get("detail") else ""
    return f"<b>{word}</b> · {e['run']} · {_where(e)}{body}"


def _axis_num(name: str) -> int:
    d = name.lstrip("xyaxis")
    return int(d) if d else 1


def _panels(fig: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The figure's (x axis, y axis) panel pairs, as layout keys."""
    lay_ = fig["layout"]
    out = []
    for k in sorted((k for k in lay_ if k.startswith("xaxis")), key=_axis_num):
        xa = lay_[k] or {}
        if xa.get("visible") is False:
            continue
        ya = "yaxis" + (xa.get("anchor") or "y")[1:]
        out.append((k, ya))
    return out


def _ref(key: str) -> str:
    """'xaxis3' -> 'x3'."""
    return key[0] + key[5:]


def _mid_y(fig: Mapping[str, Any], ya_key: str) -> float | None:
    """A y inside the panel's data (the median of its drawn values; on a
    log axis, of the positive ones), where a guide's hover target sits."""
    import numpy as np
    ref = _ref(ya_key)
    yl = fig["layout"].get(ya_key) or {}
    log = yl.get("type") == "log"
    rng = yl.get("range")
    if rng and len(rng) == 2 and all(_num(r) for r in rng):
        mid = (rng[0] + rng[1]) / 2.0
        return float(10 ** mid) if log else float(mid)
    vals = []
    for tr in fig["data"]:
        if tr.get("yaxis", "y") != ref or (tr.get("meta") or {}).get("role") in ("event", "guide"):
            continue
        vals += [float(v) for v in tr.get("y") or [] if _num(v) and (not log or v > 0)]
    if not vals:
        return None
    return float(np.median(vals))


def add_lane(fig: dict, placed: Sequence[Mapping[str, Any]],
             unplaced: Sequence[Mapping[str, Any]], runs: Sequence[str],
             styles: Mapping[str, base.RunStyle], *, spans: Sequence[Mapping[str, Any]] = (),
             mode: str = "light") -> dict:
    """Add the event lane as a thin TOP ROW of a (grid or single) figure:
    one lane strip per column of panels, its x axis matching the panels'.

      * glyphs: LANE_KINDS per run (y = the run's row, run colour; a
        stage_fail has a red outline and says so in words);
      * episode spans [{run, x0, x1, alarm, tier}]: a thin bar in the run's
        row;
      * guides: config_change / fork / rollback of highlighted runs, a faint
        vertical line in the run's colour through every panel and the lane;
        hovering near one (any panel) shows the event and the changed keys;
      * unplaced events: "unplaced (n)" above the lane's right end, the list
        on hover.

    The lane keeps a fixed height in px: meta.size.lane_h is added to the
    chart height and meta.lane tells the page how to keep the lane at its
    px when the chart grows (lib.js). Figures with nothing for the lane
    are returned unchanged. Returns fig."""
    if fig["meta"].get("empty"):
        return fig
    runs = [r for r in runs if r in styles]
    placed = [e for e in placed if e.get("run") in runs and e.get("x") is not None]
    unplaced = [e for e in unplaced if e.get("run") in runs]
    spans = [s for s in spans if s.get("run") in runs and s["x1"] > s["x0"]]
    if not (placed or unplaced or spans):
        return fig
    panels = _panels(fig)
    if not panels:
        return fig
    t = theme.tokens(mode)
    lay_ = fig["layout"]
    grid = bool(fig["meta"].get("grid"))
    if not grid:
        # a single panel: what referred to the whole plot area now refers to
        # the panel (its title above it, tints, bands)
        for key in ("shapes", "annotations"):
            for s in lay_.get(key) or []:
                if s.get("yref") == "paper":
                    s["yref"] = "y domain"
        for ax in (lay_.setdefault("xaxis", {}), lay_.setdefault("yaxis", {})):
            ax.setdefault("domain", [0.0, 1.0])
    # gap: room for the top panels' titles (wrapped titles take more lines)
    tops = [a for a in lay_.get("annotations") or []
            if a.get("yanchor") == "bottom" and str(a.get("yref", "")).endswith("domain")
            and _num(a.get("y")) and a["y"] >= 1.0]
    lines = max((str(a.get("text", "")).count("<br>") + 1 for a in tops), default=0)
    gap = LANE_TITLE_GAP_PX + TITLE_LINE_PX * (lines - 1) if lines else LANE_GAP_PX
    lane_px = LANE_ROW_PX * max(1, len(runs)) + LANE_PAD_PX
    # the reference plot-area height: the chart at its minimum height
    size = fig["meta"].get("size") or {}
    m = lay_.get("margin") or {}
    mt, mb = int(m.get("t") or 80), int(m.get("b") or 80)
    from bgrl.dash.figures import layout as lay
    h0 = lay.height_for(size, 0) if size else 300
    plot0 = max(60.0, h0 - mt - mb)
    f0 = (lane_px + gap) / (plot0 + lane_px + gap)
    panel_y = []
    for _xk, yk in panels:
        yl = lay_.setdefault(yk, {})
        d = yl.get("domain") or [0.0, 1.0]
        yl["domain"] = [round(d[0] * (1 - f0), 6), round(d[1] * (1 - f0), 6)]
        panel_y.append(yk)
    lane_lo = round(1 - lane_px / (plot0 + lane_px + gap), 6)
    # one lane strip per column of panels
    x_ref = next((xk for xk, _ in panels if not (lay_[xk] or {}).get("matches")), panels[0][0])
    cols: dict[tuple, str] = {}
    for xk, _yk in panels:
        dom = tuple(round(v, 4) for v in (lay_[xk].get("domain") or [0.0, 1.0]))
        cols.setdefault(dom, xk)
    n_ax = max(_axis_num(k) for k in lay_ if k.startswith(("xaxis", "yaxis")))
    xq = fig["meta"].get("x", "step")
    order = list(reversed(runs))                    # first run on top
    lane_axes = []
    for j, (dom, xk) in enumerate(sorted(cols.items())):
        k = n_ax + 1 + j
        lx, ly = f"xaxis{k}", f"yaxis{k}"
        xl = {"domain": list(dom), "anchor": f"y{k}", "matches": _ref(x_ref),
              "showticklabels": False, "showgrid": False, "zeroline": False, "showline": False,
              "ticks": "", "title": {"text": ""},
              "unifiedhovertitle": {"text": "events · " + _unified(xq)}}
        for key in ("range", "type"):
            if key in (lay_[x_ref] or {}):
                xl[key] = lay_[x_ref][key]
        lay_[lx] = xl
        lay_[ly] = {"domain": [lane_lo, 1.0], "anchor": f"x{k}", "type": "linear",
                    "range": [-0.5, len(order) - 0.5], "autorange": False, "fixedrange": True,
                    "showticklabels": False, "showgrid": False, "zeroline": False,
                    "showline": False, "ticks": "", "title": {"text": ""}}
        # the lane's ground: a hairline per run row
        for i in range(len(order)):
            lay_["shapes"].append({"type": "line", "xref": f"x{k} domain", "x0": 0, "x1": 1,
                                   "yref": f"y{k}", "y0": i, "y1": i, "layer": "below",
                                   "line": {"color": t["grid"], "width": 1}, "name": "lane-row"})
        lane_axes.append((lx, ly))
        _glyphs(fig, placed, order, styles, f"x{k}", f"y{k}", t)
        _spans(fig, spans, order, styles, f"x{k}", f"y{k}")
    # guides through every panel (and the lane)
    guides_out = []
    for e in placed:
        st = styles.get(e["run"])
        if e["kind"] not in GRID_GUIDE_KINDS or st is None or not st.highlighted:
            continue
        guides_out.append({"run": e["run"], "kind": e["kind"], "x": e["x"],
                           "keys": e.get("detail") or ""})
        for xk, yk in panels + lane_axes:
            lay_["shapes"].append({"type": "line", "xref": _ref(xk), "x0": e["x"], "x1": e["x"],
                                   "yref": _ref(yk) + " domain", "y0": 0, "y1": 1,
                                   "layer": "below", "name": f"guide:{e['kind']}:{e['run']}",
                                   "line": {"color": theme.rgba(st.colour, GUIDE_OPACITY),
                                            "width": 1, "dash": "dot"}})
    if guides_out:
        _guide_hover(fig, [e for e in placed if any(
            g["x"] == e["x"] and g["run"] == e["run"] and g["kind"] == e["kind"]
            for g in guides_out)], panels)
    if unplaced:
        lx0, ly0 = lane_axes[-1]
        lay_["annotations"].append({
            "xref": _ref(lx0) + " domain", "x": 1, "xanchor": "right",
            "yref": _ref(ly0) + " domain", "y": 1, "yanchor": "bottom", "yshift": 1,
            "text": f"unplaced ({len(unplaced)})", "showarrow": False,
            "hovertext": "<br>".join(_event_text(e) for e in unplaced[:20]),
            "font": {"color": t["text2"], "size": t["annot_size_small"]}, "name": "lane-unplaced"})
    gap_px = gap
    size = fig["meta"].get("size")
    if size is not None:
        size["lane_h"] = int(lane_px + gap_px)
    fig["meta"]["lane"] = {
        "runs": list(runs), "px": int(lane_px), "gap": int(gap_px), "f0": round(f0, 6),
        "axes": [ly for _lx, ly in lane_axes], "lane_x": [lx for lx, _ly in lane_axes],
        "events": [{k: e.get(k) for k in ("run", "kind", "x", "cycle", "step", "detail")}
                   for e in placed],
        "unplaced": [{k: e.get(k) for k in ("run", "kind", "cycle", "step", "detail")}
                     for e in unplaced],
        "guides": guides_out, "spans": len(spans)}
    return fig


def _unified(xq: str) -> str:
    return {"step": "step %{x:,.0f}", "cycle": "cycle %{x}", "games": "games %{x:,.0f}",
            "wall": "wall %{x:.2f} h", "active": "active %{x:.2f} h"}.get(xq, "%{x}")


def _glyphs(fig: dict, placed: Sequence[Mapping[str, Any]], order: Sequence[str],
            styles: Mapping[str, base.RunStyle], xr: str, yr: str, t: Mapping[str, Any]) -> None:
    for kind in LANE_KINDS:
        evs = [e for e in placed if e["kind"] == kind]
        if not evs:
            continue
        symbol, word = GLYPHS[kind]
        cols = [styles[e["run"]].colour for e in evs]
        line = [t["bad"] if kind == "stage_fail" else c for c in cols]
        base.add(fig, {"type": "scatter", "mode": "markers", "name": f"lane: {word}",
                       "x": [e["x"] for e in evs], "y": [order.index(e["run"]) for e in evs],
                       "xaxis": xr, "yaxis": yr, "showlegend": False,
                       "marker": {"symbol": symbol, "size": 9, "color": cols,
                                  "line": {"color": line, "width": 1.5}},
                       "text": [_event_text(e) for e in evs],
                       "hovertemplate": "%{text}<extra></extra>"},
                 run=None, role="event", no_smooth=True)


def _spans(fig: dict, spans: Sequence[Mapping[str, Any]], order: Sequence[str],
           styles: Mapping[str, base.RunStyle], xr: str, yr: str) -> None:
    for run in order:
        mine = [s for s in spans if s["run"] == run]
        if not mine:
            continue
        xs: list[Any] = []
        ys: list[Any] = []
        texts: list[Any] = []
        i = order.index(run)
        for s in mine:
            txt = f"<b>alarm episode</b> · {run} · {s.get('alarm', '')}" + \
                (f" ({s['tier']})" if s.get("tier") else "")
            xs += [s["x0"], s["x1"], None]
            ys += [i - 0.28, i - 0.28, None]
            texts += [txt, txt, None]
        base.add(fig, {"type": "scatter", "mode": "lines", "name": f"lane: episodes {run}",
                       "x": xs, "y": ys, "xaxis": xr, "yaxis": yr, "showlegend": False,
                       "line": {"color": theme.rgba(styles[run].colour, 0.6),
                                "width": SPAN_WIDTH_PX},
                       "text": texts, "hovertemplate": "%{text}<extra></extra>"},
                 run=None, role="event", no_smooth=True)


def _guide_hover(fig: dict, evs: Sequence[Mapping[str, Any]],
                 panels: Sequence[tuple[str, str]]) -> None:
    """An invisible point per guide and panel, inside the panel's data, so
    the x-unified hover near a guide names the event and its changed keys."""
    for xk, yk in panels:
        y = _mid_y(fig, yk)
        if y is None:
            continue
        base.add(fig, {"type": "scatter", "mode": "markers", "name": "event",
                       "x": [e["x"] for e in evs], "y": [y] * len(evs),
                       "xaxis": _ref(xk), "yaxis": _ref(yk), "showlegend": False,
                       "marker": {"size": 6, "opacity": 0},
                       "text": [_event_text(e) for e in evs],
                       "hovertemplate": "%{text}<extra></extra>"},
                 run=None, role="guide", no_smooth=True)


def attach(fig: dict, ctx: Any, x: str, *, alarms: Sequence[str] = (),
           place: Any = None) -> dict:
    """The lane of a view's grid figure from a PanelCtx: events of ctx.runs
    (lane_events), the episode spans of `alarms` (series.episode_spans; x
    = step | cycle only) and ctx.styles. Returns fig."""
    if fig["meta"].get("empty"):
        return fig
    placed, unplaced = lane_events(ctx.views, ctx.runs, x, place=place)
    spans: list[dict] = []
    if alarms and x in ("step", "cycle"):
        from bgrl.dash.series import episode_spans
        for r in ctx.runs:
            spans += [{**s, "run": r} for s in episode_spans(ctx.views[r], alarms, x)]
    # meta.mode is the theme mode, but some views reuse the name (strength/elo)
    mode = fig["meta"].get("mode")
    return add_lane(fig, placed, unplaced, ctx.runs, ctx.styles, spans=spans,
                    mode=mode if mode in theme.MODES else "light")


__all__ = ["GLYPHS", "GUIDE_KINDS", "event_lane", "guides", "LANE_KINDS", "GRID_GUIDE_KINDS",
           "lane_events", "add_lane", "attach"]

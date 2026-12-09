"""Figure skeleton and the rules every dashboard figure obeys.

A figure is a plain dict {data, layout, meta} that the page passes to
Plotly.react unchanged (data, layout); `meta` is for the server and the
page's generic client transforms:
  meta.scale {axis: scale id}   one scale per y axis: add() raises
                                ScaleMismatch for a second one
  meta.x                        the x quantity ('step' by default)
Each trace carries trace.meta = {run, role, no_smooth}: the page may apply
an EMA only to traces with no_smooth False (series with a CI, refit dots,
rolling medians and bands are never smoothed).

Runs: at most HIGHLIGHT_MAX (4) highlighted runs get a colour; every
other run is a 1 px light-grey context line. A run's colour follows the run
(its persisted slot), never its rank in the current selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from bgrl.core.errors import ConfigError
from bgrl.dash import theme

HIGHLIGHT_MAX = 4            # one per run colour of the theme
DIRECT_LABEL_MAX = 6         # direct labels when <= 6 runs
GL_MAX = 4                   # WebGL contexts per view (browser limit)
X_TITLES = {"step": "training step", "cycle": "cycle", "time": "wall time",
            # Curves x-axes: cumulative games, wall / active wall hours,
            # a scheduled parameter's value
            "games": "games played", "wall": "wall time (h)",
            "active": "active wall time (h, idle gaps removed)",
            "sched": "scheduled value"}


class ScaleMismatch(ConfigError):
    """Two scale ids on one axis: draw two figures."""


@dataclass(frozen=True)
class RunStyle:
    run: str
    colour: str
    width: float
    highlighted: bool
    slot: int | None


def run_styles(runs: Sequence[str], highlight: Sequence[str] = (),
               slots: Mapping[str, int] | None = None, mode: str = "light"
               ) -> dict[str, RunStyle]:
    """Style per run. `highlight` is the SELECTION, in order (it may name
    runs this figure does not draw, e.g. Cycling's focus run alone): colours
    come from dash.colours.assign over the whole selection, so every figure
    of one selection agrees. `slots` are the remembered
    preferences (dash.json run_colours). Runs outside the selection, and
    selected runs past HIGHLIGHT_MAX, are grey context lines."""
    from bgrl.dash import colours
    t = theme.tokens(mode)
    n_slots = len(t["runs"])
    chosen, _new = colours.assign(list(highlight), slots, n_slots)
    out = {}
    for r in runs:
        if r in chosen:
            out[r] = RunStyle(r, t["runs"][chosen[r]], t["line_width"], True, chosen[r])
        else:
            out[r] = RunStyle(r, t["context"], t["context_width"], False, None)
    return out


def figure(*, title: str = "", x: str = "step", x_title: str | None = None,
           y_title: str = "", scale: str | None = None, uirevision: str = "",
           height: int | None = None, mode: str = "light") -> dict[str, Any]:
    """An empty figure with the theme template applied."""
    if x not in X_TITLES:
        raise ConfigError(f"figure x must be one of {sorted(X_TITLES)}, got {x!r}")
    layout: dict[str, Any] = {
        "template": theme.plotly_template(mode),
        "xaxis": {"title": {"text": x_title if x_title is not None else X_TITLES[x]}},
        "yaxis": {"title": {"text": y_title}},
        "uirevision": uirevision,
        "showlegend": False,
        "shapes": [], "annotations": [],
    }
    if title:
        layout["title"] = {"text": title}
    fig = {"data": [], "layout": layout,
           "meta": {"scale": {"y": scale} if scale else {}, "x": x, "mode": mode}}
    # no fixed height: a size hint the page turns into a height (layout.py);
    # `height` is kept as the minimum height of a single chart
    from bgrl.dash.figures import layout as lay
    lay.size_single(fig, min_h=height)
    return fig


def check_scale(fig: Mapping[str, Any], scale: str | None, axis: str = "y") -> None:
    have = fig["meta"]["scale"].get(axis)
    if scale is not None and have is not None and have != scale:
        raise ScaleMismatch(f"axis {axis} shows scale {have!r}; refusing to add {scale!r} "
                            f"(two scales never share an axis: make a second figure)",
                            context={"axis": axis, "have": have, "add": scale})


def add(fig: dict[str, Any], trace: dict[str, Any], *, scale: str | None = None,
        axis: str = "y", run: str | None = None, role: str = "series",
        no_smooth: bool = False) -> dict[str, Any]:
    """Append a trace after the scale check; tags trace.meta."""
    check_scale(fig, scale, axis)
    if scale is not None:
        fig["meta"]["scale"].setdefault(axis, scale)
    if axis != "y":
        trace["yaxis"] = axis
    trace["meta"] = {"run": run, "role": role, "no_smooth": bool(no_smooth)}
    fig["data"].append(trace)
    return trace


def as_list(a: Any) -> list:
    """JSON-ready list (numpy -> python; non-finite -> None)."""
    arr = np.asarray(a)
    if arr.dtype.kind in "fc":
        return [None if not np.isfinite(v) else float(v) for v in arr.tolist()]
    return arr.tolist()


LEGEND_INSIDE = {"orientation": "h", "x": 1, "xanchor": "right", "y": 1.02,
                 "yanchor": "bottom"}


def legend_rules(fig: dict[str, Any]) -> dict[str, Any]:
    """Runs never get a legend entry (the run bar and direct labels
    name them); entries that are not runs (phases, ...) may, inside the
    plot's top-right corner, never below the x axis."""
    for tr in fig["data"]:
        if (tr.get("meta") or {}).get("run") is not None:
            tr["showlegend"] = False
    shown = any(tr.get("showlegend") for tr in fig["data"])
    fig["layout"]["showlegend"] = shown
    if shown:
        t = theme.tokens(fig["meta"].get("mode", "light"))
        fig["layout"]["legend"] = {**LEGEND_INSIDE, "bgcolor": theme.rgba(t["surface"], 0.85)}
    return fig


LINE_TYPES = ("scatter", "scattergl")


def hover_rules(fig: dict[str, Any], header: str | None = None) -> dict[str, Any]:
    """A line / dot figure hovers 'x unified' with an x spike (the
    template's xaxis spikes); the unified box's header names the metric
    and the x ('ratio p95 · step 180k'). Other figures (bars, heatmaps) and
    a hovermode the view set itself are left alone."""
    lay_ = fig["layout"]
    if "hovermode" in lay_ or not fig["data"] or \
            any(tr.get("type", "scatter") not in LINE_TYPES for tr in fig["data"]):
        return fig
    lay_["hovermode"] = "x unified"
    xq = fig["meta"].get("x", "step")
    xa = lay_.setdefault("xaxis", {})
    xa.setdefault("unifiedhovertitle", {"text": unified_title(header, xq)})
    return fig


def unified_title(header: str | None, x: str) -> str:
    """The header template of an x-unified hover box: metric · x quantity."""
    xs = {"step": "step %{x:,.0f}", "cycle": "cycle %{x}", "games": "games %{x:,.0f}",
          "wall": "wall %{x:.2f} h", "active": "active %{x:.2f} h"}.get(x, "%{x}")
    return f"{header} · {xs}" if header else xs


def thin_marks(fig: dict[str, Any]) -> dict[str, Any]:
    """With more than 2 runs on a panel, checkpoint dots shrink and
    lose their ring and CI bars are 1 px, so the runs do not hide each other."""
    t = theme.tokens(fig["meta"].get("mode", "light"))
    runs = {(tr.get("meta") or {}).get("run") for tr in fig["data"]
            if (tr.get("meta") or {}).get("role") == "dots"}
    if len(runs - {None}) <= 2:
        return fig
    for tr in fig["data"]:
        if (tr.get("meta") or {}).get("role") != "dots":
            continue
        tr.setdefault("marker", {}).update(size=t["marker_size_thin"],
                                           line={"color": t["surface"], "width": 0})
        if "error_y" in tr:
            tr["error_y"].update(thickness=1, width=0)
    fig["meta"]["thin_marks"] = True
    return fig


def finalize(fig: dict[str, Any], styles: Mapping[str, RunStyle] | None = None,
             fmt_value: Any = None, *, header: str | None = None) -> dict:
    """Legend rules; tight ranges for constant series (their note goes to
    meta.notes); thin marks past 2 runs; x-unified hover; and ONE label pass
    per axis (layout.place_gutter): the queued reference labels plus a run
    end label (the run id only, text ink) for each highlighted run when 2 ..
    DIRECT_LABEL_MAX runs are drawn. A 1-run figure has no end labels (the
    run bar names it)."""
    from bgrl.dash.figures import layout as lay
    legend_rules(fig)
    notes = lay.constant_ranges(fig, fmt_value)
    if notes:
        fig["meta"].setdefault("notes", []).extend(notes)
    thin_marks(fig)
    hover_rules(fig, header)
    runs = list(dict.fromkeys(tr["meta"]["run"] for tr in fig["data"]
                              if tr.get("meta", {}).get("role") in ("series", "dots")
                              and tr["meta"]["run"] is not None))
    ends = []
    if styles is not None and 2 <= len(runs) <= DIRECT_LABEL_MAX:
        done: set[tuple[str, str]] = set()
        for tr in reversed(fig["data"]):
            m = tr.get("meta") or {}
            r = m.get("run")
            ax = tr.get("yaxis", "y")
            if m.get("role") not in ("series", "dots") or (r, ax) in done or r not in styles \
                    or not styles[r].highlighted:
                continue
            xs, ys = tr.get("x") or [], tr.get("y") or []
            last = next((i for i in range(len(ys) - 1, -1, -1) if ys[i] is not None), None)
            if last is None:
                continue
            done.add((r, ax))
            # the latest end of the run's series on this axis (a split draws several)
            ends.append([r, xs[last], ys[last], ax])
        # one label per run and axis, at its series that reaches furthest right
        best: dict[tuple[str, str], list] = {}
        for tr in fig["data"]:
            m = tr.get("meta") or {}
            key = (m.get("run"), tr.get("yaxis", "y"))
            if m.get("role") not in ("series", "dots") or key not in done:
                continue
            xs, ys = tr.get("x") or [], tr.get("y") or []
            last = next((i for i in range(len(ys) - 1, -1, -1) if ys[i] is not None), None)
            if last is None or not isinstance(xs[last], (int, float)):
                continue
            if key not in best or xs[last] > best[key][1]:
                best[key] = [key[0], xs[last], ys[last], key[1]]
        ends = [best.get((e[0], e[3]), e) for e in reversed(ends)]
    if fig["meta"].get("defer_labels"):
        # a panel bound for multiples.combine: placed there, on the y range
        # the panel ends up sharing with its group
        fig["meta"]["ends_pending"] = [list(e) for e in ends]
        return fig
    lay.flush_labels(fig, [tuple(e) for e in ends])
    return fig


def alt_table(fig: dict[str, Any], caption: str, columns: Sequence[str],
              rows: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """Attach a data-table text alternative (meta.alt_table): the
    page draws it as a collapsed "Data table" under the chart, so the
    values a chart encodes only by position (a dot plot, a caterpillar)
    are readable as text. Every cell becomes a string."""
    fig["meta"]["alt_table"] = {
        "caption": caption, "columns": [str(c) for c in columns],
        "rows": [["" if c is None else str(c) for c in r] for r in rows]}
    return fig


__all__ = ["ScaleMismatch", "RunStyle", "run_styles", "figure", "add", "check_scale",
           "as_list", "finalize", "legend_rules", "alt_table", "HIGHLIGHT_MAX", "DIRECT_LABEL_MAX",
           "GL_MAX", "X_TITLES"]

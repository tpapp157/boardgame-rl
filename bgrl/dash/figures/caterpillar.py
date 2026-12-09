"""Caterpillar plot: one dot + 95% CI per entrant, sorted best first, with the
statistically tied block shaded.

Pick checkpoint draws it above its table: the reader sees how many
checkpoints the data cannot tell apart before reading rows. Input: the
ranked rows of views/pick.rank_rows (any rows with id / step_text / elo_v /
lo_v / hi_v / tied / selectable / rank). Torch-free.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from bgrl.dash import fmt, theme
from bgrl.dash.figures import base
from bgrl.dash.figures import layout as lay

TICKS_MAX = 30          # x tick labels past this are thinned (every k-th rank)


def tied_span(rows: Sequence[Mapping[str, Any]]) -> int:
    """The number of leading ranks the shaded block covers: through the last
    row marked tied (0 when nothing is tied with #1)."""
    last = 0
    for i, r in enumerate(rows, 1):
        if r.get("tied"):
            last = i
    return last if last >= 2 else 0


def caterpillar(rows: Sequence[Mapping[str, Any]], *, style: base.RunStyle | None = None,
                y_title: str = "Elo", scale: str | None = None,
                ref: tuple[float, str] | None = None) -> dict:
    """Dots with asymmetric 95% CI bars at x = rank (best first); tied rows
    in the run's colour, the rest muted; the tied block a light band; an
    optional reference line (y, label), e.g. #1's lower bound."""
    if not rows:
        from bgrl.dash.panels import empty
        return empty("no entrant to rank", x="step")
    t = theme.tokens()
    colour = style.colour if style is not None else t["runs"][0]
    fig = base.figure(x="step", x_title="rank (best first)", y_title=y_title, scale=scale)
    n_tied = tied_span(rows)
    for tied in (True, False):
        sel = [(i, r) for i, r in enumerate(rows, 1) if bool(r.get("tied")) == tied]
        if not sel:
            continue
        xs = [i for i, _r in sel]
        ys = [r["elo_v"] for _i, r in sel]
        up = [(r["hi_v"] - r["elo_v"]) if r.get("hi_v") is not None else None for _i, r in sel]
        dn = [(r["elo_v"] - r["lo_v"]) if r.get("lo_v") is not None else None for _i, r in sel]
        c = colour if tied else t["muted"]
        cd = [[str(r.get("rank", i)), str(r.get("step_text") or r.get("id")),
               fmt.elo(r["elo_v"], r.get("bound")),
               fmt.ci(r.get("lo_v"), r.get("hi_v"), fmt.elo),
               "tied with #1" if tied else "below #1's CI",
               "" if r.get("selectable", True) else " · not archived"] for i, r in sel]
        base.add(fig, {
            "type": "scatter", "mode": "markers", "x": xs, "y": ys,
            "name": "tied with #1" if tied else "not tied", "showlegend": False,
            "marker": {"color": c, "size": t["marker_size"] if len(rows) <= 40
                       else t["marker_size_thin"] + 2,
                       "symbol": ["circle" if r.get("selectable", True) else "circle-open"
                                  for _i, r in sel],
                       "line": {"color": c, "width": 1}},
            "error_y": {"type": "data", "symmetric": False, "array": up, "arrayminus": dn,
                        "color": c, "thickness": 1.2, "width": 0},
            "customdata": cd,
            "hovertemplate": "#%{customdata[0]} %{customdata[1]}<br>Elo %{customdata[2]} "
                             "%{customdata[3]}<br>%{customdata[4]}%{customdata[5]}"
                             "<extra></extra>"},
            scale=scale, role="marks", no_smooth=True)
    if n_tied:
        fig["layout"]["shapes"].append({
            "type": "rect", "xref": "x", "x0": 0.5, "x1": n_tied + 0.5, "yref": "paper",
            "y0": 0, "y1": 1, "layer": "below", "line": {"width": 0},
            "fillcolor": theme.rgba(colour, 0.10)})
        fig["layout"]["annotations"].append({
            "xref": "x", "x": (n_tied + 1) / 2, "yref": "paper", "y": 1, "yanchor": "bottom",
            "showarrow": False, "text": f"tied block ({n_tied})",
            "font": {"size": t["annot_size_small"], "color": t["text2"]}})
        lay.add_key(fig, "band", "tied with #1 (95% CI reaches #1's lower bound)")
    lay.add_key(fig, "dot", "checkpoint (bar = 95% CI)")
    if ref is not None:
        fig["layout"]["shapes"].append({
            "type": "line", "xref": "paper", "x0": 0, "x1": 1, "yref": "y", "y0": ref[0],
            "y1": ref[0], "layer": "below",
            "line": {"color": t["text2"], "width": 1, "dash": "dot"}})
        lay.queue_label(fig, ref[0], ref[1])
        lay.add_key(fig, "dotted", ref[1])
    n = len(rows)
    step = max(1, -(-n // TICKS_MAX))
    ticks = list(range(1, n + 1, step))
    fig["layout"]["xaxis"].update(range=[0.4, n + 0.6], tickvals=ticks,
                                  ticktext=[f"#{i}" for i in ticks], showgrid=False,
                                  zeroline=False)
    fig["layout"]["hovermode"] = "closest"
    lay.size_single(fig, aspect=4.2, min_h=220, max_h=320)
    fig["meta"]["tied_span"] = n_tied
    fig["meta"]["n"] = n
    base.alt_table(fig, f"{n} checkpoints, best first", ["#", "Checkpoint", y_title, "95% CI", ""],
                   [[r.get("rank", i), r.get("step_text") or r.get("id"),
                     fmt.elo(r["elo_v"], r.get("bound")),
                     fmt.ci(r.get("lo_v"), r.get("hi_v"), fmt.elo),
                     "tied with #1" if r.get("tied") else ""]
                    for i, r in enumerate(rows, 1)])
    return base.finalize(fig, None)


__all__ = ["caterpillar", "tied_span", "TICKS_MAX"]

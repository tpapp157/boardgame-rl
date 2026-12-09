"""Dot plot of the latest anchor scores: one row per anchor x table size N,
one dot + 95% CI per run, dodged within the row. The Strength page shows it
first; the full (wide) table is behind a disclosure.

Input: the rows of views/strength.anchor_table (label, design, saturated,
runs: {run: {score, lo, hi, text, ci}}) and the run styles. Torch-free.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from bgrl.dash import theme
from bgrl.dash.figures import base
from bgrl.dash.figures import layout as lay

ROW_H = 30                 # px per anchor row
DODGE = 0.22               # max vertical offset of a run's dot inside its row


def row_label(row: Mapping[str, Any], many_designs: bool) -> str:
    lab = str(row["label"])
    if many_designs and row.get("design"):
        lab += f" · {row['design']}"
    return lab + (" (at ceiling)" if row.get("saturated") else "")


def anchor_dots(rows: Sequence[Mapping[str, Any]], runs: Sequence[str],
                styles: Mapping[str, base.RunStyle], *, fair: float | None = 1.0) -> dict:
    """x = the latest score, y = the anchor row (top = first row); each run
    a dot with a horizontal 95% CI bar in its colour; rows a run lacks stay
    empty. The fair-share line (1.0) is dotted."""
    use = [r for r in rows if any((r.get("runs") or {}).get(run, {}).get("score") is not None
                                  for run in runs)]
    if not use:
        from bgrl.dash.panels import empty
        return empty("no anchor score yet", "anchor scores come from the mini-evals", x="step")
    t = theme.tokens()
    many = len({r.get("design") for r in use}) > 1
    labels = [row_label(r, many) for r in use]
    fig = base.figure(x="step", x_title="latest anchor score (fair share = 1.0)", y_title="")
    k = len(runs)
    for j, run in enumerate(runs):
        off = 0.0 if k == 1 else DODGE * (2 * j / (k - 1) - 1)
        xs, ys, lo, hi, cd = [], [], [], [], []
        for i, r in enumerate(use):
            c = (r.get("runs") or {}).get(run) or {}
            if c.get("score") is None:
                continue
            xs.append(c["score"])
            ys.append(i + off)
            lo.append(c["score"] - c["lo"] if c.get("lo") is not None else None)
            hi.append(c["hi"] - c["score"] if c.get("hi") is not None else None)
            cd.append([labels[i], run, c.get("text", ""), c.get("ci", "")])
        if not xs:
            continue
        st = styles.get(run)
        colour = st.colour if st is not None else t["runs"][j % len(t["runs"])]
        base.add(fig, {
            "type": "scatter", "mode": "markers", "x": xs, "y": ys, "name": run,
            "marker": {"color": colour, "size": t["marker_size"] if k <= 2
                       else t["marker_size_thin"] + 2,
                       "line": {"color": t["surface"], "width": 1}},
            "error_x": {"type": "data", "symmetric": False, "array": hi, "arrayminus": lo,
                        "color": colour, "thickness": 1.2, "width": 0},
            "customdata": cd,
            "hovertemplate": "%{customdata[0]}<br>%{customdata[1]}: %{customdata[2]} "
                             "%{customdata[3]}<extra></extra>"},
            run=run, role="marks", no_smooth=True)
    shapes = fig["layout"]["shapes"]
    for i in range(1, len(use)):                   # hairlines between rows
        shapes.append({"type": "line", "xref": "paper", "x0": 0, "x1": 1, "yref": "y",
                       "y0": i - 0.5, "y1": i - 0.5, "layer": "below",
                       "line": {"color": t["grid"], "width": 1}})
    if fair is not None:
        shapes.append({"type": "line", "xref": "x", "x0": fair, "x1": fair, "yref": "paper",
                       "y0": 0, "y1": 1, "layer": "below",
                       "line": {"color": t["text2"], "width": 1, "dash": "dot"}})
        lay.add_key(fig, "dotted", "fair share (1.0)")
    lay.add_key(fig, "dot", "latest score (bar = 95% CI)")
    fig["layout"]["yaxis"].update(tickvals=list(range(len(use))), ticktext=labels,
                                  range=[len(use) - 0.5, -0.5], showgrid=False,
                                  zeroline=False, automargin=True)
    fig["layout"]["xaxis"].update(zeroline=False)
    fig["layout"]["hovermode"] = "closest"
    lay.size_rows(fig, len(use), ROW_H)
    fig["meta"]["rows"] = labels
    fig["meta"]["runs"] = list(runs)
    base.alt_table(fig, "latest anchor score per run (fair share = 1.0)",
                   ["Anchor", "Run", "Score", "95% CI"],
                   [[labels[i], run, c.get("text", ""), c.get("ci", "")]
                    for i, r in enumerate(use) for run in runs
                    for c in [(r.get("runs") or {}).get(run) or {}] if c.get("score") is not None])
    return base.finalize(fig, None)


__all__ = ["anchor_dots", "row_label", "ROW_H"]

"""A study fit's pairwise heatmap and its transitivity-audit summary (Studies
and Cycling both draw them). Input: one by_n block of a fit (dash.studies.analyse). Torch-free.
"""

from __future__ import annotations

from typing import Any, Mapping

from bgrl.dash import fmt, theme
from bgrl.dash.figures import base
from bgrl.dash.figures import layout as lay


def p_text(v: Any) -> str:
    """A p / q value for a table cell."""
    if v is None:
        return "–"
    return "< 0.001" if v < 0.001 else f"{v:.3f}"


def pairwise_fig(block: Mapping[str, Any]) -> dict:
    """Row entrant's score against the column entrant (fit-filled cells marked)."""
    pw = block["pairwise"]
    ids = pw["ids"]
    if len(ids) < 2:
        from bgrl.dash.panels import empty
        return empty("fewer than two entrants")
    t = theme.tokens()
    fig = base.figure(x="step", x_title="opponent", y_title="")
    k = len(ids)
    cd = []
    for i in range(k):
        row = []
        for j in range(k):
            v = pw["score"][i][j]
            if i == j or v is None:
                row.append("")
            elif pw["filled"][i][j]:
                row.append(f"{ids[i]} vs {ids[j]}: {fmt.num(v)} (fit; never seated together)")
            else:
                row.append(f"{ids[i]} vs {ids[j]}: {fmt.num(v)} over {fmt.count(pw['games'][i][j])}"
                           " games")
        cd.append(row)
    div = t["diverging"]
    scale = [[i / (len(div) - 1), c] for i, c in enumerate(div)]
    base.add(fig, {"type": "heatmap", "x": ids, "y": ids, "z": pw["score"], "zmin": 0,
                   "zmax": 1, "zmid": 0.5, "colorscale": scale, "customdata": cd,
                   "hovertemplate": "%{customdata}<extra></extra>", "xgap": 1, "ygap": 1,
                   "colorbar": {"title": {"text": "score"}, "thickness": 12,
                                "tickvals": [0, 0.5, 1]}}, role="heatmap")
    fx = [ids[j] for i in range(k) for j in range(k) if pw["filled"][i][j]]
    fy = [ids[i] for i in range(k) for j in range(k) if pw["filled"][i][j]]
    if fx:
        base.add(fig, {"type": "scatter", "mode": "markers", "x": fx, "y": fy,
                       "name": "fit-filled (never seated together)", "showlegend": True,
                       "hoverinfo": "skip",
                       "marker": {"symbol": "x-thin", "size": 5, "opacity": 0.55,
                                  "line": {"color": t["text2"], "width": 1}}},
                 role="marks")
    fig["layout"]["xaxis"].update(type="category", tickangle=-45, automargin=True,
                                  showgrid=False)
    fig["layout"]["yaxis"].update(type="category", autorange="reversed", automargin=True,
                                  showgrid=False)
    lay.size_single(fig, aspect=1.15, min_h=360, max_h=980)
    if pw["total"] > len(ids):
        fig["meta"].setdefault("notes", []).append(
            f"the top {len(ids)} of {pw['total']} entrants by Elo")
    return base.finalize(fig, None)


def audit_summary(block: Mapping[str, Any] | None) -> dict | None:
    """The transitivity audit of a by_n block (None when not computed)."""
    a = (block or {}).get("audit")
    if not a:
        return None
    return {"p": p_text(a["null_p"]), "observed": a["observed"], "triangles": a["triangles"],
            "null": f"{fmt.num(a['null_mean'])} ± {fmt.num(a['null_sd'])}",
            "cycles": [" > ".join(c) for c in a["cycles"]]}


__all__ = ["pairwise_fig", "audit_summary", "p_text"]

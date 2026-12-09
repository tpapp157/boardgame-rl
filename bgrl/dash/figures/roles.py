"""Per-role figures.

A per-role panel is drawn as SMALL MULTIPLES, one panel per role with the
runs overlaid and the role's fair line, or, above MAX_FACETS roles, as a
HEATMAP per run (rows = role, columns = cycle, cell = share x N on the
diverging scale centred on 1). Roles never take seat colours: colour stays
= run (the 8 seat colours of bgrl.render are not used here).

  facet_or_heatmap(n_roles)     'multiples' | 'heatmap'
  role_estimates(fig, ...)      one run's per-role points as dots + CI and a
                                rolling median (never smoothed)
  heatmap(per_run, x)           the role x cycle heatmap(s), one panel per run
Torch-free.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from bgrl.dash import fmt, theme
from bgrl.dash.figures import base, multiples, series

MAX_FACETS = 4
HEAT_ROW_PX = 26


def facet_or_heatmap(n_roles: int) -> str:
    """How a per-role panel is laid out: small multiples up to
    MAX_FACETS roles, a heatmap above."""
    return "multiples" if n_roles <= MAX_FACETS else "heatmap"


def _f(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else float("nan")


def role_estimates(fig: dict, style: base.RunStyle, pts: Sequence[Mapping[str, Any]], *,
                   scale: str, name: str) -> dict | None:
    """Dots + 95% CI + rolling median (window 5) of one run's points
    [{x, score, lo, hi, cycle, n_games, fair}] (all no_smooth)."""
    pts = [p for p in pts if p.get("x") is not None and p.get("score") is not None]
    if not pts:
        return None
    xs = [p["x"] for p in pts]
    ys = [_f(p["score"]) for p in pts]
    series.rolling_band(fig, style=style, x=xs, y=ys, window=5, scale=scale)
    cd = [[fmt.num(p["score"]), fmt.ci(p.get("lo"), p.get("hi")),
           str(p.get("cycle")), fmt.count(p.get("n_games")),
           fmt.num(p.get("fair")) if p.get("fair") is not None else "1 (equal)"] for p in pts]
    tr = series.dots_ci(fig, style=style, x=xs, y=ys, lo=[_f(p.get("lo")) for p in pts],
                        hi=[_f(p.get("hi")) for p in pts], name=name, scale=scale,
                        customdata=cd)
    tr["hovertemplate"] = ("%{fullData.name}: %{customdata[0]} %{customdata[1]} · c"
                           "%{customdata[2]} · %{customdata[3]} games · fair %{customdata[4]}"
                           "<extra></extra>")
    return tr


def _zrange(vals: Sequence[Sequence[Any]]) -> tuple[float, float]:
    flat = [v for row in vals for v in row if isinstance(v, (int, float))]
    d = max([abs(v - 1.0) for v in flat] + [0.25])
    return max(0.0, 1.0 - d), 1.0 + d


def heatmap(per_run: Sequence[tuple[str, list[str], list[float], list[int], list[list]]],
            x: str, *, title: str = "share × N") -> dict | None:
    """per_run: [(run, role levels, xs, cycles, values[level][i])]. One
    heatmap panel per run (rows = role, columns = cycle), diverging colours
    centred on 1 (an equal share); hover: role, cycle, value."""
    t = theme.tokens()
    div = t["diverging"]
    cs = [[i / (len(div) - 1), c] for i, c in enumerate(div)]
    figs, titles = [], []
    zlo, zhi = _zrange([v for _r, _l, _x, _c, vals in per_run for v in vals])
    for run, levels, xs, cyc, vals in per_run:
        if not levels or not xs:
            continue
        fig = base.figure(x=x, y_title="role", scale="role_share")
        cd = [[str(c) for c in cyc] for _ in levels]
        base.add(fig, {"type": "heatmap", "x": list(xs), "y": list(levels), "z": vals,
                       "zmin": zlo, "zmax": zhi, "zmid": 1.0, "colorscale": cs,
                       "customdata": cd, "xgap": 1, "ygap": 1,
                       "colorbar": {"thickness": 10, "title": {"text": title}},
                       "hovertemplate": "%{y} · c%{customdata}: %{z:.2f}<extra>" + run +
                                        "</extra>"},
                 scale="role_share", run=run, role="heatmap")
        fig["layout"]["yaxis"].update(type="category", automargin=True)
        figs.append(fig)
        titles.append(f"{run} · {title} per role (1 = equal share)")
    if not figs:
        return None
    rows = max(len(p[1]) for p in per_run)
    ph = max(120, HEAT_ROW_PX * rows + 40)
    if len(figs) == 1:
        fig = figs[0]
        fig["layout"]["annotations"].append({
            "xref": "paper", "x": 0, "xanchor": "left", "yref": "paper", "y": 1.0,
            "yanchor": "bottom", "text": titles[0], "showarrow": False,
            "font": {"color": t["text2"], "size": t["annot_size"]}})
        from bgrl.dash.figures import layout as lay
        lay.size_single(fig, min_h=ph + 60)
    else:
        fig = multiples.combine(figs, titles=titles, panel_height=ph, cols=1,
                                shared_y="none")
    fig["meta"]["roles_layout"] = "heatmap"
    fig["meta"]["titles"] = titles
    return fig


__all__ = ["facet_or_heatmap", "role_estimates", "heatmap", "MAX_FACETS"]

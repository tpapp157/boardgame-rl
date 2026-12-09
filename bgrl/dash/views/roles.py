"""Per-role figures of the Strength and Health views. Only games with
GameModule.role_of have data here; for every other game these panels are empty states the pages never
ask for (the Strength summary lists 'roles' only when a run has per-role
scores, the Health grid adds the heatmap only past 4 roles).

  strength/roles  anchor scores per (anchor, N, ROLE): the newest checkpoint's
                  seats of one role vs a bot (dash.strength 'roles'), fair
                  share x N with the ROLE's fair line (its self-play share x
                  N, else 1.0). Small multiples, rows = (anchor, N), columns
                  = role, runs overlaid (colour = run); past 4 roles one
                  heatmap per (run, anchor, N) of score / fair (1 = fair).
  health/roles    the role x cycle heatmap of self-play win share x N (the
                  Data cell's per-role panel past 4 roles; up to 4 it is a
                  Data sub-panel, one per role).
Torch-free.
"""

from __future__ import annotations

from typing import Any, Mapping

from bgrl.dash import fmt, theme
from bgrl.dash import roles as R
from bgrl.dash.figures import base, lane, multiples
from bgrl.dash.figures import layout as lay
from bgrl.dash.figures import roles as FR
from bgrl.dash.panels import PanelCtx, empty, panel
from bgrl.dash.series import cycle_x, x_range
from bgrl.play.httpcore import HttpError

PANEL_H = 150
NO_ROLES = ("no per-role scores in the selected runs",
            "they need a game with GameModule.role_of and a mini-eval: the newest "
            "checkpoint's seats are split by the role role_of gives them",
            "bgrl-run <run file>  (eval.enabled = true)")


def _x_of(ctx: PanelCtx) -> str:
    x = ctx.p("x", "step")
    if x not in ("step", "cycle"):
        raise HttpError("bad_request", f"x must be step or cycle, got {x!r}", {"field": "x"})
    return x


def _role_anchors(v: Any) -> Mapping[str, Any]:
    return ((v.strength or {}).get("roles") or {}).get("anchors") or {}


def _pts(v: Any, a: Mapping[str, Any], x: str) -> list[dict]:
    s2c = {s: c for c, s in cycle_x(v, "step").items()}
    out = []
    for p in a.get("points") or []:
        q = dict(p)
        q["x"] = q.get("step") if x == "step" else (q.get("cycle") or s2c.get(q.get("step")))
        if q["x"] is not None and q.get("score") is not None:
            out.append(q)
    return out


def _hline(fig: dict, y: float, label: str, *, dash: str = "dot", key: str = "") -> None:
    t = theme.tokens()
    fig["layout"]["shapes"].append({
        "type": "line", "xref": "paper", "x0": 0, "x1": 1, "yref": "y", "y0": y, "y1": y,
        "line": {"color": t["text2"], "width": 1, "dash": dash}, "layer": "below"})
    lay.queue_label(fig, y, label)
    if key:
        lay.add_key(fig, "dashed" if dash == "dash" else "dotted", key)


@panel("strength", "roles")
def strength_roles(ctx: PanelCtx) -> dict:
    x = _x_of(ctx)
    cells: dict[tuple[str, str], dict[str, str]] = {}      # (anchor, N) -> role -> sid
    info: dict[str, Mapping[str, Any]] = {}
    for run in ctx.runs:
        for sid, a in _role_anchors(ctx.views[run]).items():
            cells.setdefault((str(a["anchor"]), str(a["n"])), {})[str(a["role"])] = sid
            info.setdefault(sid, a)
    if not cells:
        return empty(*NO_ROLES, x=x)
    roles = sorted({r for d in cells.values() for r in d})
    rows = sorted(cells, key=lambda k: (int(k[1]) if k[1].isdigit() else 99, k[0]))
    xr = x_range(ctx, x)
    if FR.facet_or_heatmap(len(roles)) == "heatmap":
        per = []
        for (anchor, n) in rows:
            for run in ctx.runs:
                ra = _role_anchors(ctx.views[run])
                lv, grid = [], {}
                for r in roles:
                    a = ra.get(cells[(anchor, n)].get(r, ""))
                    if not a:
                        continue
                    lv.append(r)
                    for p in _pts(ctx.views[run], a, x):
                        f = p.get("fair") or a.get("fair") or 1.0
                        grid.setdefault((p["x"], p.get("cycle")), {})[r] = p["score"] / f
                if lv:
                    keys = sorted(grid)
                    per.append((f"{run} · vs {anchor} · {n}p", lv, [k[0] for k in keys],
                                [k[1] for k in keys],
                                [[grid[k].get(r) for k in keys] for r in lv]))
        fig = FR.heatmap(per, x, title="score / role's fair share")
        if fig is None:
            return empty(*NO_ROLES, x=x)
        lane.attach(fig, ctx, x)
        return fig
    slots: list[dict | None] = []
    titles: list[str] = []
    groups: list[str] = []
    for (anchor, n) in rows:
        for role in roles:
            sid = cells[(anchor, n)].get(role)
            titles.append(f"{role} · {n}p · vs {anchor}")
            groups.append(f"{anchor}:{n}")
            if sid is None:
                slots.append(None)
                continue
            fig = base.figure(x=x, y_title="fair share × N", scale=sid)
            if xr:
                fig["layout"]["xaxis"]["range"] = list(xr)
            fairs = []
            for run in ctx.runs:
                v = ctx.views[run]
                a = _role_anchors(v).get(sid)
                if not a:
                    continue
                if FR.role_estimates(fig, ctx.styles[run], _pts(v, a, x), scale=sid,
                                     name=run) is not None:
                    fairs.append((run, a.get("fair") or 1.0, a.get("fair_from")))
            if not fig["data"]:
                slots.append(None)
                continue
            # the ROLE's fair line: its self-play share x N (one per distinct value)
            seen = sorted({round(f, 2) for _r, f, _w in fairs})
            for f in seen:
                who = [r for r, ff, _w in fairs if round(ff, 2) == f]
                src = "self-play" if any(w == "self-play" for _r, _f, w in fairs) else "equal"
                lab = f"fair {fmt.num(f)}" + (f" ({', '.join(who)})" if len(seen) > 1 else "")
                _hline(fig, f, lab, key=f"{role}'s fair share ({src})")
            cap = (info[sid].get("points") or [{}])[0].get("ceiling")
            if isinstance(cap, (int, float)):
                _hline(fig, cap, f"ceiling {fmt.num(cap)}", dash="dash", key="ceiling")
            fig["meta"]["defer_labels"] = True
            base.finalize(fig, ctx.styles, header=titles[-1])
            slots.append(fig)
    if not any(slots):
        return empty(*NO_ROLES, x=x)
    fig = multiples.combine(slots, titles=titles, panel_height=PANEL_H, cols=len(roles),
                            y_groups=groups)
    fig["meta"]["titles"] = [t for t, f in zip(titles, slots) if f is not None]
    fig["meta"]["roles_layout"] = "multiples"
    fig["meta"]["roles"] = roles
    fig["meta"]["x_range"] = xr
    lane.attach(fig, ctx, x)
    return fig


@panel("health", "roles")
def health_roles(ctx: PanelCtx) -> dict:
    """The role x cycle heatmap of self-play win share x N, one per run."""
    x = _x_of(ctx)
    per = []
    for run in ctx.runs:
        lv, xs, cyc, vals = R.role_matrix(ctx.views[run], x)
        if lv:
            per.append((run, lv, xs, cyc, vals))
    fig = FR.heatmap(per, x, title="win share × N") if per else None
    if fig is None:
        return empty("no per-role results in the selected runs",
                     "self-play logs per_role when the game declares GameModule.role_of", x=x)
    xr = x_range(ctx, x)
    if xr:
        for k, ax in fig["layout"].items():
            if k.startswith("xaxis") and isinstance(ax, dict):
                ax["range"] = list(xr)
    lane.attach(fig, ctx, x)
    return fig


__all__ = ["strength_roles", "health_roles"]

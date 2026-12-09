"""Strength view: the drill-down of a run's strength.

  strength/elo?mode=refit|asof
            refit (default): the LATEST mini-eval refit, every checkpoint
            re-rated on one scale, titled "refit @ c<k>"; as-of: each
            eval's newest checkpoint as rated then. Each checkpoint is a dot
            with its 95% CI (measurement), a rolling median (window 5) and
            a shaded rolling IQR labelled "checkpoint spread" (variation
            across checkpoints). Anchors (the bots of the refit, the pinned
            anchor of as-of) are labelled horizontal lines. One sub-panel
            per run: every refit, and every run's as-of, is its own scale.
            With more than one table size the title says "pooled over N"
            (the cycle report prints the per-N Elo).
  strength/anchors
            fair-share scores per (anchor, N, design), one sub-panel each
            (1.0 = a fair share at any N; the ceiling is dashed), runs
            overlaid (the scale is shared across runs); trend verdict and
            instability ratio in the sub-panel title.
  strength/vs_prev  the newest checkpoint vs the previous one: per N > 2
            from the mini ledgers (one panel per N, runs overlaid, fair
            share 1.0 = as strong; "below 1 for k evals" in the title when
            the streak flag is up); per N > 2 the logged rank score
            (0.5 = even; runs overlaid);
            and for 2-seat runs the score as logged (one panel per run).
  strength/coop     coop runs: the newest checkpoint's mean primary return.
  strength/roles    games with GameModule.role_of: anchor scores per role
            (views/roles.py); the summary then lists 'roles' and
            carries role_table + help.roles.
  strength/context_gap  per (headline anchor, N): clones vs the bot minus the
            learner among bots, with a Newcombe CI; no alarm.
Every trace is tagged no_smooth: estimates are never smoothed.
GET /api/view/strength/summary lists per run what applies.
Torch-free.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

from bgrl.dash import fmt, helptext, scales, theme
from bgrl.dash.figures import layout as lay
from bgrl.dash.figures import base, lane, multiples, series
from bgrl.dash.panels import PanelCtx, empty, panel
from bgrl.dash.strength import n_label
from bgrl.dash.views import payload
from bgrl.play.httpcore import HttpError

WINDOW = 5
PANEL_H = 260
ANCHOR_H = 150
NO_EVAL = ("no mini-eval yet in the selected runs",
           "the first mini-eval runs after a run's first training cycle",
           "bgrl-run <run file>  (eval.enabled = true)")
HELP = {"refit": helptext.ui("strength.elo_refit"),
        "asof": helptext.ui("strength.elo_asof"),
        "dots": helptext.ui("strength.dots")}     # text: bgrl.dash.helptext


def _f(x: Any) -> float:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else float("nan")


def _title_ann(fig: dict, text: str) -> None:
    t = theme.tokens()
    fig["layout"]["annotations"].append({
        "xref": "paper", "x": 0, "xanchor": "left", "yref": "paper", "y": 1.0,
        "yanchor": "bottom", "text": text, "showarrow": False,
        "font": {"color": t["text"], "size": t["annot_size"]}})


def _hline(fig: dict, y: float, label: str, *, dash: str = "dot",
           key: str = "anchor / reference") -> None:
    """A reference level: hairline plus a right-margin label (stacked with
    the panel's other labels, never over the data)."""
    t = theme.tokens()
    fig["layout"]["shapes"].append({
        "type": "line", "xref": "paper", "x0": 0, "x1": 1, "yref": "y", "y0": y, "y1": y,
        "line": {"color": t["text2"], "width": 1, "dash": dash}, "layer": "below"})
    lay.queue_label(fig, y, label)
    lay.add_key(fig, "dashed" if dash == "dash" else "dotted", key)


def estimates(fig: dict, st: base.RunStyle, pts: list[dict], *, ykey: str, scale: str,
              name: str, fmt_y: Callable[..., str], rows: list[str],
              extra: Callable[[dict], list[str]], label_band: bool) -> None:
    """Dots with CI + rolling median + 'checkpoint spread' band (all no_smooth)."""
    xs = [p["x"] for p in pts]
    ys = [_f(p[ykey]) for p in pts]
    # the marks' meaning goes to the encoding key (series.rolling_band, dots_ci)
    series.rolling_band(fig, style=st, x=xs, y=ys, window=WINDOW, scale=scale)
    series.dots_ci(fig, style=st, x=xs, y=ys, lo=[_f(p.get("lo")) for p in pts],
                   hi=[_f(p.get("hi")) for p in pts], name=name, scale=scale,
                   hover_rows=rows,
                   customdata=[[fmt_y(p[ykey]) if ykey != "elo" else
                                fmt.elo(p["elo"], p.get("bound")),
                                fmt.ci(p.get("lo"), p.get("hi"), fmt_y)] + extra(p)
                               for p in pts])


def _x_of(ctx: PanelCtx) -> str:
    x = ctx.p("x", "step")
    if x not in ("step", "cycle"):
        raise HttpError("bad_request", f"x must be step or cycle, got {x!r}", {"field": "x"})
    return x


def _step2cycle(v: Any) -> dict[int, int]:
    cyc = (v.tables or {}).get("cycles") or {}
    return {s: c for c, s in zip(cyc.get("cycle", []), cyc.get("step", [])) if s is not None}


def _unsupported(ctx: PanelCtx, x: str) -> dict | None:
    """The empty state when every selected run's outcome has no strength
    surface yet (strength.TEAMS_UNSUPPORTED)."""
    why = {(ctx.views[r].strength or {}).get("unsupported") for r in ctx.runs}
    if ctx.runs and None not in why:
        return empty(sorted(why)[0], "the dashboard reports FFA and coop outcomes only", x=x)
    return None


def _stack(figs: list[dict], titles: list[str], height: int, x: str,
           cols: int | None = None, xr: list[float] | None = None) -> dict:
    """One panel, or small multiples (a grid past 4 panels); size hints,
    no legend: the encoding key and the run bar explain the marks. xr is
    the page's shared x range."""
    for f in figs:
        if xr:
            f["layout"]["xaxis"]["range"] = list(xr)
        base.thin_marks(f)
    if len(figs) == 1:
        fig = base.finalize(figs[0], None, header=titles[0])
        _title_ann(fig, titles[0])
        lay.size_single(fig, min_h=height + 60)
        m = fig["layout"].setdefault("margin", {})
        m.update({"l": 56, "t": 28, "b": 44, "r": max(24, int(m.get("r") or 0))})
    else:
        for f in figs:
            base.legend_rules(f)
        fig = multiples.combine(figs, titles=titles, panel_height=height, cols=cols)
    fig["meta"]["titles"] = titles
    return fig


def _legend(fig: dict) -> dict:
    """Kept for callers: runs never get a legend."""
    return base.legend_rules(fig)


# ---------------------------------------------------------------------------
def elo_one(ctx: PanelCtx, run: str, mode: str, x: str) -> tuple[dict, str] | None:
    v = ctx.views[run]
    s = v.strength or {}
    st = ctx.styles[run]
    s2c = _step2cycle(v)
    pooled = (f" · pooled over N ({', '.join(map(str, s.get('ns') or []))})"
              if s.get("pooled_over_n") else "")
    if mode == "refit":
        ref = s.get("refit") or {}
        pts = [dict(p) for p in ref.get("checkpoints") or [] if p.get("elo") is not None]
        for p in pts:
            p["cycle"] = s2c.get(p["step"])
            p["x"] = p["step"] if x == "step" else p["cycle"]
        pts = [p for p in pts if p["x"] is not None]
        if not pts:
            return None
        scale = ref["scale"]
        title = f"{run} · refit @ c{ref['cycle']}{pooled}"
        fig = base.figure(x=x, y_title=f"Elo (anchor {ref.get('anchor')} = 0)", scale=scale)
        estimates(fig, st, pts, ykey="elo", scale=scale, name=f"{run} checkpoint",
                  fmt_y=fmt.elo, rows=["Elo", "95% CI", "step", "games"],
                  extra=lambda p: [fmt.step(p["step"]), fmt.count(p.get("games"))],
                  label_band=True)
        for o in ref.get("others") or []:
            if o.get("elo") is not None:
                _hline(fig, o["elo"], f"{o['entrant']} {fmt.elo(o['elo'])}")
        tr = ref.get("trend") or {}
        if tr.get("verdict") and tr["verdict"] != "unknown":
            title += f" · trend {tr['verdict']}"
    else:
        pts = [dict(p) for p in s.get("asof") or [] if p.get("elo") is not None
               and p.get("step") is not None]
        for p in pts:
            p["x"] = p["step"] if x == "step" else p["cycle"]
        if not pts:
            return None
        scale = s["asof_scale"]
        title = f"{run} · as estimated at the time{pooled}"
        fig = base.figure(x=x, y_title="Elo (as of its eval)", scale=scale)
        estimates(fig, st, pts, ykey="elo", scale=scale, name=f"{run} newest checkpoint",
                  fmt_y=fmt.elo, rows=["Elo", "95% CI", "cycle", "step"],
                  extra=lambda p: [str(p["cycle"]), fmt.step(p["step"])], label_band=True)
        anchor = (s.get("refit") or {}).get("anchor")
        if anchor:
            _hline(fig, 0.0, f"{anchor} (anchor) 0")
    return fig, title


@panel("strength", "elo")
def strength_elo(ctx: PanelCtx) -> dict:
    mode = ctx.p("mode", "refit")
    if mode not in ("refit", "asof"):
        raise HttpError("bad_request", f"mode must be refit or asof, got {mode!r}",
                        {"field": "mode"})
    x = _x_of(ctx)
    got = [r for r in (elo_one(ctx, run, mode, x) for run in ctx.runs) if r is not None]
    if not got:
        return _unsupported(ctx, x) or empty(*NO_EVAL, x=x)
    fig = _stack([g[0] for g in got], [g[1] for g in got], PANEL_H, x, xr=_page_x(ctx, x))
    fig["meta"]["mode"] = mode
    lane.attach(fig, ctx, x)                  # the event lane row
    return _legend(fig)


def _n_label(n: Any) -> str:
    """A grid column: '3p', or 'pooled N' (each cell's title names the
    normaliser of a pooled share; strength.n_label)."""
    if isinstance(n, int) or str(n).isdigit():
        return f"{n}p"
    return "pooled N" if str(n) == "mix" else str(n)


def _n_order(n: Any) -> tuple:
    s = str(n)
    return (not s.isdigit(), int(s) if s.isdigit() else 0, s)


DESIGN_TITLE = {"bot_vs_learners": "bots vs learners", "learner_vs_bots": "learner among bots"}


def anchor_grid(ctx: PanelCtx) -> dict[str, Any]:
    """The anchor-score layout: rows =
    (design, anchor) -- the bot anchors vs learners first, the learner among
    bots last -- and columns = table size N. A series saturated at its
    ceiling in EVERY run that has it becomes a note, not a chart; rows /
    columns left empty are dropped. One y per design (a raw, unscaled
    share is its own group)."""
    sids: dict[str, Mapping[str, Any]] = {}
    runs_of: dict[str, list[str]] = {}
    for run in ctx.runs:
        for sid, a in ((ctx.views[run].strength or {}).get("anchors") or {}).items():
            sids.setdefault(sid, a)
            runs_of.setdefault(sid, []).append(run)
    info: dict[str, dict[str, Any]] = {}
    for sid, a0 in sids.items():
        p0 = (a0.get("points") or [{}])[0]
        sat = all(((ctx.views[r].strength or {}).get("anchors") or {}).get(sid, {})
                  .get("saturated") for r in runs_of[sid])
        info[sid] = {"sid": sid, "design": p0.get("design"), "anchor": p0.get("anchor"),
                     "n": p0.get("n"), "n_label": n_label(p0.get("n"), p0.get("fair_from")),
                     "scaled": p0.get("scaled", True), "ceiling": a0.get("ceiling"),
                     "saturated": bool(sat)}
    drawn = [i for i in info.values() if not i["saturated"]]
    # columns = the table sizes; a pooled ("mixed N") series is a row of its
    # own, drawn in the first column
    row_keys = sorted({(i["design"], i["anchor"], _mixed(i["n"])) for i in drawn},
                      key=lambda k: (k[0] != "bot_vs_learners", k[2], str(k[1])))
    cols = sorted({str(i["n"]) for i in drawn if not _mixed(i["n"])}, key=_n_order) or \
        [str(next(i["n"] for i in drawn))] if drawn else []
    cells = {(row_keys.index((i["design"], i["anchor"], _mixed(i["n"]))),
              0 if _mixed(i["n"]) else cols.index(str(i["n"]))): i["sid"] for i in drawn}
    notes = []
    for i in sorted((i for i in info.values() if i["saturated"]),
                    key=lambda i: (i["design"] != "bot_vs_learners", str(i["anchor"]),
                                   _n_order(i["n"]))):
        cap = f" {fmt.num(i['ceiling'])}" if isinstance(i["ceiling"], (int, float)) else ""
        notes.append({"sid": i["sid"], "text": f"{i['anchor']} · {i['n_label']} · "
                      f"{DESIGN_TITLE.get(i['design'], i['design'])}: at its ceiling{cap} "
                      f"in every run"})
    designs = list(dict.fromkeys(d for d, _a, _m in row_keys))
    return {"rows": [{"design": d, "anchor": a, "mixed": m,
                      "label": _row_label(d, a, m, len(designs) > 1)} for d, a, m in row_keys],
            "cols": [_n_label(n) for n in cols], "cells": cells, "info": info,
            "saturated": notes, "header": grid_header(designs)}


def _mixed(n: Any) -> bool:
    """A pooled-over-N series (the 'mix' table size)."""
    return not (isinstance(n, int) or str(n).isdigit())


def _row_label(design: str, anchor: Any, mixed: bool, many: bool) -> str:
    """The varying part of a row: the anchor; the design only where the
    grid mixes designs and the row is not a bot anchor."""
    who = str(anchor) if design == "bot_vs_learners" or not many else \
        DESIGN_TITLE.get(design, design)
    return f"{who} · mixed N" if mixed else who


def grid_header(designs: list[str]) -> str:
    """The design string shared by the grid's rows, said once in the card
    header instead of in every panel title."""
    if not designs:
        return ""
    if designs == ["learner_vs_bots"]:
        return "Rows: the learner among bots; columns: table size N."
    tail = "; last rows: the learner among bots" if "learner_vs_bots" in designs else ""
    return f"Rows: bot anchor (bots vs learners{tail}); columns: table size N."


def cell_title(row: Mapping[str, Any], col: str, i: Mapping[str, Any] | None) -> str:
    """A cell's title, varying part first: '3p · bot:greedy'; a mixed-N row
    names its normaliser ('pooled N (...) · bots')."""
    n = i["n_label"] if i and row["mixed"] else col
    return f"{n} · {row['label'].replace(' · mixed N', '')}"


@panel("strength", "anchors")
def strength_anchors(ctx: PanelCtx) -> dict:
    """Fair-share score per (anchor, N, design) as a GRID: rows = anchor,
    columns = N, one shared y per design."""
    x = _x_of(ctx)
    g = anchor_grid(ctx)
    if not g["cells"]:
        hit = _unsupported(ctx, x)
        if hit:
            return hit
        if g["saturated"]:
            return empty("every anchor score is at its ceiling",
                         "the table above lists them; a series that moves gets a chart", x=x)
        return empty("no anchor scores yet in the selected runs",
                     "they come from the mini-eval ledgers (bots vs learners) and the "
                     "rounds' per_entry.vs_bots (learner among bots)",
                     "bgrl-run <run file>  (eval.enabled = true)", x=x)
    n_cols = len(g["cols"])
    xr = _page_x(ctx, x)
    slots: list[dict | None] = []
    titles: list[str] = []
    groups: list[str] = []
    for r, row in enumerate(g["rows"]):
        for c, n in enumerate(g["cols"]):
            sid = g["cells"].get((r, c))
            i = g["info"].get(sid) if sid else None
            groups.append(f"{row['design']}:{'scaled' if (i or {}).get('scaled', True) else 'raw'}")
            titles.append(cell_title(row, n, i))
            if sid is None:
                slots.append(None)
                continue
            fig = base.figure(x=x, y_title="fair share", scale=sid)
            if xr:
                fig["layout"]["xaxis"]["range"] = xr
            for run in ctx.runs:
                v = ctx.views[run]
                a = ((v.strength or {}).get("anchors") or {}).get(sid)
                if not a:
                    continue
                s2c = _step2cycle(v)
                pts = []
                for p in a.get("points") or []:
                    if p.get("score") is None:
                        continue
                    q = dict(p)
                    q["x"] = q.get("step") if x == "step" else (q.get("cycle") or
                                                                s2c.get(q.get("step")))
                    if q["x"] is not None:
                        pts.append(q)
                if pts:
                    estimates(fig, ctx.styles[run], pts, ykey="score", scale=sid, name=run,
                              fmt_y=lambda val: fmt.num(val),
                              rows=["score", "95% CI", "cycle", "games"],
                              extra=lambda p: [str(p.get("cycle")), fmt.count(p.get("n_games"))],
                              label_band=False)
            if not fig["data"]:
                slots.append(None)
                continue
            if i["scaled"]:                       # an unscaled mix share has no 1.0 line
                _hline(fig, 1.0, "fair share", key="fair share (1.0)")
            if isinstance(i["ceiling"], (int, float)):
                _hline(fig, i["ceiling"], f"ceiling {fmt.num(i['ceiling'])}", dash="dash",
                       key="ceiling")
            # legend rules, thin marks past 2 runs, hover, run end labels:
            # placed by combine on the y the design's panels share
            fig["meta"]["defer_labels"] = True
            base.finalize(fig, ctx.styles, header=titles[-1])
            slots.append(fig)
    if not any(slots):
        return empty("no anchor scores yet in the selected runs", x=x)
    fig = multiples.combine(slots, titles=titles, panel_height=ANCHOR_H, cols=n_cols,
                            y_groups=groups)
    fig["meta"]["titles"] = [t for t, f in zip(titles, slots) if f is not None]
    fig["meta"]["anchor_grid"] = {"rows": [r["label"] for r in g["rows"]], "cols": g["cols"],
                                  "header": g["header"]}
    fig["meta"]["x_range"] = xr
    lane.attach(fig, ctx, x)                  # the event lane row
    return fig


def _page_x(ctx: PanelCtx, x: str) -> list[float] | None:
    """The page's one x range (= Health's, over the selected runs' cycles)."""
    from bgrl.dash.series import x_range
    return x_range(ctx, x)


def anchor_table(ctx: PanelCtx) -> list[dict[str, Any]]:
    """The summary table above the grid: per anchor series, per run the
    current value, its CI, the trend (arrow only when significant) and the
    instability ratio."""
    from bgrl.dash.views.runs import anchor_cell as _cell
    g = anchor_grid(ctx)
    order = sorted(g["info"].values(),
                   key=lambda i: (i["design"] != "bot_vs_learners", str(i["anchor"]),
                                  _n_order(i["n"])))
    rows = []
    for i in order:
        cells = {}
        for run in ctx.runs:
            a = ((ctx.views[run].strength or {}).get("anchors") or {}).get(i["sid"])
            if not a:
                continue
            c = _cell(i["sid"], a)
            sig = c["trend"] in ("up", "down")
            # recent trend (the cards' verdict) + the whole-run slope as
            # context, and the drawdown flag
            cells[run] = {"text": c["text"], "ci": c["ci"],
                          # numbers for the dot plot
                          "score": c["score"], "lo": c["lo"], "hi": c["hi"],
                          "trend": c["arrow"] if sig else "",
                          "trend_all": c.get("trend_all") or "",
                          "drawdown": c.get("drawdown"),
                          "note": "at ceiling" if c["saturated"] else "",
                          "instability": fmt.num(c["instability"], 2)
                          if c["instability"] is not None else ""}
        rows.append({"sid": i["sid"], "label": f"{i['anchor']} · {i['n_label']}",
                     "design": DESIGN_TITLE.get(i["design"], i["design"]),
                     "saturated": i["saturated"], "runs": cells})
    return rows


def _simple(ctx: PanelCtx, field: str, ykey: str, scale_of: Callable[[str, dict], str],
            ytitle: str, why: str) -> dict:
    x = _x_of(ctx)
    figs, titles = _simple_figs(ctx, field, ykey, scale_of, ytitle, x)
    if not figs:
        return empty(why, x=x)
    return _legend(_stack(figs, titles, PANEL_H, x, xr=_page_x(ctx, x)))


def _simple_figs(ctx: PanelCtx, field: str, ykey: str, scale_of: Callable[[str, dict], str],
                 ytitle: str, x: str) -> tuple[list[dict], list[str]]:
    figs, titles = [], []
    for run in ctx.runs:
        s = ctx.views[run].strength or {}
        pts = []
        for p in s.get(field) or []:
            if p.get(ykey) is None:
                continue
            q = dict(p)
            q["x"] = q.get("step") if x == "step" else q.get("cycle")
            if q["x"] is not None:
                pts.append(q)
        if not pts:
            continue
        scale = scale_of(run, s)
        fig = base.figure(x=x, y_title=ytitle, scale=scale)
        estimates(fig, ctx.styles[run], pts, ykey=ykey, scale=scale, name=run,
                  fmt_y=lambda val: fmt.num(val), rows=["value", "95% CI", "cycle", "n"],
                  extra=lambda p: [str(p.get("cycle")), fmt.count(p.get("n"))],
                  label_band=True)
        figs.append(fig)
        titles.append(f"{run} · {ytitle}")
    return figs, titles


VS_PREV_WHY = ("no vs-previous scores in the selected runs",
               "each mini-eval logs it when the run has a previous checkpoint "
               "(eval.include_prev)",
               "bgrl-run <run file>  (eval.enabled = true)")


def streak_text(st: Mapping[str, Any] | None) -> str:
    """'below 1 for 4 evals' when the vs-prev streak is flagged (upper CI < 1
    at each of the last STREAK_MIN+ evals), else ''."""
    if not st or not st.get("flagged"):
        return ""
    return f"below 1 for {st['streak']} evals in a row"


def vs_prev_panels(ctx: PanelCtx, x: str) -> tuple[list[dict], list[str]]:
    """Per table size N > 2: the newest checkpoint vs its predecessor
    (strength['vs_prev_n']; fair share, 1.0 = as strong), runs overlaid on
    one scale per N; the streak flag in the title."""
    sids: dict[str, Any] = {}
    for run in ctx.runs:
        for sid, a in ((ctx.views[run].strength or {}).get("vs_prev_n") or {}).items():
            sids.setdefault(sid, a.get("n"))
    figs, titles = [], []
    for sid in sorted(sids, key=lambda s: _n_order(sids[s])):
        fig = base.figure(x=x, y_title="fair share vs previous", scale=sid)
        flags, ceiling = [], None
        for run in ctx.runs:
            v = ctx.views[run]
            a = ((v.strength or {}).get("vs_prev_n") or {}).get(sid)
            if not a:
                continue
            ceiling = a.get("ceiling") if ceiling is None else ceiling
            s2c = _step2cycle(v)
            pts = []
            for p in a.get("points") or []:
                if p.get("score") is None:
                    continue
                q = dict(p)
                q["x"] = q.get("step") if x == "step" else (q.get("cycle") or
                                                            s2c.get(q.get("step")))
                if q["x"] is not None:
                    pts.append(q)
            if pts:
                estimates(fig, ctx.styles[run], pts, ykey="score", scale=sid, name=run,
                          fmt_y=lambda val: fmt.num(val),
                          rows=["score", "95% CI", "previous", "games"],
                          extra=lambda p: [fmt.step(p.get("prev_step")),
                                           fmt.count(p.get("n_games"))],
                          label_band=False)
            st = streak_text(a.get("streak"))
            if st:
                flags.append(f"{run} {st}" if len(ctx.runs) > 1 else st)
        if not fig["data"]:
            continue
        _hline(fig, 1.0, "as strong as previous", key="fair share (1.0)")
        if isinstance(ceiling, (int, float)):
            _hline(fig, ceiling, f"ceiling {fmt.num(ceiling)}", dash="dash", key="ceiling")
        figs.append(fig)
        titles.append(" · ".join([f"{_n_label(sids[sid])} · newest vs previous checkpoint",
                                  *flags]))
    return figs, titles


def rank_panels(ctx: PanelCtx, x: str) -> tuple[list[dict], list[str]]:
    """Per table size N > 2 the mini-eval's logged rank score vs the previous
    checkpoint (strength['vs_prev_rank']; 0.5 = even), runs overlaid."""
    by_run = {run: (ctx.views[run].strength or {}).get("vs_prev_rank") or {} for run in ctx.runs}
    sids = {sid: a["n"] for per in by_run.values() for sid, a in per.items()}
    figs, titles = [], []
    for sid in sorted(sids, key=sids.get):
        fig = base.figure(x=x, y_title="rank score vs previous", scale=sid)
        for run in ctx.runs:
            pts = [{**p, "x": p.get(x)} for p in (by_run[run].get(sid) or {}).get("points", [])
                   if p.get(x) is not None]
            if pts:
                estimates(fig, ctx.styles[run], pts, ykey="score", scale=sid, name=run,
                          fmt_y=lambda val: fmt.num(val),
                          rows=["rank score", "95% CI", "previous", "games", "deals"],
                          extra=lambda p: [fmt.step(p.get("prev_step")),
                                           fmt.count(p.get("n_games")),
                                           fmt.count(p.get("n_groups")) +
                                           (f" ({p['note']})" if p.get("note") else "")],
                          label_band=False)
        if not fig["data"]:
            continue
        _hline(fig, 0.5, "even", key="even (0.5)")
        figs.append(fig)
        titles.append(f"{_n_label(sids[sid])} · rank score vs previous")
    return figs, titles


@panel("strength", "vs_prev")
def strength_vs_prev(ctx: PanelCtx) -> dict:
    """2-seat runs: the score as logged (one panel per run). N > 2: the
    newest's N-1 seats vs the previous checkpoint from the mini ledgers,
    one panel per N, then the logged rank score per N."""
    x = _x_of(ctx)
    figs, titles = vs_prev_panels(ctx, x)
    fr, tr = rank_panels(ctx, x)
    figs, titles = figs + fr, titles + tr
    f2, t2 = _simple_figs(ctx, "vs_prev", "score", lambda r, s: f"vs_prev:{r}",
                          "score vs previous checkpoint (2 seats, as logged)", x)
    figs, titles = figs + f2, titles + t2
    if not figs:
        return _unsupported(ctx, x) or empty(*VS_PREV_WHY, x=x)
    return _legend(_stack(figs, titles, PANEL_H, x, xr=_page_x(ctx, x)))


@panel("strength", "coop")
def strength_coop(ctx: PanelCtx) -> dict:
    return _simple(ctx, "coop", "mean", lambda r, s: s["coop_scale"],
                   "mean primary return", "no coop scores (cooperative games only)")


CONTEXT_GAP_HELP = [helptext.ui("strength.context_gap")]


def context_gaps(ctx: PanelCtx) -> dict[tuple[str, str], dict[str, dict]]:
    """(anchor, N) -> run -> dash.strength.context_gap series; each run uses
    its headline anchor (the strongest bot, as on its Runs card)."""
    from bgrl.dash.strength import context_gap
    from bgrl.dash.views.runs import headline_anchor
    out: dict[tuple[str, str], dict[str, dict]] = {}
    for run in ctx.runs:
        anchors = (ctx.views[run].strength or {}).get("anchors") or {}
        head = headline_anchor(anchors)
        if not head:
            continue
        for n, g in context_gap(anchors, head).items():
            out.setdefault((head, str(n)), {})[run] = g
    return out


@panel("strength", "context_gap")
def strength_context_gap(ctx: PanelCtx) -> dict:
    """Clones vs bot minus learner among bots, one panel per (anchor, N),
    runs overlaid. No alarm."""
    x = _x_of(ctx)
    gaps = context_gaps(ctx)
    figs, titles = [], []
    for (anchor, n) in sorted(gaps, key=lambda k: (_n_order(k[1]), k[0])):
        scale = scales.context_gap(anchor, n)
        fig = base.figure(x=x, y_title="clones − learner (fair share)", scale=scale)
        for run, g in gaps[(anchor, n)].items():
            s2c = _step2cycle(ctx.views[run])
            pts = []
            for p in g["points"]:
                q = dict(p)
                q["x"] = q["step"] if x == "step" else (q.get("cycle") or s2c.get(q["step"]))
                if q["x"] is not None:
                    pts.append(q)
            if pts:
                estimates(fig, ctx.styles[run], pts, ykey="gap", scale=scale, name=run,
                          fmt_y=lambda val: fmt.num(val),
                          rows=["gap", "95% CI", "clones", "learner"],
                          extra=lambda p: [fmt.num(p.get("clones")), fmt.num(p.get("learner"))],
                          label_band=False)
        if not fig["data"]:
            continue
        _hline(fig, 0.0, "no gap", key="no gap (0)")
        figs.append(fig)
        titles.append(f"{_n_label(n)} · clones vs {anchor} − learner among bots")
    if not figs:
        return empty("no context gap in the selected runs",
                     "it needs the clones-vs-bot score and the learner-among-bots score at the "
                     "same table size (a run that pools table sizes has none)", x=x)
    return _legend(_stack(figs, titles, PANEL_H, x, xr=_page_x(ctx, x)))


def anchor_dots_fig(ctx: PanelCtx, table: list[dict[str, Any]]) -> dict:
    """The latest anchor scores as a dot plot, rows = anchor x N, one dot +
    CI per run (figures.dotplot); the full table sits below it,
    folded."""
    from bgrl.dash.figures.dotplot import anchor_dots
    return anchor_dots(table, list(ctx.runs), ctx.styles)


@payload("strength", "summary")
def summary(ctx: PanelCtx) -> dict:
    """What applies per run: refit cycle, pooled label, outcome, panels."""
    runs = []
    for run in ctx.runs:
        s = ctx.views[run].strength or {}
        ref = s.get("refit") or {}
        pans = []
        if ref.get("checkpoints") or s.get("asof"):
            pans.append("elo")
        if s.get("anchors"):
            pans.append("anchors")
        if s.get("vs_prev") or s.get("vs_prev_n") or s.get("vs_prev_rank"):
            pans.append("vs_prev")
        if s.get("coop"):
            pans.append("coop")
        if (s.get("roles") or {}).get("anchors"):          # GameModule.role_of
            pans.append("roles")
        runs.append({"run": run, "outcome": s.get("outcome"), "ns": s.get("ns"),
                     "unsupported": s.get("unsupported"),
                     "pooled_over_n": bool(s.get("pooled_over_n")),
                     "refit_cycle": ref.get("cycle"), "anchor": ref.get("anchor"),
                     "n_checkpoints": len(ref.get("checkpoints") or []),
                     "n_anchor_series": len(s.get("anchors") or {}),
                     "trend": (ref.get("trend") or {}).get("verdict"), "panels": pans,
                     # N > 2 vs-previous series and their streak flags
                     "vs_prev_n": {_n_label(a.get("n")): streak_text(a.get("streak"))
                                   for a in (s.get("vs_prev_n") or {}).values()},
                     # N > 2 rank scores the mini-eval logged
                     "vs_prev_rank": [_n_label(a["n"]) for a in
                                      (s.get("vs_prev_rank") or {}).values()]})
    g = anchor_grid(ctx)
    # the context gap applies when any run has a per-N pair
    with_gap = {run for per_run in context_gaps(ctx).values() for run in per_run}
    for r in runs:
        if r["run"] in with_gap:
            r["panels"].append("context_gap")
    table = anchor_table(ctx)
    out = {"runs": runs, "help": {**HELP, "context_gap": CONTEXT_GAP_HELP},
           "anchor_table": table, "anchor_dots": anchor_dots_fig(ctx, table),
           "saturated": g["saturated"],
           "anchor_grid": {"rows": [r["label"] for r in g["rows"]], "cols": g["cols"],
                           "header": g["header"]},
           "panels": sorted({p for r in runs for p in r["panels"]},
                            key=["elo", "anchors", "roles", "context_gap", "vs_prev",
                                 "coop"].index)}
    if "roles" in out["panels"]:          # only for games with role_of
        from bgrl.dash.roles import role_table
        out["role_table"] = role_table(ctx.views, ctx.runs)
        out["help"]["roles"] = ROLES_HELP
    return out


ROLES_HELP = [helptext.ui("strength.roles")]


__all__ = ["anchor_grid", "anchor_table", "strength_elo", "strength_anchors", "strength_vs_prev", "strength_coop", "summary",
           "HELP", "elo_one", "strength_context_gap", "context_gaps", "vs_prev_panels",
           "rank_panels", "streak_text"]

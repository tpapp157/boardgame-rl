"""Game tab and declared panels.

  game/page?runs=a[,b]     per game module of the runs: the integration
                           checklist (dash.decl.Decl.checklist), a declaration
                           error when GameHooks.dash is invalid, the declared
                           panels of tab 'game' (ids; the page fetches each
                           figure), the panel promoted to Health (at most one),
                           and the declared metrics / figures per run (names
                           only: each card fetches game/declared).
  game/declared?runs=a&kind=metrics|figures&name=
                           one declared function's result (rows | Plotly dict |
                           SVG) or {state: computing}; run off the request
                           thread by the core's DeclRunner (dash.decl) on a
                           DeclCtx v2, with the declaration's timeout_s
                           (default 20 s: then state timed_out and a card-level
                           error), errors isolated in the card, cached by
                           (run, name, cycle count, ref, generation).
  figure game/panel?runs=&id=<panel id>
                           one declared panel: its series globs matched in the
                           runs' key catalogues; kind line | area | stacked |
                           bar | heatmap | table | stat; split_by mapped onto
                           the catalogue's dimensions (num_players through the
                           families' table sizes); x step | cycle | time
                           (hours since the run's first round); thresholds as
                           labelled lines. A per_seat_share key (labels kind)
                           is drawn as share x N with a fair-share line at 1.
                           A glob matching nothing explains itself with the
                           closest keys.
Passive helpers for Health POLICY (declared 'passive' moves): passive share per
phase from action_mix, decisions per game and margin vs bots per seating entry.
Torch-free.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Mapping, Sequence

import numpy as np

from bgrl.dash import decl as D
from bgrl.dash import fmt, helptext, theme
from bgrl.dash.figures import layout as lay
from bgrl.dash.figures import base, multiples, series
from bgrl.dash.panels import PanelCtx, empty, panel
from bgrl.dash import series as S
from bgrl.dash.views import payload
from bgrl.play.httpcore import HttpError

SPLIT_DIM = S.SPLIT_DIM             # declared split_by -> logged dimension (dash.series)
MAX_SERIES = 24
HELP = {k: helptext.ui(f"game.{k}") for k in (       # text: bgrl.dash.helptext
    "checklist", "panels", "metrics", "figures")}


# ---- declarations of the selected runs -------------------------------------------------------
def decl_of(v: Any) -> D.Decl:
    d = getattr(v, "decl", None)
    return d if d is not None else D.decl_for(getattr(getattr(v, "meta", None), "game", None))


def keys_of(v: Any) -> list[str]:
    return list(((v.tables or {}).get("keys") or {}).get("key") or [])


def panel_index(ctx: PanelCtx) -> "OrderedDict[str, tuple[Any, list[str]]]":
    """{panel id: (PanelDecl, [runs whose game declares it])}, first module first."""
    out: "OrderedDict[str, tuple[Any, list[str]]]" = OrderedDict()
    for r in ctx.runs:
        for p in decl_of(ctx.views[r]).dash.panels:
            if p.id in out:
                out[p.id][1].append(r)
            else:
                out[p.id] = (p, [r])
    return out


def promoted(ctx: PanelCtx) -> tuple[Any | None, list[str]]:
    """The one panel promoted to Health (tab 'health'); extra ones are
    named in the notes, not drawn there."""
    hp = [(p, rs) for p, rs in panel_index(ctx).values() if p.tab == "health"]
    if not hp:
        return None, []
    notes = [f"panel {p.id!r} also asks for the Health tab; only {hp[0][0].id!r} is shown "
             f"there (it stays on the Game tab)" for p, _ in hp[1:]]
    return hp[0][0], notes


# ---- series of one key ----------------------------------------------------------------------
def _x_map(v: Any, x: str) -> dict[int, float]:
    cyc = (v.tables or {}).get("cycles") or {}
    if x == "time":
        ts = [(c, t) for c, t in zip(cyc.get("cycle", []), cyc.get("ts_round", []))
              if S.ok(t)]
        t0 = min((t for _c, t in ts), default=None)
        return {c: (t - t0) / 3600.0 for c, t in ts} if t0 is not None else {}
    return {c: (c if x == "cycle" else s) for c, s in zip(cyc.get("cycle", []),
                                                         cyc.get("step", [])) if s is not None}


def _remap(pts: Sequence[tuple], xm: Mapping[int, float]) -> list[tuple]:
    return [(c, xm[c], val) for c, _x, val in pts if c in xm]


def _n_of(level: str, fam_n: Mapping[str, int]) -> int | None:
    if level in fam_n:
        return int(fam_n[level])
    s = str(level).rstrip("p")
    return int(s) if s.isdigit() else None


def levels(v: Any, key: str, split: str) -> dict[str, list[tuple]]:
    """{level: [(cycle, step, value)]} of one key under a split ('' = none)."""
    if split == "none":
        pts = S.key_pts(v, key, "step")
        return {"": pts} if pts else {}
    if split == "num_players":
        for dim in ("num_players", "players"):
            got = S.dim_pts(v, key, dim, "step")
            # a degenerate split (every value None: a summary_splits key the
            # specs do not set) says nothing; fall through to the families
            if got and set(got) - {"None", ""}:
                return {f"{lv}p" if str(lv).isdigit() else lv: p for lv, p in got.items()}
        fams = S.dim_pts(v, key, "family", "step")
        fam_n = S.family_n(v)
        if fams and fam_n:
            games = S.dim_pts(v, "per_family.games", "family")
            return S.by_n(fams, fam_n, games)
        return {}
    return S.dim_pts(v, key, SPLIT_DIM.get(split, split), "step")    # or a declared fanout dim


def share_scale(v: Any, key: str, level: str, label: Any) -> int | None:
    """N for a per_seat_share key's level (share x N: 1.0 = a fair seat),
    None when the level's table size is unknown."""
    if label is None or getattr(label, "kind", None) != "per_seat_share":
        return None
    n = _n_of(level, S.family_n(v)) if level else None
    if n is None and not level:
        ns = (v.strength or {}).get("ns") or []
        n = ns[0] if len(ns) == 1 else None
    return n


# ---- the panel figure ----------------------------------------------------------------------
def _name(key: str, label: Any, level: str, many_keys: bool) -> str:
    base_ = (label.label if label is not None and label.label else key) if many_keys or \
        not level else ""
    return " · ".join(b for b in (base_, level) if b) or key


def build_panel(ctx: PanelCtx, p: Any) -> dict:
    x = p.x if p.x in ("step", "cycle", "time") else "step"
    x_title = {"step": "training step", "cycle": "cycle", "time": "hours since the first round"}[x]
    all_keys = sorted({k for r in ctx.runs for k in keys_of(ctx.views[r])})
    matched = D.match(p.series, all_keys)
    hit = sorted({k for ks in matched.values() for k in ks})
    if not hit:
        sug = sorted({s for g in p.series for s in D.suggest(g, all_keys)})
        return empty(f"no metric key matches {', '.join(p.series)}",
                     ("did you mean " + ", ".join(sug) + "?") if sug else
                     "check the glob against the Curves picker",
                     "bgrl-dash panels --check --game <pkg>", x=x)
    lines: list[dict] = []                    # {run, key, level, name, x, y, cycle, unit}
    for r in ctx.runs:
        v = ctx.views[r]
        d = decl_of(v)
        xm = _x_map(v, x)
        for k in hit:
            lab = D.label_for(k, d)
            for lv, pts in levels(v, k, p.split_by).items():
                pts = _remap(pts, xm)
                if not pts:
                    continue
                n = share_scale(v, k, lv, lab)
                lines.append({"run": r, "key": k, "level": lv, "label": lab,
                              "name": _name(k, lab, lv, len(hit) > 1),
                              "x": [q[1] for q in pts],
                              "y": [q[2] * n if n else q[2] for q in pts],
                              "cycle": [q[0] for q in pts], "n": n,
                              "unit": (lab.unit if lab is not None else "")})
    if not lines:
        return empty(f"{', '.join(hit)} {'has' if len(hit) == 1 else 'have'} no values"
                     + ("" if p.split_by == "none" else f" split by {p.split_by}"),
                     "the key may be logged without that split, or not yet", x=x)
    lines = lines[:MAX_SERIES]
    if p.kind in ("table", "stat"):
        return _table_panel(p, lines, x)
    xq = "step" if x == "time" else x
    # one x range with the page's other charts; time has no shared axis
    xr = S.x_range(ctx, x) if x in ("step", "cycle") else None
    t = theme.tokens()
    figs, titles = [], []
    groups = ([("", lines, {})] if p.kind in ("bar", "heatmap") else _facets(ctx, p, lines))
    for title, lns, dmap in groups:
        # the scale is per METRIC: only the facets of one
        # metric (its split values) may share a y axis. A declared `scale`
        # means "share deliberately"; combine()'s range guard still keeps a
        # panel from being flattened by another 1000x its size.
        mkeys = sorted({ln["key"] for ln in lns})
        scale = p.scale or (f"panel:{p.id}:{mkeys[0]}" if len(mkeys) == 1 else f"panel:{p.id}")
        f = base.figure(x=xq, x_title=x_title, y_title=_y_title(lns), scale=scale)
        if len(groups) > 1:
            f["meta"]["plot_px"] = multiples.panel_plot_px(FACET_H)
            f["meta"]["defer_labels"] = True          # placed by combine (shared y)
        if p.kind == "bar":
            _bars(f, ctx, lns, scale)
        elif p.kind == "heatmap":
            _heatmap(f, lns)
            f["layout"]["hovermode"] = "closest"
        elif p.kind == "stacked":
            _stacked(f, ctx, p, lns, scale)
        else:
            if xr:
                f["layout"]["xaxis"]["range"] = xr
            _lines(f, ctx, p, lns, scale, dmap)
            lay.key_dashes(f, dmap)
        if any(ln["n"] for ln in lns):
            _hline(f, 1.0, "fair share", t)
            lay.add_key(f, "dotted", "fair share (share x N = 1)")
        for th in p.thresholds:
            val = th["value"] if isinstance(th, Mapping) else th
            lab = th.get("label") if isinstance(th, Mapping) else None
            _hline(f, float(val), lab or fmt.num(val), t)
        # runs never get a legend, here too: the run bar and the end
        # labels name them; split values are facets or a dash in the key
        figs.append(base.finalize(f, ctx.styles, header=title or p.title or p.id))
        titles.append(title)
    fig = figs[0] if len(figs) == 1 else multiples.combine(figs, titles=titles,
                                                           panel_height=FACET_H)
    fig["meta"]["panel"] = p.id
    if len(hit) < sum(len(ks) for ks in matched.values()) or len(lines) == MAX_SERIES:
        fig["meta"].setdefault("notes", []).append(f"at most {MAX_SERIES} series")
    misses = [g for g, ks in matched.items() if not ks]
    if misses:
        fig["meta"].setdefault("notes", []).append(
            "no key matches " + ", ".join(misses))
    return fig


FACET_H = 150                     # one small multiple of a declared panel


def _facets(ctx: PanelCtx, p: Any, lines: list[dict]) -> list[tuple[str, list[dict], dict]]:
    """[(title, lines, dash map)]: the panel's split dimensions as facets.
    Every matched metric is its own panel; the split (N, family, phase,
    ...) shares a panel with dash keyed by its VALUE for <= 3 values, else
    every value is a panel too, titled value first ('3p · pot size'). A stacked
    panel stacks one run's levels: one panel per run."""
    if p.kind == "stacked":
        runs = list(dict.fromkeys(ln["run"] for ln in lines))
        return [(r if len(runs) > 1 else "", [ln for ln in lines if ln["run"] == r], {})
                for r in runs]
    keys = list(dict.fromkeys(ln["key"] for ln in lines))
    lvls = sorted({ln["level"] for ln in lines if ln["level"]}, key=lay.natural_key)
    facet_lv = lay.needs_facets(lvls)
    out = []
    for k in keys:
        lk = [ln for ln in lines if ln["key"] == k]
        lab = lk[0]["label"]
        name = (lab.label if lab is not None and lab.label else k) if len(keys) > 1 else ""
        if facet_lv:
            for lv in lvls:
                ll = [ln for ln in lk if ln["level"] == lv]
                if ll:
                    out.append((" · ".join(b for b in (lv, name) if b), ll, {}))
        else:
            out.append((name, lk, lay.dash_map(ln["level"] for ln in lk)))
    return out


def _y_title(lines: Sequence[Mapping[str, Any]]) -> str:
    units = sorted({ln["unit"] for ln in lines if ln["unit"]})
    if all(ln["n"] for ln in lines):
        return "share x N"
    return units[0] if len(units) == 1 else ""


def _hline(fig: dict, y: float, label: str, t: Mapping[str, Any]) -> None:
    fig["layout"]["shapes"].append({
        "type": "line", "xref": "paper", "x0": 0, "x1": 1, "yref": "y", "y0": y, "y1": y,
        "layer": "below", "line": {"color": t["text2"], "width": 1, "dash": "dot"}})
    lay.queue_label(fig, y, label)


def _cd(p: Any, ln: Mapping[str, Any]) -> list[list[str]]:
    unit = f" {ln['unit']}" if ln["unit"] else ""
    return [[fmt.num(y) + unit, str(c), fmt.step(x) if p.x == "step" else fmt.num(x)]
            for x, y, c in zip(ln["x"], ln["y"], ln["cycle"])]


def _lines(fig: dict, ctx: PanelCtx, p: Any, lines: list[dict], scale: str,
           dmap: Mapping[str, str]) -> None:
    """Colour = run, dash = the split VALUE (dmap, layout.dash_map; never a
    series' position in its run). No legend: runs are named by the run bar
    and the end labels, a dash by the encoding key."""
    for ln in lines:
        st = ctx.styles[ln["run"]]
        tr = series.line(fig, style=st, x=ln["x"], y=ln["y"],
                         name=f"{ln['run']} · {ln['name']}", scale=scale,
                         hover_rows=["value", "cycle", p.x], customdata=_cd(p, ln))
        tr["line"]["dash"] = dmap.get(ln["level"], "solid")
        tr["meta"]["split"] = ln["level"]
        if p.kind == "area":
            tr["fill"] = "tozeroy"
            tr["fillcolor"] = theme.rgba(st.colour, theme.tokens()["area_opacity"])


def _stacked(fig: dict, ctx: PanelCtx, p: Any, lines: list[dict], scale: str) -> None:
    """One run's levels stacked in the run's colour (lighter fill per level,
    natural order); each band is named by a gutter label at its last value,
    placed with the panel's other labels (layout.place_gutter)."""
    lns = sorted(lines, key=lambda ln: lay.natural_key(ln["level"] or ln["name"]))
    cum: dict[float, float] = {}
    k = max(1, len(lns))
    for i, ln in enumerate(lns):
        st = ctx.styles[ln["run"]]
        tr = series.line(fig, style=st, x=ln["x"], y=ln["y"],
                         name=f"{ln['run']} · {ln['name']}", scale=scale,
                         hover_rows=["value", "cycle", p.x], customdata=_cd(p, ln))
        tr["stackgroup"] = ln["run"]
        tr["fillcolor"] = theme.rgba(st.colour, 0.55 - 0.4 * i / k)
        tr["meta"]["role"] = "stack"                   # a part, not the run's line
        tr["meta"]["split"] = ln["level"]
        top = None
        for x, y in zip(ln["x"], ln["y"]):
            if y is not None:
                cum[x] = cum.get(x, 0.0) + y
                top = (x, cum[x], y)
        if top is not None:
            lay.queue_label(fig, top[1] - top[2] / 2, ln["name"])
    lay.add_key(fig, "band", "stacked parts (named on the right)")


def _bars(fig: dict, ctx: PanelCtx, lines: list[dict], scale: str) -> None:
    by_run: dict[str, list[dict]] = {}
    for ln in lines:
        by_run.setdefault(ln["run"], []).append(ln)
    for r, lns in by_run.items():
        base.add(fig, {"type": "bar", "name": r, "x": [ln["name"] for ln in lns],
                       "y": [ln["y"][-1] for ln in lns],
                       "marker": {"color": ctx.styles[r].colour},
                       "hovertemplate": "%{x}: %{y}<extra>" + r + "</extra>"},
                 scale=scale, run=r, role="bar")
    fig["layout"]["xaxis"].update(type="category", title={"text": "latest value"})
    fig["layout"]["barmode"] = "group"


def _heatmap(fig: dict, lines: list[dict]) -> None:
    run = lines[0]["run"]
    lns = [ln for ln in lines if ln["run"] == run]
    xs = sorted({x for ln in lns for x in ln["x"]})
    z = [[dict(zip(ln["x"], ln["y"])).get(x) for x in xs] for ln in lns]
    seq = theme.tokens()["sequential"]
    base.add(fig, {"type": "heatmap", "x": xs, "y": [ln["name"] for ln in lns], "z": z,
                   "colorscale": [[i / (len(seq) - 1), c] for i, c in enumerate(seq)],
                   "colorbar": {"thickness": 12},
                   "hovertemplate": "%{y} @ %{x}: %{z}<extra></extra>"}, role="heatmap")
    fig["layout"]["yaxis"].update(type="category", automargin=True)
    fig["meta"]["heatmap_run"] = run


SPARK_MAX = 40                    # sparkline points in a wide table cell


def wide_table(lines: Sequence[Mapping[str, Any]], x: str = "step") -> dict:
    """A table panel gone wide: rows = series, columns =
    run, each cell the latest value and a sparkline of the last SPARK_MAX
    values; a run without the series reads '–'."""
    runs = list(dict.fromkeys(ln["run"] for ln in lines))
    by: "OrderedDict[str, dict]" = OrderedDict()
    for ln in lines:
        y = [float(v) for v in ln["y"] if v is not None and np.isfinite(v)]
        unit = f" {ln['unit']}" if ln["unit"] else ""
        row = by.setdefault(ln["name"], {"series": ln["name"], "cells": {}})
        row["cells"][ln["run"]] = {
            "latest": (fmt.num(y[-1]) + unit) if y else "–",
            "at": "" if not ln["x"] else
            fmt.step(ln["x"][-1]) if x == "step" else fmt.num(ln["x"][-1]),
            "spark": [round(v, 6) for v in y[-SPARK_MAX:]]}
    return {"runs": runs, "rows": list(by.values())}


def _table_panel(p: Any, lines: list[dict], x: str) -> dict:
    rows = []
    for ln in lines:
        y = [v for v in ln["y"] if v is not None and np.isfinite(v)]
        rows.append({"run": ln["run"], "series": ln["name"],
                     "latest": fmt.num(y[-1]) + (f" {ln['unit']}" if ln["unit"] else "")
                     if y else "–",
                     "mean": fmt.num(float(np.mean(y))) if y else "–",
                     "min": fmt.num(min(y)) if y else "–", "max": fmt.num(max(y)) if y else "–",
                     "n": len(y), "at": fmt.step(ln["x"][-1]) if x == "step" and ln["x"]
                     else fmt.num(ln["x"][-1]) if ln["x"] else ""})
    fig = base.figure(x="step")
    fig["meta"]["panel"] = p.id
    fig["meta"]["table" if p.kind == "table" else "stat"] = rows
    if p.kind == "table":
        fig["meta"]["wide"] = wide_table(lines, x)
    return fig


@panel("game", "panel")
def panel_figure(ctx: PanelCtx) -> dict:
    pid = ctx.p("id")
    idx = panel_index(ctx)
    if not pid or pid not in idx:
        raise HttpError("not_found", f"no declared panel {pid!r} for these runs",
                        {"what": "panel"})
    p, runs = idx[pid]
    sub = PanelCtx(ctx.app, runs, {r: ctx.views[r] for r in runs}, ctx.params,
                   {r: ctx.styles[r] for r in runs})
    fig = build_panel(sub, p)
    fig["meta"]["title"] = p.title or p.id
    fig["meta"]["help"] = p.help
    return fig


# ---- metrics and figures (off the request thread) ---------------------------------------------
FN_FIG_MAX_H = 320                # declared figure without its own height
DECL_WAIT_S = 0.25               # a served request waits this long before answering "computing"


def served(app: Any) -> bool:
    """A refresher serves the page (DashCore.serving()): declared calls are
    answered "computing" and polled; otherwise they are waited for."""
    s = getattr(app, "serving", None)
    return bool(s() if callable(s) else s)


def n_cycles(v: Any) -> int:
    return len(((v.tables or {}).get("cycles") or {}).get("cycle") or [])


def declared_key(kind: str, run: str, v: Any, name: str, ref: Any) -> tuple:
    """A declared result's cache key: (run, kind, name, decl ref, cycle
    count, declaration generation), NOT the run version: activity
    bumps between cycles re-use the result."""
    return (run, kind, name, D.fn_label(ref), n_cycles(v), D.generation())


def _shape(kind: str, name: str, res: Any) -> dict:
    """A declared function's return value -> {columns, rows} | {svg} |
    {figure}; a wrong type raises (shown as the card's error)."""
    if kind == "metrics":
        if isinstance(res, Mapping):
            res = [res]
        if not isinstance(res, list) or not all(isinstance(r, Mapping) for r in res):
            raise TypeError(f"expected a list of dict rows, got {type(res).__name__}")
        cols = list(dict.fromkeys(k for r in res for k in r))
        return {"columns": cols, "rows": [{c: _cell(r.get(c)) for c in cols} for r in res]}
    if isinstance(res, str) and res.lstrip().startswith("<svg"):
        return {"svg": res}
    if isinstance(res, Mapping) and "data" in res:
        fig = dict(res)
        lay_ = dict(fig.get("layout") or {})
        meta = dict(fig.get("meta") or {})
        # a figure without its own height gets the page's size hint (boards
        # in a row stay a row, not Plotly's 450 px default each)
        if "size" not in meta and "height" not in lay_:
            meta["size"] = {**lay.SINGLE, "max_h": FN_FIG_MAX_H}
        fig["layout"], fig["meta"] = lay_, meta
        return {"figure": fig}
    raise TypeError(f"expected a Plotly figure dict or an SVG string, got {type(res).__name__}")


def run_declared(kind: str, run: str, v: Any, name: str, ref: Any, app: Any = None, *,
                 timeout_s: float | None = None, wait: float | None = None) -> dict:
    """One declared metrics / figures function on one run, run by the
    core's DeclRunner on a DeclCtx v2 of the snapshot `v`:
    {name, run, kind, state, error, seconds, + rows / columns | figure | svg}.
    state: computing (queued or running) | done | timed_out. wait: seconds
    to wait for the result; default DECL_WAIT_S while a refresher serves
    the page, else the whole time-out (CLI, export, tests: synchronous)."""
    d = decl_of(v)
    to = float(timeout_s if timeout_s is not None else d.dash.timeout_s)
    runner = D.runner_of(app)
    cache = D.cache_of(app)
    ctx = D.DeclCtx.of(run, v)                      # the immutable snapshot, captured now
    job = runner.submit(declared_key(kind, run, v, name, ref),
                        lambda: cache.resolve(ref)(ctx), timeout_s=to,
                        label=f"{name} ({D.fn_label(ref)})", owner=(run, kind, name),
                        post=lambda res: _shape(kind, name, res))
    if wait is None:
        wait = DECL_WAIT_S if served(app) else to + 1.0
    runner.wait(job, wait)
    state = job.state if job.finished else "computing"
    out: dict[str, Any] = {"name": name, "run": run, "kind": kind, "state": state,
                           "error": job.error, "seconds": job.seconds}
    if state == "done" and job.error is None:
        out.update(job.result or {})
    elif state == "computing":
        out["timeout_s"] = to
    return out


def _cell(v: Any) -> Any:
    if isinstance(v, float):
        return fmt.num(v)
    return v if isinstance(v, (int, str, bool)) or v is None else str(v)


def title_of(name: str, d: Any = None) -> str:
    """A reader's title for a declared id: the declaration's label for it
    when it has one (DashDecl.labels), else the id in words ('bet_size_heat'
    -> 'Bet size heat'). Never a hard-coded game name."""
    lab = D.label_for(name, d) if d is not None else None
    if lab is not None and getattr(lab, "label", ""):
        text = lab.label
    else:
        text = " ".join(w for w in str(name).replace(".", " ").replace("_", " ")
                        .replace("-", " ").split())
    return text[:1].upper() + text[1:] if text else str(name)


def integration(modules: Sequence[Mapping[str, Any]]) -> dict | None:
    """Two or more game modules: their integration checklists as ONE table
    (rows = check, columns = module) instead of a card each;
    `same` says every module answers every check alike. None for one module."""
    if len(modules) < 2:
        return None
    games = [m["game"] for m in modules]
    rows: "OrderedDict[str, dict]" = OrderedDict()
    for m in modules:
        for c in m["checklist"]:
            r = rows.setdefault(c["id"], {"id": c["id"], "what": c["what"], "ok": {}})
            r["ok"][m["game"]] = bool(c["ok"])
    out = [{**r, "ok": [r["ok"].get(g) for g in games]} for r in rows.values()]
    return {"modules": games, "runs": [list(m["runs"]) for m in modules], "rows": out,
            "titles": [m.get("title") or m["game"] for m in modules],
            "same": all(len(set(r["ok"])) == 1 for r in out),
            "declared": [bool(m["declared"]) for m in modules]}


@payload("game", "page")
def page(ctx: PanelCtx) -> dict:
    modules: "OrderedDict[str, dict]" = OrderedDict()
    for r in ctx.runs:
        v = ctx.views[r]
        d = decl_of(v)
        m = modules.setdefault(d.game, {"game": d.game, "runs": [], "declared": d.declared,
                                        # the reader's name of the game (DashDecl
                                        # display_name, else the GameModule
                                        # name); the module id stays
                                        "title": d.display_name or d.game,
                                        "error": d.error, "checklist": d.checklist(),
                                        "metrics": [], "figures": []})
        m["runs"].append(r)
        # the page only lists them: each card fetches game/declared
        # title / help / columns: the entry's FnDecl; no help ->
        # the page's generic game.metrics / game.figures text
        for kind in ("metrics", "figures"):
            for name in getattr(d.dash, kind):
                fd = d.dash.fn_decl(kind, name)
                m[kind].append({"name": name, "run": r, "kind": kind,
                                "title": fd.title or title_of(name, d),
                                "help": fd.help, "columns": dict(fd.columns),
                                "timeout_s": d.dash.timeout_s})
    idx = panel_index(ctx)
    prom, notes = promoted(ctx)
    mods = list(modules.values())
    return {"modules": mods, "help": HELP, "integration": integration(mods),
            "panels": [{"id": p.id, "title": p.title or title_of(p.id), "kind": p.kind,
                        "tab": p.tab, "help": p.help, "runs": rs} for p, rs in idx.values()],
            "promoted": {"id": prom.id, "title": prom.title or title_of(prom.id)}
            if prom else None,
            "notes": notes}


@payload("game", "declared")
def declared(ctx: PanelCtx) -> dict:
    """game/declared?runs=<run>&kind=metrics|figures&name=<name>: one
    declared function's result, or {state: computing}; the page polls this
    URL until the state is done or timed_out. The state joins the ETag
    ('_etag'), so the answer is never memoised while it can change."""
    kind, name = ctx.p("kind"), ctx.p("name")
    if kind not in ("metrics", "figures") or not name or len(ctx.runs) != 1:
        raise HttpError("bad_request", "game/declared needs one run, kind=metrics|figures "
                        "and name=", {"field": "kind"})
    run = ctx.runs[0]
    v = ctx.views[run]
    ref = getattr(decl_of(v).dash, kind).get(name)
    if ref is None:
        raise HttpError("not_found", f"the game of {run} declares no {kind} {name!r}",
                        {"what": "declared"})
    out = run_declared(kind, run, v, name, ref, ctx.app)
    out["_etag"] = [out["state"], out["seconds"], out["error"]]
    return out


# ---- passive (Health: Policy) ----------------------------------------------------------------
def passive_share(v: Any, x: str = "step") -> dict[str, list[tuple]]:
    """{phase: [(cycle, x, share of the phase's decisions that are passive)]}
    from action_mix, for the run's declared passive moves."""
    globs = decl_of(v).dash.passive
    if not globs:
        return {}
    mix = S.dim_pts(v, "action_mix", "move", x)
    by: dict[str, dict[int, list[float]]] = {}
    for mv, pts in mix.items():
        ph = mv.split("/", 1)[0]
        is_p = D.passive_match(mv, globs)
        for c, xv, val in pts:
            slot = by.setdefault(ph, {}).setdefault(c, [xv, 0.0, 0.0])
            slot[1] += val if is_p else 0.0
            slot[2] += val
    out = {}
    for ph, cs in sorted(by.items()):
        pts = [(c, s[0], s[1] / s[2]) for c, s in sorted(cs.items()) if s[2] > 0]
        if any(val > 0 for _c, _x, val in pts) or ph in {m.split("/", 1)[0] for m in mix
                                                         if D.passive_match(m, globs)}:
            out[ph] = pts
    return out


def entry_series(key: str) -> Any:
    def fn(v: Any, x: str) -> dict:
        if not decl_of(v).dash.passive:
            return {}
        return S.dim_pts(v, key, "entry", x)
    return fn


__all__ = ["page", "declared", "panel_figure", "build_panel", "panel_index", "promoted",
           "levels", "share_scale", "run_declared", "declared_key", "passive_share",
           "entry_series", "decl_of"]

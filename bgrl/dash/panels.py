"""Figure panels served at /api/figure/<view>/<panel> (the view modules add
theirs with @panel).

A panel is fn(ctx) -> figure dict, where ctx = PanelCtx(app, runs (ids in
the order asked), views {run: RunView}, params (query), styles). A panel
with nothing to show returns empty(why, next, command): a figure whose
meta.empty the page renders as an empty state, never a blank chart.

Base panels:
  curves/key       one logged key over training steps: ?key=&x=step|cycle
                   [&split=<dim>&value=<v>]; one line per run
  strength/refit   the latest refit's checkpoint Elo (dots + bars) with its
                   rolling median band; one panel per run (each refit is
                   its own scale)
  strength/asof    each checkpoint's Elo as of its own eval; one panel per run
  events/lane      the event lane of the runs
Torch-free.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping

from bgrl.dash import fmt, xrange
from bgrl.dash.figures import base, lane, multiples, series
from bgrl.dash.tables import parse_dims
from bgrl.play.httpcore import HttpError

PANELS: dict[tuple[str, str], Callable[["PanelCtx"], dict]] = {}


@dataclass
class PanelCtx:
    app: Any
    runs: list[str]
    views: Mapping[str, Any]
    params: Mapping[str, str]
    styles: Mapping[str, base.RunStyle]

    def p(self, name: str, default: str | None = None) -> str | None:
        v = self.params.get(name)
        return default if v in (None, "") else v


def panel(view: str, name: str):
    def deco(fn):
        PANELS[(view, name)] = fn
        return fn
    return deco


def empty(why: str, next_: str = "", command: str = "", *, x: str = "step") -> dict:
    fig = base.figure(x=x)
    fig["meta"]["empty"] = {"why": why, "next": next_, "command": command}
    return fig


@contextmanager
def narrowed(ctx: PanelCtx) -> Iterator[None]:
    """?narrow=1 (the page is under 1000 px; lib.js asks every figure AND
    every view payload with it): auto-column grids built inside lay out one
    column (figures/multiples.py NARROW). Panels and payloads both use it."""
    token = multiples.NARROW.set(ctx.p("narrow") == "1")
    try:
        yield
    finally:
        multiples.NARROW.reset(token)


def build(view: str, name: str, ctx: PanelCtx) -> dict:
    fn = PANELS.get((view, name))
    if fn is None:
        raise HttpError("not_found", f"no panel {view}/{name}", {"what": "panel"})
    with narrowed(ctx):
        fig = fn(ctx)
    # the x range control: ?xr=N keeps the last N cycles
    fig = xrange.apply(fig, ctx.views, ctx.runs, ctx.params)
    xr = ctx.p("xr", "")
    fig["layout"]["uirevision"] = f"{view}/{name}/{ctx.p('key', '')}" + (f"/xr{xr}" if xr else "")
    return fig


def _x_of(ctx: PanelCtx) -> str:
    x = ctx.p("x", "step")
    if x not in ("step", "cycle"):
        raise HttpError("bad_request", f"x must be step or cycle, got {x!r}", {"field": "x"})
    return x


# ---------------------------------------------------------------------------
@panel("curves", "key")
def curves_key(ctx: PanelCtx) -> dict:
    key = ctx.p("key")
    if not key:
        raise HttpError("bad_request", "curves/key needs ?key=", {"field": "key"})
    x = _x_of(ctx)
    split, value = ctx.p("split"), ctx.p("value")
    scale = None
    fig = base.figure(x=x, y_title=key, uirevision="")
    drawn = 0
    for run in ctx.runs:
        t = ctx.views[run].tables or {}
        cat = t.get("keys") or {}
        if key not in (cat.get("key") or []):
            continue
        i = cat["key"].index(key)
        src = cat["source"][i]
        scale = scale or cat["scale"][i]
        if split:
            d = t["dims"]
            pts = [(d["cycle"][j], d["step"][j], d["value"][j])
                   for j in range(len(d["key"])) if d["key"][j] == key
                   and parse_dims(d["dims"][j]).get(split) == value]
        else:
            cyc = t["cycles"]
            if key not in cyc:
                continue
            stepcol = "step_epoch" if src == "epoch" else "step_round"
            pts = [(c, s, v) for c, s, v in zip(cyc["cycle"], cyc[stepcol], cyc[key])
                   if v is not None]
        if not pts:
            continue
        xs = [p[0] if x == "cycle" else p[1] for p in pts]
        cd = [[fmt.num(p[2]), str(p[0]), fmt.step(p[1])] for p in pts]
        st = ctx.styles[run]
        fork = ctx.views[run].meta.fork_step if x == "step" else None
        series.line(fig, style=st, x=xs, y=[p[2] for p in pts], scale=scale,
                    hover_rows=[key, "cycle", "step"], customdata=cd, fork_x=fork)
        drawn += 1
    if not drawn:
        return empty(f"no run in the selection logs '{key}'" +
                     (f" split by {split}={value}" if split else ""),
                     "pick another key from the key tree", x=x)
    return base.finalize(fig, ctx.styles)


def _per_run(ctx: PanelCtx, build_one: Callable[[str], dict | None], titles: str) -> dict:
    figs, names = [], []
    for run in ctx.runs:
        f = build_one(run)
        if f is not None:
            figs.append(base.finalize(f, ctx.styles))
            names.append(f"{run} {titles}")
    if not figs:
        return empty("no mini-eval yet in the selected runs",
                     "the first mini-eval runs after a run's first training cycle",
                     "bgrl-run <run file>  (eval.enabled = true)")
    return figs[0] if len(figs) == 1 else multiples.combine(figs, titles=names)


@panel("strength", "refit")
def strength_refit(ctx: PanelCtx) -> dict:
    def one(run: str) -> dict | None:
        s = ctx.views[run].strength or {}
        ref = s.get("refit")
        pts = [p for p in (ref or {}).get("checkpoints") or [] if p.get("elo") is not None]
        if not pts:
            return None
        fig = base.figure(y_title=f"Elo vs {ref.get('anchor')}", scale=ref["scale"])
        st = ctx.styles[run]
        xs = [p["step"] for p in pts]
        series.rolling_band(fig, style=st, x=xs, y=[p["elo"] for p in pts],
                            scale=ref["scale"])
        series.dots_ci(fig, style=st, x=xs, y=[p["elo"] for p in pts],
                       lo=[p["lo"] if p["lo"] is not None else float("nan") for p in pts],
                       hi=[p["hi"] if p["hi"] is not None else float("nan") for p in pts],
                       scale=ref["scale"], hover_rows=["Elo", "95% CI", "step", "games"],
                       customdata=[[fmt.elo(p["elo"], p.get("bound")),
                                    fmt.ci(p["lo"], p["hi"], fmt.elo), fmt.step(p["step"]),
                                    fmt.count(p.get("games"))] for p in pts])
        return fig
    return _per_run(ctx, one, "(refit)")


@panel("strength", "asof")
def strength_asof(ctx: PanelCtx) -> dict:
    def one(run: str) -> dict | None:
        s = ctx.views[run].strength or {}
        pts = [p for p in s.get("asof") or [] if p.get("elo") is not None
               and p.get("step") is not None]
        if not pts:
            return None
        fig = base.figure(y_title="Elo (as of its eval)", scale=s["asof_scale"])
        series.dots_ci(fig, style=ctx.styles[run], x=[p["step"] for p in pts],
                       y=[p["elo"] for p in pts],
                       lo=[p["lo"] if p["lo"] is not None else float("nan") for p in pts],
                       hi=[p["hi"] if p["hi"] is not None else float("nan") for p in pts],
                       scale=s["asof_scale"], hover_rows=["Elo", "95% CI", "cycle"],
                       customdata=[[fmt.elo(p["elo"], p.get("bound")),
                                    fmt.ci(p["lo"], p["hi"], fmt.elo), str(p["cycle"])]
                                   for p in pts])
        return fig
    return _per_run(ctx, one, "(as of)")


@panel("events", "lane")
def events_lane(ctx: PanelCtx) -> dict:
    evs = []
    for run in ctx.runs:
        e = (ctx.views[run].tables or {}).get("events") or {}
        for name, step, detail in zip(e.get("name", []), e.get("step", []),
                                      e.get("detail", [])):
            if step is not None:
                evs.append({"run": run, "kind": name, "x": step,
                            "lines": [detail] if detail else []})
    if not evs:
        return empty("no lifecycle events with a training step yet")
    return lane.event_lane(evs, ctx.runs)


__all__ = ["PANELS", "PanelCtx", "panel", "empty", "build", "narrowed"]

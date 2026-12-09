"""Cycling tab: does the policy oscillate between cycles?

Part 1, from logged data
  cycling/stats?runs=a[,b]   per run: the oscillation ranking (anchor scores
                             and every game_diag key, overall and per family /
                             split: lag-1 with block-bootstrap CI, volatility
                             index, swing, range, sparkline values), the
                             anchor-score rows with their instability ratio and
                             its reading, and 'lookback' (always None: not
                             computed).
  cycling/anchors?runs=a     the run's anchor-score series (one stacked panel
                             each), significant turns (both moves beyond 1.96
                             combined SEs) ringed
Part 2, from the probe job's per-checkpoint records (dash.recurrence)
  cycling/probe?runs=a       coverage (archived / computed / missing / pruned
                             with a record), the probe set, the job's progress,
                             the return ratio's latest reading, the contested
                             items (with their provenance from the probe set),
                             the phases, and the run's crossplay studies (the
                             pairwise figure of the newest fitted one)
  cycling/recurrence?runs=a&metric=tv|kl&phase=all|<phase>
                             checkpoint x checkpoint mean policy distance on the
                             probe set (sequential scale); checkpoints without a
                             record are blank rows / columns marked "not
                             computed" on the diagonal
  cycling/return_ratio?runs=a&phase=
                             KL(t, t-2) / KL(t, t-1) per checkpoint, 1.0 line
  POST /api/action/cycling/freeze_contested {run}
                             write the contested items as a frozen set for the
                             Gallery (a state set of dash.states: computed/sets/
                             .../contested_<run>_<step>.json; an existing file
                             is kept)
probe_summary(app, run, v) feeds the Runs card (the return ratio beside the
instability ratio). Results are cached per (run, version) / record set.
Torch-free.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from bgrl.dash import computed, cycling, fmt, helptext, jobs, jobs_probe, recurrence, theme
from bgrl.dash.figures import layout as lay
from bgrl.dash.figures import base, multiples, series
from bgrl.dash.panels import PanelCtx, empty, panel
from bgrl.dash.views import action, payload
from bgrl.play.httpcore import HttpError

_CACHE: "OrderedDict[tuple[str, int], dict]" = OrderedDict()
_CACHE_MAX = 32
SPARK_MAX = 120           # sparkline points (the last ones)


def _stats(ctx: PanelCtx, run: str) -> dict[str, Any]:
    v = ctx.views[run]
    k = (run, v.version)
    if k not in _CACHE:
        _CACHE[k] = cycling.cycling_stats(v.tables, v.strength)
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return _CACHE[k]


def _r(v: Any, d: int = 4) -> Any:
    return round(float(v), d) if isinstance(v, (int, float)) else None


def _row(r: dict[str, Any]) -> dict[str, Any]:
    y = r["y"][-SPARK_MAX:]
    out = {k: r.get(k) for k in ("id", "key", "split", "source", "label", "rank", "n",
                                  "verdict")}
    out.update({k: _r(r.get(k)) for k in ("lag1", "lag1_lo", "lag1_hi", "volatility",
                                           "swing", "rel_sd", "sd", "mean", "min", "max")})
    vol = r.get("volatility")
    out.update({"f_lag1": fmt.num(r.get("lag1"), 2) if r.get("lag1") is not None else "",
                "f_ci": fmt.ci(r.get("lag1_lo"), r.get("lag1_hi"), lambda x: f"{x:.2f}"),
                # volatility is in the series' own units per unit of lag-1: it does
                # not compare across rows, so it lives in the lag-1 tooltip
                "lag1_title": (f"volatility index {fmt.num(vol)} (SD / |lag-1|, in the "
                               f"series' units; sign of lag-1)") if vol is not None else "",
                "f_volatility": fmt.num(vol) if vol is not None else "",
                "f_swing": fmt.sig2(r.get("swing")),
                "f_range": fmt.span(r.get("min"), r.get("max"))
                if r.get("min") is not None else "",
                "spark": [_r(v, 5) for v in y]})
    out.update(q_fields(r))
    if r["source"] == "anchor":
        ins = r.get("instability")
        note = ("saturated (pinned at its ceiling)" if r.get("saturated")
                else cycling.instability_note(ins, r.get("lag1")))
        out.update({"instability": _r(ins, 3), "f_instability": fmt.num(ins, 2)
                    if ins is not None else "", "instability_note": note,
                    "saturated": r.get("saturated"), "trend": r.get("trend"),
                    "n_alternating": sum(1 for a in r.get("alternating") or [] if a)})
        out.update(reading_fields(ins, r.get("lag1"), bool(r.get("saturated"))))
    return out


# ---- the ordinal reading scale ----------------------------------------------------------
READING_SCALE = [
    {"level": 0, "word": "noise", "text": "moves like measurement noise (instability < 1.5)"},
    {"level": 1, "word": "drift", "text": "moves more than noise, steadily one way (lag-1 > 0)"},
    {"level": 2, "word": "moves more than noise", "text": "the policy moves between cycles"},
    {"level": 3, "word": "oscillating", "text": "moves well beyond noise and zigzags "
                                                "(instability >= 3, lag-1 < 0)"},
]
INSTABILITY_UNIT = "× noise SD"
INSTABILITY_BAR_MAX = 8.0          # the mini bar is full at 8 x noise SD


def reading_level(ins: float | None, lag1: float | None, saturated: bool = False) -> int | None:
    """An anchor score's place on READING_SCALE (None: no reading). Agrees
    with dash.cycling.instability_note: < 1.5 noise; lag-1 >= 0.1 drift;
    >= 3 with lag-1 <= -0.1 oscillating; anything else in between."""
    if ins is None or saturated:
        return None
    if ins < 1.5:
        return 0
    if lag1 is not None and lag1 >= cycling.MIN_EFFECT:
        return 1
    if lag1 is not None and lag1 <= -cycling.MIN_EFFECT and ins >= 3:
        return 3
    return 2


def reading_fields(ins: float | None, lag1: float | None, saturated: bool) -> dict:
    lv = reading_level(ins, lag1, saturated)
    return {"level": lv, "level_word": READING_SCALE[lv]["word"] if lv is not None else "",
            "ins_unit": f"{fmt.num(ins, 2)}{INSTABILITY_UNIT}" if ins is not None else "",
            "ins_bar": (min(1.0, max(0.0, float(ins) / INSTABILITY_BAR_MAX))
                        if ins is not None else None),
            "ins_noise": 1.0 / INSTABILITY_BAR_MAX}


def q_fields(r: Mapping[str, Any]) -> dict[str, Any]:
    """The Benjamini-Hochberg q-value column beside the lag-1 CI: p, q,
    'f_q' and its hover (method, family size, the raw verdict when the
    family adjustment overruled it)."""
    p, q = r.get("p"), r.get("q")
    title = ("Benjamini-Hochberg q over all series of this run; p from a permutation null "
             f"(cycles shuffled {cycling.N_PERM} times). A finding needs q < {cycling.Q_MAX:g}.")
    if p is not None:
        title += f" p = {p:.3g}."
    if r.get("fdr_note"):
        title += " " + r["fdr_note"] + "."
    return {"p": _r(p), "q": _r(q), "verdict_raw": r.get("verdict_raw"),
            "fdr_note": r.get("fdr_note") or "",
            "f_q": ("< 0.001" if q < 0.001 else f"{q:.3f}" if q < 0.1 else f"{q:.2f}")
            if q is not None else "", "q_title": title}


FINDINGS = ("oscillating", "oscillating?", "drifting", "drifting?")


def evidence(r: Mapping[str, Any]) -> float:
    """How far the lag-1 CI clears 0 in the verdict's direction (0 for a
    tentative verdict without a CI)."""
    lo, hi = r.get("lag1_lo"), r.get("lag1_hi")
    if r.get("verdict") == "oscillating" and hi is not None:
        return -float(hi)
    if r.get("verdict") == "drifting" and lo is not None:
        return float(lo)
    return 0.0


def order_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Findings first (oscillating / drifting, confirmed before tentative,
    by evidence, then swing), then the rest in swing order; rank_all /
    rank_main number the rows contiguously as shown with / without the
    split series."""
    def fkey(r: Mapping[str, Any]) -> tuple:
        return (r["verdict"].endswith("?"), -evidence(r), -abs(r.get("lag1") or 0.0),
                -(r.get("swing") or 0.0), r["id"])
    found = sorted((r for r in rows if r.get("verdict") in FINDINGS), key=fkey)
    rest = [r for r in rows if r.get("verdict") not in FINDINGS]
    out = found + rest
    k_all = k_main = 0
    for r in out:
        r["finding"] = r.get("verdict") in FINDINGS
        k_all += 1
        r["rank_all"] = k_all
        if r.get("split"):
            r["rank_main"] = None
        else:
            k_main += 1
            r["rank_main"] = k_main
    return out


def _named(row: dict[str, Any], vlabel: Any) -> dict[str, Any]:
    """A split row's label names its split values through the declaration
    (decl.split_label) instead of the raw 'family=3p'; `split` keeps the raw
    id."""
    if row.get("split") and row.get("source") == "game_diag":
        parts = [vlabel(*kv.split("=", 1)) if "=" in kv else kv
                 for kv in str(row["split"]).split("|")]
        row["label"] = str(row["key"])[len("game_diag."):] + f" [{', '.join(parts)}]"
    return row


@payload("cycling", "stats")
def stats_payload(ctx: PanelCtx) -> dict[str, Any]:
    runs = []
    from bgrl.dash.decl import split_namer
    vlabel = split_namer(ctx.views, ctx.runs)
    for run in ctx.runs:
        s = _stats(ctx, run)
        runs.append({"run": run, "n_cycles": s["n_cycles"],
                     "ranking": order_rows([_named(_row(r), vlabel) for r in s["ranking"]]),
                     "anchors": [_row(r) for r in s["anchors"]],
                     "lookback": None})
    return {"runs": runs, "interpret": cycling.INTERPRET,
            "min_points": cycling.MIN_POINTS, "min_ci_points": cycling.MIN_CI_POINTS,
            "reading_scale": READING_SCALE, "instability_unit": INSTABILITY_UNIT,
            "lookback": {"available": False,
                         "why": "lookback (score vs the checkpoint 1 and 2 back) needs a "
                                "study of the run's checkpoints (Studies)"}}


@panel("cycling", "anchors")
def anchors_panel(ctx: PanelCtx) -> dict:
    if not ctx.runs:
        return empty("no run selected", "pick a run")
    run = ctx.runs[0]
    s = _stats(ctx, run)
    st = ctx.styles[run]
    t = theme.tokens()
    figs, titles = [], []
    for a in s["anchors"]:
        idx = [i for i, x in enumerate(a["step"]) if x is not None]
        if not idx:
            continue
        sid = a["id"]
        fig = base.figure(y_title="score", scale=sid)
        xs = [a["step"][i] for i in idx]
        ys = [a["y"][i] for i in idx]
        lo = [a["lo"][i] if a["lo"][i] is not None else float("nan") for i in idx]
        hi = [a["hi"][i] if a["hi"][i] is not None else float("nan") for i in idx]
        cd = [[fmt.num(a["y"][i]), fmt.ci(a["lo"][i], a["hi"][i]), str(a["cycle"][i]),
               fmt.step(a["step"][i])] for i in idx]
        series.dots_ci(fig, style=st, x=xs, y=ys, lo=lo, hi=hi, scale=sid,
                       hover_rows=["score", "95% CI", "cycle", "step"], customdata=cd)
        alt = [i for i in idx if a["alternating"][i]]
        if alt:
            base.add(fig, {"type": "scatter", "mode": "markers", "name": "significant turn",
                           "x": [a["step"][i] for i in alt], "y": [a["y"][i] for i in alt],
                           "hoverinfo": "skip", "showlegend": False,
                           "marker": {"symbol": "circle-open", "size": t["marker_size"] + 8,
                                      "color": t["serious"], "line": {"width": 2}}},
                     scale=sid, run=run, role="highlight", no_smooth=True)
            lay.add_key(fig, "ring", "significant turn")
        if (a.get("points") or [{}])[0].get("scaled", True):   # 1.0 = a fair share
            fig["layout"]["shapes"].append({
                "type": "line", "xref": "paper", "x0": 0, "x1": 1, "yref": "y", "y0": 1.0,
                "y1": 1.0, "layer": "below",
                "line": {"color": t["axis"], "width": 1, "dash": "dot"}})
            lay.add_key(fig, "dotted", "fair share (1.0)")
        ins = a.get("instability")
        note = ("saturated" if a.get("saturated") else
                f"instability {fmt.num(ins, 2)} ({cycling.instability_note(ins, a.get('lag1'))})"
                if ins is not None else "instability n/a")
        l1 = f"lag-1 {fmt.num(a['lag1'], 2)}" if a.get("lag1") is not None else "lag-1 n/a"
        titles.append(f"{a['label']} · {note} · {l1}")
        figs.append(base.finalize(fig, None))
    if not figs:
        return empty(f"{run} has no anchor-score series yet",
                     "anchor scores come from the mini-eval ledgers in the run's eval folder and the "
                     "round events' vs-bots games")
    # no legend: the ring / dot / line meanings are the card's encoding key
    if len(figs) == 1:
        out = figs[0]
        out["layout"]["title"] = {"text": titles[0], "font": {"size": theme.tokens()["annot_size"]}}
        out["layout"]["margin"] = {"t": 28}
        return out
    return multiples.combine(figs, titles=titles, panel_height=140)


# ---------------------------------------------------------------------------
# part 2: probe records
HELP2 = {k: helptext.ui(f"cycling.{k}") for k in (   # text: bgrl.dash.helptext
    "recurrence", "metric", "return_ratio", "contested", "coverage")}
_PROBE_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
_REL_CACHE: "OrderedDict[tuple, Any]" = OrderedDict()


def _cache(c: OrderedDict, key: tuple, fn: Any, cap: int = 32) -> Any:
    if key in c:
        c.move_to_end(key)
        return c[key]
    c[key] = fn()
    while len(c) > cap:
        c.popitem(last=False)
    return c[key]


def _index(app: Any, run: str) -> dict[int, dict]:
    try:
        idx = app.collector.state(run).ckpts
    except (KeyError, AttributeError):
        return {}
    return {int(k): v for k, v in (idx or {}).items() if v.get("weights_hash")}


def probe_state(app: Any, run: str, v: Any) -> dict[str, Any]:
    """Coverage and records of one run (cached by version + coverage)."""
    meta = v.meta
    index = _index(app, run)
    spec = jobs_probe.current_inputs(meta, app.store)
    if spec is None:
        return {"set": None, "index": index, "ih": None, "recs": {}, "computed": [],
                "present": sorted(s for s, c in index.items() if c.get("present")),
                "missing": sorted(s for s, c in index.items() if c.get("present"))}
    ih = spec.hash
    cov = computed.coverage(app.store, index, recurrence.JOB, ih)
    key = (run, ih, tuple(sorted(s for s, ok in cov.items() if ok)),
           tuple(sorted((s, c["weights_hash"]) for s, c in index.items())))

    def build() -> dict:
        done = [s for s, ok in sorted(cov.items()) if ok]
        recs = recurrence.records(app.store, {s: index[s] for s in done}, ih)
        return {"recs": recs, "computed": sorted(recs)}
    got = _cache(_PROBE_CACHE, key, build, cap=16)
    present = sorted(s for s, c in index.items() if c.get("present"))
    return {"set": spec, "index": index, "ih": ih, "recs": got["recs"],
            "computed": got["computed"], "present": present,
            "missing": [s for s in present if s not in got["recs"]],
            "path": jobs_probe.find_probe(meta, app.store)}


def _phase(ctx: PanelCtx) -> str | None:
    p = ctx.p("phase", "all")
    return None if p == "all" else p


def _rr(st: Mapping[str, Any], phase: str | None) -> list[dict]:
    key = ("rr", tuple(st["computed"]), st["ih"], phase)
    return _cache(_REL_CACHE, key, lambda: recurrence.return_ratio(
        st["recs"], st["computed"], phase=phase))


def probe_summary(app: Any, run: str, v: Any) -> dict[str, Any] | None:
    """The Runs card's probe line: the latest return ratio with its reading
    and the coverage; None when the run has no probe record."""
    try:
        st = probe_state(app, run, v)
    except Exception:                         # a broken record never breaks the card
        return None
    if not st["recs"]:
        return None
    rr = _rr(st, None)
    last = rr[-1] if rr else None
    return {"computed": len(st["computed"]), "present": len(st["present"]),
            "missing": len(st["missing"]),
            "return_ratio": None if last is None else {
                "ratio": last["ratio"], "text": fmt.num(last["ratio"], 2),
                "word": return_word(last["ratio"]), "step": last["step"]}}


def return_word(r: float) -> str:
    return "returning (cycling)" if r < 0.8 else ("drifting" if r > 1.25 else "neither")


@payload("cycling", "probe")
def probe_payload(ctx: PanelCtx) -> dict[str, Any]:
    if len(ctx.runs) != 1:
        raise HttpError("bad_request", "cycling/probe takes one run", {"field": "runs"})
    app, run = ctx.app, ctx.runs[0]
    v = ctx.views[run]
    st = probe_state(app, run, v)
    status = jobs.read_status(app.store, run)
    job = status if status.get("run") == run else {"state": "none"}
    out: dict[str, Any] = {
        "run": run, "help": HELP2, "metrics": list(recurrence.METRICS),
        "n_present": len(st["present"]), "n_computed": len(st["computed"]),
        "n_missing": len(st["missing"]), "missing": st["missing"][:12],
        "pruned_computed": len([s for s in st["computed"] if s not in st["present"]]),
        "job": job, "lock": jobs.lock_state(app.store),
        "jobs_known": "probe" in jobs.JOBS,
        "command": jobs.shell_command(app.scope.pkg, run, ["probe"]),
        # "compute every 4th checkpoint" beside "compute all missing": the same
        # job with --stride; n = picked checkpoints still without a record
        "stride": {"k": jobs.STRIDE_DEFAULT,
                   "n": jobs.stride_missing(dict.fromkeys(st["present"]), st["computed"]),
                   "command": jobs.shell_command(app.scope.pkg, run, ["probe"],
                                                 stride=jobs.STRIDE_DEFAULT)},
        "set": None, "phases": [], "return_ratio": None, "contested": None,
        "crossplay": crossplay(app, run),
        # one shared empty state for the probe panels
        "probe_empty": None if st["recs"] else _needs_probe(ctx, run, st)["meta"]["empty"]}
    if st["set"] is not None:
        ps = jobs_probe.load_set(st["path"])
        h = ps.header
        out["set"] = {"n": len(ps), "path": str(st["path"]),
                      "own": Path(st["path"]).parent.name == "probe",
                      "from": h.get("run_id"), "created": h.get("created"),
                      "stratify": h.get("stratify"), "phases": h.get("phases")}
        out["phases"] = list(h.get("phases") or [])
    if st["recs"]:
        rr = _rr(st, None)
        if rr:
            last = rr[-1]
            recent = [p["ratio"] for p in rr[-5:]]
            out["return_ratio"] = {"latest": fmt.num(last["ratio"], 2), "step": last["step"],
                                   "word": return_word(last["ratio"]),
                                   "median5": fmt.num(float(np.median(recent)), 2),
                                   "n": len(rr), "stride": fmt.step(last["stride"])}
        con = _cache(_REL_CACHE, ("con", tuple(st["computed"]), st["ih"]),
                     lambda: recurrence.contested(st["recs"], st["computed"]))
        items = jobs_probe.load_set(st["path"]).items if st.get("path") else []
        rows = []
        for it in con["items"]:
            src = items[it["item"]] if it["item"] < len(items) else {}
            rows.append({**it, "tv_text": fmt.num(it["tv"], 2),
                         "between_text": " vs ".join(fmt.step(s) for s in it["between"]),
                         "source": (f"round {src.get('round')} · game {src.get('game_idx')} · "
                                    f"t {src.get('t')}") if src else "",
                         "family": src.get("spec_family", "")})
        out["contested"] = {"items": rows, "steps": con["steps"],
                            "steps_text": f"{fmt.step(con['steps'][0])} – "
                                          f"{fmt.step(con['steps'][-1])}" if con["steps"] else "",
                            "mean_tv": fmt.num(con.get("mean_tv"), 2)
                            if con.get("mean_tv") is not None else ""}
    # extra ETag input: the job's progress and the record set change the answer
    out["_etag"] = repr([job.get("state"), job.get("done"), job.get("updated"),
                         len(st["computed"]), st["ih"], [c["state"] for c in out["crossplay"]]])
    return out


def _labels(steps: list[int]) -> list[str]:
    return [fmt.step(s) for s in steps]


def _tagged(fn: Any) -> Any:
    """Probe panels change when records appear (no run version bump): the
    figure names the record set in meta._etag (dash.api adds it to the ETag)."""
    def wrapped(ctx: PanelCtx) -> dict:
        fig = fn(ctx)
        if ctx.runs:
            st = probe_state(ctx.app, ctx.runs[0], ctx.views[ctx.runs[0]])
            fig.setdefault("meta", {})["_etag"] = repr([st["ih"], st["computed"]])
        return fig
    wrapped.__name__ = fn.__name__
    wrapped.__doc__ = fn.__doc__
    return wrapped


@panel("cycling", "recurrence")
@_tagged
def recurrence_panel(ctx: PanelCtx) -> dict:
    if not ctx.runs:
        return empty("no run selected", "pick a run")
    run = ctx.runs[0]
    metric = ctx.p("metric", "tv")
    if metric not in recurrence.METRICS:
        raise HttpError("bad_request", f"metric must be one of {recurrence.METRICS}",
                        {"field": "metric"})
    phase = _phase(ctx)
    st = probe_state(ctx.app, run, ctx.views[run])
    if not st["recs"]:
        return _needs_probe(ctx, run, st)
    steps = recurrence.grid(sorted(set(st["present"]) | set(st["computed"])))
    z = _cache(_REL_CACHE, ("mat", tuple(st["computed"]), st["ih"], tuple(steps), metric,
                            phase),
               lambda: recurrence.matrix(st["recs"], steps, metric=metric, phase=phase))
    t = theme.tokens()
    lab = _labels(steps)
    seq = t["sequential"]
    scale = [[i / (len(seq) - 1), c] for i, c in enumerate(seq)]
    unit = "TV" if metric == "tv" else "KL (nats)"
    cd = [[f"{lab[i]} vs {lab[j]}: {fmt.num(z[i][j], 3)} {unit}" if z[i][j] is not None
           else f"{lab[i]} vs {lab[j]}: not computed" for j in range(len(steps))]
          for i in range(len(steps))]
    fig = base.figure(x="step", x_title="checkpoint (step)", y_title="checkpoint (step)")
    base.add(fig, {"type": "heatmap", "x": lab, "y": lab, "z": z, "zmin": 0,
                   "colorscale": scale, "customdata": cd, "xgap": 1, "ygap": 1,
                   "hovertemplate": "%{customdata}<extra></extra>",
                   "colorbar": {"title": {"text": unit}, "thickness": 12}}, role="heatmap")
    miss = [lab[i] for i, s in enumerate(steps) if s not in st["recs"]]
    if miss:
        base.add(fig, {"type": "scatter", "mode": "markers", "x": miss, "y": miss,
                       "name": "not computed", "showlegend": True, "hoverinfo": "skip",
                       "marker": {"symbol": "square-open", "size": 9,
                                  "line": {"color": t["text2"], "width": 1}}}, role="marks")
    fig["layout"]["xaxis"].update(type="category", tickangle=-45, automargin=True,
                                  showgrid=False)
    fig["layout"]["yaxis"].update(type="category", autorange="reversed", automargin=True,
                                  showgrid=False)
    lay.size_single(fig, aspect=1.1, min_h=360, max_h=900)
    fig["meta"]["steps"] = steps
    fig["meta"]["missing"] = len(miss)
    if len(steps) < len(set(st["present"]) | set(st["computed"])):
        fig["meta"].setdefault("notes", []).append(
            f"every {-(-len(set(st['present']) | set(st['computed'])) // len(steps))}th "
            f"checkpoint (at most {recurrence.MAX_GRID})")
    return base.finalize(fig, None)


@panel("cycling", "return_ratio")
@_tagged
def return_ratio_panel(ctx: PanelCtx) -> dict:
    if not ctx.runs:
        return empty("no run selected", "pick a run")
    run = ctx.runs[0]
    st = probe_state(ctx.app, run, ctx.views[run])
    if not st["recs"]:
        return _needs_probe(ctx, run, st)
    rr = _rr(st, _phase(ctx))
    if not rr:
        return empty("the return ratio needs three probe records at one stride",
                     f"{len(st['computed'])} checkpoint(s) computed so far",
                     f"bgrl-dash compute {run} --game {ctx.app.scope.pkg} --jobs probe "
                     f"--missing")
    t = theme.tokens()
    sid = f"return_ratio:{run}"
    fig = base.figure(x="step", y_title="KL(t, t-2) / KL(t, t-1)", scale=sid)
    xs = [p["step"] for p in rr]
    ys = [p["ratio"] for p in rr]
    cd = [[fmt.num(p["ratio"], 3), fmt.num(p["kl2"], 3), fmt.num(p["kl1"], 3),
           fmt.step(p["stride"])] for p in rr]
    series.dots_ci(fig, style=ctx.styles[run], x=xs, y=ys, scale=sid,   # a ratio: no CI
                   hover_rows=["ratio", "KL(t, t-2)", "KL(t, t-1)", "stride"], customdata=cd)
    fig["layout"]["shapes"].append({
        "type": "line", "xref": "paper", "x0": 0, "x1": 1, "yref": "y", "y0": 1.0, "y1": 1.0,
        "layer": "below", "line": {"color": t["text2"], "width": 1, "dash": "dot"}})
    lay.queue_label(fig, 1.0, "1.0")
    lay.add_key(fig, "dotted", "1.0: neither returning nor drifting")
    return base.finalize(fig, None)


def _needs_probe(ctx: PanelCtx, run: str, st: Mapping[str, Any]) -> dict:
    pkg = getattr(getattr(ctx.app, "scope", None), "pkg", None) or "<pkg>"
    n = len(st.get("present") or [])
    return empty("no probe records for this run yet",
                 f"compute them for its {n} archived checkpoint(s) (CPU, in the background); "
                 "the first run builds the probe set from the newest shard",
                 f"bgrl-dash compute {run} --game {pkg} --jobs probe --missing")


def crossplay(app: Any, run: str) -> list[dict]:
    """The run's crossplay studies with their fit state; the pairwise figure
    of the newest one that has a fit."""
    from bgrl.dash import fitworker, studies
    from bgrl.dash.figures.pairwise import audit_summary, pairwise_fig
    m = app.metas().get(run)
    if m is None:
        return []
    found = [s for s in studies.discover(app.runs_root, {run: m.path}, [])
             if s.kind == "crossplay"]
    out = []
    fig_done = False
    for s in sorted(found, key=lambda s: -s.mtime_ns):
        t = studies.study_target(s)
        st = studies.fit_state(app, t)
        row = {"id": t.id, "name": s.name, "state": st["state"], "fig": None, "n": None}
        if not fig_done and st.get("shown"):
            fit = fitworker.load_fit(app.store, st["shown"])
            if fit and fit.get("ns"):
                n = fit["ns"][0]
                row["fig"] = pairwise_fig(fit["by_n"][str(n)])
                row["n"] = n
                row["audit"] = audit_summary(fit["by_n"][str(n)])
                fig_done = True
        out.append(row)
    return out


@action("cycling", "freeze_contested")
def freeze_contested(app: Any, body: Any) -> dict:
    """Write the run's current contested items as a frozen set for the
    Gallery; an existing set of the same (run, newest step) is kept."""
    if not isinstance(body, Mapping) or not isinstance(body.get("run"), str):
        raise HttpError("bad_request", "freeze_contested needs {run}", {"field": "run"})
    (run,) = app.check_runs([body["run"]])
    v = app.view(run)
    st = probe_state(app, run, v)
    if not st["recs"]:
        raise HttpError("conflict", f"{run} has no probe records to choose from", {})
    con = recurrence.contested(st["recs"], st["computed"])
    newest = con["steps"][-1]
    path = jobs_probe.set_dir(app.store, v.meta) / f"contested_{run}_{newest}.json"
    if path.is_file():
        return {"path": str(path), "created": False, "n": len(con["items"])}
    from bgrl.dash import states
    from bgrl.dash.jobs import game_source_hash
    ps = jobs_probe.load_set(st["path"])
    items = [{**it, "round": ps.items[it["item"]].get("round"),
              "game_idx": ps.items[it["item"]].get("game_idx"),
              "t": ps.items[it["item"]].get("t")} for it in con["items"]]
    # a state set: the items rebuilt as entries from their shard
    entries, unresolved = states.resolve_items(v.meta, items)
    s = states.make_set("contested", f"{run}_{newest}", v.meta.module, v.meta.schema_hash,
                        entries, game_source_hash=game_source_hash(v.meta.path),
                        source={"run": run, "steps": con["steps"],
                                "probe_set": str(st["path"]), "probe_id": st["set"].set_hash,
                                "items": items, "unresolved": unresolved})
    states.write_set(path, s)
    return {"path": str(path), "created": True, "n": len(con["items"]),
            "entries": len(entries), "unresolved": len(unresolved)}

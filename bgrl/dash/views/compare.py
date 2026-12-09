"""Compare: what differs between 2-4 runs, and which one is stronger.

  GET /api/view/compare/page?runs=a,b[,c,d]&b=step|games|hours
    units       the compared units: seed groups among the runs (replicates)
                and the remaining single runs, with their seed counts
    differs     WHAT DIFFERS: facet diff (dash.facets), lineage (parent, fork
                step, ancestor in the comparison), code (bgrl / game version
                and source hash from code.json), module, run-file description,
                the single-seed note
    matrix      THE VERDICT AS ONE runs x runs MATRIX: one cell per pair (row
                minus column; upper triangle), the class glyph + the headline delta with its 95%
                CI (H2H: latest-median d(Elo) of the first study holding
                both; else the learner-among-bots anchor score at the
                matched step), unfitted studies + Fit, the context-test q.
                The page opens a pair's detail (below) on a click.
    verdict     the detail per pair of runs (pairs inside one seed group are
                replicates, not compared), by comparability class:
                  H2H     deduplicated studies that rated both runs (named
                          pools, the runs' own studies, _eval studies and
                          the eval roots' studies; the last fit of each,
                          from the Studies fits): per N and study, best-vs-
                          best and latest-median-vs-latest-median d(Elo)
                          with a 95% CI, and the chi-square context test q.
                          UNFITTED candidates whose plan.json seats both
                          runs are counted ("2 unfitted studies contain
                          both") with a Fit action (the background fit,
                          under its cap). The match commands come
                          from Pick's all-composition generator (A A B and
                          A B B at 3 players; each 2:1 context named).
                  ANCHOR  fair-share scores against the bots both runs were
                          scored against, per N and design, at the matched
                          step (each run's point at the largest step <= the
                          shorter run's last), with the difference and its CI
                  NONE    "strength not comparable across rulesets"; dynamics
                          only (the matched-budget table below)
                H2H pairs get the anchor block too (a second reading).
    matched     MATCHED-BUDGET table: every Health metric (data,
                learner, value, policy, system) per unit at the matched
                budget B = the smallest of the units' last budgets, as the
                median and IQR of the last WINDOW (5) cycles at or before B,
                the value at B, best so far at B (max of the rolling median
                up to B) and each unit's latest value; delta (of the
                medians) to the first unit. A unit with nothing at or before
                B (a fork whose B is in its parent's prefix) collapses into
                one line ("collapsed"). Budget = step
                (default), games or wall hours (cumulative over the run's
                own cycles). A rows-per-step note when the runs consume
                different data per learner step; an FDR note when many
                metrics are compared (no intervals: the differences are
                descriptive).
    multiples   the aligned small multiples are the Health cell figures for
                these runs (x = step), drawn by the page.
Torch-free.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from bgrl.core.errors import ConfigError
from bgrl.core.io import read_json
from bgrl.dash import facets as F
from bgrl.dash import fitworker, fmt, helptext
from bgrl.dash import series as S
from bgrl.dash import studies as ST
from bgrl.dash.panels import PanelCtx
from bgrl.dash.strength import series_info
from bgrl.dash.views import payload
# the Health cell table (public): Compare shows the same areas and sub-panels
from bgrl.dash.views import health as HV
# Pick's all-composition match generator (public; the one generator)
from bgrl.dash.views import pick as PK
from bgrl.eval import stats
from bgrl.eval.ledger import LEDGER_NAME
from bgrl.play.httpcore import HttpError

MAX_RUNS = 4
WINDOW = 5                    # trailing cycles whose median / IQR is a unit's value at B
LATEST_K = 3                  # checkpoints in a run's "latest median" (H2H)
FDR_MIN = 10                  # metrics compared before the FDR note
RPS_TOL = 0.10                # rows per step differing by more: the note
BUDGETS = {"step": "training steps", "games": "self-play games", "hours": "wall hours"}
AREAS = ("data", "learner", "value", "policy", "system")
# config facet groups whose names do not explain themselves -> help id (Model,
# Game rules, Learner, Evaluation, Other have no icon)
GROUP_HELP = {"module": "compare.group.module", "encoder": "compare.group.encoder",
              "specs": "compare.group.specs", "seating": "compare.group.seating"}
MULTIPLES = AREAS             # Health cells drawn as the aligned small multiples
HELP = {k: helptext.ui(f"compare.{k}") for k in (    # text: bgrl.dash.helptext
    "differs", "verdict", "glyphs", "h2h", "anchor", "matched", "multiples")}


# ---- units and what differs ---------------------------------------------------------------
def units(metas: Mapping[str, Any], pkg: str = "") -> list[dict]:
    """Seed groups among the runs, then single runs, in selection order."""
    groups = F.seed_groups(metas, pkg)
    in_group = {r: g for g in groups for r in g.runs}
    out, seen = [], set()
    for r in metas:
        g = in_group.get(r)
        if g is not None:
            if g.label not in seen:
                seen.add(g.label)
                out.append({"id": g.label, "label": g.label, "runs": list(g.runs),
                            "seeds": len(g.runs), "group": True})
        else:
            out.append({"id": r, "label": r, "runs": [r], "seeds": 1, "group": False})
    return out


def _code(meta: Any) -> dict[str, str]:
    try:
        d = read_json(meta.path / "code.json")
    except (OSError, ValueError):
        return {}
    out = {}
    for part in ("bgrl", "game"):
        e = d.get(part) if isinstance(d, Mapping) else None
        if isinstance(e, Mapping):
            out[part] = f"{e.get('version') or '?'} · {str(e.get('source_hash') or '')[:12]}"
    return out


def lineage(metas: Mapping[str, Any]) -> list[dict]:
    """Per run: parent checkpoint, fork step, and which compared run (if any)
    is an ancestor -- shared history makes early steps identical."""
    out = []
    for r, m in metas.items():
        anc, seen, cur = None, set(), m
        while cur is not None and cur.parent_run and cur.parent_run not in seen:
            seen.add(cur.parent_run)
            if cur.parent_run in metas:
                anc = cur.parent_run
                break
            cur = None
        out.append({"run": r, "parent": m.parent, "fork_step": m.fork_step,
                    "ancestor_in_comparison": anc,
                    "text": (f"fork of {m.parent}" if m.parent else "fresh start") +
                            (f" (shares history with {anc} up to step "
                             f"{fmt.step(m.fork_step)})" if anc and m.fork_step else "")})
    return out


def differs(metas: Mapping[str, Any], pkg: str = "") -> dict:
    code = {r: _code(m) for r, m in metas.items()}
    code_rows = []
    for part in ("bgrl", "game"):
        vals = {r: code[r].get(part, "–") for r in metas}
        code_rows.append({"part": part, "values": vals, "differs": len(set(vals.values())) > 1})
    return {"facets": [f.to_json() for f in F.facets(metas, pkg)],
            "lineage": lineage(metas), "code": code_rows,
            "modules": {r: m.module for r, m in metas.items()},
            "docs": {r: m.doc for r, m in metas.items() if m.doc},
            "single_seed": F.single_seed_note(metas, pkg),
            # icons on the group names that do not explain themselves
            "group_help": {F.GROUP_LABELS[g]: "@" + i for g, i in GROUP_HELP.items()}}


# ---- budgets and the matched-budget table ---------------------------------------------------
def budget_map(v: Any, budget: str) -> dict[int, float]:
    """cycle -> the run's budget at that cycle's end: its step, or the
    cumulative games / wall hours over its own cycles."""
    cyc = (v.tables or {}).get("cycles") or {}
    cs = list(cyc.get("cycle") or [])
    if budget == "step":
        return {c: float(s) for c, s in zip(cs, cyc.get("step") or []) if s is not None}
    col = "games" if budget == "games" else "minutes"
    vals = cyc.get(col) or []
    out, acc = {}, 0.0
    for c, x in sorted(zip(cs, vals), key=lambda t: t[0]):
        if S.ok(x):
            acc += float(x)
            out[c] = acc / 60.0 if budget == "hours" else acc
    return out


def matched_budget(bmaps: Mapping[str, Mapping[int, float]]) -> float | None:
    """The smallest of the runs' last budgets (every run has reached it)."""
    lasts = [max(b.values()) for b in bmaps.values() if b]
    return min(lasts) if lasts and len(lasts) == len(bmaps) else None


def at_budget(pts: Sequence[tuple], bmap: Mapping[int, float], at: float | None,
              window: int = WINDOW) -> dict | None:
    """A run's reading of one series at budget B: over its points
    with budget <= B, in budget order --
      med, q25, q75  median and IQR of the trailing `window` cycles
      value          the single value at B (the last point at or before it)
      best           best so far at B: the max of the trailing rolling
                     median (same window) up to B
      b, n           the budget of the last point, points in the window
    None when the run has no point at or before B."""
    if at is None:
        return None
    # points are (cycle, x, value[, extras...]): some series carry more
    use = sorted((bmap[p[0]], float(p[2])) for p in pts
                 if p[0] in bmap and bmap[p[0]] <= at + 1e-9 and S.ok(p[2]))
    if not use:
        return None
    vals = [v for _b, v in use]
    tail = vals[-window:]
    q25, q75 = (float(x) for x in np.percentile(tail, [25, 75]))
    return {"med": float(np.median(tail)), "q25": q25, "q75": q75, "value": vals[-1],
            "best": float(np.max(stats.rolling_median(vals, window))), "b": use[-1][0],
            "n": len(tail)}


def value_at(pts: Sequence[tuple], bmap: Mapping[int, float], at: float | None
             ) -> tuple[float | None, float | None]:
    """(median of the last WINDOW points with budget <= at, budget of the
    last of them); (None, None) when the run has no point at or before it."""
    r = at_budget(pts, bmap, at)
    return (None, None) if r is None else (r["med"], r["b"])


def latest(pts: Sequence[tuple], bmap: Mapping[int, float]) -> tuple[float | None, float | None]:
    use = sorted((bmap[p[0]], p[2]) for p in pts if p[0] in bmap)
    return (use[-1][1], use[-1][0]) if use else (None, None)


def _metric_subs() -> list[tuple[str, Any]]:
    return [(a, s) for a in AREAS for s in HV.CELLS[a].subs(None)]


def _fmt(sub: Any, x: float | None) -> str:
    if x is None:
        return "–"
    f = sub.fmt or fmt.num
    return f(x)


def _delta(sub: Any, d: float | None) -> str:
    if d is None:
        return ""
    s = _fmt(sub, abs(d))
    return ("+" if d > 0 else "−" if d < 0 else "±") + s


def rows_per_step(v: Any) -> float | None:
    """Training rows the run consumes per learner step: the sum of
    counters.rows over cycles with a step increment, divided by those
    increments."""
    cyc = (v.tables or {}).get("cycles") or {}
    rows = cyc.get("counters.rows") or []
    steps = cyc.get("step") or []
    tot_r = tot_s = 0.0
    prev = None
    for s, r in zip(steps, rows):
        if s is not None and prev is not None and s > prev and S.ok(r):
            tot_r += float(r)
            tot_s += float(s - prev)
        if s is not None:
            prev = s
    return tot_r / tot_s if tot_s > 0 else None


def matched_table(views: Mapping[str, Any], unit_list: Sequence[Mapping[str, Any]],
                  budget: str = "step") -> dict:
    bmaps = {r: budget_map(v, budget) for r, v in views.items()}
    B = matched_budget(bmaps)
    rows = []
    for area, sub in _metric_subs():
        per_run: dict[str, dict] = {}
        for r, v in views.items():
            try:
                levels = sub.series(v, "step")
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                levels = {}
            per_run[r] = levels or {}
        for lv in sorted({lv for d in per_run.values() for lv in d}):
            cells = []
            any_val = False
            for u in unit_list:
                reads, last_vals, last_b = [], [], []
                for r in u["runs"]:
                    pts = per_run[r].get(lv) or []
                    rd = at_budget(pts, bmaps[r], B)
                    lval, lb = latest(pts, bmaps[r])
                    if rd is not None:
                        reads.append(rd)
                    if lval is not None:
                        last_vals.append(lval)
                        last_b.append(lb)

                def mean(k: str) -> float | None:
                    return float(np.mean([x[k] for x in reads])) if reads else None
                at, val, best = mean("med"), mean("value"), mean("best")
                lt = float(np.mean(last_vals)) if last_vals else None
                any_val |= at is not None or lt is not None
                if len(reads) > 1:            # a seed group: the spread across its seeds
                    meds = [x["med"] for x in reads]
                    spread = f"seeds {_fmt(sub, min(meds))}–{_fmt(sub, max(meds))}"
                elif reads:                   # one run: the IQR of its window
                    spread = fmt.iqr(reads[0]["q25"], reads[0]["q75"], sub.fmt or fmt.num)
                else:
                    spread = ""
                cells.append({"unit": u["id"], "at_v": at, "at": _fmt(sub, at), "spread": spread,
                              "value_v": val, "value": _fmt(sub, val),
                              "best_v": best, "best": _fmt(sub, best),
                              "latest_v": lt, "latest": _fmt(sub, lt),
                              "latest_at": _budget_text(budget, max(last_b)) if last_b else ""})
            if not any_val:
                continue
            ref = cells[0]["at_v"]
            for c in cells[1:]:
                c["delta"] = _delta(sub, c["at_v"] - ref) if c["at_v"] is not None and \
                    ref is not None else ""
            cells[0]["delta"] = ""
            sid = sub.help_id or HV.sub_help_id(sub.title)
            rows.append({"area": area, "area_title": HV.CELLS[area].title, "metric": sub.title,
                         "level": lv, "cells": cells,
                         # the row is a Health chart: the same icon text
                         "help": f"@health.sub.{sid}" if sid else None})
    notes = []
    collapsed: dict[str, str] = {}
    if B is None:
        notes.append("a run has no cycle with this budget logged: nothing to match")
    else:
        # a unit with nothing at or before B (a fork whose B falls in its
        # parent's prefix): its at-B columns collapse into ONE line
        missing = [u for u in unit_list
                   if all(not any(b <= B + 1e-9 for b in bmaps[r].values()) for r in u["runs"])]
        for u in missing:
            m = getattr(views[u["runs"][0]], "meta", None)
            par = getattr(m, "parent_run", None)
            fs = getattr(m, "fork_step", None)
            if par and fs is not None:
                collapsed[u["id"]] = (f"fork: steps before {fmt.step(fs)} are {par}'s "
                                      f"(the parent's); latest values only")
            else:
                collapsed[u["id"]] = ("no cycle at or before the matched budget; latest "
                                      "values only")
    rps = {r: rows_per_step(v) for r, v in views.items()}
    known = {r: x for r, x in rps.items() if x is not None}
    if len(known) >= 2 and max(known.values()) > (1 + RPS_TOL) * min(known.values()):
        notes.append("rows per learner step differ (" + ", ".join(
            f"{r} {fmt.num(x)}" for r, x in known.items()) + "): at equal steps the runs "
            "have learned from different amounts of data; compare at equal games too")
    if len(rows) >= FDR_MIN:
        notes.append(f"{len(rows)} metrics compared: at a 5% level about {max(1, len(rows) // 20)}"
                     " would differ by chance alone; these differences are descriptive, "
                     "not tests")
    return {"budget": budget, "budget_label": BUDGETS[budget], "at": B,
            "at_text": _budget_text(budget, B), "rows": rows, "notes": notes,
            "collapsed": collapsed, "window": WINDOW,
            "rows_per_step": {r: (fmt.num(x) if x is not None else "–") for r, x in rps.items()}}


def _budget_text(budget: str, b: float | None) -> str:
    if b is None:
        return "–"
    if budget == "step":
        return f"step {fmt.step(int(b))}"
    if budget == "games":
        return f"{fmt.count(int(b))} games"
    return f"{fmt.num(b)} h"


# ---- verdict ----------------------------------------------------------------------------
def _se(lo: Any, hi: Any) -> float | None:
    if lo is None or hi is None:
        return None
    return (float(hi) - float(lo)) / (2 * 1.96)


def _diff(a: float, sa: float | None, b: float, sb: float | None) -> dict:
    d = a - b
    se = math.sqrt(sa * sa + sb * sb) if sa is not None and sb is not None else None
    lo, hi = (d - 1.96 * se, d + 1.96 * se) if se is not None else (None, None)
    return {"d": d, "lo": lo, "hi": hi,
            "sig": bool(lo is not None and (lo > 0 or hi < 0))}


def h2h_block(fit: Mapping[str, Any], a: str, b: str) -> list[dict]:
    """Per N of one study fit holding both runs: best-vs-best and latest-
    median-vs-latest-median (first run minus second)."""
    out = []
    for n in fit.get("ns") or []:
        ents = fit["by_n"][str(n)]["ratings"]["entrants"]
        ea = [e for e in ents if e.get("run") == a and e.get("elo") is not None]
        eb = [e for e in ents if e.get("run") == b and e.get("elo") is not None]
        if not ea or not eb:
            continue
        comp_ok = {e["component"] for e in ea} & {e["component"] for e in eb}
        ba, bb = max(ea, key=lambda e: e["elo"]), max(eb, key=lambda e: e["elo"])
        best = _diff(ba["elo"], _se(ba["lo"], ba["hi"]), bb["elo"], _se(bb["lo"], bb["hi"]))

        def lmed(es: list) -> tuple[float, float | None, list[str]]:
            last = sorted(es, key=lambda e: e["step"])[-LATEST_K:]
            ses = [_se(e["lo"], e["hi"]) for e in last]
            se = (1.2533 * float(np.mean(ses)) / math.sqrt(len(last))
                  if all(s is not None for s in ses) else None)
            return float(np.median([e["elo"] for e in last])), se, [e["id"] for e in last]
        ma, sa, ia = lmed(ea)
        mb, sb, ib = lmed(eb)
        lat = _diff(ma, sa, mb, sb)
        out.append({"n": n, "same_component": bool(comp_ok),
                    "best": {**best, "a": ba["id"], "b": bb["id"],
                             "text": _elo_diff(best)},
                    "latest": {**lat, "a": ia, "b": ib, "text": _elo_diff(lat)}})
    return out


def _elo_diff(d: Mapping[str, Any]) -> str:
    s = fmt.elo(d["d"])
    if d.get("lo") is not None:
        s += f" {fmt.ci(d['lo'], d['hi'], fmt.elo)}"
    return s


def entrant_run(eid: Any) -> str | None:
    """The run of a checkpoint entrant id '<run>/<step>' or '<run>/latest';
    None for a bot or any other entrant."""
    s = str(eid or "")
    if "/" not in s or s.startswith("bot:"):
        return None
    run, tail = s.rsplit("/", 1)
    return run if (tail.isdigit() or tail == "latest") and run else None


_PLAN_RUNS: dict[tuple[str, int, int], frozenset] = {}
PLAN_CACHE_MAX = 4096
LEDGER_HEAD = 1 << 16          # bytes of a ledger read when a study has no plan.json


def study_runs(d: Path) -> frozenset:
    """The runs whose checkpoints a study seats, WITHOUT fitting it: its
    plan.json entrants (every tournament writes one before play), else the
    slots of the first LEDGER_HEAD bytes of its ledger. Cached by the file's
    (path, size, mtime)."""
    plan = d / "plan.json"
    src = plan if plan.is_file() else d / LEDGER_NAME
    try:
        st = src.stat()
    except OSError:
        return frozenset()
    key = (str(src), st.st_size, st.st_mtime_ns)
    hit = _PLAN_RUNS.get(key)
    if hit is not None:
        return hit
    ids: list[Any] = []
    try:
        if src is plan:
            ids = list((json.loads(plan.read_text(encoding="utf-8")) or {}).get("entrants") or [])
        else:
            with open(src, "rb") as f:
                head = f.read(LEDGER_HEAD).decode("utf-8", "replace").splitlines()
            for line in head[:-1] if len(head) > 1 else head:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                ids += [s.get("entrant") for s in row.get("slots") or [] if isinstance(s, dict)]
    except (OSError, ValueError, AttributeError):
        ids = []
    out = frozenset(r for r in map(entrant_run, ids) if r)
    if len(_PLAN_RUNS) >= PLAN_CACHE_MAX:
        _PLAN_RUNS.clear()
    _PLAN_RUNS[key] = out
    return out


def target_runs(t: Any) -> frozenset:
    """The runs an UNFITTED target holds: a single study's plan, or the
    union over a pool's selected study dirs."""
    if t.study_dir is not None:
        return study_runs(t.study_dir)
    out: set[str] = set()
    try:
        files = ST.ledger_files(t.spec)
    except (OSError, ValueError, ConfigError):
        return frozenset()
    for d, _size, _mtime in files:               # (study dir, ledger size, mtime)
        out |= study_runs(Path(d))
    return frozenset(out)


def h2h_candidates(app: Any, runs: Sequence[str]) -> list[Any]:
    """Every target that can hold checkpoints of two compared runs: named
    pools, the runs' own non-mini untyped studies, the shared _eval studies
    and the studies of the eval roots (tournament trees)."""
    found, ts, _err = ST.targets(app)
    cands = [t for t in ts.values() if t.id.startswith("p:")]
    cands += [ts[f"s:{s.id}"] for s in found if not s.mini and not s.kind and
              ((s.root_kind == "run" and s.root in runs) or s.root_kind in ("eval", "root"))]
    return cands


def h2h_evidence(app: Any, runs: Sequence[str]) -> tuple[list[dict], list[dict]]:
    """(fitted, unfitted). fitted: the last fit of every candidate that
    rated checkpoints of at least two of the runs. unfitted: candidates with
    no fit yet whose plan seats at least two of the runs -- counted, with a
    Fit action (the Studies background fit, under its cap)."""
    out, unfitted = [], []
    want = set(runs)
    for t in h2h_candidates(app, runs):
        key, fit = fitworker.last_fit(app.store, t.id)
        if fit:
            has = {e.get("run") for n in fit.get("ns") or []
                   for e in fit["by_n"][str(n)]["ratings"]["entrants"]}
            if len(has & want) >= 2:
                st = ST.fit_state(app, t)
                out.append({"id": t.id, "label": t.label, "state": st["state"], "fit": fit,
                            "runs": sorted(has & want)})
            continue
        has = target_runs(t) & want
        if len(has) >= 2:
            st = ST.fit_state(app, t)
            unfitted.append({"id": t.id, "label": t.label, "pool": t.id.startswith("p:"),
                             "state": st["state"], "text": st.get("text"),
                             "runs": sorted(has)})
    return out, unfitted


def context_q(fit: Mapping[str, Any], a: str, b: str) -> dict | None:
    """The smallest chi-square context-test q (studies._context, BH over the
    study's tested pairs) of any checkpoint pair of runs a and b, over the
    fit's player counts: does a's score against b depend on who else sits
    at the table? None when no such pair was tested."""
    best = None
    for n in fit.get("ns") or []:
        blk = fit["by_n"].get(str(n)) or {}
        ctx = blk.get("context") or {}
        run_of = {e.get("id"): e.get("run") for e in
                  (blk.get("ratings") or {}).get("entrants") or []}
        for pr in ctx.get("pairs") or []:
            ra, rb = run_of.get(pr.get("a")), run_of.get(pr.get("b"))
            if {ra, rb} != {a, b} or pr.get("q") is None:
                continue
            if best is None or pr["q"] < best["q"]:
                best = {"q": float(pr["q"]), "n": n, "pair": [pr["a"], pr["b"]],
                        "groups": len(pr.get("groups") or [])}
    if best is None:
        return None
    het = best["q"] < ST.FDR_Q
    best["heterogeneous"] = het
    best["text"] = (f"context test q {fmt.num(best['q'], 2)} at {best['n']}p: " +
                    ("the score between them depends on the third player" if het else
                     "no table-mix effect detected"))
    return best


def _score_text(p: Mapping[str, Any]) -> str:
    ci = fmt.ci(p.get("lo"), p.get("hi"))
    return fmt.num(p["score"]) + (f" {ci}" if ci else "")


def anchor_block(sa: Mapping[str, Any] | None, sb: Mapping[str, Any] | None,
                 shared_ns: Sequence[Any]) -> list[dict]:
    """Shared anchor series of two runs at the matched step."""
    aa = (sa or {}).get("anchors") or {}
    ab = (sb or {}).get("anchors") or {}
    want = {f"{n}p" for n in shared_ns}
    out = []
    for sid in sorted(set(aa) & set(ab)):
        info = series_info(sid, aa[sid])
        if info is None:
            continue
        anchor, n, design = info
        if want and f"{n}p" not in want:
            continue
        pa = [p for p in aa[sid].get("points") or [] if p.get("score") is not None
              and p.get("step") is not None]
        pb = [p for p in ab[sid].get("points") or [] if p.get("score") is not None
              and p.get("step") is not None]
        if not pa or not pb:
            continue
        at = min(max(p["step"] for p in pa), max(p["step"] for p in pb))
        qa = [p for p in pa if p["step"] <= at]
        qb = [p for p in pb if p["step"] <= at]
        matched = bool(qa and qb)
        xa = max(qa or pa, key=lambda p: p["step"]) if qa else min(pa, key=lambda p: p["step"])
        xb = max(qb or pb, key=lambda p: p["step"]) if qb else min(pb, key=lambda p: p["step"])
        # Newcombe / MOVER from each arm's own (boundary-safe) CI; an arm with
        # a zero-width CI gives no verdict, never SE = 0
        from bgrl.eval.stats import diff_interval
        d = diff_interval(xa["score"], xa.get("lo"), xa.get("hi"),
                          xb["score"], xb.get("lo"), xb.get("hi"))
        out.append({"sid": sid, "anchor": anchor, "n": f"{n}p",
                    "design": "bots vs learners" if design == "bot_vs_learners"
                              else "learner among bots",
                    "matched": matched, "at_step": at,
                    "a": {"step": xa["step"], "step_text": fmt.step(xa["step"]),
                          "text": _score_text(xa)},
                    "b": {"step": xb["step"], "step_text": fmt.step(xb["step"]),
                          "text": _score_text(xb)},
                    "diff": {**d, "text": f"{'+' if d['d'] >= 0 else '−'}"
                             f"{fmt.num(abs(d['d']))}" + (
                                 f" {fmt.ci(d['lo'], d['hi'])}" if d["lo"] is not None else
                                 f" · {d['insufficient']}" if d["insufficient"] else "")}})
    return out


def match_command(a: str, b: str, n: int, *, runs_root: Any = None,
                  per_pair: int | None = None) -> dict:
    """The bgrl-eval matches that put the latest checkpoints of a and b at
    an N-player table in EVERY composition (Pick's generator, repeat=True:
    at 3 players A A B and A B B), so no single 2:1 context stands for the
    pair; each 2:1 context is named. ~per_pair games in all (default: what
    separates SEPARATION Elo, eval.stats.games_needed), split over the
    compositions and their seat arrangements. The studies land in a's eval
    dir as cmp_<tag>_<N>p_<i>, where Compare finds them (unfitted -> Fit)."""
    n = int(n)
    per_pair = per_pair or stats.games_needed(PK.SEPARATION)
    comps, notes = PK.compositions([f"{a}/latest", f"{b}/latest"], n, repeat=True)
    games = [max(1, math.ceil(per_pair / max(1, len(comps)) / min(PK.arrangements(c), 120)))
             for c in comps]
    tag = hashlib.sha256(f"{a}|{b}".encode()).hexdigest()[:6]
    lines = PK.match_lines(comps, games=games, study=f"cmp_{tag}_{n}p", runs_root=runs_root)
    return {"n": n, "lines": lines, "per_pair": per_pair, "notes": notes,
            "compositions": comps,
            "contexts": [t for t in (PK.context_text(c) for c in comps) if t]}


def unfitted_text(studies_: Sequence[Mapping[str, Any]], pools: Sequence[Mapping[str, Any]]
                  ) -> str:
    """'2 unfitted studies contain both (and pool main 3p)'."""
    k = len(studies_)
    s = (f"{k} unfitted stud{'y contains' if k == 1 else 'ies contain'} both" if k else "")
    if pools:
        names = ", ".join(p["label"] for p in pools)
        s = (s + f" (and pool {names})") if s else f"unfitted pool {names} contains both"
    return s


def verdict(pair: tuple[str, str], comp: Mapping[str, Any], evidence: Sequence[Mapping],
            strengths: Mapping[str, Any], unfitted: Sequence[Mapping] = (), *,
            runs_root: Any = None) -> dict:
    a, b = pair
    cls = comp["cls"]
    out: dict[str, Any] = {"a": a, "b": b, "cls": cls, "reason": comp["reason"],
                           "shared_ns": comp.get("shared_ns") or []}
    if cls == F.NONE:
        out["text"] = "strength not comparable across rulesets"
        out["detail"] = "dynamics only: see the matched-budget table"
        out["cell"] = matrix_cell(out)
        return out
    out["anchor"] = anchor_block(strengths.get(a), strengths.get(b), out["shared_ns"])
    if cls == F.H2H:
        studies_ = []
        for ev in evidence:
            if a in ev["runs"] and b in ev["runs"]:
                blk = h2h_block(ev["fit"], a, b)
                if blk:
                    studies_.append({"id": ev["id"], "label": ev["label"], "state": ev["state"],
                                     "by_n": blk, "context": context_q(ev["fit"], a, b)})
        out["studies"] = studies_
        un = [u for u in unfitted if a in u["runs"] and b in u["runs"]]
        un_s = [u for u in un if not u["pool"]]
        un_p = [u for u in un if u["pool"]]
        if un:
            out["unfitted"] = {"studies": [{k: u[k] for k in ("id", "label", "state", "text")}
                                           for u in un_s],
                               "pools": [{k: u[k] for k in ("id", "label", "state", "text")}
                                         for u in un_p],
                               "text": unfitted_text(un_s, un_p),
                               # the Fit button fits the single studies (seconds each);
                               # a pool only when no single study holds both
                               "fit_ids": [u["id"] for u in (un_s or un_p)],
                               "fitting": any(u["state"] == "fitting" for u in un)}
        ns = [n for n in out["shared_ns"] if isinstance(n, int)] or [2]
        out["commands"] = [match_command(a, b, n, runs_root=runs_root) for n in ns]
        if not studies_:
            out["empty"] = (
                {"why": out["unfitted"]["text"], "next": "fit them (Fit: in the background, "
                 "one at a time) and the head-to-head verdict appears here", "command": ""}
                if un else
                {"why": f"no study has rated checkpoints of both {a} and {b}",
                 "next": "play them against each other in every table composition (the "
                         "commands below); the studies then show up here, unfitted, with a "
                         "Fit button", "command": ""})
    elif not out["anchor"]:
        out["empty"] = {"why": f"{a} and {b} share no anchor score at a common table size",
                        "next": "both runs need mini-evals against the same bots "
                                "(eval.enabled, a common bot list)", "command": ""}
    out["cell"] = matrix_cell(out)
    return out


# ---- the verdict matrix (runs x runs) -----------------------------------------------------
GLYPH = {F.H2H: "⇄", F.ANCHOR: "◇", F.NONE: "∅", "REPLICATE": "≈"}
CLASS_WORD = {F.H2H: "head to head", F.ANCHOR: "through shared bots",
              F.NONE: "not comparable", "REPLICATE": "replicates"}


def _headline_anchor(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The anchor row a matrix cell headlines: matched steps first, then
    learner among bots, then the smallest N."""
    if not rows:
        return None

    def rank(r: Mapping[str, Any]) -> tuple:
        n = int(str(r["n"]).rstrip("p") or 0) if str(r["n"]).rstrip("p").isdigit() else 99
        return (not r["matched"], r["design"] != "learner among bots", n, r["anchor"])
    return sorted(rows, key=rank)[0]


def matrix_cell(v: Mapping[str, Any]) -> dict:
    """One cell of the verdict matrix: the class glyph, the headline delta
    (row run minus column run) with its 95% CI, what it is, and the H2H
    extras (unfitted studies + Fit, the context test q)."""
    cls = v["cls"]
    cell: dict[str, Any] = {"cls": cls, "glyph": GLYPH.get(cls, "?"),
                            "word": CLASS_WORD.get(cls, cls), "head": None}
    if cls in (F.NONE, "REPLICATE"):
        cell["note"] = ("strength not comparable: dynamics only" if cls == F.NONE else
                        "replicates: their spread is the run-to-run noise")
        return cell
    for s in v.get("studies") or []:
        blk = s["by_n"][0]
        lat = blk["latest"]
        cell["head"] = {"kind": "elo", "text": lat["text"], "d": lat["d"], "lo": lat["lo"],
                        "hi": lat["hi"], "sig": lat["sig"],
                        "basis": f"d(Elo), latest median, {blk['n']}p, {s['label']}" +
                                 ("" if s["state"] == "fresh" else " (fit not current)")}
        if s.get("context"):
            cell["context"] = {k: s["context"][k] for k in ("q", "text", "heterogeneous")}
        break
    if cell["head"] is None:
        r = _headline_anchor(v.get("anchor") or [])
        if r is not None:
            d = r["diff"]
            cell["head"] = {"kind": "score", "text": d["text"], "d": d["d"], "lo": d["lo"],
                            "hi": d["hi"], "sig": d["sig"],
                            "basis": f"fair-share score vs {r['anchor']}, {r['design']}, {r['n']}"
                                     + (f" @ {fmt.step(r['at_step'])}" if r["matched"] else
                                        ", no common step")}
    if v.get("unfitted"):
        u = v["unfitted"]
        cell["unfitted"] = {"text": u["text"], "fit_ids": u["fit_ids"], "fitting": u["fitting"]}
    if cell["head"] is None:
        cell["note"] = "no shared evidence" if not v.get("unfitted") else ""
    return cell


# ---- the payload --------------------------------------------------------------------------
@payload("compare", "page")
def page(ctx: PanelCtx) -> dict:
    runs = list(dict.fromkeys(ctx.runs))
    if not 2 <= len(runs) <= MAX_RUNS:
        raise HttpError("bad_request", f"Compare takes 2-{MAX_RUNS} runs (?runs=a,b)",
                        {"field": "runs"})
    budget = ctx.p("b", "step")
    if budget not in BUDGETS:
        raise HttpError("bad_request", f"b must be one of {', '.join(BUDGETS)}", {"field": "b"})
    app = ctx.app
    pkg = app.scope.pkg
    metas = {r: ctx.views[r].meta for r in runs}
    ul = units(metas, pkg)
    group_of = {r: u["id"] for u in ul for r in u["runs"]}
    from bgrl.dash.views.runs import rules_of
    rules = rules_of(ctx)
    mat = F.matrix(metas, rules=rules, pkg=pkg)
    ev, unfitted = h2h_evidence(app, runs)
    strengths = {r: ctx.views[r].strength for r in runs}
    pairs = []
    for i, a in enumerate(runs):
        for b in runs[i + 1:]:
            if group_of[a] == group_of[b]:
                v = {"a": a, "b": b, "cls": "REPLICATE",
                     "reason": "replicates (only seeds differ): their spread is the "
                               "run-to-run noise"}
                v["cell"] = matrix_cell(v)
                pairs.append(v)
                continue
            pairs.append(verdict((a, b), mat[a][b], ev, strengths, unfitted,
                                 runs_root=app.runs_root))
    out = {"runs": runs, "units": ul, "differs": differs(metas, pkg), "verdict": pairs,
           "matrix": {"runs": runs, "legend": [{"cls": c, "glyph": GLYPH[c],
                                                "word": CLASS_WORD[c]} for c in GLYPH],
                      "bold": "bold: the 95% CI of the difference excludes 0",
                      "sign": "each cell: row run minus column run"},
           "unfitted": [{k: u[k] for k in ("id", "label", "pool", "state", "runs")}
                        for u in unfitted],
           "matched": matched_table({r: ctx.views[r] for r in runs}, ul, budget),
           "multiples": [{"cell": c, "title": HV.CELLS[c].title} for c in MULTIPLES],
           "budgets": [{"id": k, "label": v} for k, v in BUDGETS.items()], "help": HELP,
           "evidence": [{"id": e["id"], "label": e["label"], "state": e["state"],
                         "runs": e["runs"]} for e in ev],
           "rules_declared": bool(rules)}
    out["_etag"] = ST.digest([(e["id"], e["state"], (e["fit"] or {}).get("key")) for e in ev] +
                             [(u["id"], u["state"], u.get("text")) for u in unfitted])
    return out


__all__ = ["page", "units", "differs", "lineage", "budget_map", "matched_budget", "value_at",
           "at_budget", "matched_table", "rows_per_step", "h2h_block", "h2h_evidence",
           "h2h_candidates", "study_runs", "target_runs", "entrant_run", "context_q",
           "anchor_block", "verdict", "matrix_cell", "match_command", "unfitted_text",
           "GLYPH", "HELP", "MAX_RUNS", "WINDOW"]

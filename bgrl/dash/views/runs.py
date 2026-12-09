"""Runs view: the landing page.

Payloads (GET /api/view/runs/<name>?runs=a,b; all runs without ?runs=):
  cards   one card for each of the CARD_RUNS most recently active runs:
          cycle / step, last cycle vs typical, strength block (anchor scores
          per N and design with trend verdicts, run-local Elo rolling
          median, instability ratio), alarms "n new · n chronic (n acked)"
          with one-liners, GPU shared now vs baseline, since-last-look
          (dash.json last_seen). The run's state (running, finished, ...) is
          not guessed: cards and rows show when it was last active.
  table   one row per run: runs that failed to read first, then pinned runs,
          then by last activity.
          Facets (dash.facets) = what differs between the runs,
          grouped (module, encoder, model, specs, rules, learner, ...; a
          value changed mid-run ends in ' *'), in 'variations' / 'facets';
          seed groups (replicates), the single-seed note, and lineage.
          'strength_cols' (one column per quantity; every cell
          has its N cue), the headline's 'col' and 'spark_range' (end, min,
          max), data-quality warnings as plain notes ('own_warnings' per
          row, 'notes' shared by every row; technical text + fix behind).
Actions (POST /api/action/runs/<name>, body JSON):
  seen    {"runs": [..]}: "mark seen" -- stores {cycle, ts, best, version}
          per run in user/dash.json last_seen. A refresh is not a visit.
  pin     {"run": r, "pinned": bool}: user/dash.json pinned (a pinned run
          sorts above the others).
A run whose last refresh failed (RunView.error) carries `error`
(chip text, message, failing-for, last-good age) in cards and rows, sorts
first. Actions write dash.json through
app.prefs (dash.settings.Settings); payloads never write.
Every rule is decided here; runs.js only draws. Torch-free.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import numpy as np

from bgrl.core.errors import BgrlError
from bgrl.dash import colours
from bgrl.dash import episodes as E
from bgrl.dash import facets
from bgrl.dash import fmt
from bgrl.dash import theme
from bgrl.dash.quality import plain_of
from bgrl.dash.roles import runs_card_row
from bgrl.dash.settings import update_or_unavailable
from bgrl.dash.strength import n_label, series_info
from bgrl.dash.views import action, payload
from bgrl.play.httpcore import HttpError

log = logging.getLogger(__name__)

CARD_RUNS = 3                    # cards at the top of the page
GPU_PEAK_CYCLES = 10
SPARK_N = 12                     # points in the Runs table's strength sparkline
MAX_COMPARE = 4
_ARROW = {"up": "↑ up", "down": "↓ down", "flat": "~ flat", "unknown": "",
          None: ""}
_LIGHT_WORD = {"ok": "no new alarm", "warn": "new alarm", "bad": "hard alarm"}


# ---- small helpers ----------------------------------------------------------------
def _f(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) \
        and np.isfinite(x) else None


def _score(v: Any) -> str:
    return f"{v:.2f}" if _f(v) is not None else fmt.MISSING


def ago(seconds: Any) -> str:
    """fmt.dur, in days beyond two days ('6.4 d')."""
    s = _f(seconds)
    return f"{s / 86400:.1f} d" if s is not None and s >= 172800 else fmt.dur(s)


def colour_var(slot: Any) -> str:
    """CSS variable of a selected run's slot; '--context' (grey) for a run
    that is not selected (colour only on selection)."""
    if not isinstance(slot, int) or isinstance(slot, bool):
        return "--context"
    n = len(theme.tokens()["runs"])
    return f"--runs-{slot % n + 1}"


def light_of(v: Any) -> dict[str, str]:
    """The run's alarm light: colour class (style.css .st.<cls>) and words. A
    HARD episode is red, a NEW soft one amber; chronic soft alarms are
    neither. A run the server has not read yet is 'collecting'."""
    if getattr(v, "collecting", False):
        return {"cls": "muted", "word": "collecting"}
    cls = (v.light or {}).get("light")
    return {"cls": cls, "word": _LIGHT_WORD[cls]} if cls in _LIGHT_WORD else \
        {"cls": "muted", "word": "alarms not read"}


def last_activity(v: Any, now: float) -> float | None:
    age = (v.activity or {}).get("age_s")
    return now - age if _f(age) is not None else None


# ---- strength ---------------------------------------------------------------------
def headline_anchor(anchors: Mapping[str, Any]) -> str | None:
    """The bot anchor whose latest learner scores are LOWEST on average: the
    strongest fixed bot, the one a score can still move against (a weak
    bot's series sits at its ceiling)."""
    by: dict[str, list[float]] = {}
    for sid, a in anchors.items():
        p = series_info(sid, a)
        if not p or p[2] != "bot_vs_learners":
            continue
        last = (a.get("points") or [{}])[-1]
        s = _f(last.get("score"))
        if s is not None:
            by.setdefault(p[0], []).append(s / (a.get("ceiling") or 1.0))
    if not by:
        return None
    return min(sorted(by), key=lambda k: float(np.mean(by[k])))


def anchor_cell(sid: str, a: Mapping[str, Any]) -> dict[str, Any]:
    """One anchor series' Strength cell (value, CI, trend arrow; the Runs
    table and Strength's summary table share it)."""
    anchor, n, design = series_info(sid, a) or ("?", "?", "?")
    last = (a.get("points") or [{}])[-1]
    trend = (a.get("trend") or {}).get("verdict")
    cap, s = _f(a.get("ceiling")), _f(last.get("score"))
    # a saturated series has no instability ratio; say "at ceiling" only
    # when the latest score is there too
    sat = bool(a.get("saturated")) and cap is not None and s is not None and s >= 0.98 * cap
    return {"sid": sid, "anchor": anchor, "n": n, "design": design,
            "n_label": n_label(n, last.get("fair_from")),
            "score": _f(last.get("score")), "lo": _f(last.get("lo")), "hi": _f(last.get("hi")),
            "text": _score(last.get("score")), "ci": fmt.ci(last.get("lo"), last.get("hi"), _score),
            "trend": trend, "arrow": "at ceiling" if sat else _ARROW.get(trend, ""),
            "saturated": sat, "instability": _f(a.get("instability")),
            "step": last.get("step"), "cycle": last.get("cycle"),
            "trend_all": (a.get("trend_all") or {}).get("verdict"),
            "drawdown": drawdown_flag(a.get("drawdown")),
            "spark": [_f(q.get("score")) for q in (a.get("points") or [])][-SPARK_N:]}


def drawdown_flag(dd: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The DRAWDOWN flag of one series:
    "down from peak at <step>: <peak> → <now>" when eval.stats.drawdown
    flags it, else None. The hover says how it was decided."""
    if not isinstance(dd, Mapping) or not dd.get("flagged"):
        return None
    step = dd.get("peak_x")
    return {"flagged": True, "cls": "warn", "word": "down from peak",
            "peak_step": int(step) if _f(step) is not None else None,
            "peak": _f(dd.get("peak")), "now": _f(dd.get("now")),
            "text": f"down from peak at {fmt.step(step)}: {_score(dd.get('peak'))} → "
                    f"{_score(dd.get('now'))}",
            "title": f"rolling median of the last {dd.get('window')} cycles: "
                     f"{_score(dd.get('now'))} now vs its peak {_score(dd.get('peak'))}; "
                     f"gap {fmt.num(dd.get('gap'))} {fmt.ci(dd.get('lo'), dd.get('hi'))} "
                     f"= {abs(dd.get('z') or 0):.1f} SE (flag above 3; the SE includes the "
                     f"series' own cycle-to-cycle swing)"}


def instability_word(r: float | None) -> str:
    if r is None:
        return ""
    return "≈ noise" if r < 1.5 else ("moving" if r < 3 else "oscillating")


def _headline_series(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The cell headline_cell shows: 1-vs-bots first, else the headline
    anchor, at the first N with a score."""
    for d in ("learner_vs_bots", "bot_vs_learners"):
        for r in rows:
            c = r["cells"].get(d)
            if c and c["score"] is not None:
                return c
    return None


def strength_block(s: Mapping[str, Any] | None, *, anchor: str | None = None) -> dict[str, Any]:
    """Headline dispatch: 'coop' -> mean primary return with CI;
    otherwise anchor scores per N x design. Games with GameModule.role_of
    also get out['roles'], the per-role row (dash.roles.runs_card_row):
    absent for every other game."""
    s = s or {}
    out: dict[str, Any] = {"kind": "anchor", "rows": [], "designs": [], "anchor": None,
                           "elo": None, "instability": None, "others": [], "drawdown": None,
                           "pooled_over_n": bool(s.get("pooled_over_n"))}
    if s.get("unsupported"):
        out["kind"] = "unsupported"
        out["text"] = s["unsupported"]
        return out
    if s.get("outcome") == "coop":
        last = (s.get("coop") or [None])[-1]
        out["kind"] = "coop"
        out["coop"] = None if not last else {
            "mean": last.get("mean"), "text": fmt.num(last.get("mean")),
            "ci": fmt.ci(last.get("lo"), last.get("hi")), "step": last.get("step")}
        return out
    anchors = s.get("anchors") or {}
    head = anchor if anchor else headline_anchor(anchors)
    out["anchor"] = head
    rows: dict[str, dict[str, Any]] = {}
    for sid in sorted(anchors):
        p = series_info(sid, anchors[sid])
        if not p:
            continue
        a_name, n, design = p
        c = anchor_cell(sid, anchors[sid])
        if design == "learner_vs_bots" or a_name == head:
            row = rows.setdefault(n, {"n": n, "label": c["n_label"], "cells": {}})
            row["cells"][design] = c
            if design == "learner_vs_bots":          # the pooled share names its normaliser
                row["label"] = c["n_label"]
        else:
            out["others"].append(c)
    order = sorted(rows, key=lambda n: (not n.isdigit(), int(n) if n.isdigit() else 0))
    out["rows"] = [rows[n] for n in order]
    out["designs"] = [d for d in ("learner_vs_bots", "bot_vs_learners")
                      if any(d in r["cells"] for r in out["rows"])]
    # the run's DRAWDOWN flag: the headline series' (the one headline_cell
    # shows), so the card and the table agree
    head_c = _headline_series(out["rows"])
    out["drawdown"] = (head_c or {}).get("drawdown")
    # games with GameModule.role_of: one row per role
    role_row = runs_card_row(s, head)
    if role_row is not None:
        out["roles"] = role_row
    # instability: the 1-vs-bots series when it has one, else the median of
    # the headline anchor's (saturated series have none)
    lvb = [c["instability"] for r in out["rows"] for d, c in r["cells"].items()
           if d == "learner_vs_bots" and c["instability"] is not None]
    rest = [c["instability"] for r in out["rows"] for d, c in r["cells"].items()
            if d != "learner_vs_bots" and c["instability"] is not None]
    ratio = lvb[0] if lvb else (float(np.median(rest)) if rest else None)
    out["instability"] = None if ratio is None else {
        "ratio": ratio, "text": f"{ratio:.1f}", "word": instability_word(ratio),
        "series": "1 learner vs bots" if lvb else f"{head} vs learners (median over N)"}
    refit = s.get("refit") or {}
    own = [p for p in refit.get("checkpoints") or [] if _f(p.get("median")) is not None]
    if own:
        p = own[-1]
        out["elo"] = {"median": p["median"], "text": fmt.elo(p["median"]),
                      "spread": fmt.iqr(p.get("q25"), p.get("q75"), fmt.elo),
                      "cycle": refit.get("cycle"), "step": p.get("step"),
                      "label": f"mini-eval Elo, rolling median of the last 5 checkpoints "
                               f"(refit @ c{refit.get('cycle')}); run-local scale"}
    return out


DESIGN_WORDS = {"learner_vs_bots": "1 learner vs bots", "bot_vs_learners": "vs learners"}
FAIR_SHARE_UNIT = ("fair-share score: 1.0 = a fair share of the wins at any table size N; "
                   "above 1 = better than a fair share")


def headline_cell(block: Mapping[str, Any]) -> dict[str, Any]:
    """The table's one strength cell: the 1-vs-bots score (else the headline
    anchor at the run's first N); coop -> mean return. The trend arrow is
    shown only when the trend is significant (up / down); a score at its
    ceiling says so in the note."""
    if block.get("kind") == "coop":
        c = block.get("coop") or {}
        return {"text": c.get("text", fmt.MISSING), "ci": c.get("ci", ""), "arrow": "",
                "label": "mean return", "design": "coop", "anchor": None, "n": None,
                "n_label": "", "spark": [], "note": "", "unit": "mean primary return"}
    for d in ("learner_vs_bots", "bot_vs_learners"):
        for r in block.get("rows") or []:
            c = r["cells"].get(d)
            if c and c["score"] is not None:
                # short N in the cell; the label says what normalised a pooled share
                np_ = "pooled N" if r["n"] == "mix" else f"{r['n']}p"
                full = c.get("n_label") or np_
                lab = (f"1 vs bots, {full}" if d == "learner_vs_bots"
                       else f"{c['anchor']} vs learners, {full}")
                sig = c["trend"] in ("up", "down")
                return {"text": c["text"], "ci": c["ci"],
                        "arrow": _ARROW.get(c["trend"], "") if sig else "",
                        "label": lab, "trend": c["trend"], "design": d,
                        "anchor": c["anchor"] if d == "bot_vs_learners" else None,
                        "n": r["n"], "n_label": np_, "spark": c.get("spark") or [],
                        "note": "at ceiling" if c["saturated"] else "",
                        "drawdown": c.get("drawdown"),
                        "unit": FAIR_SHARE_UNIT}
    return {"text": fmt.MISSING, "ci": "", "arrow": "", "label": "", "design": None,
            "anchor": None, "n": None, "n_label": "", "spark": [], "note": "", "unit": ""}


def strength_header(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The Strength column header names what the cells share (design,
    anchor, N); what differs stays in each cell."""
    cs = [c for c in cells if c.get("design")]
    if not cs:
        return {"text": "Strength", "title": "", "per_cell": []}
    designs = {c["design"] for c in cs}
    if designs == {"coop"}:
        return {"text": "Mean return", "title": "mean primary return of the newest checkpoint",
                "per_cell": []}
    bits, per = [], []
    if len(designs) == 1:
        d = next(iter(designs))
        anchors = {c.get("anchor") for c in cs}
        if d == "bot_vs_learners" and len(anchors) == 1:
            bits.append(f"{next(iter(anchors))} vs learners")
        elif d == "learner_vs_bots":
            bits.append(DESIGN_WORDS[d])
        else:
            per.append("anchor")
    else:
        per.append("design")
    ns = {c.get("n_label") for c in cs}
    if len(ns) == 1:
        bits.append(next(iter(ns)))
    else:
        per.append("n")
    return {"text": "Fair share" + (f" ({', '.join(bits)})" if bits else ""),
            "title": FAIR_SHARE_UNIT, "per_cell": per}


def quantity_of(c: Mapping[str, Any]) -> str | None:
    """What a headline cell measures, N aside: 'coop', 'learner_vs_bots' or
    'bot_vs_learners:<anchor>' (None without a score)."""
    d = c.get("design")
    if not d:
        return None
    return f"{d}:{c.get('anchor')}" if d == "bot_vs_learners" else d


def strength_columns(cells: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One Strength column per QUANTITY the rows' headline cells hold:
    learner among bots and "<bot> vs learners" are different numbers and
    never share a column. N is not a quantity: every cell
    carries its own N cue ('pooled N' / '3p'). Order: first seen."""
    out: dict[str, dict[str, Any]] = {}
    for c in cells:
        q = quantity_of(c)
        if q is None or q in out:
            continue
        if q == "coop":
            out[q] = {"id": q, "text": "Mean return",
                      "title": "mean primary return of the newest checkpoint"}
        elif q == "learner_vs_bots":
            out[q] = {"id": q, "text": "Fair share · 1 learner vs bots", "title": FAIR_SHARE_UNIT}
        else:
            out[q] = {"id": q, "text": f"Fair share · {c.get('anchor')} vs learners",
                      "title": FAIR_SHARE_UNIT}
    return list(out.values()) or [{"id": "", "text": "Strength", "title": ""}]


def spark_range(ys: Sequence[Any]) -> dict[str, Any] | None:
    """The sparkline's labels: end value and min / max of
    the points drawn, so the line has a scale."""
    vals = [y for y in (_f(v) for v in ys or []) if y is not None]
    if len(vals) < 2:
        return None
    return {"end": _score(vals[-1]), "min": _score(min(vals)), "max": _score(max(vals)),
            "text": f"{_score(min(vals))}–{_score(max(vals))}"}


def table_caption(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Columns identical on every row collapse into a one-line caption:
    alarms shared by every run; Tags and GPU hidden when empty. Needs >= 2
    rows to call anything "identical". Warnings shared by every run are
    returned in 'shared_warnings' (the page shows them once, in the
    "n notes" chip next to the caption)."""
    hidden, caption = [], []
    shared: list[str] = []
    if len(rows) >= 2:
        al = {r["alarms"]["text"] for r in rows}
        if len(al) == 1:
            hidden.append("alarms")
            caption.append(f"all: {next(iter(al))} alarms")
        texts = [{w["text"] for w in r["warnings"]} for r in rows]
        shared = sorted(set.intersection(*texts)) if texts else []
    if not any((set(w["text"] for w in r["warnings"]) - set(shared)) for r in rows):
        hidden.append("warnings")
    if not any(r.get("tags") for r in rows):
        hidden.append("tags")
    if not any(r.get("gpu") for r in rows):
        hidden.append("gpu")
    return {"hidden": hidden, "caption": caption, "shared_warnings": shared}


def best_step(s: Mapping[str, Any] | None) -> int | None:
    """The refit table's best checkpoint (the current best candidate)."""
    own = [p for p in ((s or {}).get("refit") or {}).get("checkpoints") or []
           if _f(p.get("elo")) is not None]
    return max(own, key=lambda p: p["elo"])["step"] if own else None


# ---- alarms, GPU, since last look -------------------------------------------------
def alarm_line(e: Any) -> str:
    note = getattr(e, "onset_note", "")
    bits = [e.alarm, e.state.lower() + (" (escalated)" if e.escalated else ""),
            f"since c{e.onset_cycle}" + (f" ({note})" if note else "")]
    if getattr(e, "grade", "") == "standing":          # > 3x its threshold
        bits.append(E.STANDING_WORD)
    if _f(e.current_ratio) is not None:
        bits.append(f"now {e.current_ratio:.2g}× threshold")
    if _f(e.worst_ratio) is not None:
        bits.append(f"worst {e.worst_ratio:.2g}×")
    if e.alarm.startswith("gpu_spill") and e.where:
        bits.append(e.where)
    bits += list(e.badges or [])
    return " · ".join(bits)


def alarms_block(eps: Sequence[Any], light: Mapping[str, Any]) -> dict[str, Any]:
    active = [e for e in eps if e.state != "CLEARED"]
    order = {"NEW": 0, "CHRONIC": 1, "ACKED": 2}
    items = [{"alarm": e.alarm, "state": e.state, "tier": e.tier,
              "cls": ("bad" if e.tier == "hard" else "warn") if e.state == "NEW"
              else ("warn" if e.state == "CHRONIC" else "muted"),
              # new vs chronic: a different glyph shape AND weight
              "kind": e.state.lower(),
              "line": alarm_line(e), "hint": e.hint,
              "grade": getattr(e, "grade", ""), "onset_note": getattr(e, "onset_note", ""),
              "escalations": getattr(e, "escalations", 0)}
             for e in sorted(active, key=lambda e: (order.get(e.state, 3), e.alarm))]
    n = {k: (light or {}).get(k, 0) for k in ("new", "chronic", "acked")}
    text = f"{n['new']} new · {n['chronic']} chronic" + \
        (f" ({n['acked']} acked)" if n["acked"] else "")
    badges = sorted({b for e in active for b in e.badges or []})
    return {"text": text, **n, "items": items, "cleared": sum(1 for e in eps
                                                               if e.state == "CLEARED"),
            # escalation onsets over the run, for calibration
            "escalations": sum(getattr(e, "escalations", 0) for e in eps),
            "badges": ["trust region: monitored only (kl_stop off)" if b == "kl_stop off"
                       else b for b in badges]}


def gpu_block(v: Any, fold: Any) -> dict[str, Any] | None:
    g = (v.tables or {}).get("gpu") or {}
    cyc = g.get("cycle") or []
    if not cyc:
        return None
    base = E.gpu_baseline(fold) if fold is not None else None
    now = next((_f(x) for x in reversed(g.get("shared_mb") or []) if _f(x) is not None), None)
    last_c = sorted(set(c for c in cyc if isinstance(c, int)))[-GPU_PEAK_CYCLES:]
    peaks = [_f(x) for c, x in zip(cyc, g.get("shared_max_mb") or []) if c in last_c]
    peaks = [x for x in peaks if x is not None]
    peak = max(peaks) if peaks else None
    spill = base is not None and peak is not None and peak > base + E.GPU_SPILL_MB
    delta = (now - base) if now is not None and base is not None else None
    return {"now_mb": now, "baseline_mb": base, "peak_mb": peak, "spill": spill,
            "text": f"shared {fmt.mb(now)} (baseline {fmt.mb(base)}"
                    + (f", {'+' if delta >= 0 else ''}{int(round(delta))} MB" if delta is not None
                       else "") + ")",
            "peak_text": fmt.mb(peak), "cls": "bad" if spill else "ok"}


def since_last_look(v: Any, seen: Mapping[str, Any] | None) -> dict[str, Any]:
    cyc = [c for c in ((v.tables or {}).get("cycles") or {}).get("cycle", [])
           if isinstance(c, int)]
    if not isinstance(seen, Mapping) or not isinstance(seen.get("cycle"), int):
        return {"first": True, "text": "not marked seen yet", "new_cycles": len(cyc),
                "new_best": None, "new_alarms": 0, "changed": True}
    c0 = seen["cycle"]
    new_cycles = sum(1 for c in cyc if c > c0)
    best = best_step(v.strength)
    new_best = best if best is not None and best != seen.get("best") else None
    new_alarms = sum(1 for e in v.episodes if e.state == "NEW" and e.last_cycle > c0)
    bits = []
    if new_cycles:
        bits.append(f"+{new_cycles} cycle{'s' if new_cycles != 1 else ''}")
    if new_best is not None:
        bits.append(f"new best candidate {new_best}")
    if new_alarms:
        bits.append(f"{new_alarms} new alarm{'s' if new_alarms != 1 else ''}")
    return {"first": False, "text": ", ".join(bits) or "nothing new", "new_cycles": new_cycles,
            "new_best": new_best, "new_alarms": new_alarms, "changed": bool(bits),
            "seen_ts": seen.get("ts"), "seen_cycle": c0}


# ---- per-run summary --------------------------------------------------------------
def _games(v: Any) -> float | None:
    g = [_f(x) for x in ((v.tables or {}).get("cycles") or {}).get("games", [])]
    g = [x for x in g if x is not None]
    return float(sum(g)) if g else None


def _fold(app: Any, run: str) -> Any:
    try:
        return app.collector.state(run).fold
    except (KeyError, AttributeError, BgrlError):
        return None


def _probe_summary(app: Any, run: str, v: Any) -> dict[str, Any] | None:
    """The return ratio from probe records, None without records
    or outside a live app (tests building summaries without a store)."""
    if app is None or not hasattr(app, "store") or not hasattr(app, "collector"):
        return None
    from bgrl.dash.views.cycling import probe_summary
    return probe_summary(app, run, v)


def summary(app: Any, run: str, v: Any, *, now: float, settings: Mapping[str, Any],
            anchor: str | None = None, slots: Mapping[str, int] | None = None
            ) -> dict[str, Any]:
    m = v.meta
    cyc = (v.tables or {}).get("cycles") or {}
    cycles = [c for c in cyc.get("cycle", [])]
    last_cycle = cycles[-1] if cycles else m.state.get("cycle")
    steps = [s for s in cyc.get("step", []) if isinstance(s, (int, float))]
    ts_round = [t for t in cyc.get("ts_round", []) if _f(t) is not None]
    act = last_activity(v, now)
    block = strength_block(v.strength, anchor=anchor)
    cad = _f((v.activity or {}).get("cadence_s"))
    since_cycle = (now - ts_round[-1]) if ts_round else None
    return {
        "run": run, "colour": colour_var((slots or {}).get(run)),
        "selected": run in (slots or {}),
        "light": light_of(v), "collecting": bool(getattr(v, "collecting", False)),
        "pinned": run in (settings.get("pinned") or []),
        "module": m.module, "kind": m.kind, "tags": list(m.tags or []), "doc": m.doc,
        "parent": m.parent, "parent_run": m.parent_run,
        "cycle": last_cycle, "step": steps[-1] if steps else None,
        "step_text": fmt.step(steps[-1]) if steps else fmt.MISSING,
        "games": _games(v), "games_text": fmt.count(_games(v)),
        "last_update": act, "last_update_text": (ago(now - act) + " ago")
        if act is not None else fmt.MISSING,
        "last_cycle": {"ago_s": since_cycle, "typical_s": cad,
                       "text": (f"last cycle {ago(since_cycle)} ago"
                                if since_cycle is not None else "no cycle yet")
                       + (f" (typical {fmt.dur(cad)})" if cad is not None else "")},
        "strength": block, "headline": headline_cell(block),
        "probe": _probe_summary(app, run, v),
        "alarms": alarms_block(v.episodes, v.light),
        "gpu": gpu_block(v, _fold(app, run)),
        "warnings": list(v.warnings or []),
        "since": since_last_look(v, (settings.get("last_seen") or {}).get(run)),
        "version": v.version,
        "error": error_block(v, now),
    }


def error_block(v: Any, now: float) -> dict[str, Any] | None:
    """A run whose last refresh failed: the chip text, the
    full message and how old the data shown is. None for a healthy run."""
    e = getattr(v, "error", None)
    if not e:
        return None
    good = _f(e.get("last_good_ts"))
    since = _f(e.get("since"))
    if e.get("last_good_version") is None or good is None:
        last_good = "no good read of this run yet: nothing below is current"
    else:
        last_good = f"showing the last good data, read {ago(now - good)} ago"
    return {"text": "collect failed", "message": e.get("error") or "",
            "since_text": f"failing for {ago(now - since)}" if since is not None else "",
            "last_good_text": last_good, "last_good_version": e.get("last_good_version")}


def sort_key(row: Mapping[str, Any]) -> tuple:
    """Runs that failed to read, then pinned runs, then the newest activity."""
    rank = 0 if row.get("error") else 1 if row.get("pinned") else 2
    return (rank, -(row.get("last_update") or 0.0), row["run"])


# ---- grouping and filtering (many runs) -----------------------------------------------
NO_SEED_GROUP = "no replicate"


def grouping(runs: Sequence[str], fs: Sequence[Any], sgs: Sequence[Any]) -> dict[str, Any]:
    """How the Runs table (and the run bar's "+ Add run" list) can group the
    runs: by seed group (replicates, when any exist) or by the value of one
    facet that differs between them. options = [{id, label, group_label}]
    ("seed", "f:<facet key>"); groups = {option id: [{label, runs}]} in the
    order the runs are given (the table's sort); of_run = {run: {option id:
    group label}}. A run outside every seed group is "no replicate"."""
    options: list[dict[str, Any]] = []
    of_run: dict[str, dict[str, str]] = {r: {} for r in runs}
    if sgs:
        options.append({"id": "seed", "label": "Seed group", "group_label": "Seeds"})
        sg = {r: g.label for g in sgs for r in g.runs}
        for r in runs:
            of_run[r]["seed"] = sg.get(r, NO_SEED_GROUP)
    for f in fs:
        oid = "f:" + f.key
        options.append({"id": oid, "label": facets.label_of(f.key),
                        "group_label": facets.GROUP_LABELS.get(f.group, f.group)})
        for r in runs:
            of_run[r][oid] = str(f.values.get(r, "–"))
    groups: dict[str, list[dict[str, Any]]] = {}
    for o in options:
        order: dict[str, list[str]] = {}
        for r in runs:
            order.setdefault(of_run[r][o["id"]], []).append(r)
        groups[o["id"]] = [{"label": k, "runs": v} for k, v in order.items()]
    return {"options": options, "groups": groups, "of_run": of_run}


def search_text(run: str, facet_values: Mapping[str, str], *extra: Any) -> str:
    """The lower-case text the Runs filter and the "+ Add run" search match:
    the run name, every differing facet as "label=value" (so "lr=0.001" and
    "0.001" both hit), and extra words (seed group, parent, tags)."""
    parts = [run] + [f"{facets.label_of(k)}={v}" for k, v in facet_values.items()]
    for e in extra:
        if isinstance(e, (list, tuple)):
            parts.extend(str(x) for x in e if x)
        elif e:
            parts.append(str(e))
    return " ".join(parts).lower()


def facet_text(facet_values: Mapping[str, str]) -> str:
    """'label=value · ...' of the differing facets (the Add-run hover)."""
    return " · ".join(f"{facets.label_of(k)}={v}" for k, v in facet_values.items())


# ---- payloads -----------------------------------------------------------------------
def selection(ctx: Any) -> list[str]:
    """The page's run selection (?sel=a,b, in order); empty = none."""
    return [r for r in (ctx.p("sel", "") or "").split(",") if r]


def _summaries(ctx: Any) -> list[dict[str, Any]]:
    app = ctx.app
    now = app.clock()
    settings = app.settings
    anchor = ctx.p("anchor")
    slots = app.select_colours(selection(ctx))
    rows = [summary(app, r, ctx.views[r], now=now, settings=settings, anchor=anchor,
                    slots=slots) for r in ctx.runs]
    return sorted(rows, key=sort_key)


@payload("runs", "bar")
def bar(ctx: Any) -> dict[str, Any]:
    """The shared run bar: every run with its alarm light and last
    activity, and the selection's colours (recording a first selection's
    slot as the run's preference). The page shows the selected runs as
    chips and offers the rest in an "Add run" menu."""
    app = ctx.app
    now = app.clock()
    slots = app.select_colours(selection(ctx))
    t = theme.tokens()
    # the "+ Add run" list filters by facet value and groups like
    # the Runs table (same facets, seed groups and grouping options)
    pkg = app.scope.pkg
    metas = {r: ctx.views[r].meta for r in ctx.runs}
    fs = facets.facets(metas, pkg)
    sgs = facets.seed_groups(metas, pkg)
    sg = {r: g.label for g in sgs for r in g.runs}
    runs = []
    for r in ctx.runs:
        v = ctx.views[r]
        act = last_activity(v, now)
        fv = {f.key: f.values[r] for f in fs}
        runs.append({"run": r, "light": light_of(v),
                     "last_activity": act,
                     "ago": (ago(now - act) + " ago") if act is not None else "",
                     "slot": slots.get(r), "colour": colour_var(slots.get(r)),
                     "hex": t["runs"][slots[r]] if r in slots else t["context"],
                     "search": search_text(r, fv, sg.get(r)),
                     "facet_text": facet_text(fv)})
    runs.sort(key=lambda x: -(x["last_activity"] or 0))
    gp = grouping([x["run"] for x in runs], fs, sgs)
    for x in runs:
        x["groups"] = gp["of_run"].get(x["run"], {})
    return {"runs": runs, "selected": [r for r in selection(ctx) if r in slots],
            "max": colours.MAX_SELECTED, "grouping": {"options": gp["options"]}}


@payload("runs", "cards")
def cards(ctx: Any) -> dict[str, Any]:
    rows = _summaries(ctx)
    return {"cards": recent(rows), "now": ctx.app.clock(), "n_runs": len(rows)}


def recent(rows: Sequence[Mapping[str, Any]], n: int = CARD_RUNS) -> list[Mapping[str, Any]]:
    """The n most recently active runs; runs without any activity (or not
    read yet) are left out."""
    seen = [r for r in rows if r.get("last_update") is not None]
    return sorted(seen, key=lambda r: (-r["last_update"], r["run"]))[:n]


def note_of(w: Mapping[str, Any]) -> dict[str, Any]:
    """A data-quality warning as the Runs page shows it: the plain line, the
    technical text and the fix (quality.plain_of)."""
    return {"code": w.get("code"), "plain": plain_of(w), "text": w.get("text") or "",
            "fix": w.get("fix") or "", "cls": "warn" if w.get("severity") != "info" else ""}


@payload("runs", "facets")
def facets_payload(ctx: Any) -> dict[str, Any]:
    """What differs between the requested runs (?runs=a,b,...), their seed
    groups, the single-seed note and the comparability class of every pair
    (the Compare view's input). Rules come from each run's game
    declaration (GameHooks.dash.rules); undeclared games get the
    conservative default (every spec param / game.* key is a rule)."""
    pkg = ctx.app.scope.pkg
    metas = {r: ctx.views[r].meta for r in ctx.runs}
    rules = rules_of(ctx)
    return {"facets": [f.to_json() for f in facets.facets(metas, pkg)],
            "seed_groups": [g.to_json() for g in facets.seed_groups(metas, pkg)],
            "single_seed": facets.single_seed_note(metas, pkg),
            "comparability": facets.matrix(metas, rules=rules, pkg=pkg),
            "rules_declared": bool(rules)}


def rules_of(ctx: Any) -> dict[str, Any]:
    """{run: RulesDecl} for the runs whose game declares rules."""
    out = {}
    for r in ctx.runs:
        d = getattr(ctx.views[r], "decl", None)
        if d is not None and d.rules is not None:
            out[r] = d.rules
    return out


@payload("runs", "table")
def table(ctx: Any) -> dict[str, Any]:
    rows = _summaries(ctx)
    # facets: what differs between the listed runs, grouped; the
    # module is a facet, so runs of two modules never share a seed group
    pkg = ctx.app.scope.pkg
    metas = {r: ctx.views[r].meta for r in ctx.runs}
    fs = facets.facets(metas, pkg)
    var = [f.key for f in fs]
    sgs = facets.seed_groups(metas, pkg)
    groups = {r: g.label for g in sgs for r in g.runs}
    gp = grouping([row["run"] for row in rows], fs, sgs)
    for row in rows:
        r = row["run"]
        row["variations"] = {f.key: f.values[r] + (" *" if f.changed[r] else "") for f in fs}
        row["seed_group"] = groups.get(r)
        row["warn_text"] = "; ".join(w["text"] for w in row["warnings"])
        # the group of the row under each grouping, and its filter text
        row["groups"] = gp["of_run"].get(r, {})
        row["search"] = search_text(r, {f.key: f.values[r] for f in fs}, groups.get(r),
                                    row.get("parent"), row.get("tags") or [])
    cap = table_caption(rows)
    shared_notes: dict[str, dict[str, Any]] = {}
    for row in rows:
        # data-quality warnings as plain-language notes, the technical text
        # and the fix behind a (?)
        notes = [note_of(w) for w in row["warnings"]]
        row["own_warnings"] = [n for n in notes if n["text"] not in cap["shared_warnings"]]
        for n in notes:
            if n["text"] in cap["shared_warnings"]:
                shared_notes.setdefault(n["text"], n)
        hd = row["headline"]
        hd["col"] = quantity_of(hd) or ""
        hd["spark_range"] = spark_range(hd.get("spark") or [])
    out = {"rows": rows, "variations": var, "seed_groups": bool(groups),
           "notes": list(shared_notes.values()),
           "strength_cols": strength_columns([r["headline"] for r in rows]),
           "facets": {f.key: {"group": f.group, "group_label": facets.GROUP_LABELS[f.group],
                              "label": facets.label_of(f.key)} for f in fs},
           "single_seed": facets.single_seed_note(metas, pkg),
           "caption": cap["caption"], "hidden": cap["hidden"],
           "strength_head": strength_header([r["headline"] for r in rows]),
           "max_compare": MAX_COMPARE, "now": ctx.app.clock(),
           "grouping": {"options": gp["options"], "groups": gp["groups"]}}
    if not rows:
        out["empty"] = {"why": f"no runs of {ctx.app.scope.label} under "
                               f"{ctx.app.runs_root}",
                        "next": "start a run, or point --runs-root at the directory "
                                "holding the run dirs",
                        "command": "bgrl-dash serve --game <pkg> --runs-root <dir>"}
    return out


# ---- actions (user/dash.json) -------------------------------------------------------
# every write goes through app.prefs (dash.settings.Settings)
@action("runs", "seen")
def mark_seen(app: Any, body: Any) -> dict[str, Any]:
    runs = (body or {}).get("runs") if isinstance(body, Mapping) else None
    if not isinstance(runs, list) or not runs or not all(isinstance(r, str) for r in runs):
        raise HttpError("bad_request", "body needs {\"runs\": [run ids]}", {"field": "runs"})
    ids = app.check_runs(list(dict.fromkeys(runs)))
    now = app.clock()
    marks = {}
    for r in ids:                                    # snapshots, outside the settings lock
        v = app.view(r)
        cyc = [c for c in ((v.tables or {}).get("cycles") or {}).get("cycle", [])
               if isinstance(c, int)]
        marks[r] = {"cycle": cyc[-1] if cyc else -1, "ts": now,
                    "best": best_step(v.strength), "version": v.version}
    update_or_unavailable(app, lambda s: s.setdefault("last_seen", {}).update(marks))
    return {"last_seen": marks}


@action("runs", "pin")
def pin(app: Any, body: Any) -> dict[str, Any]:
    if not isinstance(body, Mapping) or not isinstance(body.get("run"), str):
        raise HttpError("bad_request", "body needs {\"run\": id, \"pinned\": bool}",
                        {"field": "run"})
    run = app.check_runs([body["run"]])[0]
    on = bool(body.get("pinned", True))

    def apply(s: dict) -> list[str]:
        pinned = [r for r in s.get("pinned") or [] if r != run] + ([run] if on else [])
        s["pinned"] = sorted(pinned)
        return s["pinned"]
    return {"pinned": update_or_unavailable(app, apply)}


__all__ = ["cards", "table", "mark_seen", "pin", "strength_block", "headline_anchor",
           "facets_payload", "sort_key", "light_of", "recent",
           "since_last_look", "CARD_RUNS",
           "strength_columns", "quantity_of", "spark_range", "note_of",
           "grouping", "search_text", "facet_text", "NO_SEED_GROUP"]

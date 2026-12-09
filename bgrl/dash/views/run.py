"""The Run page: the drill-down for ONE run, reached from any run name
(#v=run&run=<id>).

  GET /api/view/run/page?runs=<one run>
    header      cycle / step, last cycle vs typical, lineage, module, tags
    segments    lifecycle changes, newest first: fresh / fork / config changes
                (with the changed keys) / new segments / code changes / rollbacks /
                stage failures; an event with no step sits at its cycle's step
                (by_cycle) or is 'unplaced' (the page folds this list
                under the lane behind a "List" toggle)
    strength    the anchor scores per N x design with their trend, the refit Elo
                rolling median (views.runs.strength_block) and the headline cell
    health      the six-area strip: per area the status level and a one-line
                reason (views.health matrix for this run); a click opens that
                Health area for this run
    alarms      active episodes with their "what to read" hints, + cleared count
    synthesis   one line when instability > 3 AND probe KL >
                3x target: "the trust region is the first suspect", inputs
                in the hover (dash.gating.synthesis); None otherwise
    escalations escalation onsets over the run
    checkpoints the most recent checkpoints: step, cycle, short hash, present,
                created, refit Elo with CI
    warnings    data-quality warnings; a run whose last refresh failed has
                the full message + the age of the data shown first
                (code collect_failed; also in `error`)
    since       since-last-look (views.runs.since_last_look)
The event lane is the existing figure events/lane?runs=<run>. Torch-free.
"""

from __future__ import annotations

from typing import Any

from bgrl.dash import fmt
from bgrl.dash.panels import PanelCtx
from bgrl.dash.quality import PLAIN
from bgrl.dash.views import PAYLOADS, payload
from bgrl.dash.views import runs as R
from bgrl.play.httpcore import HttpError

SEGMENT_KINDS = ("fresh", "fork", "config_change", "segment_start", "code_change", "rollback",
                 "stage_fail", "paused")
SEGMENT_WORDS = {"fresh": "fresh start", "fork": "fork", "config_change": "config change",
                 "segment_start": "new config segment", "code_change": "code change",
                 "rollback": "rollback", "stage_fail": "stage failed", "paused": "paused"}
RECENT_CKPTS = 8
MAX_SEGMENTS = 20


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def segments(v: Any) -> list[dict[str, Any]]:
    """Lifecycle changes of the run, newest first. An event with no step
    goes to its cycle's step when the cycle is known ('by_cycle'), as on the
    lane (figures/lane.lane_events); one with neither is 'unplaced' and
    listed apart."""
    from bgrl.dash.series import cycle_x
    ev = (v.tables or {}).get("events") or {}
    names = ev.get("name") or []
    cx = cycle_x(v, "step") if names else {}
    out = []
    for i, k in enumerate(names):
        if k not in SEGMENT_KINDS:
            continue
        def col(c: str) -> Any:
            vals = ev.get(c) or []
            return vals[i] if i < len(vals) else None
        cyc, step = col("cycle"), col("step")
        by_cycle = not _num(step) and _num(cyc) and cyc in cx
        if by_cycle:
            step = cx[cyc]
        out.append({"kind": k, "word": SEGMENT_WORDS[k], "cycle": cyc,
                    "step": step, "step_text": fmt.step(step) if _num(step) else fmt.MISSING,
                    "by_cycle": bool(by_cycle), "unplaced": not _num(step),
                    "ts": col("ts"), "detail": col("detail") or "",
                    "cls": "bad" if k == "stage_fail" else ("warn" if k == "rollback" else "")})
    out.sort(key=lambda e: -(e["ts"] or 0.0))
    return out[:MAX_SEGMENTS]


def checkpoints(app: Any, run: str, v: Any) -> list[dict[str, Any]]:
    """The newest checkpoints with their refit Elo when rated."""
    try:
        idx = app.collector.state(run).ckpts
    except (KeyError, AttributeError):
        idx = {}
    elo = {p.get("step"): p for p in (((v.strength or {}).get("refit") or {})
                                      .get("checkpoints") or [])}
    out = []
    for step in sorted(idx, key=lambda s: int(s))[-RECENT_CKPTS:][::-1]:
        c = idx[step]
        e = elo.get(int(step))
        out.append({"step": int(step), "step_text": fmt.step(int(step)), "cycle": c.get("cycle"),
                    "hash": (c.get("weights_hash") or "")[:12], "present": bool(c.get("present")),
                    "created": c.get("created") or "",
                    "elo": fmt.elo(e["elo"], e.get("bound")) if e and e.get("elo") is not None
                    else "", "elo_ci": fmt.ci(e.get("lo"), e.get("hi"), fmt.elo) if e else ""})
    return out


KL_TARGET_DEFAULT = 0.1          # = nn.metrics.DEFAULT_KL_STOP['kl_target']


def probe_kl_x(v: Any) -> float | None:
    """The latest probe KL as a multiple of kl_target (the Health Learner
    area's first panel)."""
    from bgrl.dash.series import key_pts
    kl = key_pts(v, "metrics.probe_kl_end")
    if not kl:
        return None
    tgt = key_pts(v, "kl_stop.kl_target")
    t = tgt[-1][2] if tgt else (v.meta.config or {}).get("learner.kl_stop.kl_target")
    t = float(t) if isinstance(t, (int, float)) and t > 0 else KL_TARGET_DEFAULT
    return float(kl[-1][2]) / t


def synthesis(v: Any) -> dict[str, Any] | None:
    """The one-line synthesis: strength oscillation AND
    large per-cycle policy moves -> the trust region first (dash.gating)."""
    from bgrl.dash import gating
    return gating.synthesis(v.strength, v.episodes, probe_kl_x(v))


def health_strip(ctx: PanelCtx) -> list[dict[str, Any]]:
    """One cell per Health area for this run: level + one-line reason."""
    g = PAYLOADS[("health", "grid")](ctx)
    m = g["matrix"]
    row = m["rows"][0]["cells"] if m["rows"] else {}
    return [{"area": a["id"], "title": a["title"], **{k: row.get(a["id"], {}).get(k)
                                                     for k in ("level", "reason", "detail")}}
            for a in m["areas"]]


@payload("run", "page")
def page(ctx: PanelCtx) -> dict[str, Any]:
    if len(ctx.runs) != 1:
        raise HttpError("bad_request", "the Run page takes exactly one run (?runs=<id>)",
                        {"field": "runs"})
    run = ctx.runs[0]
    app, v = ctx.app, ctx.views[run]
    now = app.clock()
    s = R.summary(app, run, v, now=now, settings=app.settings)
    m = v.meta
    header = {"run": run, "cycle": s["cycle"], "step_text": s["step_text"],
              "games_text": s["games_text"], "last_cycle": s["last_cycle"]["text"],
              "last_update": s["last_update_text"], "module": m.module, "kind": m.kind,
              "doc": m.doc, "tags": list(m.tags or []), "parent": m.parent,
              "parent_run": getattr(m, "parent_run", None),
              "fork_step": getattr(m, "fork_step", None),
              "pinned": s["pinned"]}
    warnings = s["warnings"]
    err = s.get("error")
    if err:
        # the full message and the age of what is shown, first in
        # the page's warning list (run.js draws it like any warning)
        warnings = [{"code": "collect_failed", "plain": PLAIN["collect_failed"],
                     "text": " · ".join(x for x in (err["message"], err["since_text"],
                                                    err["last_good_text"]) if x)}] + warnings
    return {"run": run, "header": header, "segments": segments(v),
            "strength": s["strength"], "headline": s["headline"],
            "health": health_strip(ctx), "alarms": s["alarms"],
            "checkpoints": checkpoints(app, run, v), "warnings": warnings,
            "since": s["since"], "gpu": s["gpu"], "error": err,
            "synthesis": synthesis(v),
            "escalations": sum(getattr(e, "escalations", 0) for e in v.episodes)}


__all__ = ["page", "segments", "checkpoints", "health_strip", "SEGMENT_KINDS", "synthesis",
           "probe_kl_x"]

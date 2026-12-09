"""Strength of one run, from what it already logged.

  refit     the LAST mini-eval event's ratings: every checkpoint re-rated by
            one fit over all mini ledgers so far (scale elo_mini:<run>:
            refit@c<k>), from the event's `ratings`, which pool the
            table sizes: with more than one N the table says 'pooled
            over N' (the event's per-N fits, ratings_by_n, are printed in
            the cycle report; the Studies tab refits per N).
  asof      each eval event's rating of its NEWEST checkpoint, as rated
            then (scale elo_mini:<run>:asof). An old checkpoint's as-of and
            refit values differ: the pool and anchoring moved since.
  anchors   fair-share scores (eval.stats.fair_share_score: 1.0 = a fair
            share at any N) per (anchor, N, design):
              bot_vs_learners  from the mini_c<cycle> ledgers: tables
                               {newest: N-1, bot: 1}; the learners' share
              learner_vs_bots  from the round events' per_entry.vs_bots
                               (one learner seat among bots): result_mean,
                               scaled by N when the run plays one N, else
                               N = 'mix', scaled by 1 / the same cycle's
                               mirror result_mean (E[1/N] of the mix;
                               fair_from 'mirror'); unscaled (scaled
                               False) when a cycle has no mirror entry
  trends    'trend' = eval.stats.recent_trend: the trend over the trailing
            window (max(10 cycles, last 25% of steps)) -- what the cards
            show; 'trend_all' = eval.stats.trend over the whole run (context
            in the drill-down). 'up' / 'down' only when the block-bootstrap
            CI of the Theil-Sen slope excludes 0
  drawdown  eval.stats.drawdown per series: the rolling median (3) against
            its running max; flagged = "down from peak"
  instability  eval.stats.instability_ratio per anchor series (first
            differences: detrended)
  CIs       boundary-safe: Wilson at 0 / all wins, clamped to [0, ceiling]
  vs_prev_n the newest checkpoint vs the PREVIOUS one per table size N > 2,
            from the mini ledgers' {newest: N-1, previous: 1} cells:
            the newest seats' fair share x N (1.0 = as strong as its
            predecessor; scale scales.vs_prev(n)), with the series stats and
            a 'streak' {streak, flagged, since_step, longest}: flagged when
            the last STREAK_MIN+ points all have their upper CI below 1.
            Kept apart from 'anchors' (not a bot anchor).
  vs_prev   the 2-seat win share as logged (event vs_prev of kind
            'head_to_head', or without a kind)
  vs_prev_rank  per N > 2 the rank score as logged (vs_prev.by_n entries of
            kind 'rank_score'): finishing places, 0.5 = even. Not a win
            share, so never in vs_prev, and not vs_prev_n's fair share
            (1.0 = even), so a scale of its own (scales.vs_prev_rank).
            {scale id: {n, points}}; empty when no event logs one.
  roles     (games with GameModule.role_of only) the anchor
            scores per (anchor, N, design, ROLE): the mini ledgers' seats are
            mapped to roles by role_of on each row's spec (torch-free; a
            slot's logged 'role' wins), and the newest checkpoint's seats of
            one role score fair share x N over the games where it held that
            role. A role's FAIR share is the role's own self-play share x N
            (round per_role result_mean of the same cycle: what an equally
            strong opponent leaves a seat of that role; 'fair_from'
            'self-play'), else 1.0 ('equal'). At N = 2 the series is also the
            learner among bots per role. out['roles'] = {names, seat_roles
            ({seat: role} when every spec fixes it, else None), anchors:
            {scales.role_score id: {anchor, n, design, role, points, fair,
            **series stats}}}. Absent for a game without role_of: nothing
            else in the payload changes.
  context_gap(anchors, anchor)  clones vs bot minus learner among bots, per N
  rolling   trailing median and IQR (window 5) of the refit Elo by step
Outcome 'coop' runs report the mean primary return of the newest
checkpoint per eval event instead (scale coop_mean:<stream>); 2-seat runs
also get the vs-previous score series (as logged). The caller passes the
GameModule's outcome and primary_stream (DashCore, from decl_for):
views never guess them. Outcome 'teams' yields no numbers, only
out['unsupported'] (FFA shares would be wrong for team games).
StrengthCache keeps per-study anchor results in <store>/derived/runs/
<run>/strength.json and re-reads a study ledger only when the collector
reports it changed. Torch-free.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from bgrl.core.io import atomic_write_json, ensure_dir, read_json
from bgrl.dash import scales
from bgrl.dash.figures.series import rolling
from bgrl.eval import stats

log = logging.getLogger(__name__)

CACHE_FILE = "strength.json"
CACHE_VERSION = 3            # bump when study_anchor_scores changes: old caches are dropped
STREAK_MIN = 3               # vs-prev: this many consecutive points with upper CI < 1
TEAMS_UNSUPPORTED = "team outcomes are not supported yet"
_STEP = re.compile(r"^(?P<run>.+)/(?P<step>\d+)$")


def step_of(entrant: str, run_id: str | None = None) -> int | None:
    m = _STEP.match(str(entrant))
    if not m or (run_id is not None and m.group("run") != run_id):
        return None
    return int(m.group("step"))


def _read_rows(path: Path) -> list[dict]:
    out = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and "slots" in r and "returns" in r:
            out.append(r)
    return out


OTHER_SEAT = "\x00other role"            # a renamed learner seat (per-role scores)


def row_roles(row: Mapping[str, Any], roles: Callable[..., list[str] | None] | None
              ) -> list[str] | None:
    """[role of seat 0..n-1] of a ledger row: the slots' logged 'role' when
    every slot has one, else roles(spec, n) (GameModule.role_of through
    dash.decl.Decl.roles), else None."""
    n = int(row.get("num_players") or len(row.get("slots") or []))
    logged = {int(s["seat"]): s.get("role") for s in row.get("slots") or []}
    if n and all(isinstance(logged.get(i), str) and logged[i] for i in range(n)):
        return [logged[i] for i in range(n)]
    if roles is None:
        return None
    got = roles(row.get("spec") or {"num_players": n}, n)
    return list(got) if got and len(got) == n else None


def _role_rows(rows: Sequence[Mapping[str, Any]], entrant: str, role: str,
               roles: Callable[..., list[str] | None] | None) -> list[dict]:
    """The rows where `entrant` holds a seat of `role`, with its seats of
    other roles renamed (stats.fair_share_score then scores that role's
    seats only)."""
    out = []
    for r in rows:
        rr = row_roles(r, roles)
        if rr is None:
            continue
        slots, hit = [], False
        for s in r["slots"]:
            seat = int(s["seat"])
            if str(s["entrant"]) == entrant and seat < len(rr) and rr[seat] != role:
                slots.append({**s, "entrant": OTHER_SEAT})
            else:
                hit |= str(s["entrant"]) == entrant
                slots.append(s)
        if hit:
            out.append({**r, "slots": slots})
    return out


def study_role_scores(rows: Sequence[Mapping[str, Any]], run_id: str, latest: str,
                      by: Mapping[tuple[str, int], list], *, primary: str = "win",
                      n_boot: int = 200, seed: int = 0,
                      roles: Callable[..., list[str] | None] | None = None) -> list[dict]:
    """Per (bot, N, role): the newest checkpoint's seats OF THAT ROLE against
    the bot, fair share x N over the games where it held the role (the
    module doc's 'roles'). `by` = study_anchor_scores' cells. A point's
    ceiling is N / (the newest's seats of the role)."""
    out = []
    for (other, n), rs in sorted(by.items()):
        if not other.startswith("bot:"):
            continue
        names = sorted({x for r in rs for x in (row_roles(r, roles) or [])})
        for role in names:
            sub = _role_rows(rs, latest, role, roles)
            if not sub:
                continue
            fs = stats.fair_share_score(sub, latest, n=n, primary_stream=primary,
                                        n_boot=n_boot, seed=seed)
            if fs["score"] is None:
                continue
            held = [sum(1 for s in r["slots"] if str(s["entrant"]) == latest) for r in sub]
            out.append({"anchor": other, "n": n, "design": "bot_vs_learners", "role": role,
                        "latest": latest, "step": step_of(latest, run_id),
                        "score": fs["score"], "lo": fs["lo"], "hi": fs["hi"],
                        "n_games": fs["n_games"],
                        "ceiling": n / max(1, int(np.median(held)))})
    return out


def study_anchor_scores(rows: Sequence[Mapping[str, Any]], run_id: str, *,
                        primary: str = "win", n_boot: int = 200, seed: int = 0,
                        roles: Callable[..., list[str] | None] | None = None) -> list[dict]:
    """Scores of one mini study, per table size: bot_vs_learners (the newest
    own checkpoint's N-1 seats against each bot) and, for N > 2, the
    newest's N-1 seats against the PREVIOUS checkpoint (design
    scales.PREV_DESIGN, anchor 'prev'; the predecessor may be a fork
    parent's checkpoint). Two-seat vs-prev stays with the eval event's
    vs_prev (as logged). With roles (GameModule.role_of) also the
    per-role cells of study_role_scores (entries carrying 'role'); rows whose
    slots log a role use it even without the callable."""
    own = {str(s["entrant"]) for r in rows for s in r["slots"]
           if step_of(s["entrant"], run_id) is not None}
    if not own:
        return []
    latest = max(own, key=lambda e: step_of(e, run_id))
    out = []
    by: dict[tuple[str, int], list] = {}
    for r in rows:
        comp = r.get("composition") or {}
        n = int(r["num_players"])
        if set(comp) - {latest} and comp.get(latest) == n - 1:
            other = next(e for e in comp if e != latest)
            if other.startswith("bot:"):
                by.setdefault((other, n), []).append(r)
            elif n > 2 and step_of(other) is not None:
                by.setdefault((other, n), []).append(r)
    # one predecessor per N: the newest checkpoint older than `latest`
    prevs: dict[int, str] = {}
    for other, n in by:
        if not other.startswith("bot:") and (n not in prevs or
                                              step_of(other) > step_of(prevs[n])):
            prevs[n] = other
    by = {k: v for k, v in by.items() if k[0].startswith("bot:") or prevs.get(k[1]) == k[0]}
    for (other, n), rs in sorted(by.items()):
        fs = stats.fair_share_score(rs, latest, n=n, primary_stream=primary, n_boot=n_boot,
                                    seed=seed)
        if fs["score"] is None:
            continue
        prev = not other.startswith("bot:")
        out.append({"anchor": scales.PREV_ANCHOR if prev else other, "n": n,
                    "design": scales.PREV_DESIGN if prev else "bot_vs_learners",
                    "latest": latest, "step": step_of(latest, run_id), "score": fs["score"],
                    "lo": fs["lo"], "hi": fs["hi"], "n_games": fs["n_games"],
                    **({"prev": other, "prev_step": step_of(other)} if prev else {})})
    if roles is not None or any(s.get("role") for r in rows[:1] for s in r["slots"]):
        out += study_role_scores(rows, run_id, latest, by, primary=primary, n_boot=n_boot,
                                 seed=seed, roles=roles)
    return out


def below_streak(pts: Sequence[Mapping[str, Any]], *, ref: float = 1.0,
                 min_len: int = STREAK_MIN) -> dict[str, Any]:
    """The trailing run of points (by step) whose upper CI is below `ref`
    (the newest checkpoint was worse than its predecessor,
    beyond noise, several evals in a row). A point without a CI breaks the
    run. Returns {streak, flagged, since_step, longest, min_len}."""
    use = sorted((p for p in pts if p.get("step") is not None), key=lambda p: p["step"])
    below = [_finite(p.get("hi")) is not None and p["hi"] < ref for p in use]
    k = 0
    for b in reversed(below):
        if not b:
            break
        k += 1
    longest = run = 0
    for b in below:
        run = run + 1 if b else 0
        longest = max(longest, run)
    return {"streak": k, "flagged": k >= min_len,
            "since_step": use[len(use) - k]["step"] if k else None,
            "longest": longest, "min_len": min_len}


class StrengthCache:
    """Per-study anchor results of one run, persisted in the store. `roles`:
    the game's role mapping (dash.decl.Decl.roles) or None; the
    file records whether it was used ('roles', absent = False, so caches of
    games without roles stay valid), and use_roles() drops results computed
    the other way."""

    def __init__(self, path: Path | None):
        self.path = path
        self.studies: dict[str, list[dict]] = {}
        self.roles: Callable[..., list[str] | None] | None = None
        self._with_roles = False
        if path is not None and path.is_file():
            try:
                d = read_json(path)
                if d.get("version") == CACHE_VERSION:
                    self.studies = dict(d.get("studies") or {})
                    self._with_roles = bool(d.get("roles", False))
            except (OSError, ValueError, AttributeError):
                self.studies = {}

    def use_roles(self, roles: Callable[..., list[str] | None] | None) -> bool:
        """Set the role mapping; True when the cached studies were computed
        with(out) roles the other way and were dropped (re-read them all)."""
        self.roles = roles
        if self._with_roles == (roles is not None):
            return False
        self._with_roles = roles is not None
        dropped = bool(self.studies)
        self.studies = {}
        return dropped

    def update(self, run_path: Path, run_id: str, changed: Iterable[str],
               gone: Iterable[str] = (), *, primary: str = "win") -> bool:
        dirty = False
        for s in gone:
            dirty |= self.studies.pop(s, None) is not None
        for s in sorted(set(changed)):
            rows = _read_rows(run_path / "eval" / s / "results.jsonl")
            self.studies[s] = study_anchor_scores(rows, run_id, primary=primary,
                                                  seed=_seed(s), roles=self.roles)
            dirty = True
        if dirty and self.path is not None:
            ensure_dir(self.path.parent)
            doc = {"version": CACHE_VERSION, "studies": self.studies}
            if self._with_roles:
                doc["roles"] = True
            atomic_write_json(self.path, doc, indent=None)
        return dirty


def _seed(study: str) -> int:
    m = re.search(r"(\d+)$", study)
    return int(m.group(1)) if m else 0


def _ns_of(config: Mapping[str, Any]) -> list[int]:
    """Table sizes the run trains on (selfplay.specs.<i>.params.num_players
    with weight > 0)."""
    ns = set()
    for k, v in config.items():
        m = re.match(r"^selfplay\.specs\.(\d+)\.params\.num_players$", k)
        if m and isinstance(v, int):
            w = config.get(f"selfplay.specs.{m.group(1)}.weight", 1)
            if not isinstance(w, (int, float)) or w > 0:
                ns.add(v)
    return sorted(ns)


def _finite(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) \
        and np.isfinite(x) else None


def _ceiling(pts: list[dict]) -> float | None:
    """The best possible score of a series: N / (N - 1) for bot_vs_learners
    and vs-prev (the newest's N-1 copies win every game), N for
    learner_vs_bots."""
    p = pts[0] if pts else {}
    if _finite(p.get("ceiling")) is not None:        # a per-role series
        return float(p["ceiling"])
    n = p.get("n")
    if not isinstance(n, int) or n < 2:
        return None
    return n / (n - 1) if p.get("design") in ("bot_vs_learners", scales.PREV_DESIGN) \
        else float(n)


def _series_stats(pts: list[dict]) -> dict[str, Any]:
    # `is not None`: a score of exactly 0 (every game lost) is a point, not a
    # gap (dropping it would hide the start of a rise and the floor of a
    # collapse)
    use = [p for p in pts if p.get("step") is not None and _finite(p.get("score")) is not None]
    x = [p["step"] for p in use]
    y = [p["score"] for p in use]
    se = [((p["hi"] - p["lo"]) / 3.92) if _finite(p.get("lo")) is not None
          and _finite(p.get("hi")) is not None else np.nan for p in use]
    cap = _ceiling(pts)
    # a series pinned at its ceiling has a collapsed CI: its instability
    # ratio would measure the CI collapsing, not the policy moving
    saturated = bool(cap and y and np.mean([v >= 0.98 * cap for v in y]) >= 0.8)
    dd = stats.drawdown(x, y, se)
    if saturated:
        dd = {**dd, "flagged": False, "reason": "at ceiling"}
    return {"trend": stats.recent_trend(x, y),
            "trend_all": stats.trend(x, y) if len(x) >= 4 else dict(_UNKNOWN),
            "drawdown": dd,
            "instability": None if saturated else stats.instability_ratio(y, se, x=x),
            "ceiling": cap, "saturated": saturated}


_UNKNOWN = {"slope": None, "lo": None, "hi": None, "verdict": "unknown"}


def _lvb_ci(e: Mapping[str, Any], k: float) -> tuple[float | None, float | None]:
    """The learner-among-bots CI, scaled by k (N, or 1 / the mirror share)
    and boundary-safe: the round's normal-approximation
    result_ci goes below 0 near 0 and collapses to [0, 0] when every game is
    lost; such a CI is replaced by the Wilson interval of result_mean over
    the round's games, and every CI is clamped to [0, k] (k = the score of a
    learner that wins every game)."""
    ci = e.get("result_ci") or [None, None]
    lo, hi = (_finite(ci[0]) if len(ci) > 0 else None), (_finite(ci[1]) if len(ci) > 1 else None)
    m, games = _finite(e.get("result_mean")), e.get("games")
    degenerate = lo is None or hi is None or hi - lo <= 0.0
    if m is not None and 0.0 <= m <= 1.0 and isinstance(games, int) and games > 0 and \
            (degenerate or m <= 0.0 or m >= 1.0):
        lo, hi = stats.wilson(m, games)
    if lo is None or hi is None:
        return None, None
    return stats.clamp_ci(lo * k, hi * k, 0.0, k)


def strength(run_id: str, fold: Any, *, config: Mapping[str, Any] | None = None,
             studies: Mapping[str, list[dict]] | None = None,
             outcome: str = "ffa", primary: str = "win",
             roles: Callable[..., list[str] | None] | None = None) -> dict[str, Any]:
    """The run's strength result (module docstring). roles: the game's role
    mapping (dash.decl.Decl.roles) when it declares role_of, else None."""
    ns = _ns_of(config or {})
    out: dict[str, Any] = {"run": run_id, "outcome": outcome, "primary": primary, "ns": ns,
                           "pooled_over_n": len(ns) > 1, "refit": None, "asof": [],
                           "anchors": {}, "coop": [], "vs_prev": [], "vs_prev_n": {},
                           "vs_prev_rank": {}}
    if outcome == "teams":
        # FFA shares / Elo would be wrong numbers for team games: show nothing
        out["unsupported"] = TEAMS_UNSUPPORTED
        return out
    state = fold.state()
    evals = [(c, s["eval"]) for c, s in state.items() if s.get("eval")]
    if evals:
        c_last, ev = evals[-1]
        pts = []
        for e, r in (ev.get("ratings") or {}).items():
            pts.append({"entrant": e, "step": step_of(e, run_id), "elo": _finite(r.get("elo")),
                        "lo": _finite(r.get("lo")), "hi": _finite(r.get("hi")),
                        "games": r.get("games"), "bound": r.get("bound")})
        own = sorted((p for p in pts if p["step"] is not None), key=lambda p: p["step"])
        med, q1, q3 = rolling([p["elo"] if p["elo"] is not None else np.nan for p in own], 5)
        for p, m, a, b in zip(own, med, q1, q3):
            p["median"], p["q25"], p["q75"] = (None if not np.isfinite(v) else float(v)
                                               for v in (m, a, b))
        xs = [p["step"] for p in own if p["elo"] is not None]
        ys = [p["elo"] for p in own if p["elo"] is not None]
        out["refit"] = {"cycle": c_last, "scale": scales.elo_mini(run_id, c_last),
                        "anchor": ev.get("anchor"), "checkpoints": own,
                        "others": [p for p in pts if p["step"] is None],
                        "trend": stats.recent_trend(xs, ys) if len(xs) >= 4 else None,
                        "trend_all": stats.trend(xs, ys) if len(xs) >= 4 else None}
    for c, ev in evals:
        latest = ev.get("latest")
        r = (ev.get("ratings") or {}).get(latest) or {}
        if latest and r:
            out["asof"].append({"cycle": c, "entrant": latest, "step": step_of(latest, run_id),
                                "elo": _finite(r.get("elo")), "lo": _finite(r.get("lo")),
                                "hi": _finite(r.get("hi")), "bound": r.get("bound")})
        if isinstance(ev.get("scores"), Mapping) and latest in ev["scores"]:
            s = ev["scores"][latest]
            out["coop"].append({"cycle": c, "step": step_of(latest, run_id),
                                "mean": _finite(s.get("mean")), "lo": _finite(s.get("lo")),
                                "hi": _finite(s.get("hi")), "n": s.get("n")})
        vp = ev.get("vs_prev")
        if not isinstance(vp, Mapping):
            continue
        for n, e in (vp.get("by_n") or {}).items():
            if e.get("kind") == "rank_score" and _finite(e.get("score")) is not None:
                out["vs_prev_rank"].setdefault(
                    scales.vs_prev_rank(n), {"n": int(n), "points": []})["points"].append(
                    {"cycle": c, "step": step_of(latest, run_id), "score": e["score"],
                     "lo": _finite(e.get("score_lo")), "hi": _finite(e.get("score_hi")),
                     "n_games": e.get("n"), "n_groups": e.get("n_groups"),
                     "note": e.get("note"), "prev_step": step_of(ev.get("prev") or "")})
        if vp.get("kind", "head_to_head") == "head_to_head" and \
                _finite(vp.get("score")) is not None:
            out["vs_prev"].append({"cycle": c, "step": step_of(latest, run_id),
                                   "score": vp["score"], "lo": _finite(vp.get("score_lo")),
                                   "hi": _finite(vp.get("score_hi")), "n": vp.get("n")})
    out["asof_scale"] = scales.elo_mini(run_id, asof=True)
    if outcome == "coop" or out["coop"]:
        out["coop_scale"] = f"coop_mean:{primary}"
    # anchor scores, design bot_vs_learners (mini ledgers)
    series: dict[str, list[dict]] = {}
    prev: dict[str, list[dict]] = {}
    role_pts: dict[str, list[dict]] = {}
    for study in sorted(studies or {}, key=_seed):
        for a in (studies or {})[study]:
            if a.get("role") is not None:            # per-role cells
                role_pts.setdefault(scales.role_score(a["anchor"], a["n"], a["design"],
                                                      a["role"]), []).append(
                    {"cycle": _seed(study), **a})
                continue
            if a.get("design") == scales.PREV_DESIGN:
                prev.setdefault(scales.vs_prev(a["n"]), []).append({"cycle": _seed(study), **a})
                continue
            sid = scales.anchor_score(a["anchor"], a["n"], "bot_vs_learners")
            series.setdefault(sid, []).append({"cycle": _seed(study), **a})
    out["vs_prev_n"] = {}
    for sid, pts in sorted(prev.items()):
        pts.sort(key=lambda p: (p.get("step") is None, p.get("step") or 0))
        p0 = pts[0]
        out["vs_prev_n"][sid] = {"anchor": p0["anchor"], "n": p0["n"], "design": p0["design"],
                                 "points": pts, **_series_stats(pts),
                                 "streak": below_streak(pts)}
    # design learner_vs_bots (round events)
    n_lvb: int | str = ns[0] if len(ns) == 1 else "mix"
    raw = []
    for c, s in state.items():
        pe = (s.get("round") or {}).get("per_entry") or {}
        e = pe.get("vs_bots")
        if not isinstance(e, Mapping) or _finite(e.get("result_mean")) is None:
            continue
        m = pe.get("mirror")
        fair = _finite(m.get("result_mean")) if isinstance(m, Mapping) else None
        raw.append((c, s, e, fair if fair is not None and fair > 0 else None))
    # Over a mix of table sizes the share is not scaled by one N. The same
    # cycle's mirror games (every seat a learner) give the fair share for the
    # run's table-size mix, E[1/N], so share / mirror is 1.0 at a fair share
    # (approximation: assumes vs-bots games follow the self-play N mix).
    # Without a mirror at every cycle the series stays unscaled.
    by_mirror = n_lvb == "mix" and raw and all(r[3] is not None for r in raw)
    lvb = []
    for c, s, e, fair in raw:
        k = float(n_lvb) if isinstance(n_lvb, int) else (1.0 / fair if by_mirror else 1.0)
        lo, hi = _lvb_ci(e, k)
        step = ((s.get("round") or {}).get("clocks") or {}).get("step")
        lvb.append({"cycle": c, "step": step, "score": e["result_mean"] * k,
                    "lo": lo, "hi": hi,
                    "n_games": e.get("games"), "n": n_lvb, "anchor": "bots",
                    "design": "learner_vs_bots",
                    "scaled": isinstance(n_lvb, int) or bool(by_mirror),
                    "fair_from": "n" if isinstance(n_lvb, int) else
                                 ("mirror" if by_mirror else None)})
    if lvb:
        series[scales.anchor_score("bots", n_lvb, "learner_vs_bots")] = lvb
    for sid, pts in series.items():
        p0 = pts[0]
        out["anchors"][sid] = {"anchor": p0["anchor"], "n": p0["n"], "design": p0["design"],
                               "points": pts, **_series_stats(pts)}
    if roles is not None or role_pts:
        out["roles"] = role_block(state, role_pts, config or {}, ns, roles)
    return out


def role_fair(state: Mapping[int, Any], ns: Sequence[int]) -> dict[str, dict[int, float]]:
    """{role: {cycle: fair share x N}}: the round's per_role result_mean (the
    learner's self-play share in that role) x N, when the run plays one N
    (several N: no per-role fair share, the caller uses 1.0)."""
    if len(ns) != 1:
        return {}
    out: dict[str, dict[int, float]] = {}
    for c, s in state.items():
        for r, e in ((s.get("round") or {}).get("per_role") or {}).items():
            m = _finite(e.get("result_mean")) if isinstance(e, Mapping) else None
            if m is not None and m > 0:
                out.setdefault(str(r), {})[c] = m * ns[0]
    return out


def role_block(state: Mapping[int, Any], role_pts: Mapping[str, list[dict]],
               config: Mapping[str, Any], ns: Sequence[int],
               roles: Callable[..., list[str] | None] | None) -> dict[str, Any]:
    """strength()['roles'] (the module doc's 'roles')."""
    from bgrl.dash.roles import seat_roles, spec_params
    fixed, names = seat_roles(spec_params(config), roles) if roles is not None else (None, [])
    fair = role_fair(state, ns)
    anchors: dict[str, Any] = {}
    for sid, pts in sorted(role_pts.items()):
        pts.sort(key=lambda p: (p.get("step") is None, p.get("step") or 0))
        p0 = pts[0]
        for p in pts:
            f = fair.get(p0["role"], {})
            # the round of the same cycle (or the newest before it)
            cs = [c for c in f if c <= p["cycle"]]
            p["fair"] = f[max(cs)] if cs else None
            p["fair_from"] = "self-play" if cs else "equal"
        known = [p["fair"] for p in pts if p["fair"] is not None]
        anchors[sid] = {"anchor": p0["anchor"], "n": p0["n"], "design": p0["design"],
                        "role": p0["role"], "points": pts,
                        "fair": float(np.median(known)) if known else 1.0,
                        "fair_from": "self-play" if known else "equal", **_series_stats(pts)}
    names = sorted(set(names) | {a["role"] for a in anchors.values()})
    return {"names": names, "seat_roles": fixed, "anchors": anchors}


def context_gap(anchors: Mapping[str, Any], anchor: str) -> dict[str, dict[str, Any]]:
    """The 'context gap' per table size N: at each
    checkpoint step that has both, the learners' fair-share score as N-1
    clones against `anchor` (bot_vs_learners) MINUS the score of one
    learner among bots (learner_vs_bots) at the same N. Both are fair
    shares, so 0 = the policy does as well alone among bots as with its
    clones. A gap that GROWS while the learner-among-bots score falls is the
    collusion reading: the clones help each other (or play a style that
    only works against copies of itself) rather than getting stronger.
    Matched by step: the mini-eval rates checkpoint s, the round at step s
    plays the same policy. CI: diff_interval (Newcombe / MOVER) from the two
    points' CIs; 'insufficient' when an arm has none. No alarm.
    A learner-among-bots share pooled over N has no per-N partner: no gap.
    Returns {n: {anchor, n, points: [{step, cycle, gap, lo, hi, clones,
    learner, insufficient}]}}."""
    by_n: dict[str, dict[str, list[dict]]] = {}
    for sid, a in anchors.items():
        info = series_info(sid, a)
        if info is None:
            continue
        a_name, n, design = info
        if design == "bot_vs_learners" and a_name == anchor:
            by_n.setdefault(n, {})["clones"] = a.get("points") or []
        elif design == "learner_vs_bots":
            by_n.setdefault(n, {})["learner"] = a.get("points") or []
    out: dict[str, dict[str, Any]] = {}
    for n, d in sorted(by_n.items()):
        if "clones" not in d or "learner" not in d:
            continue
        lv = {p["step"]: p for p in d["learner"]
              if p.get("step") is not None and _finite(p.get("score")) is not None}
        pts = []
        for c in d["clones"]:
            l_ = lv.get(c.get("step"))
            if l_ is None or _finite(c.get("score")) is None:
                continue
            g = stats.diff_interval(c["score"], _finite(c.get("lo")), _finite(c.get("hi")),
                                    l_["score"], _finite(l_.get("lo")), _finite(l_.get("hi")))
            pts.append({"step": c["step"], "cycle": c.get("cycle"), "gap": g["d"],
                        "lo": g["lo"], "hi": g["hi"], "insufficient": g["insufficient"],
                        "clones": c["score"], "learner": l_["score"]})
        if pts:
            out[n] = {"anchor": anchor, "n": n, "points": sorted(pts, key=lambda p: p["step"])}
    return out


def n_label(n: Any, fair_from: str | None = None) -> str:
    """'3p', or for a share pooled over table sizes what normalised it: the
    same cycle's mirror games (E[1/N]), else nothing."""
    if str(n) != "mix":
        return f"{n}p"
    return ("pooled N (normalised by mirror E[1/N])" if fair_from == "mirror"
            else "pooled N (unscaled share)")


def series_info(sid: str, a: Mapping[str, Any]) -> tuple[str, str, str] | None:
    """(anchor, n as text, design) of one anchor series, from its structured
    fields (never re-parsed from the scale id, whose anchor
    part may contain colons); None when the series carries none."""
    p0 = (a.get("points") or [{}])[0] if isinstance(a, Mapping) else {}
    anchor = a.get("anchor", p0.get("anchor")) if isinstance(a, Mapping) else None
    n = a.get("n", p0.get("n")) if isinstance(a, Mapping) else None
    design = a.get("design", p0.get("design")) if isinstance(a, Mapping) else None
    if anchor is None or n is None or design not in scales.DESIGNS:
        return None
    return str(anchor), str(n), str(design)


__all__ = ["strength", "study_anchor_scores", "series_info", "n_label", "StrengthCache", "step_of",
           "context_gap", "below_streak", "study_role_scores", "row_roles", "role_block",
           "role_fair",
           "CACHE_FILE", "TEAMS_UNSUPPORTED", "STREAK_MIN"]

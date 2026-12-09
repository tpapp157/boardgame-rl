"""Pick checkpoint: one run's checkpoints ranked on a scale, and the
commands that would confirm the best.

  GET /api/view/pick/table?runs=<run>&scale=<target id>&n=<N>
    scales      the scales this run can be ranked on: the run-local refit of
                its mini-evals (r:<run>, the default), every non-mini study in
                the run's eval/ dir (s:) and every named pool (p:); each with
                its fit state. The fits are the Studies fits (dash.fitworker,
                background, CPU); the page starts a missing / stale one with
                POST /api/action/studies/fit, like the Studies page. The
                run-local refit reads 'debounced' (no refit by
                itself) until its fit is refit_every (5) cycles or 1 h old; a fit
                waiting for a free worker reads 'fitting' with queued /
                ahead. state.text says either in words.
    ns          the table sizes of the shown fit; one N at a time, never pooled
    table       the run's checkpoints on that scale, by Elo: rank, checkpoint,
                Elo [lo, hi], games, P(best) (share of the ratings bootstrap
                draws in which it is the run's highest), "tied with #1" (95%
                CI reaches #1's lower bound), the finished-ahead score vs each
                bot, archive present (a pruned checkpoint cannot be picked)
                and gallery
    header      one sentence on the size of the tied set and what a
                confirmation would take (eval.stats.games_needed)
    commands    the copyable bgrl-eval commands that settle it: one `match`
                per table composition of the candidates, then the pooled
                refit; for a single-study scale whose plan is on disk, the
                held-out re-evaluation of #1 (eval.stats.held_out). The
                dashboard never launches them.
    rollback    rollback candidates: the last present checkpoint before each
                active alarm episode's onset, and the peak of the rolling
                median before a significant downward trend on this scale
No "Mark best" record: the dashboard monitors and compares runs, it does not
record decisions.
Torch-free.
"""

from __future__ import annotations

import hashlib
import math
import shlex
from collections import Counter
from itertools import combinations, combinations_with_replacement
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from bgrl.core.resolve import runs_root as default_runs_root
from bgrl.dash import fitworker, fmt, helptext, studies
from bgrl.dash.figures.series import rolling
from bgrl.dash.panels import PanelCtx
from bgrl.dash.views import payload
from bgrl.eval import stats
from bgrl.play.httpcore import HttpError

MAX_CANDIDATES = 6          # a confirmation tournament of at most the top 6
MAX_MATCHES = 20            # compositions listed; past it the top ones only
# The Elo difference a confirmation is sized to detect (two-sided z-test at
# 5%, power 0.8; eval.stats.games_needed): 50 Elo, ~400 games/pair. Sizing it to the candidates' own gaps would ask for
# thousands of games to split checkpoints 3 Elo apart, a difference that
# does not matter for a pick.
SEPARATION = 50
FEW_GAMES = 20              # fewer games: the estimate is flagged "few games"
ROLL_WINDOW = 5
HELP = {k: helptext.ui(i) for k, i in (       # text: bgrl.dash.helptext
    ("table", "pick.table"), ("winners_curse", "pick.confirm"), ("scale", "pick.scale"),
    ("vs_bots", "pick.col.vs_bot"), ("rollback", "pick.rollback"),
    ("caterpillar", "pick.caterpillar"))}


# ---- scales -----------------------------------------------------------------------------
def scale_targets(app: Any, run: str) -> list[studies.Target]:
    """The scales offered for one run: run-local refit first, then the
    run's own non-mini studies, then the named pools."""
    found, ts, _err = studies.targets(app)
    out = [ts[f"r:{run}"]] if f"r:{run}" in ts else []
    out += [ts[f"s:{s.id}"] for s in found
            if s.root_kind == "run" and s.root == run and not s.mini and not s.kind]
    out += [t for t in ts.values() if t.pool and t.id.startswith("p:")]
    return out


def _scale_list(app: Any, targets: Sequence[studies.Target]) -> list[dict]:
    out = []
    for t in targets:
        st = studies.fit_state(app, t)
        out.append({"id": t.id, "label": t.label, "state": st["state"],
                    "text": st.get("text"),       # "queued (1 ahead)", "fit from c12; ..."
                    "kind": "run" if t.id.startswith("r:") else
                            "pool" if t.id.startswith("p:") else "study"})
    return out


# ---- the ranked table ---------------------------------------------------------------------
def _index(app: Any, run: str) -> dict[int, dict]:
    try:
        idx = app.collector.state(run).ckpts
    except (KeyError, AttributeError):
        return {}
    return {int(k): v for k, v in (idx or {}).items()}


def rank_rows(ents: Sequence[Mapping[str, Any]], run: str, index: Mapping[int, Mapping],
              bots: Sequence[str]) -> list[dict]:
    """The run's checkpoints of one fit block, best first, with pick fields.
    present: the archive dir exists (collector index); a checkpoint the
    index does not know was never archived or is gone: not selectable."""
    own = sorted((e for e in ents if e.get("run") == run),
                 key=lambda e: (-e["elo"], e["step"]))
    rows = []
    for i, e in enumerate(own, 1):
        c = index.get(int(e["step"])) or {}
        present = bool(c.get("present"))
        vb = e.get("vs_bots") or {}
        rows.append({
            "rank": i, "id": e["id"], "step": e["step"], "step_text": fmt.step(e["step"]),
            "cycle": c.get("cycle"), "elo_v": e["elo"], "lo_v": e["lo"], "hi_v": e["hi"],
            "elo": fmt.elo(e["elo"], e.get("bound")), "ci": fmt.ci(e["lo"], e["hi"], fmt.elo),
            "bound": e.get("bound"), "games": e["games"], "games_text": fmt.count(e["games"]),
            "few_games": int(e["games"] or 0) < FEW_GAMES,
            "p_best_v": e.get("p_best"),
            "p_best": fmt.prob(e["p_best"], 0) if e.get("p_best") is not None else "–",
            "tied": bool(e.get("tied")),
            "vs_bots": {b: (f"{fmt.num(vb[b][0], 2)} ({fmt.count(vb[b][1])})" if b in vb else "–")
                        for b in bots},
            "present": present, "selectable": present,
            "state": "present" if present else ("pruned" if c else "not archived"),
            "hash": (c.get("weights_hash") or "")[:12],
            "gallery": None})
    return rows


def candidates(rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Who a confirmation seats: the tied set (selectable only), at most
    MAX_CANDIDATES; a clear #1 is confirmed against the runner-up."""
    sel = [r for r in rows if r["selectable"]]
    tied = [r for r in sel if r["tied"]]
    cands = tied if len(tied) >= 2 else sel[:2]
    return list(cands[:MAX_CANDIDATES])


def _q(path: Any) -> str:
    """A path as one shell word (POSIX quoting; the page says so)."""
    return shlex.quote(str(path))


# ---- the all-composition match generator (shared with Compare) --------------------------
def compositions(ids: Sequence[str], n: int, *, filler: str | None = None,
                 repeat: bool = False) -> tuple[list[list[str]], list[str]]:
    """(every table composition of `ids` at an n-seat table, notes).

    repeat=False (Pick: distinct checkpoints): every n-subset when there are
      at least n ids; with fewer, all of them plus `filler` (a bot) in the
      remaining seats (no filler: nothing).
    repeat=True (Compare: runs, each seated by its latest checkpoint): every
      multiset of n seats over the ids in which each id sits at least once
      (two runs at 3 players: A A B and A B B), so no single 2:1 context
      stands for the pair; with more ids than seats, every n-subset."""
    ids = list(dict.fromkeys(ids))
    k = len(ids)
    if k == 0 or n < 1:
        return [], []
    if repeat:
        if k > n:
            return [list(c) for c in combinations(ids, n)], []
        return [list(c) for c in combinations_with_replacement(ids, n)
                if set(c) == set(ids)], []
    if k >= n:
        return [list(c) for c in combinations(ids, n)], []
    if filler is None:
        return [], [f"{k} candidates for {n} seats and no bot to fill the rest"]
    return [ids + [filler] * (n - k)], [f"{n - k} seat(s) filled with {filler}"]


def arrangements(comp: Sequence[str]) -> int:
    """Distinct seat arrangements of a composition (a match plays each):
    n! / prod(copies!)."""
    out = math.factorial(len(comp))
    for m in Counter(comp).values():
        out //= math.factorial(m)
    return out


def context_text(comp: Sequence[str]) -> str:
    """'2 x A + 1 x B (2:1 context)' for a composition with a repeated
    entrant; '' when every seat holds a different entrant."""
    c = Counter(comp)
    if max(c.values()) < 2:
        return ""
    parts = [f"{m} × {e}" for e, m in c.items()]
    ratio = ":".join(str(m) for m in c.values())
    return " + ".join(parts) + f" ({ratio} context)"


def root_arg(runs_root: Any) -> str:
    """' --runs-root <root>' only when the dashboard reads another root than
    the CLI's default ($BGRL_RUNS, else runs/ beside the checkout); '' for None."""
    if runs_root is None:
        return ""
    try:
        same = Path(runs_root).resolve() == default_runs_root().resolve()
    except OSError:
        same = False
    return "" if same else f" --runs-root {_q(runs_root)}"


def match_lines(comps: Sequence[Sequence[str]], *, games: int | Sequence[int], study: str,
                runs_root: Any) -> list[str]:
    """One `bgrl-eval match` per composition, study '<study>_<i:02d>'.
    games: --games per seat arrangement, one value or one per composition."""
    root = root_arg(runs_root)
    gs = [games] * len(comps) if isinstance(games, int) else list(games)
    return [f"bgrl-eval match {' '.join(comp)} --games {g} --study {study}_{i:02d}{root}"
            for i, (comp, g) in enumerate(zip(comps, gs))]


def commands(cands: Sequence[Mapping[str, Any]], *, run: str, n: int, runs_root: Path,
             tag: str, filler: str | None, per_pair: int,
             held_out: Mapping[str, Any] | None = None) -> dict:
    """The confirmation commands (generated, never run here).

    One `bgrl-eval match` per table composition of the candidates (every
    N-subset; with fewer candidates than seats the rest are filled with
    `filler`, the scale's anchor bot), sized so that every pair of
    candidates meets in ~per_pair games: each pair sits together in
    C(k-2, N-2) compositions and a match plays every seat arrangement
    (N! of N distinct entrants) per eval spec of that size, `--games` times.
    The studies land in <run>/eval/pick_<tag>_<N>p_<i>; the last command
    refits them as one pool."""
    ids = [c["id"] for c in cands]
    k = len(ids)
    if k < 2:
        return {"lines": [], "notes": ["fewer than two archived checkpoints: nothing to "
                                       "confirm against"], "per_pair": per_pair}
    comps, notes = compositions(ids, n, filler=filler)
    if not comps:
        return {"lines": [], "notes": notes, "per_pair": per_pair}
    meet = (math.comb(k - 2, n - 2) if n >= 2 else 1) if k >= n else 1
    per_comp = math.ceil(per_pair / max(1, meet))
    arr = math.factorial(n) if len(set(comps[0])) == n else n
    g = max(1, math.ceil(per_comp / min(arr, 120)))
    if len(comps) > MAX_MATCHES:
        notes.append(f"the first {MAX_MATCHES} of {len(comps)} compositions")
        comps = comps[:MAX_MATCHES]
    # --runs-root only when the dashboard reads another root than the CLI's
    # default; the game comes from the checkpoints
    root = root_arg(runs_root)
    lines = match_lines(comps, games=g, study=f"pick_{tag}_{n}p", runs_root=runs_root)
    lines.append(f"bgrl-eval ratings --pool 'pick_{tag}_{n}p_*' --run {run} "
                 f"--split-by num_players" + (f" --anchor {filler}" if filler else "") + root)
    out = {"lines": lines, "notes": notes, "per_pair": per_pair, "games_per_cell": g,
           "matches": len(comps)}
    if held_out:
        out["held_out"] = held_out
    return out


def held_out_line(target: studies.Target, best: str, game: str, runs_root: Path) -> dict | None:
    """The held-out re-evaluation of #1 for a single-study scale whose
    plan.json is on disk: eval.stats.held_out plays the cells that seat
    #1 again with new seeds and reports the shrinkage (winner's curse)."""
    d = target.study_dir
    if d is None or not (d / "plan.json").is_file():
        return None
    code = (f"from bgrl.eval.stats import held_out; "
            f"r = held_out({d.name!r}, {best!r}, game={game!r}, eval_root={str(d.parent)!r}, "
            f"runs_root={str(runs_root)!r}); print(r.study, r.shrinkage())")
    return {"line": f"python -c {_q(code)}", "study": d.name, "best": best}


def header(rows: Sequence[Mapping[str, Any]], n: int, cands: Sequence[Mapping[str, Any]],
           per_pair: int, sep: int) -> str:
    if not rows:
        return "No checkpoint of this run on this scale."
    tied = [r for r in rows if r["tied"]]
    pruned = [r for r in tied if not r["selectable"]]
    top = rows[0]
    p = f" (P(best) {top['p_best']})" if top["p_best_v"] is not None else ""
    if len(tied) <= 1:
        s = (f"At {n} players, {top['id']}{p} is ahead of every other checkpoint beyond the "
             f"95% CIs.")
        if len(cands) >= 2:
            s += (f" A confirmation against the runner-up at ~{fmt.count(per_pair)} games would "
                  f"separate ~{sep} Elo.")
        return s
    s = (f"At {n} players, {len(tied)} checkpoints are statistically tied for best "
         f"(their 95% CIs reach #1's).")
    if pruned:
        s += f" {len(pruned)} of them {'is' if len(pruned) == 1 else 'are'} pruned."
    if len(cands) >= 2:
        s += (f" A confirmation tournament of the top {len(cands)} at ~{fmt.count(per_pair)} "
              f"games/pair would separate ~{sep} Elo.")
    return s + cap_text(len(tied), len(cands))


# ---- page density: caterpillar above a collapsed table ----------------------------------
NEXT_ROWS = 5               # rows shown after the tied block before "show all"


def cap_text(n_tied: int, n_cands: int) -> str:
    """Why a confirmation seats at most MAX_CANDIDATES; ''
    when the tied set fits."""
    if n_tied <= MAX_CANDIDATES or n_cands < MAX_CANDIDATES:
        return ""
    return (f" Only the top {MAX_CANDIDATES} are seated: the tournament cost grows with the "
            f"square of the entrants (every pair must meet).")


def shown_rows(rows: Sequence[Mapping[str, Any]], more: int = NEXT_ROWS) -> int:
    """How many ranked rows the table shows before "show all": the tied
    block (through the last tied row; #1 alone when nothing is tied) plus
    the next `more`."""
    from bgrl.dash.figures.caterpillar import tied_span
    return min(len(rows), max(tied_span(rows), 1) + more)


def caterpillar_fig(app: Any, run: str, rows: Sequence[Mapping[str, Any]],
                    anchor: Any) -> dict:
    from bgrl.dash.figures import base
    from bgrl.dash.figures.caterpillar import caterpillar
    slots = (getattr(app, "settings", None) or {}).get("run_colours")
    style = base.run_styles([run], [run], slots=slots)[run]
    ref = None
    if rows and rows[0].get("lo_v") is not None and len(rows) > 1:
        ref = (rows[0]["lo_v"], "#1's lower 95% bound")
    return caterpillar(rows, style=style, y_title=f"Elo (anchor {anchor} = 0)", ref=ref)


# ---- rollback candidates -----------------------------------------------------------------
def drawdown_peaks(anchors: Mapping[str, Any] | None, index: Mapping[int, Mapping]
                   ) -> list[tuple[int, float, str]]:
    """(checkpoint step, z, reason) per anchor series whose DRAWDOWN flag
    is up: the present checkpoint at (or last
    before) the series' peak step. Most severe (lowest z) first."""
    from bgrl.dash.gating import series_label
    present = sorted(s for s, c in index.items() if c.get("present"))
    out = []
    for sid, a in sorted((anchors or {}).items()):
        dd = a.get("drawdown") or {}
        px = dd.get("peak_x")
        if not dd.get("flagged") or not isinstance(px, (int, float)):
            continue
        at = [s for s in present if s <= px]
        if not at:
            continue
        z = float(dd.get("z") or 0.0)
        out.append((at[-1], z, f"peak of {series_label(sid, a)} before its drawdown "
                               f"({fmt.num(dd.get('peak'))} → {fmt.num(dd.get('now'))}, "
                               f"{abs(z):.1f} SE)"))
    return sorted(out, key=lambda t: (t[1], -t[0]))


def onset_suppressed(e: Any) -> str | None:
    """Why an alarm onset is not a rollback candidate: it was
    inherited from a fork's parent, or it is the first cycle of a segment
    (run start, fork, resume, config change: a restart, not a change)."""
    if getattr(e, "inherited", False) or getattr(e, "segment_start", False):
        return f"{e.alarm}: onset c{e.onset_cycle} {e.onset_note or 'at segment start'}"
    return None


def rollback(rows: Sequence[Mapping[str, Any]], index: Mapping[int, Mapping],
             episodes: Sequence[Any], anchors: Mapping[str, Any] | None = None
             ) -> list[dict]:
    """Rollback candidates, best first: the checkpoint at the peak
    of each anchor series with a drawdown flag (by severity), then the
    rolling-median peak before a significant downward trend of this
    scale's Elo, then the last present checkpoint before each active
    episode's onset (newest first; inherited / segment-start onsets are
    suppressed: onset_suppressed)."""
    out: dict[int, dict] = {}
    order: list[int] = []

    def add(s: int, why: str, kind: str) -> None:
        if s not in out:
            out[s] = {"step": s, "reasons": [], "kind": kind}
            order.append(s)
        out[s]["reasons"].append(why)

    for s, _z, why in drawdown_peaks(anchors, index):
        add(s, why, "drawdown")
    present = sorted((s, c) for s, c in index.items() if c.get("present")
                     and isinstance(c.get("cycle"), int))
    onsets: list[tuple[int, str]] = []
    for e in episodes:
        if getattr(e, "state", "") == "CLEARED" or onset_suppressed(e):
            continue
        before = [s for s, c in present if c["cycle"] < e.onset_cycle]
        if before:
            onsets.append((before[-1], f"last checkpoint before {e.alarm} began "
                                       f"(c{e.onset_cycle})"))
    use = sorted((r for r in rows if r.get("bound") is None), key=lambda r: r["step"])
    if len(use) >= 4:
        tr = stats.trend([r["step"] for r in use], [r["elo_v"] for r in use])
        if tr.get("verdict") == "down":
            med, _q1, _q3 = rolling([r["elo_v"] for r in use], ROLL_WINDOW)
            ok = [(m, r) for m, r in zip(med, use) if np.isfinite(m) and r["selectable"]]
            if ok:
                peak = max(ok, key=lambda t: t[0])[1]
                add(peak["step"], "peak of the rolling median before a significant "
                                  "downward trend on this scale", "trend")
    for s, why in sorted(onsets, key=lambda t: -t[0]):
        add(s, why, "onset")
    by = {r["step"]: r for r in rows}
    res = []
    for s in order:
        r = by.get(s)
        c = index.get(s) or {}
        res.append({"step": s, "step_text": fmt.step(s), "cycle": c.get("cycle"),
                    "id": r["id"] if r else None, "elo": r["elo"] if r else "",
                    "rank": r["rank"] if r else None, "reasons": out[s]["reasons"],
                    "kind": out[s]["kind"]})
    return res


# ---- the payload -------------------------------------------------------------------------
def _tag(key: str, n: int) -> str:
    return hashlib.sha256(f"{key}:{n}".encode()).hexdigest()[:6]


@payload("pick", "table")
def table(ctx: PanelCtx) -> dict:
    if len(ctx.runs) != 1:
        raise HttpError("bad_request", "Pick checkpoint takes exactly one run (?runs=<id>)",
                        {"field": "runs"})
    app, run = ctx.app, ctx.runs[0]
    v = ctx.views[run]
    ts = scale_targets(app, run)
    by_id = {t.id: t for t in ts}
    sid = ctx.p("scale") or (ts[0].id if ts else None)
    if sid not in by_id:
        raise HttpError("not_found", f"no scale {sid!r} for run {run!r}", {"what": "scale"})
    t = by_id[sid]
    st = studies.fit_state(app, t)
    out: dict[str, Any] = {"run": run, "scale": sid, "scale_label": t.label,
                           "scales": _scale_list(app, ts), "state": st, "help": HELP,
                           "fit": None}
    fit = fitworker.load_fit(app.store, st["shown"]) if st.get("shown") else None
    if fit:
        ns = [n for n in fit["ns"] if any(e.get("run") == run for e in
                                          fit["by_n"][str(n)]["ratings"]["entrants"])]
        out["fit"] = {"ns": ns, "all_ns": fit["ns"], "anchor": fit.get("anchor"),
                      "ci_method": fit.get("ci_method"), "finished": fit.get("finished"),
                      "key": fit.get("key")}
        if ns:
            want = ctx.p("n")
            n = int(want) if want and want.isdigit() and int(want) in ns else ns[0]
            b = fit["by_n"][str(n)]
            ents = b["ratings"]["entrants"]
            bots = sorted(e["id"] for e in ents if e["run"] is None and
                          str(e["id"]).startswith("bot:"))
            index = _index(app, run)
            rows = rank_rows(ents, run, index, bots)
            cands = candidates(rows)
            sep = SEPARATION
            per_pair = stats.games_needed(sep)
            anchor = b["ratings"].get("anchor")
            filler = anchor if isinstance(anchor, str) and anchor.startswith("bot:") else \
                (bots[0] if bots else None)
            ho = (held_out_line(t, rows[0]["id"], v.meta.game, Path(app.runs_root))
                  if rows and rows[0]["selectable"] else None)
            cmd = commands(cands, run=run, n=n, runs_root=Path(app.runs_root),
                           tag=_tag(st["shown"], n), filler=filler,
                           per_pair=per_pair, held_out=ho)
            out.update({
                "n": n, "bots": bots, "rows": rows, "anchor": anchor,
                "tied": sum(1 for r in rows if r["tied"]),
                "candidates": [c["id"] for c in cands], "separation": sep,
                "header": header(rows, n, cands, per_pair, sep), "commands": cmd,
                "rollback": rollback(rows, index, v.episodes,
                                     ((v.strength or {}).get("anchors") or {})),
                "rollback_suppressed": [t for t in map(onset_suppressed, (
                    e for e in v.episodes if getattr(e, "state", "") != "CLEARED")) if t],
                "shown": shown_rows(rows), "max_candidates": MAX_CANDIDATES,
                "caterpillar": caterpillar_fig(app, run, rows, anchor),
                "other_ns": [x for x in fit["ns"] if x not in ns]})
    out["_etag"] = studies.digest([st, sid, ctx.p("n")])
    return out


__all__ = ["table", "scale_targets", "rank_rows", "candidates", "SEPARATION", "commands",
           "compositions", "arrangements", "context_text", "root_arg", "match_lines",
           "header", "rollback", "held_out_line", "HELP", "shown_rows", "cap_text",
           "drawdown_peaks", "onset_suppressed",
           "caterpillar_fig", "NEXT_ROWS"]

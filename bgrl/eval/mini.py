"""Per-cycle mini-eval stage.

    python -m bgrl.eval.mini --run-dir D --cycle C

The run driver runs it after the train stage (a stage subprocess: runtime
may not import eval). Entrants: the newest checkpoint, the previous one
(eval.include_prev), eval.anchors and, with eval.include_seating, every
fixed agent named in the current self-play seating mixture. Each other
entrant meets the newest checkpoint at one table per eval spec (every
rotation, eval.games_per_cell games each) in study 'mini_c<cycle>' under
runs/<id>/eval/ -- ledgered like any tournament; self-play records never
enter a ledger (they are never passed here).

Ratings are refit from EVERY mini ledger of the run (so successive
checkpoints share one scale), anchored at the first anchor, and logged as
one metrics event 'eval' {study: 'mini', cycle, latest, prev, anchor,
ratings {id: {elo, lo, hi, games}}, ratings_by_n {"<N>": {id: ...}},
vs_prev {...}, vs {id: {...}}}. `ratings` pools every table size;
ratings_by_n is one fit per num_players (with one N, the same table).

vs_prev = vs[prev]. Each vs entry is the newest checkpoint's score against
one entrant THIS cycle, 0.5 = even: {kind, score, score_lo, score_hi, n,
elo, lo, hi, bound, by_n {"<N>": the same keys without by_n}}. kind:
  head_to_head  2-seat tables: the win share, its Wilson 95% interval, and
                the share as Elo (elo, lo, hi). 32 games at 0.5 is about
                +-0.16, so it rarely ranks checkpoints.
  rank_score    N > 2 tables: stats.rank_score (finishing places, interval
                clustered by deal). NOT a win rate and never an Elo: elo, lo,
                hi and bound are None. Also n_groups (independent deals) and
                note ("n too small": too few deals for an interval).
The entry itself is the 2-seat value when 2-seat tables were played, else
the rank score over all games of every N > 2; by_n splits it.

outcome='coop' games: every entrant fills all seats of its own tables
(no head-to-head, no Elo); the event carries scores {id: {mean, lo, hi,
n}} of the primary stream this cycle and vs_prev {diff, n} (no kind, by_n
or ratings_by_n). runtime.seating's 'band' pools read `ratings`; the cycle
report prints a "mini-eval" line from the event, and one line per N when
there are several.

Exit codes as the other stages: 0 ok, 2 config, 3 infra / tournament
failure. The driver reports a failure and continues the run (the
mini-eval is a diagnostic, never a gate).
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path
from typing import Any, Sequence

from bgrl.core import metrics
from bgrl.core.config import PlayConfig
from bgrl.core.errors import BgrlError, ConfigError, SchemaError
from bgrl.core.game import load_game
from bgrl.core.resolve import list_checkpoints
from bgrl.eval import design
from bgrl.eval import ledger as L
from bgrl.eval import stats
from bgrl.eval import tournament as T
from bgrl.runtime.config import RunConfig, load_run_config
from bgrl.runtime.rundir import RunDir

log = logging.getLogger("bgrl.eval.mini")

STAGE = "mini_eval"
MINI_PRIOR = 1.0
"""Rating prior of the mini-eval fit (ratings module doc): about one
virtual game per entrant against an average one, so an early all-win cell
gives a finite, shrunk Elo instead of a diverged fit."""
STUDY = "mini"
HEAD_TO_HEAD, RANK_SCORE = "head_to_head", "rank_score"     # 'kind' of a vs entry
EXIT_OK, EXIT_CONFIG, EXIT_INFRA = 0, 2, 3


def study_name(cycle: int) -> str:
    return f"{STUDY}_c{int(cycle):04d}"


def seating_agents(cfg: RunConfig) -> list[str]:
    """Fixed agent ids named by the seating mixture's 'others' (pools are
    not fixed agents and are skipped)."""
    out: list[str] = []
    for entry in cfg.selfplay.seating:
        for src in entry.others:
            if src.agent is not None and src.agent not in out:
                out.append(src.agent)
    return out


def entrants(rd: RunDir, cfg: RunConfig) -> tuple[str, str | None, list[str]]:
    """(latest, prev | None, others) as canonical ids; others = prev +
    anchors + seating agents, deduplicated, never the latest itself."""
    ckpts = [c.canonical_id for c in list_checkpoints(rd.run_id, rd.runs_root)]
    if not ckpts:
        raise ConfigError(f"run {rd.run_id} has no checkpoint to evaluate")
    latest = ckpts[-1]
    prev = ckpts[-2] if cfg.eval.include_prev and len(ckpts) > 1 else None
    raw = ([prev] if prev else []) + list(cfg.eval.anchors)
    if cfg.eval.include_seating:
        raw += seating_agents(cfg)
    canon = T.canonical_entrants(raw, rd.runs_root) if raw else []
    others = [x for x in dict.fromkeys(canon) if x != latest]
    return latest, prev, others


def build_plan(gm: Any, cfg: RunConfig, cycle: int, latest: str, others: Sequence[str]
               ) -> design.Plan:
    """One composition {latest: n-1, other: 1} per other entrant and table
    size n of the selected eval specs."""
    specs = gm.eval_specs(cfg.game)
    fams = list(cfg.eval.families) if cfg.eval.families is not None else list(specs)
    default_n = 1 if gm.max_seats == 1 else 2
    sizes = sorted({int(s.get("num_players", default_n)) for f in fams
                    for s in specs.get(f, [])})
    if getattr(gm, "outcome", "ffa") == "coop":
        # a coop entrant fills every seat (its own team); no head-to-head
        comps = [{e: n} for n in sizes for e in [latest, *others]]
    else:
        comps = [{latest: n - 1, o: 1} for n in sizes for o in others]
    return design.plan([latest, *others], [], specs, cfg.eval.games_per_cell, table_sizes=(),
                       study=study_name(cycle), families=fams, compositions=comps)


def _finite(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _head_to_head(rows: Sequence[dict], a: str, b: str, primary: str) -> dict[str, Any] | None:
    """A's mean score vs B in 2-seat rows, as Elo with a normal-approx CI."""
    s = stats.head_to_head(rows, a, b, primary_stream=primary)
    if s.size == 0:
        return None
    m = float(s.mean())
    se = float(s.std(ddof=1) / math.sqrt(s.size)) if s.size > 1 else 0.5
    clip = lambda x: min(max(x, 1e-3), 1 - 1e-3)   # noqa: E731
    wlo, whi = stats.wilson(m, int(s.size))
    return {"kind": HEAD_TO_HEAD, "score": m, "n": int(s.size),
            "score_lo": wlo, "score_hi": whi,
            "elo": stats.score_to_elo(clip(m)),
            "lo": stats.score_to_elo(clip(m - 1.96 * se)),
            "hi": stats.score_to_elo(clip(m + 1.96 * se)),
            "bound": "lower" if m >= 1.0 else "upper" if m <= 0.0 else None}


def _rank(rows: Sequence[dict], a: str, b: str, primary: str, n: int | None = None
          ) -> dict[str, Any] | None:
    """A's rank score vs B (stats.rank_score) with the keys of _head_to_head;
    no Elo: a share of seat pairs is not a 2-player win rate."""
    r = stats.rank_score(rows, a, b, n=n, primary_stream=primary)
    if r["score"] is None:
        return None
    return {"kind": RANK_SCORE, "score": r["score"], "n": r["n_games"],
            "score_lo": r["lo"], "score_hi": r["hi"], "elo": None, "lo": None, "hi": None,
            "bound": None, "n_groups": r["n_groups"], "note": r["note"]}


def _vs(rows: Sequence[dict], a: str, b: str, primary: str) -> dict[str, Any] | None:
    """The 'vs' entry of A against B (module doc); None without a game."""
    by_n: dict[str, dict[str, Any]] = {}
    for n in _table_sizes(rows):
        e = _head_to_head(rows, a, b, primary) if n == 2 else _rank(rows, a, b, primary, n)
        if e is not None:
            by_n[str(n)] = e
    if not by_n:
        return None
    if "2" in by_n:
        top = by_n["2"]
    elif len(by_n) == 1:
        top = next(iter(by_n.values()))
    else:
        top = _rank(rows, a, b, primary)
    return {**top, "by_n": by_n}


def _table_sizes(rows: Sequence[dict]) -> list[int]:
    return sorted({int(r["num_players"]) for r in rows if r.get("duplicate_of") is None})


def _ratings(rows: Sequence[dict], **kw: Any) -> dict[str, dict]:
    """One fit over `rows` as the event's {id: {elo, lo, hi, games, bound}}.
    Without the intransitivity audit and the per-composition fits: the event
    carries neither, they do not change these numbers (the audit draws after
    the bootstrap, each split has its own Generator), and on a long run
    skipping them pays for the fits per N."""
    fit = T.rate(rows, split_by=(), prior=MINI_PRIOR, n_sim=0, by_composition=False, **kw)
    return {eid: {"elo": _finite(e.get("elo")), "lo": _finite(e.get("lo")),
                  "hi": _finite(e.get("hi")), "games": int(e.get("games", 0)),
                  "bound": e.get("bound")}
            for eid, e in (fit.get("all") or {}).get("entrants", {}).items()}


def _scores(rows: Sequence[dict], primary: str) -> dict[str, dict[str, Any]]:
    """coop: per entrant (an entrant filling every seat), the mean primary
    return over finished games with a normal-approximation 95% interval."""
    by: dict[str, list[float]] = {}
    for r in rows:
        if r.get("duplicate_of") is not None or not r.get("finished", True):
            continue
        ents = {str(s["entrant"]) for s in r["slots"]}
        if len(ents) != 1:
            continue
        by.setdefault(ents.pop(), []).append(float(r["returns"][primary][0]))
    out = {}
    for e, v in sorted(by.items()):
        m, lo, hi, n = stats.mean_ci(v)
        out[e] = {"mean": m, "lo": lo, "hi": hi, "n": n}
    return out


def summarize(rd: RunDir, cfg: RunConfig, gm: Any, cycle: int, latest: str,
              prev: str | None, others: Sequence[str]) -> dict[str, Any]:
    """The 'eval' event fields from the run's mini ledgers."""
    paths = sorted(rd.eval_root.glob(f"{STUDY}_c*/{L.LEDGER_NAME}"))
    rows = L.read(paths) if paths else []
    anchor = T.canonical_entrants(list(cfg.eval.anchors[:1]), rd.runs_root)
    anchor_id = anchor[0] if anchor else None
    this = [r for r in rows if r.get("study") == study_name(cycle)]
    if getattr(gm, "outcome", "ffa") == "coop":
        scores = _scores(this, gm.primary_stream)
        vp = None
        if prev and latest in scores and prev in scores:
            a, b = scores[latest], scores[prev]
            vp = {"diff": a["mean"] - b["mean"], "n": a["n"]}
        return {"study": STUDY, "cycle": int(cycle), "latest": latest, "prev": prev,
                "anchor": anchor_id, "ratings": {}, "scores": scores,
                "primary": gm.primary_stream, "vs_prev": vp, "vs": {}, "games": len(this)}
    kw = dict(primary_stream=gm.primary_stream, anchor=anchor_id, n_boot=cfg.eval.n_boot,
              seed=cycle)
    ratings = _ratings(rows, **kw) if rows else {}
    ns = _table_sizes(rows)
    # one N: the per-N table IS the pooled one
    by_n = ({str(n): ratings for n in ns} if len(ns) < 2 else
            {str(n): _ratings([r for r in rows if int(r["num_players"]) == n], **kw)
             for n in ns})
    vs = {o: _vs(this, latest, o, gm.primary_stream) for o in others}
    return {"study": STUDY, "cycle": int(cycle), "latest": latest, "prev": prev,
            "anchor": anchor_id, "ratings": ratings, "ratings_by_n": by_n,
            "vs_prev": vs.get(prev) if prev else None,
            "vs": {k: v for k, v in vs.items() if v is not None},
            "games": len(this)}


def run_mini(rd: RunDir, cycle: int) -> dict[str, Any]:
    cfg = load_run_config(rd.config_json)
    st = rd.read_state()
    game = st.game
    gm = load_game(game)
    from bgrl.runtime.codehash import check_stage
    check_stage(rd.path, game, STAGE)                       # code edited mid-run?
    latest, prev, others = entrants(rd, cfg)
    if not others and getattr(gm, "outcome", "ffa") != "coop":
        raise ConfigError("mini-eval has no opponent for the newest checkpoint (no previous "
                          "checkpoint, anchors or seating agents)")
    plan = build_plan(gm, cfg, cycle, latest, others)
    if not plan.cells:
        raise ConfigError("mini-eval: no eval spec fits a table of the planned size",
                          context={"families": cfg.eval.families})
    tcfg = T.TournamentConfig(device=cfg.eval.device, actors=cfg.eval.actors, k=cfg.eval.k,
                              play=PlayConfig(greedy=True, bootstrap="none"))
    res = T.run_study(plan.study, plan, tcfg, game=game, eval_root=rd.eval_root,
                      runs_root=rd.runs_root)
    if res.exit_code != 0:
        raise BgrlError(f"mini-eval tournament exited {res.exit_code}")
    ev = summarize(rd, cfg, gm, cycle, latest, prev, others)
    ev["played"], ev["abandoned"] = res.played, res.abandoned
    metrics.log("event", None, name="eval", **ev)
    return ev


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bgrl.eval.mini")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--cycle", type=int, required=True)
    ap.add_argument("--round", type=int, default=None, help="ignored (stage convention)")
    a = ap.parse_args(argv)
    metrics.setup_logging(STAGE)
    p = Path(a.run_dir).resolve()
    rd = RunDir(p.name, p.parent)
    try:
        metrics.configure(rd.metrics_path, stage=STAGE)
        ev = run_mini(rd, a.cycle)
        log.info("mini-eval cycle %d: %d games, latest %s", a.cycle, ev["games"], ev["latest"])
    except (ConfigError, SchemaError) as exc:
        log.error("mini-eval refused: %s: %s", type(exc).__name__, exc)
        return EXIT_CONFIG
    except BgrlError as exc:
        log.error("mini-eval failed: %s: %s", type(exc).__name__, exc)
        return EXIT_INFRA
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())

__all__ = ["run_mini", "entrants", "build_plan", "summarize", "seating_agents", "study_name",
           "main", "STUDY", "HEAD_TO_HEAD", "RANK_SCORE"]

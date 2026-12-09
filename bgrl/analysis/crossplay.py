"""Last-k cross-play mini-matrix with an intransitivity flag.

    python -m bgrl.analysis.crossplay RUN [--k 4] [--games 4] [--runs-root R]

The run's last k checkpoints play a round robin through the tournament
engine (eval.tournament.run_study: supervisor + actors + the CPU inference
server; CUDA hidden from every child) in study 'crossplay_k<k>_s<step>'
under runs/<id>/eval/ -- ledgered like any study, so a rerun resumes and
the mini-eval's 'mini_c*' ledgers are never mixed in. Compositions: every
pair once per table size of the game's eval specs ({a: 1, b: 1} at 2
players; {a: n-1, b: 1} and {a: 1, b: n-1} at n > 2), every rotation.

analyze(rows, ids) is pure: ratings (eval.ratings.fit, one split, anchored
at the oldest checkpoint), the pairwise score matrix A[a, b] (a's mean
pairwise score vs b, eval.ratings.pairwise_scores) and
count_cycles(A) -> 'intransitive' = at least one 3-cycle among closed
triangles. The fitted transitive null's p-value is reported beside it (a
cycle on few games is often noise; a full tournament judges it
against that null, not against zero).
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

from bgrl.analysis.cpu import cpu_guard
from bgrl.analysis.discover import discover_checkpoints, run_info
from bgrl.core.errors import BgrlError, ConfigError, InfraError
from bgrl.core.game import load_game
from bgrl.core.io import atomic_write_json
from bgrl.eval import design
from bgrl.eval import ledger as L
from bgrl.eval import ratings as R
from bgrl.eval import tournament as T

log = logging.getLogger(__name__)

REPORT_NAME = "crossplay.json"


def last_k(run: Any, k: int, runs_root_: str | os.PathLike | None = None) -> list[str]:
    """Canonical ids of the run's last k checkpoints, oldest first."""
    if int(k) < 2:
        raise ConfigError(f"crossplay needs k >= 2, got {k}")
    ids = [c.canonical_id for c in discover_checkpoints(run, runs_root_)]
    if len(ids) < 2:
        raise ConfigError(f"run {run_info(run, runs_root_).run_id!r} has {len(ids)} "
                          f"checkpoint(s); crossplay needs at least 2")
    return ids[-int(k):]


def compositions(ids: Sequence[str], sizes: Sequence[int]) -> list[dict[str, int]]:
    out: list[dict[str, int]] = []
    for n in sorted(set(int(s) for s in sizes)):
        for a, b in combinations(ids, 2):
            if n == 2:
                out.append({a: 1, b: 1})
            else:
                out += [{a: n - 1, b: 1}, {a: 1, b: n - 1}]
    return out


def build_plan(gm: Any, ids: Sequence[str], *, study: str, games_per_cell: int = 4,
               families: Sequence[str] | None = None, game_cfg: Any = None) -> design.Plan:
    """Round-robin plan over `ids` on the game's eval specs."""
    specs = gm.eval_specs(game_cfg)
    fams = list(families) if families is not None else list(specs)
    sizes = sorted({int(s.get("num_players", 2)) for f in fams for s in specs.get(f, [])})
    return design.plan(list(ids), [], specs, int(games_per_cell), table_sizes=(),
                       study=study, families=fams, compositions=compositions(ids, sizes))


def _games(rows: Sequence[Mapping[str, Any]], ix: Mapping[str, int], primary: str,
           truncated_as: str) -> list[tuple]:
    """ratings.Game tuples (tie blocks of entrant indices), as fit() builds."""
    out = []
    for r in rows:
        if r.get("duplicate_of") is not None:
            continue
        seats = [s["entrant"] for s in sorted(r["slots"], key=lambda s: int(s["seat"]))]
        if any(e not in ix for e in seats):
            continue
        if not r.get("finished", True):
            if truncated_as == "exclude":
                continue
            blocks = [tuple(range(len(seats)))]
        else:
            blocks = R.ranking_of(r, primary)
        out.append(tuple(tuple(ix[seats[s]] for s in b) for b in blocks))
    return out


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def analyze(rows: Sequence[Mapping[str, Any]], ids: Sequence[str], *,
            primary_stream: str = "win", anchor: str | None = None,
            truncated_as: str = "tie", n_boot: int = 200, seed: int = 0) -> dict[str, Any]:
    """Ratings + pairwise matrix + 3-cycle flag over ledger rows of `ids`."""
    ids = list(ids)
    ix = {e: i for i, e in enumerate(ids)}
    rows = [r for r in rows if all(s["entrant"] in ix for s in r["slots"])]
    games = _games(rows, ix, primary_stream, truncated_as)
    A, N = R.pairwise_scores(len(ids), games)
    triangles, cycles = R.count_cycles(A)
    ratings: dict[str, dict[str, Any]] = {}
    null_p = None
    if rows:
        fit = R.fit(rows, split_by=(), anchor=anchor or ids[0], truncated_as=truncated_as,
                    n_boot=n_boot, primary_stream=primary_stream, seed=seed)
        split = fit.get("all") or {}
        null_p = split.get("null_p")
        for e, d in split.get("entrants", {}).items():
            ratings[e] = {"elo": _f(d.get("elo")), "lo": _f(d.get("lo")),
                          "hi": _f(d.get("hi")), "games": int(d.get("games", 0))}
    return {"ids": ids, "anchor": anchor or ids[0],
            "matrix": [[_f(v) for v in row] for row in A],
            "pair_games": [[float(v) for v in row] for row in N],
            "ratings": ratings, "games": len(games), "triangles": int(triangles),
            "cycles": [[ids[i] for i in c] for c in cycles],
            "intransitive": bool(cycles), "null_p": _f(null_p)}


def format_report(res: Mapping[str, Any]) -> str:
    ids = list(res["ids"])
    short = [i.rsplit("/", 1)[-1] for i in ids]
    w = max(8, *(len(s) for s in short))
    lines = [f"cross-play: {len(ids)} checkpoints, {res['games']} games"
             + (f", study {res['study']}" if res.get("study") else "")]
    lines.append(" " * (w + 2) + " ".join(s.rjust(w) for s in short) + "   elo")
    for i, s in enumerate(short):
        cells = ["--".rjust(w) if v is None else f"{v:.2f}".rjust(w)
                 for v in res["matrix"][i]]
        elo = (res["ratings"].get(ids[i]) or {}).get("elo")
        lines.append(s.rjust(w) + "  " + " ".join(cells) + "   "
                     + ("--" if elo is None else f"{elo:+.0f}"))
    flag = "YES" if res["intransitive"] else "no"
    lines.append(f"intransitive: {flag} ({len(res['cycles'])} 3-cycles of "
                 f"{res['triangles']} triangles"
                 + (f"; transitive-null p = {res['null_p']:.3f}" if res["null_p"] is not None
                    else "") + ")")
    for c in res["cycles"]:
        lines.append("  cycle: " + " > ".join(c) + " > " + c[0])
    return "\n".join(lines)


def crossplay(run: Any, k: int = 4, *, runs_root_: str | os.PathLike | None = None,
              games_per_cell: int = 4, families: Sequence[str] | None = None,
              cfg: T.TournamentConfig | None = None, study: str | None = None,
              n_boot: int = 200, seed: int = 0) -> dict[str, Any]:
    """Play the last-k round robin (CPU server) and analyze it. The report
    is also written to runs/<id>/eval/<study>/crossplay.json."""
    ri = run_info(run, runs_root_)
    if not ri.game:
        raise ConfigError(f"run {ri.run_id!r}: state.json names no game")
    gm = load_game(ri.game)
    root = ri.path.parent
    ids = last_k(ri, k, root)
    cfg = cfg or T.TournamentConfig(device="cpu")
    if cfg.device.split(":")[0] != "cpu":
        raise ConfigError("crossplay runs on the CPU server (analysis is CPU-only: the GPU "
                          "belongs to training)", context={"device": cfg.device})
    step = R.step_of(ids[-1])
    study = study or f"crossplay_k{len(ids)}_s{step[1] if step else 'x'}"
    plan = build_plan(gm, ids, study=study, games_per_cell=games_per_cell, families=families)
    if not plan.cells:
        raise ConfigError("crossplay: no eval spec fits a table", context={"families": families})
    rd = ri.rundir
    res = T.run_study(study, plan, cfg, game=ri.game, eval_root=rd.eval_root, runs_root=root)
    if res.exit_code != 0:
        raise InfraError(f"crossplay tournament exited {res.exit_code}",
                         context={"study": study, "abandoned": res.abandoned})
    rows = L.read(res.ledger_path)
    out = analyze(rows, ids, primary_stream=gm.primary_stream, truncated_as=cfg.truncated_as,
                  n_boot=n_boot, seed=seed)
    out.update(run=ri.run_id, study=study, ledger=str(res.ledger_path), played=res.played,
               abandoned=res.abandoned)
    atomic_write_json(Path(res.ledger_path).parent / REPORT_NAME, out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bgrl.analysis.crossplay")
    ap.add_argument("run")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--games", type=int, default=4, help="games per cell (per rotation)")
    ap.add_argument("--runs-root")
    ap.add_argument("--actors", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=200)
    a = ap.parse_args(argv)
    cpu_guard()
    try:
        res = crossplay(a.run, a.k, runs_root_=a.runs_root, games_per_cell=a.games,
                        cfg=T.TournamentConfig(device="cpu", actors=a.actors),
                        n_boot=a.n_boot)
    except BgrlError as e:
        sys.stderr.write(f"crossplay: {type(e).__name__}: {e}\n")
        return 2 if isinstance(e, ConfigError) else 3
    sys.stdout.write(format_report(res) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

__all__ = ["last_k", "compositions", "build_plan", "analyze", "format_report", "crossplay",
           "main", "REPORT_NAME"]

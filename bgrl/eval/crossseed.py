"""Cross-seed matrix: do agents of independent training seeds play as well
with each other as with copies of themselves?

    ids = matched_entrants(["seedA", "seedB", "seedC"], step=40000)
    plan = build_plan(ids, specs_by_family, games_per_cell=20, table_sizes=(2, 3))
    run_study(...); res = analyze(rows, groups=group_of_ids(ids))

ENTRANTS: one checkpoint per independent-seed run at MATCHED steps (per run
the archive step nearest the target, ties to the lower step; default target
= the newest step every run has reached). DESIGN: per player count N, every
mirror table {i: N} and every two-run split {i: k, j: N - k} (k = 1..N-1),
all rotations (eval.design), so the matrix is full.

MATRIX (per player count). Each seat's score is its primary return minus
the table mean (0 = fair share; any stream, constant-sum or not). A seat of
run i at a table spreads its score evenly over its N - 1 table partners:
M[i, j] = weighted mean score of run-i seats per run-j partner. The
diagonal is "with seats of my own seed", the off-diagonal "with seats of
another seed".

GAP = mean(diag M) - mean(offdiag M) (the JPC-style D - O of Lanctot et al.
2017, generalised to shared-policy N-player tables; jpc_rel = (D - O) / |D|
is also reported). A positive gap means seats do better next to copies of
their own seed: a private convention / implicit collusion that does not
transfer to other seeds. In 2-player CONSTANT-SUM games the gap is 0 by
construction (the mirror diagonal is 0 and M[i, j] = -M[j, i]); there the
per-pair matrix (head-to-head strength between seeds) is the result and
the gap is reported only for completeness. CI: percentile bootstrap over
CRN clusters (study, cell, game_in_cell) -- all rotations of one seeded
game move together. Duplicates are excluded; truncated games follow
truncated_as ('tie': every seat scores 0, 'exclude': dropped).

Event: a metrics record of kind 'eval' with job 'cross_seed'. numpy only; the tournament engine is
imported lazily.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bgrl.core import metrics
from bgrl.core.errors import ConfigError
from bgrl.core.resolve import list_checkpoints, runs_root as _runs_root
from bgrl.eval import design
from bgrl.eval.ratings import step_of

STUDY_PREFIX = "cross_seed"
EVENT_KIND = "cross_seed"


# =============================================================================
# ENTRANTS AT MATCHED STEPS
# =============================================================================
def nearest_step(steps: Sequence[int], target: int) -> int:
    """The step nearest `target` (ties -> the lower step)."""
    if not steps:
        raise ConfigError("no checkpoints to choose from")
    return min(steps, key=lambda s: (abs(int(s) - int(target)), int(s)))


def matched_entrants(runs: Sequence[str], step: int | None = None,
                     runs_root: str | os.PathLike | None = None) -> dict[str, str]:
    """{run: canonical checkpoint id} at matched steps. step None = the
    newest step every run has reached (min over runs of the max step).
    ConfigError: fewer than 2 distinct runs, a run without checkpoints, or
    runs of different games (checkpoint meta 'game')."""
    runs = list(dict.fromkeys(str(r) for r in runs))
    if len(runs) < 2:
        raise ConfigError(f"cross-seed needs checkpoints from >= 2 runs, got {runs}")
    ckpts = {r: list_checkpoints(r, runs_root) for r in runs}
    empty = [r for r, c in ckpts.items() if not c]
    if empty:
        raise ConfigError(f"cross-seed: runs without checkpoints: {empty}")
    if step is None:
        step = min(max(c.step for c in cs) for cs in ckpts.values())
    out, games = {}, {}
    for r, cs in ckpts.items():
        by_step = {c.step: c for c in cs}
        c = by_step[nearest_step(sorted(by_step), step)]
        out[r] = c.canonical_id
        g = c.meta.get("game")
        if g:
            games[r] = g
    if len(set(games.values())) > 1:
        raise ConfigError(f"cross-seed runs play different games: {games}")
    return out


def group_of(entrant: str) -> str:
    """The run of a checkpoint id ('run/<step>' -> 'run'); other entrants
    (bots) are their own group."""
    so = step_of(entrant)
    return so[0] if so else entrant


# =============================================================================
# DESIGN
# =============================================================================
def compositions(ids: Sequence[str], table_sizes: Sequence[int]) -> list[dict[str, int]]:
    """Every mirror {i: N} and every split {i: k, j: N-k} per table size."""
    ids = list(dict.fromkeys(ids))
    out: list[dict[str, int]] = []
    for n in sorted(set(int(x) for x in table_sizes)):
        if n < 2:
            raise ConfigError(f"cross-seed table size must be >= 2, got {n}")
        out += [{i: n} for i in ids]
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                for k in range(1, n):
                    out.append({ids[a]: k, ids[b]: n - k})
    return out


def build_plan(ids: Sequence[str] | Mapping[str, str],
               specs_by_family: Mapping[str, Sequence[Mapping[str, Any]]],
               games_per_cell: int | Mapping[int, int], *, study: str | None = None,
               table_sizes: Sequence[int] = (2,), families: Sequence[str] | None = None,
               max_rotations: int = 120, seed: int = 0) -> design.Plan:
    """The full cross-seed design (module docstring) as an eval.design Plan.
    ids: entrant ids, or matched_entrants()'s {run: id}."""
    ids = list(ids.values()) if isinstance(ids, Mapping) else list(ids)
    if len(set(ids)) < 2:
        raise ConfigError(f"cross-seed needs >= 2 entrants, got {ids}")
    study = study or STUDY_PREFIX
    return design.plan(ids, [], specs_by_family, games_per_cell, table_sizes=(),
                       study=study, families=families,
                       compositions=compositions(ids, table_sizes),
                       max_rotations=max_rotations, seed=seed)


# =============================================================================
# MATRIX, GAP, BOOTSTRAP
# =============================================================================
def _cluster_key(row: Mapping[str, Any]) -> tuple:
    gic = row.get("game_in_cell")
    if gic is not None:
        return (row.get("study"), int(row.get("cell", 0)), int(gic))
    if row.get("seed_key"):                           # the seed key names the seeded game
        return (row.get("study"), tuple(row["seed_key"]))
    return (row.get("study"), int(row.get("game_idx", -1)))


def _usable(rows: Sequence[Mapping[str, Any]], truncated_as: str) -> list[Mapping[str, Any]]:
    if truncated_as not in ("tie", "exclude"):
        raise ConfigError("truncated_as must be 'tie' or 'exclude'")
    out = []
    for r in rows:
        if r.get("duplicate_of") is not None:
            continue
        if not r.get("finished", True) and truncated_as == "exclude":
            continue
        out.append(r)
    return out


def _accumulate(rows: Sequence[Mapping[str, Any]], groups: list[str], gi: Mapping[str, int],
                group_fn: Any, primary: str) -> tuple[np.ndarray, np.ndarray, list]:
    """Per-cluster score sums S[k] and partner weights C[k] (k x G x G)."""
    G = len(groups)
    keys: dict[tuple, int] = {}
    S: list[np.ndarray] = []
    C: list[np.ndarray] = []
    for r in rows:
        slots = sorted(r["slots"], key=lambda s: int(s["seat"]))
        n = len(slots)
        if n < 2:
            continue
        ret = np.asarray(r["returns"][primary], dtype=np.float64)
        x = (ret - ret.mean()) if r.get("finished", True) else np.zeros(n)
        k = keys.setdefault(_cluster_key(r), len(keys))
        if k == len(S):
            S.append(np.zeros((G, G)))
            C.append(np.zeros((G, G)))
        g = [gi[group_fn(s["entrant"])] for s in slots]
        w = 1.0 / (n - 1)
        for a in range(n):
            for b in range(n):
                if a != b:
                    S[k][g[a], g[b]] += w * x[int(slots[a]["seat"])]
                    C[k][g[a], g[b]] += w
    if not S:
        return np.zeros((0, G, G)), np.zeros((0, G, G)), []
    return np.stack(S), np.stack(C), list(keys)


def _gap_of(S: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    with np.errstate(invalid="ignore", divide="ignore"):
        M = np.where(C > 0, S / np.where(C > 0, C, 1.0), np.nan)
    G = M.shape[0]
    diag = np.diag(M)
    off = M[~np.eye(G, dtype=bool)]
    d = float(np.nanmean(diag)) if np.isfinite(diag).any() else float("nan")
    o = float(np.nanmean(off)) if np.isfinite(off).any() else float("nan")
    return M, d, o, d - o


def _finite(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def analyze(rows: Sequence[Mapping[str, Any]], *, groups: Mapping[str, str] | None = None,
            primary_stream: str = "win", truncated_as: str = "tie", n_boot: int = 1000,
            alpha: float = 0.05, seed: int = 0) -> dict[str, Any]:
    """{'<N>p': {runs, matrix, weights, diag, offdiag, gap, lo, hi,
    jpc_rel, games, clusters}} per player count (module docstring).
    groups: {entrant id: run} (default group_of). matrix rows/cols follow
    `runs`; None marks an empty cell."""
    group_fn = (lambda e: groups.get(e, group_of(e))) if groups else group_of
    rows = _usable(rows, truncated_as)
    by_n: dict[int, list] = {}
    for r in rows:
        by_n.setdefault(int(r.get("num_players", len(r["slots"]))), []).append(r)
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    for n in sorted(by_n):
        rs = by_n[n]
        names = sorted({group_fn(s["entrant"]) for r in rs for s in r["slots"]})
        gi = {g: i for i, g in enumerate(names)}
        S, C, keys = _accumulate(rs, names, gi, group_fn, primary_stream)
        M, d, o, gap = _gap_of(S.sum(0), C.sum(0))
        K = S.shape[0]
        boots = []
        if K > 1 and n_boot > 0:
            Sf, Cf = S.reshape(K, -1), C.reshape(K, -1)
            G = len(names)
            for _ in range(int(n_boot)):
                wts = np.bincount(rng.integers(K, size=K), minlength=K).astype(np.float64)
                _, _, _, gb = _gap_of((wts @ Sf).reshape(G, G), (wts @ Cf).reshape(G, G))
                if np.isfinite(gb):
                    boots.append(gb)
        lo = hi = float("nan")
        if boots:
            lo, hi = (float(v) for v in np.quantile(boots, [alpha / 2, 1 - alpha / 2]))
        out[f"{n}p"] = {
            "runs": names,
            "matrix": [[_finite(v) for v in row] for row in M],
            "weights": C.sum(0).round(6).tolist(),
            "diag": _finite(d), "offdiag": _finite(o), "gap": _finite(gap),
            "lo": _finite(lo), "hi": _finite(hi),
            "jpc_rel": _finite(gap / abs(d)) if np.isfinite(d) and abs(d) > 1e-12 else None,
            "games": len(rs), "clusters": K, "n_boot": len(boots)}
    return out


def format_report(res: Mapping[str, Any]) -> str:
    lines = []
    for split, r in res.items():
        lines.append(f"[{split}] games {r['games']}  gap (diag - offdiag) {r['gap']}  "
                     f"CI [{r['lo']}, {r['hi']}]  diag {r['diag']}  offdiag {r['offdiag']}")
        for name, row in zip(r["runs"], r["matrix"]):
            cells = "  ".join("   .   " if v is None else f"{v:+.4f}" for v in row)
            lines.append(f"  {name:<32} {cells}")
    return "\n".join(lines)


# =============================================================================
# THE JOB
# =============================================================================
def run_cross_seed(runs: Sequence[str], *, game: str, step: int | None = None,
                   games_per_cell: int | Mapping[int, int] = 10,
                   table_sizes: Sequence[int] = (2,), families: Sequence[str] | None = None,
                   study: str | None = None, eval_root: str | os.PathLike | None = None,
                   runs_root: str | os.PathLike | None = None, cfg: Any = None,
                   n_boot: int = 1000, seed: int = 0, log_event: bool = True) -> dict[str, Any]:
    """Matched entrants -> full design -> tournament -> ledger -> analyze;
    logs the 'eval' event (kind 'cross_seed') and returns its fields."""
    from bgrl.core.game import load_game
    from bgrl.eval import ledger as L
    from bgrl.eval import tournament as T
    gm = load_game(game)
    ids = matched_entrants(runs, step, runs_root)
    specs = {k: [dict(s) for s in v] for k, v in gm.eval_specs(gm.config_cls()).items()}
    study = study or f"{STUDY_PREFIX}_{'_'.join(sorted(ids))}".replace("/", "-")[:120]
    plan = build_plan(ids, specs, games_per_cell, study=study, table_sizes=table_sizes,
                      families=families, seed=seed)
    if not plan.cells:
        raise ConfigError("cross-seed: no eval spec fits the requested table sizes",
                          context={"table_sizes": list(table_sizes)})
    root = Path(eval_root) if eval_root else _runs_root(runs_root) / "_eval"
    tcfg = cfg or T.TournamentConfig()
    res = T.run_study(study, plan, tcfg, game=game, eval_root=root, runs_root=runs_root)
    rows = L.read(res.ledger_path)
    matrix = analyze(rows, groups={v: k for k, v in ids.items()},
                     primary_stream=gm.primary_stream, truncated_as=tcfg.truncated_as,
                     n_boot=n_boot, seed=seed)
    ev = {"study": study, "kind": EVENT_KIND, "entrants": dict(ids), "target_step": step,
          "games": len(rows), "played": res.played, "abandoned": res.abandoned,
          "splits": matrix}
    if log_event:
        # the record's own 'kind' is 'eval', so the eval kind travels as 'job'
        fields = {k: v for k, v in ev.items() if k != "kind"}
        metrics.log("eval", None, job=EVENT_KIND, **fields)
    return ev


__all__ = ["matched_entrants", "nearest_step", "group_of", "compositions", "build_plan",
           "analyze", "format_report", "run_cross_seed", "EVENT_KIND"]

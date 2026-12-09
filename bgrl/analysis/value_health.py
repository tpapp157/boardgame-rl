"""Value health by progress decile.

The value head is scored against the OUTCOME of RESOLVED games only: a
truncated game has no label, and scoring V against its own bootstrap is
circular.

Per stream, per spec_family (+ 'all'), per progress decile (progress =
ply / (moves - 1); 10 bins):
  prob streams  AUC (label: return > 0.5; ties 0.5 left out of the AUC),
                Brier with its Murphy decomposition (reliability,
                resolution, uncertainty), |V - 0.5|
  real streams  AUC (label: return > 0), MSE and correlation in game units
                (V * scale), mean |V|
plus the game-level AUC with a bootstrap CI over GAMES (the per-step AUC
overstates its precision: every step of a game shares one label), the
'committed' calls of prob streams, and -- with heuristic=True -- the same
columns for state.heuristic_value and the paired AUC delta V - heuristic.

V comes from the shards' logged values (ckpt=None: the generator's own
values) or from scoring every row with a checkpoint on the CPU
(nn.local.LocalInference; --gpu opts in via the Guard).
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from bgrl.analysis import infer
from bgrl.analysis.cpu import Guard, cpu_guard
from bgrl.analysis.discover import ShardSelection, run_info, select
from bgrl.analysis.rows import RowTable, rows
from bgrl.core.errors import ConfigError
from bgrl.core.game import load_game
from bgrl.core.records import replay

N_DECILES = 10


# ---------------------------------------------------------------------------
# instruments (numpy only)
# ---------------------------------------------------------------------------
def _ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks, ties averaged."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    _, first, counts = np.unique(xs, return_index=True, return_counts=True)
    avg = first + (counts - 1) / 2.0 + 1.0
    r = np.empty(x.size, dtype=np.float64)
    r[order] = np.repeat(avg, counts)
    return r


def auc(scores: Any, labels: Any) -> float:
    """Rank AUC (Mann-Whitney), ties averaged; NaN without both classes."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    r = _ranks(s)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def murphy(v: Any, y: Any, n_bins: int = 10) -> dict[str, Any]:
    """Brier score and its decomposition over equal-WIDTH forecast bins
    (bins defined by the forecast value, so checkpoints stay comparable):
        brier = rel - res + unc + wbv - 2 * wbc
    rel = sum_b n_b (vbar_b - ybar_b)^2 / n, res = sum_b n_b (ybar_b - ybar)^2
    / n, unc = var(y) (= ybar (1 - ybar) for 0/1 outcomes), and the
    within-bin forecast variance wbv / covariance wbc (Stephenson et al.
    2008) that vanish when forecasts are constant inside each bin -- then
    brier == rel - res + unc exactly."""
    v = np.asarray(v, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    nan = math.nan
    if v.size == 0:
        return dict(brier=nan, rel=nan, res=nan, unc=nan, wbv=nan, wbc=nan, ece=nan,
                    base=nan, n=0, bins=[])
    n = v.size
    base = float(y.mean())
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(v, edges[1:-1]), 0, n_bins - 1)
    rel = res = ece = wbv = wbc = 0.0
    bins = []
    for b in range(n_bins):
        m = idx == b
        nb = int(m.sum())
        if nb == 0:
            continue
        vb, yb = float(v[m].mean()), float(y[m].mean())
        rel += nb * (vb - yb) ** 2
        res += nb * (yb - base) ** 2
        ece += nb * abs(vb - yb)
        wbv += float(((v[m] - vb) ** 2).sum())
        wbc += float(((v[m] - vb) * (y[m] - yb)).sum())
        bins.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": nb,
                     "v": vb, "y": yb})
    return dict(brier=float(np.mean((v - y) ** 2)), rel=rel / n, res=res / n,
                unc=float(np.mean((y - base) ** 2)), wbv=wbv / n, wbc=wbc / n, ece=ece / n,
                base=base, n=n, bins=bins)


def committed(v: Any, y: Any, lo: float = 0.1, hi: float = 0.9) -> dict[str, float]:
    """Do the head's CONFIDENT calls come true? (At
    a true 50/50 position 50% accuracy is correct; only claims are checkable.)"""
    v = np.asarray(v, dtype=np.float64)
    won = np.asarray(y, dtype=np.float64) > 0.5
    up, dn = v > hi, v < lo
    n = max(v.size, 1)
    return {"n_up": int(up.sum()), "p_up": float(won[up].mean()) if up.any() else math.nan,
            "n_dn": int(dn.sum()), "p_dn": float(1 - won[dn].mean()) if dn.any() else math.nan,
            "coverage": float((up.sum() + dn.sum()) / n)}


def _per_game_seat(game: np.ndarray, seat: np.ndarray, *cols: np.ndarray
                   ) -> tuple[np.ndarray, list[np.ndarray]]:
    """Mean of each col per (game, seat); returns (game id per unit, cols)."""
    key = np.stack([game.astype(np.int64), seat.astype(np.int64)], axis=1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    cnt = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    out = [np.bincount(inv, weights=np.asarray(c, np.float64), minlength=len(uniq)) / cnt
           for c in cols]
    return uniq[:, 0], out


def _boot_games(g_of_unit: np.ndarray, fn, n_boot: int, seed: int) -> list[float]:
    games = np.unique(g_of_unit)
    pos = {q: np.flatnonzero(g_of_unit == q) for q in games}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([pos[q] for q in rng.choice(games, size=games.size)])
        val = fn(idx)
        if np.isfinite(val):
            out.append(val)
    return out


def game_auc(game: Any, seat: Any, score: Any, label: Any, *, n_boot: int = 500,
             seed: int = 0) -> dict[str, float]:
    """AUC at the (game, seat) level -- V averaged over the seat's steps --
    with a percentile CI resampled over GAMES."""
    g, (s, y) = _per_game_seat(np.asarray(game), np.asarray(seat), score, label)
    lab = y > 0.5
    point = auc(s, lab)
    if not np.isfinite(point):
        return {"auc": math.nan, "lo": math.nan, "hi": math.nan, "n": int(g.size)}
    boot = _boot_games(g, lambda i: auc(s[i], lab[i]), n_boot, seed)
    lo, hi = (np.percentile(boot, [2.5, 97.5]) if boot else (math.nan, math.nan))
    return {"auc": point, "lo": float(lo), "hi": float(hi), "n": int(g.size)}


def paired_auc_delta(game: Any, seat: Any, a: Any, b: Any, label: Any, *,
                     n_boot: int = 500, seed: int = 0) -> dict[str, float]:
    """AUC(a) - AUC(b) per (game, seat) with the CI bootstrapped on the
    DIFFERENCE (both AUCs on the same resample keeps the pairing; two
    overlapping CIs are not a test)."""
    g, (sa, sb, y) = _per_game_seat(np.asarray(game), np.asarray(seat), a, b, label)
    lab = y > 0.5
    point = auc(sa, lab) - auc(sb, lab)
    nan = math.nan
    if not np.isfinite(point):
        return {"delta": nan, "lo": nan, "hi": nan, "p_gt0": nan}
    boot = np.asarray(_boot_games(g, lambda i: auc(sa[i], lab[i]) - auc(sb[i], lab[i]),
                                  n_boot, seed))
    if not boot.size:
        return {"delta": point, "lo": nan, "hi": nan, "p_gt0": nan}
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"delta": float(point), "lo": float(lo), "hi": float(hi),
            "p_gt0": float(np.mean(boot > 0))}


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def score_rows(table: RowTable, model_id: str, gm: Any, *, local: Any = None,
               guard: Guard | None = None, batch: int = infer.DEFAULT_BATCH,
               runs_root_: str | os.PathLike | None = None) -> dict[str, np.ndarray]:
    """{stream: V per row} (model units) of `model_id` on the table's rows."""
    if table.records is None:
        raise ConfigError("score_rows needs rows(..., keep_records=True)")
    local = local or infer.make_local(gm, guard, runs_root_=runs_root_)
    inputs = infer.step_inputs(table, np.arange(len(table)), gm)
    reps = infer.forward(local, model_id, inputs, batch=batch, want="value")
    names = [s.name for s in gm.streams]
    return {s: np.asarray([r["values"].get(s, math.nan) for r in reps], np.float64)
            for s in names}


def heuristic_values(table: RowTable, gm: Any, game_cfg: Any = None
                     ) -> dict[str, np.ndarray]:
    """{stream: state.heuristic_value(player)[stream][player]} per row (game
    units), by replaying each game's moves. ConfigError if the game has no
    heuristic_value."""
    if table.records is None:
        raise ConfigError("heuristic_values needs rows(..., keep_records=True)")
    names = [s.name for s in gm.streams]
    out = {s: np.full(len(table), np.nan) for s in names}
    order = np.lexsort((table.cols["ply"], table.cols["game"]))
    by_game: dict[int, list[int]] = {}
    for i in order:
        by_game.setdefault(int(table.cols["game"][i]), []).append(int(i))
    for g, idx in by_game.items():
        rec = table.records[g]
        m = rec["meta"]
        want: dict[int, list[int]] = {}
        for i in idx:
            want.setdefault(int(table.cols["ply"][i]), []).append(i)
        for ply, (state, _seat, _move) in enumerate(replay(gm, m["spec"], m["seed"],
                                                           rec["moves"], game_cfg)):
            if ply not in want:
                continue
            hv_fn = getattr(state, "heuristic_value", None)
            if hv_fn is None:
                raise ConfigError(f"game {gm.name!r} has no state.heuristic_value; "
                                  "run without heuristic=True")
            for i in want[ply]:
                p = int(table.cols["player"][i])
                hv = hv_fn(p)
                for s in names:
                    if s in hv:
                        out[s][i] = float(np.asarray(hv[s], np.float64)[p])
    return out


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def _cell(kind: str, v: np.ndarray, y: np.ndarray, n_bins: int) -> dict[str, Any]:
    """Metrics of one cell (V and y in game units)."""
    n = int(v.size)
    if kind == "prob":
        decided = y != 0.5
        mu = murphy(v, y, n_bins)
        return {"n": n, "auc": auc(v[decided], y[decided] > 0.5), "brier": mu["brier"],
                "rel": mu["rel"], "res": mu["res"], "unc": mu["unc"],
                "abs_dev": float(np.mean(np.abs(v - 0.5))) if n else math.nan}
    corr = math.nan
    if n > 1 and np.std(v) > 0 and np.std(y) > 0:
        corr = float(np.corrcoef(v, y)[0, 1])
    return {"n": n, "auc": auc(v, y > 0), "mse": float(np.mean((v - y) ** 2)) if n
            else math.nan, "corr": corr, "abs_v": float(np.mean(np.abs(v))) if n else math.nan}


def _deciles(kind: str, prog: np.ndarray, v: np.ndarray, y: np.ndarray, game: np.ndarray,
             n_bins: int, h: np.ndarray | None) -> list[dict[str, Any]]:
    d = np.minimum((prog * N_DECILES).astype(np.int64), N_DECILES - 1)
    out = []
    for k in range(N_DECILES):
        m = d == k
        c = {"decile": k, **_cell(kind, v[m], y[m], n_bins),
             "n_games": int(np.unique(game[m]).size)}
        if h is not None:
            hc = _cell(kind, h[m], y[m], n_bins)
            c.update({f"heur_{k_}": x for k_, x in hc.items() if k_ != "n"})
        out.append(c)
    return out


def value_health_table(table: RowTable, gm: Any, values: Mapping[str, np.ndarray] | None = None,
                       *, heuristic: Mapping[str, np.ndarray] | None = None,
                       n_bins: int = 10, n_boot: int = 500, seed: int = 0) -> dict[str, Any]:
    """The value-health result for a RowTable. values: {stream: V per row,
    model units} (default: the logged 'value:<s>' columns)."""
    fin = np.asarray(table.cols["finished"], bool)
    out: dict[str, Any] = {"provenance": dict(table.provenance), "role": table.role,
                           "rows": len(table), "rows_resolved": int(fin.sum()),
                           "games_truncated": int(sum(1 for g in table.games
                                                      if not g["finished"])),
                           "streams": {}}
    fams = np.asarray(table.cols["spec_family"], dtype=object)
    for spec in gm.streams:
        s = spec.name
        raw = (values[s] if values is not None and s in values
               else np.asarray(table.cols.get(f"value:{s}", np.full(len(table), np.nan))))
        v_all = np.asarray(raw, np.float64) * (1.0 if spec.kind == "prob" else spec.scale)
        y_all = np.asarray(table.cols[f"ret:{s}"], np.float64)
        ok = fin & np.isfinite(v_all) & np.isfinite(y_all)
        h_all = None
        if heuristic is not None and s in heuristic:
            h_all = np.asarray(heuristic[s], np.float64)
            ok &= np.isfinite(h_all)
        v, y = v_all[ok], y_all[ok]
        prog = np.asarray(table.cols["progress"], np.float64)[ok]
        game = np.asarray(table.cols["game"])[ok]
        seat = np.asarray(table.cols["player"])[ok]
        h = h_all[ok] if h_all is not None else None
        lab = y if spec.kind == "prob" else (y > 0).astype(np.float64)
        st: dict[str, Any] = {"kind": spec.kind, "scale": spec.scale, "n": int(v.size),
                              "overall": _cell(spec.kind, v, y, n_bins),
                              "game_auc": game_auc(game, seat, v, lab, n_boot=n_boot,
                                                   seed=seed)}
        if spec.kind == "prob":
            st["committed"] = committed(v, y)
        if h is not None:
            st["heur_game_auc"] = game_auc(game, seat, h, lab, n_boot=n_boot, seed=seed)
            st["paired_auc_delta"] = paired_auc_delta(game, seat, v, h, lab,
                                                      n_boot=n_boot, seed=seed)
        fam_v = fams[ok]
        st["by_family"] = {}
        for fam in ["all"] + sorted({str(f) for f in fam_v}):
            m = np.ones(v.size, bool) if fam == "all" else (fam_v == fam)
            st["by_family"][fam] = {
                "overall": _cell(spec.kind, v[m], y[m], n_bins),
                "deciles": _deciles(spec.kind, prog[m], v[m], y[m], game[m], n_bins,
                                    None if h is None else h[m])}
        out["streams"][s] = st
    return out


def value_health(run: Any, shards: ShardSelection | Sequence[Any] | None = None,
                 ckpt: str | None = None, *, gm: Any = None, role: str = "learner",
                 heuristic: bool = False, games_per_shard: int | None = None,
                 cross_segment: bool = False, n_bins: int = 10, n_boot: int = 500,
                 seed: int = 0, guard: Guard | None = None,
                 runs_root_: str | os.PathLike | None = None) -> dict[str, Any]:
    """Value health of `ckpt` (None: the logged generator values) on the
    run's shards (default: the newest). CPU unless guard says otherwise."""
    ri = run_info(run, runs_root_)
    guard = guard or cpu_guard()
    gm = gm or load_game(ri.game)
    sel = shards if shards is not None else select(ri, "newest", 1)
    table = rows(sel, role=role, cross_segment=cross_segment,
                 games_per_shard=games_per_shard, seed=seed, gm=gm)
    values = None
    if ckpt is not None:
        values = score_rows(table, ckpt, gm, guard=guard, runs_root_=ri.path.parent)
    heur = heuristic_values(table, gm) if heuristic else None
    res = value_health_table(table, gm, values, heuristic=heur, n_bins=n_bins,
                             n_boot=n_boot, seed=seed)
    res["ckpt"] = ckpt or "logged"
    res["run_id"] = ri.run_id
    res["header"] = table.describe()
    return res


def _f(x: Any, nd: int = 3) -> str:
    return "  nan" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def report_value(res: Mapping[str, Any]) -> str:
    """Text tables: per stream, per family, one line per progress decile."""
    lines = [res.get("header", ""), f"value source: {res.get('ckpt')}  rows (resolved): "
             f"{res['rows_resolved']} of {res['rows']}; truncated games excluded: "
             f"{res['games_truncated']}"]
    for s, st in res["streams"].items():
        ga = st["game_auc"]
        lines.append(f"\n--- stream {s} ({st['kind']}): game-level AUC {_f(ga['auc'])} "
                     f"[{_f(ga['lo'])}, {_f(ga['hi'])}] over {ga['n']} (game, seat)")
        if "paired_auc_delta" in st:
            pd_ = st["paired_auc_delta"]
            lines.append(f"    V - heuristic AUC delta {_f(pd_['delta'])} "
                         f"[{_f(pd_['lo'])}, {_f(pd_['hi'])}], P(>0) {_f(pd_['p_gt0'], 2)}")
        cols = (["auc", "brier", "rel", "res", "abs_dev"] if st["kind"] == "prob"
                else ["auc", "mse", "corr", "abs_v"])
        for fam, ft in st["by_family"].items():
            lines.append(f"  family {fam}:")
            lines.append("    decile      n  games " + " ".join(f"{c:>7}" for c in cols))
            for d in ft["deciles"]:
                lines.append(f"    {d['decile']:>6} {d['n']:>6} {d['n_games']:>6} "
                             + " ".join(f"{_f(d.get(c)):>7}" for c in cols))
    return "\n".join(lines)


__all__ = ["auc", "murphy", "committed", "game_auc", "paired_auc_delta", "score_rows",
           "heuristic_values", "value_health_table", "value_health", "report_value",
           "N_DECILES"]

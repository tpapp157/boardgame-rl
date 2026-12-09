"""Oscillation statistics from logged data. Pure functions over a run's
tables and its strength result: no jobs, no torch.

  lag1        lag-1 autocorrelation of a per-cycle series. Negative = the
              series zigzags (a high cycle tends to follow a low one): the
              signature of alternating best responses. ~0 = noise, positive
              = slow drift / persistence.
  lag1_ci     its CI by a moving-block bootstrap (the scheme of
              eval.stats.block_bootstrap_ci: blocks of ~n^(1/3) consecutive
              cycles, resampled indices sorted, only pairs of consecutive
              cycles counted), vectorised so ~100 series cost < 1 s.
  p, q        p = the two-sided p-value of 'no serial dependence' from
              eval.stats.lag1_perm_null (999 shuffles of the cycle order);
              q = its Benjamini-Hochberg q-value over the run's family
              (every series of the run with a p). p comes from the
              permutation null because on short series (~45 cycles) the
              block bootstrap's 95% CI covers a true lag-1 of 0 only ~90%
              of the time; the permutation test holds its 5% level. The
              bootstrap CI is the one shown on screen.
  verdict     'oscillating' when the CI is below 0, q < 0.1 and lag-1 <=
              -0.1, 'drifting' when the CI is above 0, q < 0.1 and lag-1 >=
              0.1, else 'noise-like' (marked '?' when
              the series is too short for a CI). 'verdict_raw' keeps the
              per-series verdict before the family adjustment.
  volatility  SD / |lag-1| with the sign of lag-1 kept (negative =
              oscillating).
  swing       the RANKING score: relative SD (SD / |mean| capped at 1, so
              keys with different units compare and a rare counter with a
              mean near 0 does not win) x max(0, -lag-1). SD / |lag-1|
              itself grows without bound as lag-1 -> 0, i.e. it would rank
              pure noise first; swing ranks large, reverting movement first.
  alternating per point of an anchor-score series: the score moved by more
              than 1.96 combined SEs and reverses the previous such move: a
              significant turn (only the turning point is flagged)
              for the anchor panel's highlight.
Series: every anchor-score series (strength.anchors) and every game_diag
key, overall ('all') and per family / summary split (split fields whose
only value is None are skipped: tables.degenerate_splits).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from bgrl.dash import helptext
from bgrl.dash.tables import parse_dims

MIN_POINTS = 4          # lag-1 needs at least this many finite points
MIN_CI_POINTS = 8       # below this a bootstrap CI says nothing
N_BOOT = 400
ALT_Z = 1.96            # a turn needs both moves larger than ALT_Z combined SEs
MIN_EFFECT = 0.1        # |lag-1| below this reads 'noise-like' even when its CI excludes 0
N_PERM = 999            # permutation-null shuffles
Q_MAX = 0.1             # a finding needs its BH q-value below this
P_METHOD = "perm"       # 'perm' | 'boot' (too liberal on short series: module docstring)

INTERPRET = {k: helptext.ui(i) for k, i in (     # text: bgrl.dash.helptext
    ("lag1", "cycling.col.lag1"), ("q", "cycling.col.q"),
    ("volatility", "cycling.volatility"), ("swing", "cycling.col.swing"),
    ("instability", "cycling.col.instability"))}


def _arr(y: Sequence[Any]) -> np.ndarray:
    a = np.asarray([np.nan if v is None else v for v in y], np.float64)
    return a[np.isfinite(a)]


def lag1(y: Sequence[Any]) -> float | None:
    """Lag-1 autocorrelation sum((y_t - m)(y_t+1 - m)) / sum((y_t - m)^2)
    over the finite values in order; None when too short or constant."""
    a = _arr(y)
    if len(a) < MIN_POINTS:
        return None
    d = a - a.mean()
    den = float((d * d).sum())
    if den <= 1e-300:
        return None
    return float((d[:-1] * d[1:]).sum() / den)


def lag1_ci(y: Sequence[Any], *, n_boot: int = N_BOOT, seed: int = 0, level: float = 0.95,
            block: int | None = None) -> tuple[float | None, float | None]:
    """Moving-block bootstrap CI of lag1 (module docstring)."""
    r = lag1_boot(y, n_boot=n_boot, seed=seed, block=block)
    if r is None:
        return None, None
    q = (1 - level) / 2
    lo, hi = np.quantile(r, [q, 1 - q])
    return float(lo), float(hi)


def boot_p(r: np.ndarray | None) -> float | None:
    """Two-sided bootstrap p-value of 'lag-1 = 0' from the bootstrap
    replicates (twice the smaller tail beyond 0; (k + 1) / (B + 1) rule)."""
    if r is None or not len(r):
        return None
    b = len(r)
    lo = (1 + int((r <= 0).sum())) / (b + 1)
    hi = (1 + int((r >= 0).sum())) / (b + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def lag1_boot(y: Sequence[Any], *, n_boot: int = N_BOOT, seed: int = 0,
              block: int | None = None) -> np.ndarray | None:
    """The moving-block bootstrap replicates of lag1 (None when too short)."""
    a = _arr(y)
    n = len(a)
    if n < MIN_CI_POINTS:
        return None
    b = min(block or max(3, int(round(n ** (1 / 3)))), n)
    k = int(math.ceil(n / b))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - b + 1, size=(n_boot, k))
    idx = (starts[:, :, None] + np.arange(b)).reshape(n_boot, k * b)[:, :n]
    idx.sort(axis=1)
    Y = a[idx]
    D = Y - Y.mean(axis=1, keepdims=True)
    consec = (np.diff(idx, axis=1) == 1)
    npair = consec.sum(axis=1)
    var = (D * D).mean(axis=1)
    ok = (npair > 0) & (var > 1e-300)
    cross = np.where(consec, D[:, :-1] * D[:, 1:], 0.0).sum(axis=1)
    r = (n - 1) / n * cross[ok] / npair[ok] / var[ok]
    r = r[np.isfinite(r)]
    if len(r) < max(10, n_boot // 4):
        return None
    return r


def volatility(sd: float | None, r: float | None) -> float | None:
    """SD / |lag-1| with the sign of lag-1 kept."""
    if sd is None or r is None or r == 0:
        return None
    return float(sd / abs(r) * (1 if r > 0 else -1))


def verdict(r: float | None, lo: float | None, hi: float | None,
            q: float | None = None) -> str:
    """Per-series verdict from the CI; with q (the family-adjusted q-value)
    a finding also needs q < Q_MAX (both: a row whose CI spans 0 is never a
    finding on screen)."""
    if r is None:
        return "too short"
    if lo is None or hi is None:
        return "oscillating?" if r < -0.3 else ("drifting?" if r > 0.3 else "unclear")
    ok_q = q is None or q < Q_MAX
    sig_neg = hi < 0 and ok_q
    sig_pos = lo > 0 and ok_q
    if sig_neg and r <= -MIN_EFFECT:
        return "oscillating"
    if sig_pos and r >= MIN_EFFECT:
        return "drifting"
    return "noise-like"


def family_verdicts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """BH q-values over the rows' p (one run = one family) and the verdicts
    re-read with them. Rows gain 'q' and 'verdict_raw'; a row
    whose raw verdict was a finding but whose q is not below Q_MAX says so
    in 'fdr_note'."""
    from bgrl.eval.stats import bh_qvalues
    qs = bh_qvalues([r.get("p") for r in rows])
    for r, q in zip(rows, qs):
        r["q"] = q
        raw = r.get("verdict")
        r["verdict_raw"] = raw
        if raw in ("constant", "too short") or str(raw).endswith("?") or raw == "unclear":
            continue
        r["verdict"] = verdict(r.get("lag1"), r.get("lag1_lo"), r.get("lag1_hi"),
                               q if q is not None else 1.0)
        if raw in ("oscillating", "drifting") and r["verdict"] != raw:
            r["fdr_note"] = (f"{raw} by its own CI, not after the family adjustment "
                             f"(q {q:.2f} over {sum(1 for x in qs if x is not None)} series)"
                             if q is not None else f"{raw} by its own CI; no p-value")
    return rows


def lag1_p(a: np.ndarray, *, seed: int, boot: np.ndarray | None = None) -> float | None:
    """The lag-1 p-value by P_METHOD (module docstring)."""
    if P_METHOD == "boot":
        return boot_p(boot)
    from bgrl.eval.stats import lag1_perm_null
    return lag1_perm_null(a, N_PERM, seed=seed)["p"]


def series_stats(y: Sequence[Any], *, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, Any]:
    a = _arr(y)
    n = len(a)
    mean = float(a.mean()) if n else None
    sd = float(a.std(ddof=1)) if n >= 2 else None
    # SD / |mean|, capped at 1: a rare counter (mean ~ 0, one spike) must not
    # outrank real swings just because its mean is tiny
    rel = min(1.0, sd / abs(mean)) if sd is not None and mean is not None \
        and abs(mean) > 1e-12 else (1.0 if sd else None)
    r = lag1(a)
    boot = lag1_boot(a, n_boot=n_boot, seed=seed) if r is not None else None
    if boot is not None:
        q_ = (1 - 0.95) / 2
        lo, hi = (float(v) for v in np.quantile(boot, [q_, 1 - q_]))
    else:
        lo, hi = None, None
    p = lag1_p(a, seed=seed, boot=boot) if r is not None and n >= MIN_CI_POINTS else None
    swing = rel * max(0.0, -r) if rel is not None and r is not None else None
    return {"n": n, "mean": mean, "sd": sd, "rel_sd": rel,
            "min": float(a.min()) if n else None, "max": float(a.max()) if n else None,
            "lag1": r, "lag1_lo": lo, "lag1_hi": hi, "p": p, "p_method": P_METHOD,
            "volatility": volatility(sd, r),
            "swing": swing, "verdict": "constant" if n >= MIN_POINTS and not sd
            else verdict(r, lo, hi)}


def alternating(y: Sequence[Any], se: Sequence[Any] | None = None, *, z: float = ALT_Z
                ) -> list[bool]:
    """Per point: True at a turn: the move into it and the move out of it
    have opposite signs and both exceed z combined SEs (z * sqrt(se_a^2 +
    se_b^2)); without
    SEs any reversal counts. None / non-finite points are never flagged."""
    ya = np.asarray([np.nan if v is None else v for v in y], np.float64)
    sa = np.asarray([np.nan if v is None else v for v in (se or [None] * len(ya))],
                    np.float64)
    out = [False] * len(ya)
    fin = [i for i in range(len(ya)) if np.isfinite(ya[i])]

    def big(i: int, j: int) -> bool:
        d = abs(ya[j] - ya[i])
        s = math.hypot(sa[i], sa[j]) if np.isfinite(sa[i]) and np.isfinite(sa[j]) else 0.0
        return d > z * s

    for a_, b_, c_ in zip(fin, fin[1:], fin[2:]):
        d1, d2 = ya[b_] - ya[a_], ya[c_] - ya[b_]
        if d1 * d2 < 0 and big(a_, b_) and big(b_, c_):
            out[b_] = True
    return out


# ---------------------------------------------------------------------------
def run_series(tables: Mapping[str, Any] | None, strength: Mapping[str, Any] | None
               ) -> list[dict[str, Any]]:
    """Every series of one run: {id, key, split, source, label, step, cycle,
    y, se?, extra}. Anchors first, then game_diag 'all', then splits."""
    out: list[dict[str, Any]] = []
    for sid, a in sorted(((strength or {}).get("anchors") or {}).items()):
        pts = [p for p in a.get("points") or [] if isinstance(p.get("score"), (int, float))]
        if not pts:
            continue
        se = [((p["hi"] - p["lo"]) / 3.92) if isinstance(p.get("lo"), (int, float))
              and isinstance(p.get("hi"), (int, float)) else None for p in pts]
        out.append({"id": sid, "key": sid, "split": "", "source": "anchor",
                    "label": _anchor_label(sid, pts[0]),
                    "step": [p.get("step") for p in pts], "cycle": [p.get("cycle") for p in pts],
                    "y": [p["score"] for p in pts], "lo": [p.get("lo") for p in pts],
                    "hi": [p.get("hi") for p in pts], "se": se,
                    "instability": a.get("instability"), "saturated": bool(a.get("saturated")),
                    "trend": (a.get("trend") or {}).get("verdict")})
    t = tables or {}
    cyc = t.get("cycles") or {}
    for k in sorted(cyc):
        if not k.startswith("game_diag."):
            continue
        rows = [(c, s, v) for c, s, v in zip(cyc.get("cycle", []), cyc.get("step", []), cyc[k])
                if isinstance(v, (int, float))]
        if rows:
            out.append(_diag(k, "", rows))
    d = t.get("dims") or {}
    groups: dict[tuple[str, str], list] = {}
    for c, s, k, ds, v in zip(d.get("cycle", []), d.get("step", []), d.get("key", []),
                              d.get("dims", []), d.get("value", [])):
        if not str(k).startswith("game_diag.") or not isinstance(v, (int, float)):
            continue
        if "None" in parse_dims(ds).values():
            continue                                      # degenerate split
        groups.setdefault((k, ds), []).append((c, s, v))
    for (k, ds), rows in sorted(groups.items()):
        rows.sort(key=lambda r: r[0])
        out.append(_diag(k, ds, rows))
    return out


def _anchor_label(sid: str, p: Mapping[str, Any]) -> str:
    design = "learners vs bot" if p.get("design") == "bot_vs_learners" else "learner vs bots"
    from bgrl.dash.strength import n_label
    return f"{p.get('anchor', sid)} · {n_label(p.get('n'), p.get('fair_from'))} · {design}"


def _diag(key: str, split: str, rows: list) -> dict[str, Any]:
    return {"id": f"{key}|{split}" if split else key, "key": key, "split": split,
            "source": "game_diag", "label": key[len("game_diag."):] +
            (f" [{split.replace('|', ', ')}]" if split else ""),
            "cycle": [r[0] for r in rows], "step": [r[1] for r in rows],
            "y": [r[2] for r in rows]}


def _seed(s: str) -> int:
    return sum(map(ord, s)) % 100003


def rank(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort by swing (desc); rows without a swing (too short, constant) go
    last; ties by lag-1 ascending. Adds 'rank' (1-based)."""
    def key(r: Mapping[str, Any]) -> tuple:
        sw, l1 = r.get("swing"), r.get("lag1")
        return (sw is None, -(sw or 0.0), l1 if l1 is not None else 9.0, r["id"])
    out = sorted(rows, key=key)
    for i, r in enumerate(out):
        r["rank"] = i + 1
    return out


def cycling_stats(tables: Mapping[str, Any] | None, strength: Mapping[str, Any] | None, *,
                  n_boot: int = N_BOOT) -> dict[str, Any]:
    """One run's Cycling payload: {'ranking': [...], 'anchors': [...],
    'n_cycles'}. Ranking rows: id, key, split, source, label, step (x of
    the sparkline), y, and series_stats; anchor rows add lo / hi / se,
    instability, saturated, trend and 'alternating' per point."""
    ranking, anchors = [], []
    for s in run_series(tables, strength):
        st = series_stats(s["y"], n_boot=n_boot, seed=_seed(s["id"]))
        row = {**s, **st}
        if s["source"] == "anchor":
            row["alternating"] = alternating(s["y"], s.get("se"))
            anchors.append(row)
        ranking.append(row)
    family_verdicts(ranking)          # anchors share the row dicts
    cyc = (tables or {}).get("cycles") or {}
    return {"n_cycles": len(cyc.get("cycle") or []), "ranking": rank(ranking),
            "anchors": anchors}


def instability_note(x: float | None, r: float | None = None) -> str:
    """Reading of an instability ratio (~1 noise, >> 1 the policy moves);
    lag-1 tells oscillation (negative) from drift (positive)."""
    if x is None:
        return "n/a (too few points or saturated)"
    if x < 1.5:
        return "~ noise"
    base = "moves more than noise" if x < 3 else "policy moves between cycles"
    if r is not None and r <= -MIN_EFFECT:
        return f"{base}: oscillating" if x >= 3 else f"{base}, zigzags"
    if r is not None and r >= MIN_EFFECT:
        return f"{base}: drift, not oscillation"
    return base


__all__ = ["lag1", "lag1_ci", "lag1_boot", "boot_p", "lag1_p", "volatility", "verdict",
           "family_verdicts", "series_stats", "alternating",
           "run_series", "rank", "cycling_stats", "instability_note", "INTERPRET",
           "MIN_POINTS", "MIN_CI_POINTS", "N_PERM", "Q_MAX", "P_METHOD"]

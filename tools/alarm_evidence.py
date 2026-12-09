"""Where should the learner alarm thresholds sit? Tables from real run logs.

    python -I tools/alarm_evidence.py RUNS_ROOT [--runs a,b] [--try probe_kl_max=1.0 ...]
                                      [--epochs RUN]

Reads <run>/logs/metrics.jsonl only (no torch, no writes). Prints
  1  per run: median / p90 / max per epoch of the probe KL, the pi/mu ratio
     p95 and p05, the lowest phase entropy and the grad-norm p99
  2  the share of epochs that fire at the default thresholds and at each --try
  3  whether a high value goes with a strength loss: the rank correlation with
     the Elo change over that epoch, and the medians of epochs just before a
     decline against the other epochs
--epochs RUN lists that run epoch by epoch.

Strength is the mini-eval Elo of the checkpoint each cycle wrote, taken from
the last event that rates it (the fit with the most games). A DECLINE is a
cycle where the median of the next 3 ratings is at least --drop Elo below the
median of the previous 3; the cycles `before` it are the 3 that lead into it.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bgrl.dash.views.health import LEARNER_ALARMS  # noqa: E402  (torch-free copy)
from bgrl.runtime.report import CycleFold, read_events  # noqa: E402

# column -> (alarm name, sign): sign +1 fires above the threshold, -1 below
COLUMNS = {"kl": ("probe_kl_max", 1), "r95": ("ratio_p95_max", 1), "r05": ("ratio_p05_min", -1),
           "ent": ("entropy_min", -1), "gn99": ("grad_norm_p99_max", 1)}
CURRENT = {a: LEARNER_ALARMS[a] for a, _ in COLUMNS.values()
           if LEARNER_ALARMS[a] is not None}


def num(x) -> float:
    ok = isinstance(x, (int, float)) and not isinstance(x, bool)
    return float(x) if ok and math.isfinite(x) else math.nan


def epoch_row(ep: dict) -> dict[str, float]:
    m, r = ep.get("metrics") or {}, ep.get("ratio") or {}
    ent = [num((d or {}).get("joint")) for d in (m.get("entropy") or {}).values()]
    ent = [e for e in ent if not math.isnan(e)]
    return {"kl": num(m.get("probe_kl_end")), "r95": num(r.get("p95")), "r05": num(r.get("p05")),
            "ent": min(ent) if ent else math.nan,
            "gn99": num((ep.get("grad_norm") or {}).get("p99"))}


def load(path: Path) -> list[dict]:
    """One row per epoch, in order: cycle, the COLUMNS, elo of the cycle's
    checkpoint (nan when it was not rated) and the decline marks."""
    fold = CycleFold()
    fold.feed(read_events(path))
    elo: dict[str, float] = {}
    latest: dict[int, str] = {}
    rows = []
    for c, s in fold.state().items():
        ev = s["eval"] or {}
        for k, d in (ev.get("ratings") or {}).items():
            elo[k] = num((d or {}).get("elo"))
        if ev.get("latest"):
            latest[c] = ev["latest"]
        rows += [{"cycle": c, **epoch_row(ep)} for ep in s["epochs"]]
    for r in rows:
        r["elo"] = elo.get(latest.get(r["cycle"], ""), math.nan)
    return rows


def mark_declines(rows: list[dict], drop: float) -> None:
    e = np.array([r["elo"] for r in rows])
    for r in rows:
        r["before"], r["decline"] = False, False
    for i in range(3, len(rows) - 2):
        a, b = e[i - 3:i], e[i:i + 3]
        if np.isfinite(a).all() and np.isfinite(b).all() and \
                np.median(a) - np.median(b) >= drop:
            rows[i]["decline"] = True
            for j in range(i - 2, i + 1):        # the epochs that led into it
                rows[j]["before"] = True


def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 8:
        return math.nan, n
    rx, ry = (np.argsort(np.argsort(v[ok])).astype(float) for v in (x, y))
    return float(np.corrcoef(rx, ry)[0, 1]), n


def fmt(v: float, spec: str = ".3g") -> str:
    return "-" if math.isnan(v) else format(v, spec)


def stat(v: np.ndarray, f) -> float:
    v = v[np.isfinite(v)]
    return float(f(v)) if v.size else math.nan


def fire_share(v: np.ndarray, th: float, sign: int) -> float:
    v = v[np.isfinite(v)]
    return float(np.mean(v > th if sign > 0 else v < th)) if v.size else math.nan


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs_root", type=Path)
    ap.add_argument("--runs", default="", help="comma list; default every run with epochs")
    ap.add_argument("--try", dest="tries", action="append", default=[], metavar="ALARM=VALUE")
    ap.add_argument("--drop", type=float, default=100.0, help="Elo loss that counts as a decline")
    ap.add_argument("--epochs", default="", metavar="RUN", help="list one run epoch by epoch")
    a = ap.parse_args(argv)

    want = [r for r in a.runs.split(",") if r]
    runs = {}
    for p in sorted(a.runs_root.glob("*/logs/metrics.jsonl")):
        name = p.parents[1].name
        if want and name not in want:
            continue
        rows = load(p)
        if rows:
            mark_declines(rows, a.drop)
            runs[name] = rows
    if not runs:
        print("no runs with epochs")
        return 1

    if a.epochs:
        print("cycle " + " ".join(f"{c:>8}" for c in (*COLUMNS, "elo")) + "  mark")
        for r in runs[a.epochs]:
            mark = "DECLINE" if r["decline"] else "before" if r["before"] else ""
            print(f"{r['cycle']:>5} " + " ".join(f"{fmt(r[c]):>8}" for c in (*COLUMNS, "elo"))
                  + "  " + mark)
        return 0

    w = max(map(len, runs)) + 1
    print("1. per epoch: median / p90 / worst (p10 and min for r05, ent)")
    print(f"{'run':<{w}}{'n':>4} " + " ".join(f"{c:>20}" for c in COLUMNS))
    for name, rows in runs.items():
        cells = []
        for c, (_, sign) in COLUMNS.items():
            v = np.array([r[c] for r in rows])
            fs = (np.median, lambda x: np.quantile(x, .9), np.max) if sign > 0 else \
                (np.median, lambda x: np.quantile(x, .1), np.min)
            cells.append(" / ".join(fmt(stat(v, f)) for f in fs))
        print(f"{name:<{w}}{len(rows):>4} " + " ".join(f"{c:>20}" for c in cells))

    col_of = {al: (c, s) for c, (al, s) in COLUMNS.items()}
    tries = list(CURRENT.items())
    for t in a.tries:
        k, _, v = t.partition("=")
        if k not in col_of:
            ap.error(f"--try {t}: alarm must be one of {sorted(col_of)}")
        tries.append((k, float(v)))
    print("\n2. share of epochs that fire")
    heads = [f"{k.rsplit('_', 1)[0]} {v:g}" for k, v in tries]
    print(f"{'run':<{w}} " + " ".join(f"{h:>15}" for h in heads))
    for name, rows in [*runs.items(), ("ALL", [r for rs in runs.values() for r in rs])]:
        out = []
        for k, th in tries:
            c, sign = col_of[k]
            out.append(fire_share(np.array([r[c] for r in rows]), th, sign))
        print(f"{name:<{w}} " + " ".join(f"{fmt(100 * x, '.0f') + '%':>15}" for x in out))

    print(f"\n3. against strength (decline = {a.drop:g} Elo, medians of 3)")
    print("   rho: rank correlation with the Elo change over the same epoch (negative = high "
          "value, loss)\n   before / other: median value in epochs leading into a decline / "
          "in the rest")
    print(f"{'run':<{w}}{'decl':>5}{'n':>4} " + " ".join(f"{c + ' rho, bef/oth':>22}"
                                                        for c in COLUMNS))
    for name, rows in runs.items():
        e = np.array([r["elo"] for r in rows])
        de = np.concatenate([[math.nan], np.diff(e)])
        bef = np.array([r["before"] for r in rows])
        if not np.isfinite(de).any():
            continue
        cells = []
        for c in COLUMNS:
            v = np.array([r[c] for r in rows])
            rho, _ = spearman(v, de)
            cells.append(f"{fmt(rho, '+.2f')}, {fmt(stat(v[bef], np.median))}/"
                         f"{fmt(stat(v[~bef], np.median))}")
        nd = sum(r["decline"] for r in rows)
        print(f"{name:<{w}}{nd:>5}{int(np.isfinite(de).sum()):>4} "
              + " ".join(f"{c:>22}" for c in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

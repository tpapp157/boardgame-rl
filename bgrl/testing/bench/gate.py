"""bgrl-bench gate: the algorithm regression gate.

Runs the short bench cells (GATE_CELLS x GATE_SEEDS at GATE_BUDGET, CPU,
in-process, deterministic epochs budget) and compares each cell's mean
'tail' NashConv over seeds (run.CellResult.tail: the mean of the
evaluations in the last quarter of the run) to bench_baseline.json, next to
this file. A cell REGRESSES when

    mean > base_mean + max(SD_MULT x base_sd, REL_TOL x base_mean)

(beyond max(2 x seed SD, 10%); NashConv: lower is better). A cell
better by the same margin is reported as 'improved' (refresh the baseline
with --write-baseline after an intended change). A cell with no baseline
entry is 'new' and does not fail the gate. The baseline records the budget
and seeds it was made with; comparing runs made with another budget or
seed set is refused (ConfigError).

Cost on 4 CPU threads: about 0.23 (kuhn2) - 0.33 (leduc) s per epoch, so a
40-epoch cell takes 9-13 s and the full gate (14 cells x 3 seeds) about
7 minutes. The gate should stay well under 30 minutes.
"""

from __future__ import annotations

import datetime as _dt
import math
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from bgrl.core.errors import ConfigError
from bgrl.core.io import atomic_write_json, read_json
from bgrl.testing.bench import compositions as C
from bgrl.testing.bench.run import Budget, CellResult, run_cell

BASELINE_PATH = Path(__file__).with_name("bench_baseline.json")
BASELINE_SCHEMA = "bgrl.bench_baseline/1"
GATE_BUDGET = Budget(epochs=40, eval_every=2)
GATE_SEEDS = (0, 1, 2)
SD_MULT = 2.0
REL_TOL = 0.10
METRIC = "tail"

# every composition once on its home game; default on every game
GATE_CELLS: tuple[tuple[str, str], ...] = (
    ("kuhn2", "default"), ("kuhn3", "default"), ("leduc", "default"),
    ("kuhn2", "neurd_prox"), ("kuhn2", "kl_stop"), ("kuhn2", "kl_lr_cut"),
    ("kuhn2", "adv_batch"), ("kuhn2", "ppo_mmd"), ("kuhn2", "ppo_mmd_batch"),
    ("kuhn2", "ppo_mmd_prox"), ("kuhn2", "pg_mmd"), ("kuhn2", "uniform_mix"),
    ("kuhn3", "seat_vector"), ("leduc", "hlgauss"),
)


def parse_cells(text: str | None) -> tuple[tuple[str, str], ...]:
    """'kuhn2/default,leduc/hlgauss' -> cells (None -> GATE_CELLS); a bare
    game or composition name selects every gate cell that has it."""
    if not text:
        return GATE_CELLS
    out: list[tuple[str, str]] = []
    for tok in (t.strip() for t in text.split(",") if t.strip()):
        if "/" in tok:
            g, c = tok.split("/", 1)
            C.get_game(g)
            C.get(c)
            sel = [(g, c)]
        else:
            sel = [gc for gc in GATE_CELLS if tok in gc]
            if not sel:
                raise ConfigError(f"gate: {tok!r} matches no gate cell")
        out += [gc for gc in sel if gc not in out]
    return tuple(out)


# ---------------------------------------------------------------------------
# baseline and comparison (pure)
# ---------------------------------------------------------------------------
def _stats(values: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(values, np.float64)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "values": [float(v) for v in a], "n": int(a.size)}


def group(results: Iterable[CellResult]) -> dict[str, list[CellResult]]:
    g: dict[str, list[CellResult]] = {}
    for r in results:
        g.setdefault(r.key, []).append(r)
    return g


def make_baseline(results: Iterable[CellResult], budget: Budget, seeds: Sequence[int],
                  *, note: str = "") -> dict[str, Any]:
    results = list(results)
    cfg = results[0].config if results else {}
    return {"schema": BASELINE_SCHEMA, "created": _dt.date.today().isoformat(),
            "metric": METRIC, "budget": budget.to_json(), "seeds": [int(s) for s in seeds],
            "rule": {"sd_mult": SD_MULT, "rel_tol": REL_TOL},
            "torch": cfg.get("torch"), "threads": cfg.get("threads"), "note": note,
            "cells": {k: {**_stats([getattr(r, METRIC) for r in sorted(rs, key=lambda r: r.seed)]),
                          "uniform": rs[0].uniform}
                      for k, rs in sorted(group(results).items())}}


def load_baseline(path: str | os.PathLike = BASELINE_PATH) -> dict[str, Any]:
    if not Path(path).exists():
        raise ConfigError(f"gate: no baseline at {path} (run `bgrl-bench gate "
                          f"--write-baseline` once)")
    b = read_json(path)
    if not isinstance(b, dict) or b.get("schema") != BASELINE_SCHEMA:
        raise ConfigError(f"gate: {path} is not a {BASELINE_SCHEMA} file")
    return b


@dataclass
class GateReport:
    rows: list[dict[str, Any]] = field(default_factory=list)
    wall_s: float = 0.0

    @property
    def ok(self) -> bool:
        return not any(r["status"] == "REGRESSED" for r in self.rows)

    def to_json(self) -> dict[str, Any]:
        return {"ok": self.ok, "wall_s": self.wall_s, "rows": self.rows}

    def table(self) -> str:
        lines = [f"{'cell':<22}{'mean':>9}{'base':>9}{'base sd':>9}{'limit':>9}  status"]
        for r in self.rows:
            def f(x: Any) -> str:
                return f"{x:>9.4f}" if isinstance(x, (int, float)) and math.isfinite(x) \
                    else f"{'-':>9}"
            lines.append(f"{r['cell']:<22}{f(r['mean'])}{f(r.get('base_mean'))}"
                         f"{f(r.get('base_sd'))}{f(r.get('limit'))}  {r['status']}")
        lines.append(f"gate {'PASSED' if self.ok else 'FAILED'}"
                     + (f" in {self.wall_s / 60:.1f} min" if self.wall_s else ""))
        return "\n".join(lines)


def compare(results: Iterable[CellResult], baseline: Mapping[str, Any], *,
            budget: Budget | None = None, seeds: Sequence[int] | None = None) -> GateReport:
    """Cell-by-cell verdicts (status ok / improved / REGRESSED / new)."""
    if budget is not None and baseline.get("budget") != budget.to_json():
        raise ConfigError(f"gate: baseline budget {baseline.get('budget')} != run budget "
                          f"{budget.to_json()} (write a new baseline for a new budget)")
    if seeds is not None and list(baseline.get("seeds", [])) != [int(s) for s in seeds]:
        raise ConfigError(f"gate: baseline seeds {baseline.get('seeds')} != run seeds "
                          f"{list(seeds)}")
    rule = baseline.get("rule", {})
    k_sd = float(rule.get("sd_mult", SD_MULT))
    rel = float(rule.get("rel_tol", REL_TOL))
    metric = baseline.get("metric", METRIC)
    rep = GateReport()
    for key, rs in sorted(group(results).items()):
        cur = _stats([getattr(r, metric) for r in rs])
        row: dict[str, Any] = {"cell": key, "mean": cur["mean"], "sd": cur["sd"],
                               "values": cur["values"]}
        base = baseline.get("cells", {}).get(key)
        if base is None:
            row["status"] = "new"
        else:
            margin = max(k_sd * float(base["sd"]), rel * abs(float(base["mean"])))
            row.update(base_mean=float(base["mean"]), base_sd=float(base["sd"]),
                       margin=margin, limit=float(base["mean"]) + margin)
            if cur["mean"] > row["limit"]:
                row["status"] = "REGRESSED"
            elif cur["mean"] < float(base["mean"]) - margin:
                row["status"] = "improved"
            else:
                row["status"] = "ok"
        rep.rows.append(row)
    return rep


# ---------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------
def run_gate(*, cells: Sequence[tuple[str, str]] = GATE_CELLS,
             seeds: Sequence[int] = GATE_SEEDS, budget: Budget = GATE_BUDGET,
             baseline_path: str | os.PathLike = BASELINE_PATH,
             out_dir: str | os.PathLike | None = None, threads: int = 4,
             write_baseline: bool = False, note: str = "",
             progress: Callable[[CellResult], None] | None = None
             ) -> tuple[GateReport, list[CellResult]]:
    """Run the gate cells; compare to (or, with write_baseline, write) the
    baseline. Returns (report, cell results)."""
    import time
    if not write_baseline:
        baseline = load_baseline(baseline_path)       # refuse early, before compute
        compare([], baseline, budget=budget, seeds=seeds)
    t0 = time.perf_counter()
    results: list[CellResult] = []
    for g, c in cells:
        for s in seeds:
            r = run_cell(g, c, s, budget, out_dir=out_dir, threads=threads)
            results.append(r)
            if progress is not None:
                progress(r)
    wall = time.perf_counter() - t0
    if write_baseline:
        b = make_baseline(results, budget, seeds, note=note)
        b["wall_s"] = wall
        try:                       # a partial (--cells) rewrite keeps the other cells
            old = load_baseline(baseline_path)
        except (ConfigError, ValueError):
            old = None
        if old is not None and old.get("budget") == b["budget"] \
                and old.get("seeds") == b["seeds"]:
            partial = set(old.get("cells", {})) - set(b["cells"])
            b["cells"] = {**old.get("cells", {}), **b["cells"]}
            if partial:
                b["wall_s"] = old.get("wall_s", wall)    # keep the full gate's timing
        atomic_write_json(baseline_path, b)
        baseline = b
    rep = compare(results, baseline, budget=budget, seeds=seeds)
    rep.wall_s = wall
    return rep, results


__all__ = ["GATE_CELLS", "GATE_SEEDS", "GATE_BUDGET", "BASELINE_PATH", "GateReport",
           "make_baseline", "load_baseline", "compare", "run_gate", "parse_cells",
           "SD_MULT", "REL_TOL", "METRIC"]

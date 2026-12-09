"""bgrl-bench runner: one (game, composition, seed, budget) CELL -> a NashConv
curve.

A cell is an in-process loop on CPU (no subprocesses):

  repeat:
    serve the CURRENT learner through LocalInference (a baked copy, id e<k>)
    play GameBench.games_per_epoch self-play games with core.play.run_sync
      (every seat that model, every seat logged, generator = e<k>)
    run_epoch(learner, those records, snapshot_id=e<k>)   -- logged values,
      ratio 1 at step 0, the same epoch algorithm as the run driver
    every `eval_every` epochs (and at the end): exact NashConv of the
      learner's policy on the 'chips' stream via treewalk / nashconv

Budget: `epochs` (deterministic: same seed -> same curve on the same
machine and thread count) and/or `seconds` (wall cap, checked after each
epoch; for long cells). Seeds: torch init from
derive('bench/<game>', seed, 0, 'init'); self-play from GameSeeds.for_game(
'bench/<game>/<seed>', epoch, i); the epoch rng from derive(..., 'train').
The game / seed streams do not depend on the composition, so compositions
are compared on common random numbers (paired seeds).

Results: <out>/<game>_<composition>_<seed>.jsonl via core.io.atomic_write
(rewritten after every evaluation): a 'header' line (cell, budget, resolved
configs, versions), one 'point' line per evaluation {epoch, step, games,
wall_s, nashconv}, one 'epoch' line per epoch (small learner summary) and a
'final' line. Default out = <runs_root>/bench_results/<YYYY-MM-DD>/.

Aggregation: iqm() (25% trimmed mean, the interquartile mean)
and a percentile bootstrap over seeds; aggregate() -> per (game,
composition) final-NashConv IQM [lo, hi] and the IQM curve; table() prints it.

torch is imported lazily (layering T8); CPU only, asserted.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import math
import os
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from bgrl.core.errors import ConfigError, InfraError
from bgrl.core.io import atomic_write_text, ensure_dir, read_bytes
from bgrl.core.rng import derive
from bgrl.testing.bench import compositions as C

log = logging.getLogger("bgrl.bench")

RESULTS_DIR = "bench_results"
SCHEMA = "bgrl.bench/1"


# ---------------------------------------------------------------------------
# budget and result
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Budget:
    """Stop after `epochs` epochs or `seconds` wall seconds, whichever first
    (None = no limit on that axis; at least one must be set)."""
    epochs: int | None = 30
    seconds: float | None = None
    eval_every: int = 2

    def __post_init__(self) -> None:
        if self.epochs is None and self.seconds is None:
            raise ConfigError("bench Budget: set epochs and/or seconds")
        if self.epochs is not None and self.epochs < 1:
            raise ConfigError(f"bench Budget: epochs must be >= 1, got {self.epochs}")
        if self.seconds is not None and not self.seconds > 0:
            raise ConfigError(f"bench Budget: seconds must be > 0, got {self.seconds}")
        if self.eval_every < 1:
            raise ConfigError(f"bench Budget: eval_every must be >= 1, got {self.eval_every}")

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class CellResult:
    game: str
    composition: str
    seed: int
    budget: dict
    uniform: float                     # NashConv of the uniform policy
    curve: list[dict] = field(default_factory=list)   # {epoch, step, games, wall_s, nashconv}
    epochs: list[dict] = field(default_factory=list)  # per-epoch learner summary
    wall_s: float = 0.0
    stopped: str = ""                  # 'epochs' | 'seconds'
    config: dict = field(default_factory=dict)
    path: str | None = None

    @property
    def final(self) -> float:
        """NashConv at the last evaluation."""
        return float(self.curve[-1]["nashconv"]) if self.curve else math.nan

    @property
    def tail(self) -> float:
        """Mean NashConv over the evaluations in the last quarter of the run
        (epoch >= 0.75 x last epoch): last-iterate MMD curves oscillate, so a
        single final point is a noisy statistic (the gate uses this)."""
        if not self.curve:
            return math.nan
        last = float(self.curve[-1]["epoch"])
        v = [float(p["nashconv"]) for p in self.curve if float(p["epoch"]) >= 0.75 * last]
        return float(np.mean(v))

    @property
    def key(self) -> str:
        return f"{self.game}/{self.composition}"

    def lines(self) -> list[dict]:
        out: list[dict] = [{"kind": "header", "schema": SCHEMA, "game": self.game,
                            "composition": self.composition, "seed": self.seed,
                            "budget": self.budget, "uniform": self.uniform,
                            "config": self.config}]
        out += [{"kind": "epoch", **e} for e in self.epochs]
        out += [{"kind": "point", **p} for p in self.curve]
        if self.stopped:
            out.append({"kind": "final", "nashconv": self.final, "tail": self.tail,
                        "wall_s": self.wall_s,
                        "stopped": self.stopped, "epochs": len(self.epochs)})
        return out

    def write(self, path: str | os.PathLike) -> None:
        text = "".join(json.dumps(d, sort_keys=True, default=_json_default) + "\n"
                       for d in self.lines())
        atomic_write_text(path, text)
        self.path = str(path)

    @classmethod
    def read(cls, path: str | os.PathLike) -> CellResult:
        lines = [json.loads(s) for s in read_bytes(path).decode("utf-8").splitlines() if s]
        if not lines or lines[0].get("kind") != "header":
            raise ConfigError(f"{path}: not a bench results file (no header line)")
        h = lines[0]
        r = cls(game=h["game"], composition=h["composition"], seed=int(h["seed"]),
                budget=h["budget"], uniform=float(h["uniform"]), config=h.get("config", {}),
                path=str(path))
        for d in lines[1:]:
            kind = d.pop("kind", None)
            if kind == "point":
                r.curve.append(d)
            elif kind == "epoch":
                r.epochs.append(d)
            elif kind == "final":
                r.wall_s, r.stopped = float(d["wall_s"]), str(d["stopped"])
        return r


def _json_default(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (set, frozenset, tuple)):
        return list(x)
    return str(x)


def cell_filename(game: str, composition: str, seed: int) -> str:
    return f"{game}_{composition}_{seed}.jsonl"


def default_out_dir(runs_root: str | os.PathLike | None = None,
                    date: str | None = None) -> Path:
    from bgrl.core.resolve import runs_root as _runs_root
    return _runs_root(runs_root) / RESULTS_DIR / (date or _dt.date.today().isoformat())


# ---------------------------------------------------------------------------
# CPU guard
# ---------------------------------------------------------------------------
def cpu_setup(threads: int = 4) -> None:
    """The bench never touches the GPU (it is left to training). Hide CUDA
    with -1 (never "": Windows deletes an empty variable), cap thread pools,
    assert torch sees no CUDA."""
    import sys
    if "torch" not in sys.modules:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    import torch
    if torch.cuda.is_available():
        raise InfraError("bgrl-bench is CPU-only, but CUDA is visible (set "
                         "CUDA_VISIBLE_DEVICES=-1 before torch is imported)")
    torch.set_num_threads(int(threads))


# ---------------------------------------------------------------------------
# trees (built once per process and game)
# ---------------------------------------------------------------------------
_TREES: dict[str, Any] = {}


def game_tree(game: str) -> tuple[Any, Any]:
    """(GameModule, GameTree) of a bench game, cached."""
    from bgrl.core.game import load_game
    from bgrl.testing.bench.treewalk import GameTree
    gb = C.get_game(game)
    gm = load_game(gb.game)
    if game not in _TREES:
        _TREES[game] = GameTree.build(gm)
    return gm, _TREES[game]


def _int_seed(ss: np.random.SeedSequence) -> int:
    hi, lo = (int(x) for x in ss.generate_state(2, np.uint32))
    return ((hi << 32) | lo) & ((1 << 63) - 1)


# ---------------------------------------------------------------------------
# one cell
# ---------------------------------------------------------------------------
def run_cell(game: str, composition: str = C.DEFAULT, seed: int = 0,
             budget: Budget | None = None, *, out_dir: str | os.PathLike | None = None,
             threads: int = 4, learner_extra: Mapping[str, Any] | None = None,
             progress: Callable[[CellResult], None] | None = None) -> CellResult:
    """Train one cell from scratch and return its NashConv curve. With
    out_dir the results file is (re)written after every evaluation."""
    budget = budget or Budget()
    cpu_setup(threads)
    import torch

    from bgrl.core.agents import NNAgent, SeatAssignment
    from bgrl.core.config import PlayConfig
    from bgrl.core.play import play_game, run_sync
    from bgrl.core.rng import GameSeeds
    from bgrl.learn.aux_targets import final_returns
    from bgrl.nn.epoch import run_epoch
    from bgrl.nn.learner import Learner
    from bgrl.nn.local import LocalInference
    from bgrl.nn.model import build_for_game
    from bgrl.testing.bench.nashconv import model_policy, nashconv, uniform_nashconv

    res = C.resolve(game, composition, learner_extra=learner_extra)
    gm, tree = game_tree(game)
    enc = gm.encoder
    opts = res.learner.as_options()
    torch.manual_seed(_int_seed(derive(f"bench/{game}", int(seed), 0, "init")))
    learner = Learner(lambda: build_for_game(gm, res.model), enc.schema, enc.actions,
                      gm.streams, opts, "cpu")
    rng = np.random.Generator(np.random.PCG64(derive(f"bench/{game}", int(seed), 0, "train")))
    play_id = f"bench/{game}/{int(seed)}"
    family = "default" if "default" in gm.spec_generators else next(iter(gm.spec_generators))
    gen = gm.spec_generators[family]
    gcfg = gm.config_cls()
    aux = final_returns(gm.streams, gm.max_seats) if res.composition.seat_targets else ()
    play_cfg = PlayConfig()
    li = LocalInference("cpu", gm=gm)

    out = CellResult(game=game, composition=composition, seed=int(seed),
                     budget=budget.to_json(), uniform=uniform_nashconv(tree).nashconv,
                     config={**res.describe(), "threads": int(threads),
                             "torch": torch.__version__,
                             "deterministic_algorithms":
                                 bool(torch.are_deterministic_algorithms_enabled())})
    path = Path(out_dir) / cell_filename(game, composition, seed) if out_dir else None
    if path is not None:
        ensure_dir(path.parent)

    def evaluate(epoch: int, t_wall: float) -> None:
        li.add_model("eval", learner.model)
        try:
            pol = model_policy(tree, gm, li.forward, "eval")
        finally:
            li.remove_model("eval")
        nc = nashconv(tree, pol)
        out.curve.append({"epoch": epoch, "step": int(learner.clocks.step),
                          "games": epoch * res.game.games_per_epoch, "wall_s": t_wall,
                          "nashconv": float(nc.nashconv),
                          "values": [float(v) for v in nc.values]})

    t0 = time.perf_counter()
    games_n = res.game.games_per_epoch
    epoch = 0
    stopped = ""
    while not stopped:
        mid = f"e{epoch}"
        t_e = time.perf_counter()
        li.add_model(mid, learner.model, pinned=True)
        gens = []
        for i in range(games_n):
            seeds = GameSeeds.for_game(play_id, epoch, i)
            spec = gen(np.random.Generator(np.random.PCG64(derive(play_id, epoch, i, "spec"))),
                       {}, gcfg)
            n = gm.num_players(spec)
            seats = SeatAssignment.mirror(NNAgent(gm, mid), n)
            gens.append(play_game(gm, spec, family, seeds, seats, play_cfg, gcfg,
                                  context=epoch, game_idx=i, generator=mid,
                                  bootstrap_model=mid))
        recs = run_sync(gens, li.forward)
        li.remove_model(mid)
        t_play = time.perf_counter()
        r = run_epoch(learner, {(epoch, i): rec for i, rec in enumerate(recs)}, opts, rng,
                      game=gm, snapshot_id=mid, aux_targets=aux)
        t_train = time.perf_counter()
        epoch += 1
        elapsed = t_train - t0
        if budget.epochs is not None and epoch >= budget.epochs:
            stopped = "epochs"
        elif budget.seconds is not None and elapsed >= budget.seconds:
            stopped = "seconds"
        out.epochs.append(_epoch_summary(epoch, r, t_play - t_e, t_train - t_play))
        if stopped or epoch % budget.eval_every == 0:
            evaluate(epoch, time.perf_counter() - t0)
            if path is not None and not stopped:
                out.write(path)
            if progress is not None:
                progress(out)
    out.wall_s = time.perf_counter() - t0
    out.stopped = stopped
    if path is not None:
        out.write(path)
    del learner
    return out


def _epoch_summary(epoch: int, r: Any, play_s: float, train_s: float) -> dict:
    pm = r.parts_median
    ks = r.kl_stop or {}
    return {"epoch": epoch, "steps": int(r.steps), "stopped": r.stopped,
            "play_s": round(play_s, 4), "train_s": round(train_s, 4),
            "loss": {k: round(float(v), 6) for k, v in pm.items()
                     if k.startswith("L_") or k == "total"},
            "probe_kl_end": r.metrics.get("probe_kl_end"),
            "kl_stop_fired": ks.get("fired") is not None,
            "prox": r.prox, "alarms": sorted({a["name"] for a in r.alarms}),
            "rows": int(r.counters.get("rows", 0))}


# ---------------------------------------------------------------------------
# grids (sequential, in-process)
# ---------------------------------------------------------------------------
def run_grid(games: Sequence[str], compositions: Sequence[str], seeds: Sequence[int],
             budget: Budget, *, out_dir: str | os.PathLike | None = None, threads: int = 4,
             only_applicable: bool = False,
             progress: Callable[[CellResult], None] | None = None,
             skip_existing: bool = False) -> list[CellResult]:
    """Every (game, composition, seed) cell in order. only_applicable skips
    compositions whose `games` exclude the game; skip_existing re-reads a
    finished results file instead of re-running the cell (resume)."""
    out: list[CellResult] = []
    for g in games:
        for c in compositions:
            if only_applicable and not C.get(c).applies_to(g):
                continue
            for s in seeds:
                p = Path(out_dir) / cell_filename(g, c, s) if out_dir else None
                if skip_existing and p is not None and p.exists():
                    prev = CellResult.read(p)
                    if prev.stopped and prev.budget == budget.to_json():
                        out.append(prev)
                        continue
                cell = run_cell(g, c, s, budget, out_dir=out_dir, threads=threads)
                out.append(cell)
                if progress is not None:
                    progress(cell)
    return out


def load_results(directory: str | os.PathLike) -> list[CellResult]:
    """Every finished results file in a directory (unfinished ones skipped)."""
    out = []
    for p in sorted(Path(directory).glob("*.jsonl")):
        try:
            r = CellResult.read(p)
        except (ValueError, KeyError, ConfigError):
            continue
        if r.stopped:
            out.append(r)
    return out


# ---------------------------------------------------------------------------
# aggregation (IQM + bootstrap CI over seeds)
# ---------------------------------------------------------------------------
def iqm(values: Iterable[float]) -> float:
    """Interquartile mean: mean after cutting int(0.25 n) values from each
    end. n < 4: the mean."""
    a = np.sort(np.asarray(list(values), np.float64))
    if a.size == 0:
        return math.nan
    k = int(0.25 * a.size)
    return float(a[k:a.size - k].mean())


def bootstrap_ci(values: Iterable[float], stat: Callable[[np.ndarray], float] = iqm, *,
                 n_boot: int = 2000, conf: float = 0.95,
                 rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Percentile bootstrap CI of stat over seeds (resampling seeds with
    replacement). One value -> (v, v)."""
    a = np.asarray(list(values), np.float64)
    if a.size == 0:
        return (math.nan, math.nan)
    if a.size == 1:
        return (float(a[0]), float(a[0]))
    rng = rng if rng is not None else np.random.default_rng(0)
    idx = rng.integers(0, a.size, size=(int(n_boot), a.size))
    stats = np.array([stat(a[i]) for i in idx])
    lo, hi = np.quantile(stats, [(1 - conf) / 2, 1 - (1 - conf) / 2])
    return (float(lo), float(hi))


def summarise(values: Sequence[float], *, n_boot: int = 2000, conf: float = 0.95,
              rng: np.random.Generator | None = None) -> dict[str, Any]:
    a = np.asarray(values, np.float64)
    lo, hi = bootstrap_ci(a, n_boot=n_boot, conf=conf, rng=rng)
    return {"n": int(a.size), "iqm": iqm(a), "lo": lo, "hi": hi,
            "mean": float(a.mean()) if a.size else math.nan,
            "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "values": [float(v) for v in a]}


def aggregate(results: Iterable[CellResult], *, n_boot: int = 2000, conf: float = 0.95,
              seed: int = 0) -> dict[str, dict[str, Any]]:
    """{'<game>/<composition>': {game, composition, seeds, uniform, final:
    summarise(final NashConv over seeds), curve: [{epoch, iqm, lo, hi, n}]}}.
    Curves are aligned by epoch (points every seed has)."""
    groups: dict[str, list[CellResult]] = {}
    for r in results:
        groups.setdefault(r.key, []).append(r)
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(groups):
        rs = sorted(groups[key], key=lambda r: r.seed)
        by_epoch: dict[int, list[float]] = {}
        for r in rs:
            for p in r.curve:
                by_epoch.setdefault(int(p["epoch"]), []).append(float(p["nashconv"]))
        curve = []
        for e in sorted(by_epoch):
            v = by_epoch[e]
            if len(v) != len(rs):
                continue
            lo, hi = bootstrap_ci(v, n_boot=n_boot, conf=conf, rng=rng)
            curve.append({"epoch": e, "iqm": iqm(v), "lo": lo, "hi": hi, "n": len(v)})
        out[key] = {"game": rs[0].game, "composition": rs[0].composition,
                    "seeds": [r.seed for r in rs], "uniform": rs[0].uniform,
                    "budget": rs[0].budget,
                    "wall_s": summarise([r.wall_s for r in rs], n_boot=1, rng=rng)["mean"],
                    "final": summarise([r.final for r in rs], n_boot=n_boot, conf=conf,
                                       rng=rng),
                    "tail": summarise([r.tail for r in rs], n_boot=n_boot, conf=conf,
                                      rng=rng),
                    "curve": curve}
    return out


def table(agg: Mapping[str, Mapping[str, Any]], metric: str = "final") -> str:
    """NashConv IQM [95% CI] per (game, composition), best first per game.
    metric 'final' (last evaluation) or 'tail' (mean of the last quarter)."""
    if metric not in ("final", "tail"):
        raise ConfigError(f"table: metric {metric!r} not in ('final', 'tail')")
    rows = [f"NashConv ({metric}) IQM over seeds, percentile-bootstrap 95% CI",
            f"{'game':<7}{'composition':<15}{'seeds':>6}{'IQM':>10}{'95% CI':>22}"
            f"{'mean':>9}{'sd':>8}{'uniform':>9}{'s/cell':>8}"]
    by_game: dict[str, list] = {}
    for a in agg.values():
        by_game.setdefault(a["game"], []).append(a)
    for g in sorted(by_game):
        for a in sorted(by_game[g], key=lambda a: a[metric]["iqm"]):
            f = a[metric]
            rows.append(f"{g:<7}{a['composition']:<15}{f['n']:>6}{f['iqm']:>10.4f}"
                        f"{'[' + format(f['lo'], '.4f') + ', ' + format(f['hi'], '.4f') + ']':>22}"
                        f"{f['mean']:>9.4f}{f['sd']:>8.4f}{a['uniform']:>9.4f}"
                        f"{a['wall_s']:>8.1f}")
    return "\n".join(rows)


__all__ = ["Budget", "CellResult", "run_cell", "run_grid", "load_results", "iqm",
           "bootstrap_ci", "summarise", "aggregate", "table", "cpu_setup", "game_tree",
           "default_out_dir", "cell_filename", "RESULTS_DIR"]

"""`bgrl-bench`: the algorithm bench console script.

  bgrl-bench run   --game kuhn2 --composition default --seeds 3 [--minutes M |
                   --seconds S | --epochs E] [--eval-every K] [--out DIR]
                   (alias: algo) one composition on one game, seeds 0..S-1
  bgrl-bench grid  --games kuhn2,kuhn3,leduc --compositions all|a,b --seeds 5
                   --minutes 20 --out DIR [--skip-existing] [--applicable]
  bgrl-bench table DIR [--metric final|tail] [--json FILE]   IQM + bootstrap CI
  bgrl-bench gate  [--cells kuhn2/default,...] [--write-baseline] [--baseline F]
  bgrl-bench perf  --game mod:GAME --decisions N   (perf.main)
  bgrl-bench list  games and compositions

Results default to <runs_root>/bench_results/<date>/ (runs_root: --runs-root
> $BGRL_RUNS > runs/ beside the bgrl checkout). CPU only; --threads (default 4) caps torch.
Exit codes: 0 ok, 1 gate regression, 2 usage / config error, 3 infra error.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from bgrl.core.errors import BgrlError, ConfigError, InfraError
from bgrl.core.io import atomic_write_json

EXIT_OK, EXIT_GATE, EXIT_CONFIG, EXIT_INFRA = 0, 1, 2, 3


def _out(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _budget(a: argparse.Namespace, default_epochs: int | None):
    from bgrl.testing.bench.run import Budget
    seconds = a.seconds if a.seconds is not None else (
        a.minutes * 60.0 if a.minutes is not None else None)
    epochs = a.epochs if a.epochs is not None else (None if seconds is not None
                                                    else default_epochs)
    return Budget(epochs=epochs, seconds=seconds, eval_every=a.eval_every)


def _seeds(a: argparse.Namespace) -> list[int]:
    if a.seed_list:
        return [int(s) for s in a.seed_list.split(",") if s.strip()]
    return list(range(int(a.seeds)))


def _out_dir(a: argparse.Namespace, sub: str | None = None) -> Path:
    from bgrl.testing.bench.run import default_out_dir
    if a.out:
        return Path(a.out)
    d = default_out_dir(a.runs_root)
    return d.parent / f"{sub}-{d.name}" if sub else d


def _cell_line(r) -> str:
    return (f"{r.game}/{r.composition} seed {r.seed}: NashConv {r.uniform:.4f} -> "
            f"{r.final:.4f} (tail {r.tail:.4f}), {len(r.epochs)} epochs, "
            f"{r.wall_s:.1f} s")


def _add_budget(sp: argparse.ArgumentParser, eval_every: int = 2) -> None:
    sp.add_argument("--minutes", type=float, default=None, help="wall budget per cell")
    sp.add_argument("--seconds", type=float, default=None, help="wall budget per cell")
    sp.add_argument("--epochs", type=int, default=None,
                    help="epoch budget per cell (deterministic; default 30 when no "
                         "wall budget is given)")
    sp.add_argument("--eval-every", type=int, default=eval_every,
                    help="NashConv every K epochs (and at the end)")


def _add_common(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--seeds", type=int, default=1, help="seeds 0..S-1")
    sp.add_argument("--seed-list", default=None, help="explicit seeds, e.g. 3,4,5")
    sp.add_argument("--out", default=None, help="results dir (default "
                    "<runs_root>/bench_results/<date>)")
    sp.add_argument("--runs-root", default=None)
    sp.add_argument("--threads", type=int, default=4, help="torch / OMP threads (CPU)")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bgrl-bench", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "algo"):
        sp = sub.add_parser(name, help="one composition on one game")
        sp.add_argument("--game", required=True)
        sp.add_argument("--composition", default="default")
        _add_common(sp)
        _add_budget(sp)
    sp = sub.add_parser("grid", help="games x compositions x seeds (sequential)")
    sp.add_argument("--games", default="kuhn2,kuhn3,leduc")
    sp.add_argument("--compositions", default="all")
    sp.add_argument("--applicable", action="store_true",
                    help="skip compositions not meant for a game (seat_vector: kuhn3, "
                         "hlgauss: leduc)")
    sp.add_argument("--skip-existing", action="store_true",
                    help="reuse finished results files with the same budget (resume)")
    _add_common(sp)
    _add_budget(sp)
    sp = sub.add_parser("table", help="aggregate a results dir (IQM + bootstrap CI)")
    sp.add_argument("dir")
    sp.add_argument("--metric", default="final", choices=("final", "tail"))
    sp.add_argument("--n-boot", type=int, default=2000)
    sp.add_argument("--json", default=None, help="also write the aggregate here")
    sp = sub.add_parser("gate", help="regression gate vs bench_baseline.json")
    sp.add_argument("--cells", default=None,
                    help="subset, e.g. kuhn2/default,leduc (default: all gate cells)")
    sp.add_argument("--baseline", default=None, help="baseline file (default: the "
                    "committed bgrl/testing/bench/bench_baseline.json)")
    sp.add_argument("--write-baseline", action="store_true",
                    help="write the baseline from this run instead of comparing")
    sp.add_argument("--note", default="", help="note stored in a written baseline")
    sp.add_argument("--out", default=None)
    sp.add_argument("--runs-root", default=None)
    sp.add_argument("--threads", type=int, default=4)
    sp.add_argument("--json", default=None, help="write the gate report here")
    sp = sub.add_parser("perf", help="per-game perf breakdown (perf.main)",
                        add_help=False)
    sp.add_argument("rest", nargs=argparse.REMAINDER)
    sp = sub.add_parser("throughput", help="self-play throughput sweep / gate "
                        "(bgrl.runtime.throughput)", add_help=False)
    sp.add_argument("rest", nargs=argparse.REMAINDER)
    sub.add_parser("list", help="bench games and compositions")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["perf"]:                     # perf owns its own argparse
        from bgrl.testing.bench.perf import main as perf_main
        return perf_main(argv[1:])
    if argv[:1] == ["throughput"]:               # owns its own argparse too
        from bgrl.runtime.throughput import main as tp_main
        return tp_main(argv[1:])
    a = _parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s bench: %(message)s")
    try:
        return _dispatch(a)
    except ConfigError as exc:
        sys.stderr.write(f"bgrl-bench {a.cmd}: ConfigError: {exc}\n")
        return EXIT_CONFIG
    except (InfraError, BgrlError) as exc:
        sys.stderr.write(f"bgrl-bench {a.cmd}: {type(exc).__name__}: {exc}\n")
        return EXIT_INFRA


def _dispatch(a: argparse.Namespace) -> int:
    from bgrl.testing.bench import compositions as C
    if a.cmd == "list":
        _out("games:")
        for g in C.GAMES.values():
            _out(f"  {g.name:<8}{g.game:<28}{g.games_per_epoch:>5} games/epoch  {g.doc}")
        _out("compositions:")
        for c in C.COMPOSITIONS.values():
            only = f" [{','.join(c.games)}]" if c.games else ""
            _out(f"  {c.name:<15}{c.question:<13}{c.doc}{only}")
        return EXIT_OK
    if a.cmd == "table":
        from bgrl.testing.bench.run import aggregate, load_results, table
        res = load_results(a.dir)
        if not res:
            raise ConfigError(f"no finished bench results in {a.dir}")
        agg = aggregate(res, n_boot=a.n_boot)
        _out(table(agg, a.metric))
        if a.json:
            atomic_write_json(a.json, agg)
        return EXIT_OK
    if a.cmd in ("run", "algo", "grid"):
        from bgrl.testing.bench.run import aggregate, run_cell, run_grid, table
        budget = _budget(a, default_epochs=30)
        out = _out_dir(a)
        seeds = _seeds(a)
        if a.cmd == "grid":
            games = [g.strip() for g in a.games.split(",") if g.strip()]
            comps = (list(C.COMPOSITIONS) if a.compositions == "all"
                     else [c.strip() for c in a.compositions.split(",") if c.strip()])
            for g in games:
                C.get_game(g)
            for c in comps:
                C.get(c)
            res = run_grid(games, comps, seeds, budget, out_dir=out, threads=a.threads,
                           only_applicable=a.applicable, skip_existing=a.skip_existing,
                           progress=lambda r: _out(_cell_line(r)))
        else:
            res = []
            for s in seeds:
                r = run_cell(a.game, a.composition, s, budget, out_dir=out,
                             threads=a.threads)
                _out(_cell_line(r))
                res.append(r)
        _out(f"results in {out}")
        _out(table(aggregate(res)))
        return EXIT_OK
    if a.cmd == "gate":
        from bgrl.testing.bench import gate as G
        cells = G.parse_cells(a.cells)
        rep, _ = G.run_gate(cells=cells, baseline_path=a.baseline or G.BASELINE_PATH,
                            out_dir=_out_dir(a, "gate"), threads=a.threads,
                            write_baseline=a.write_baseline, note=a.note,
                            progress=lambda r: _out(_cell_line(r)))
        _out(rep.table())
        if a.write_baseline:
            _out(f"baseline written: {a.baseline or G.BASELINE_PATH}")
        if a.json:
            atomic_write_json(a.json, rep.to_json())
        return EXIT_OK if rep.ok else EXIT_GATE
    raise ConfigError(f"unknown command {a.cmd!r}")   # pragma: no cover


if __name__ == "__main__":   # pragma: no cover
    sys.exit(main())

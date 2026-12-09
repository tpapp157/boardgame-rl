"""bgrl-eval: tournaments and ratings from the ledger.

  bgrl-eval match A B [C ...] [--game REF] [--games N] [--study S] ...
      one table seating the listed entrants (repeat an id for copies:
      `match A A B` is {A: 2, B: 1}); every eval spec of that size, every
      rotation, N games per cell. A / B are checkpoint ids ('<run>/latest',
      '<run>/<step>') or bot ids ('bot:random', 'bot:<name>').
  bgrl-eval ladder RUN [--anchors bot:random ...] [--table-sizes 2 3]
      ladder + chords + anchors over the run's archive (eval.design.plan).
  bgrl-eval abr TARGET --cycles N [--warm] [--series STEP_LIST] [--set k=v ...]
      approximate best response (eval.abr): train an exploiter run
      against the frozen TARGET, then a ledgered exploiter-vs-target study
      in the exploiter run's eval/ (NN entrants sample unless --greedy).
  bgrl-eval ratings STUDY [--run RUN | --eval-root DIR]
      refit from the ledger and print.
  bgrl-eval ratings --pool FILE|GLOB [--exclude GLOB ...] [--audit]
      refit from several study ledgers pooled: FILE is a JSON pool file
      (ledger.PoolSpec), GLOB names study dirs under the eval root. Each
      game counts once (ledger.read_pool); concatenated copies such as
      *_tall dirs are detected as derived and dropped, typed studies
      (crossplay_*, abr*, heldout_*) are left out. A provenance header
      precedes the ratings. --audit adds the intransitivity null.

Ledgers go to <runs_root>/<run>/eval/<study>/ when an entrant (or the
ladder) belongs to a run, else <runs_root>/_eval/<study>/ (--eval-root
overrides). The game comes from --game, else the first checkpoint's
meta.json 'game', else the run's state.json / config.json 'game'.
--json prints one JSON object (result + summary + ratings) on stdout.
Exit codes: 0 ok, 2 config, 3 infra, 4 too many abandoned games.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import zlib
from pathlib import Path
from typing import Any, Sequence

from bgrl.core.errors import BgrlError, ConfigError, InfraError, SchemaError
from bgrl.core.game import load_game
from bgrl.core.io import read_json
from bgrl.core.resolve import list_checkpoints, resolve, runs_root
from bgrl.eval import design
from bgrl.eval import ledger as L
from bgrl.eval import tournament as T

log = logging.getLogger("bgrl.eval.cli")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bgrl-eval", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser, play: bool = True) -> None:
        sp.add_argument("--game", help="'module:attr' (default: from the checkpoint/run)")
        sp.add_argument("--runs-root", help="runs root (default $BGRL_RUNS, else runs/ beside the bgrl checkout)")
        sp.add_argument("--eval-root", help="directory holding <study>/ (default: see top)")
        sp.add_argument("--json", action="store_true", help="print one JSON object")
        sp.add_argument("--n-boot", type=int, default=200, help="bootstrap resamples")
        sp.add_argument("--truncated-as", choices=("tie", "exclude"), default="tie")
        sp.add_argument("--anchor", help="entrant at Elo 0 (default: first id)")
        sp.add_argument("-v", "--verbose", action="store_true")
        if not play:
            return
        sp.add_argument("--study", help="study name (default derived from the design)")
        sp.add_argument("--games", type=int, default=10, help="games per cell (per rotation)")
        sp.add_argument("--families", nargs="*", help="eval spec families to play")
        sp.add_argument("--spec", action="append", default=[],
                        help="explicit spec JSON (repeatable; replaces eval_specs)")
        sp.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sp.add_argument("--actors", type=int, default=2)
        sp.add_argument("--k", type=int, default=8, help="games multiplexed per actor")
        sp.add_argument("--opening-plies", type=int, default=0)
        sp.add_argument("--turn-cap", type=int, default=None, help="eval turn cap")
        sp.add_argument("--temperature", type=float, default=1.0)
        sp.add_argument("--sample", action="store_true",
                        help="NN entrants sample at --temperature (default: greedy)")
        sp.add_argument("--max-rotations", type=int, default=120)
        sp.add_argument("--max-resident", type=int, default=8,
                        help="models the server holds at once")
        sp.add_argument("--max-abandoned", type=int, default=0)
        sp.add_argument("--seed", type=int, default=0, help="design / bootstrap seed")

    m = sub.add_parser("match", help="one table composition, every rotation")
    m.add_argument("entrants", nargs="+")
    common(m)
    lad = sub.add_parser("ladder", help="ladder + chords + anchors over a run's archive")
    lad.add_argument("run")
    lad.add_argument("--anchors", nargs="*", default=["bot:random"])
    lad.add_argument("--table-sizes", nargs="*", type=int, default=[2])
    lad.add_argument("--spine-k", type=int, default=2, help="ladder neighbours")
    lad.add_argument("--chords", type=int, default=1)
    common(lad)
    ab = sub.add_parser("abr", help="approximate best response vs a frozen checkpoint")
    ab.add_argument("target", help="checkpoint id; with --series the run (or any of its ids)")
    ab.add_argument("--cycles", type=int, required=True, help="exploiter training budget")
    ab.add_argument("--warm", action="store_true",
                    help="fork the target's model (--init model --clock reset) instead of a "
                         "fresh init")
    ab.add_argument("--series", metavar="STEP_LIST",
                    help="repeat over archive steps of the target's run: '1000,2000' | 'all'")
    ab.add_argument("--run-id", help="exploiter run id (default abr_<run>_<step>[_warm])")
    ab.add_argument("--set", action="append", default=[], metavar="PATH=VALUE",
                    help="exploiter config override (repeatable; after the ABR overrides)")
    common(ab)
    ab.add_argument("--greedy", dest="sample", action="store_false",
                    help="NN entrants play argmax in the ABR tournament (default: sample)")
    ab.set_defaults(sample=True, games=100)
    r = sub.add_parser("ratings", help="refit ratings from a study's ledger (or a pool)")
    r.add_argument("study", nargs="?")
    r.add_argument("--pool", metavar="FILE|GLOB",
                   help="pool study ledgers: a JSON pool file or a glob on study dir names")
    r.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                   help="with --pool: leave out matching study dirs (repeatable)")
    r.add_argument("--audit", action="store_true",
                   help="with --pool: run the transitive-null simulations (slow on big pools)")
    r.add_argument("--run", help="read <runs_root>/<run>/eval/<study>")
    r.add_argument("--split-by", nargs="*", default=["num_players", "spec_family"])
    common(r, play=False)
    return p


# ---- helpers ------------------------------------------------------------------
def _game_of_run(run_id: str, root: Path) -> str | None:
    for name in ("state.json", "config.json"):
        try:
            d = read_json(root / run_id / name)
        except (FileNotFoundError, ValueError):
            continue
        if isinstance(d, dict) and isinstance(d.get("game"), str):
            return d["game"]
    return None


def _infer_game(args: argparse.Namespace, ids: Sequence[str], root: Path) -> str:
    if args.game:
        return args.game
    for i in ids:
        r = resolve(i, root)
        if r.kind == "run":
            g = r.meta.get("game") or _game_of_run(r.run_id, root)
            if g:
                return str(g)
    raise ConfigError("cannot tell the game: pass --game 'module:attr'")


def _first_run(ids: Sequence[str], root: Path) -> str | None:
    for i in ids:
        r = resolve(i, root)
        if r.kind == "run":
            return r.run_id
    return None


def _eval_root(args: argparse.Namespace, run_id: str | None, root: Path) -> Path:
    if args.eval_root:
        return Path(args.eval_root)
    return root / run_id / "eval" if run_id else root / "_eval"


def _specs(args: argparse.Namespace, gm: Any) -> dict[str, list[dict]]:
    if args.spec:
        try:
            return {"cli": [json.loads(s) for s in args.spec]}
        except ValueError as exc:
            raise ConfigError(f"--spec is not JSON: {exc}") from exc
    return {k: [dict(s) for s in v] for k, v in gm.eval_specs(gm.config_cls()).items()}


def _tcfg(args: argparse.Namespace) -> T.TournamentConfig:
    from bgrl.core.config import PlayConfig
    play = PlayConfig(temperature=args.temperature, greedy=not args.sample, bootstrap="none")
    return T.TournamentConfig(device=args.device, actors=args.actors, k=args.k, play=play,
                              opening_plies=args.opening_plies, turn_cap=args.turn_cap,
                              truncated_as=args.truncated_as,
                              max_resident_models=args.max_resident,
                              max_abandoned=args.max_abandoned)


def _default_study(prefix: str, plan_args: dict) -> str:
    h = zlib.crc32(json.dumps(plan_args, sort_keys=True).encode()) & 0xFFFFFFFF
    return f"{prefix}_{h:08x}"


def _bounds(gm: Any) -> tuple[float, float] | None:
    """(0, 1) when the primary stream is a 'prob' stream (win shares): the
    summary's intervals then stay inside these bounds; None otherwise."""
    try:
        kind = gm.stream(gm.primary_stream).kind
    except (AttributeError, ConfigError):
        return None
    return (0.0, 1.0) if kind == "prob" else None


def _finish(args: argparse.Namespace, gm: Any, ledger_path: Path | str,
            result: T.StudyResult | None, *, rows: list[dict] | None = None,
            header: str = "", n_sim: int = 200) -> int:
    if rows is None:
        rows = L.read(ledger_path)
    summary = T.summarize(rows, gm.primary_stream, bounds=_bounds(gm))
    # coop: every seat shares one result, so rankings carry no information;
    # the summary's mean primary return per entrant is the measure
    rated = rows and getattr(gm, "outcome", "ffa") != "coop"
    ratings = T.rate(rows, primary_stream=gm.primary_stream, truncated_as=args.truncated_as,
                     anchor=args.anchor, n_boot=args.n_boot,
                     split_by=getattr(args, "split_by", ("num_players", "spec_family")),
                     seed=getattr(args, "seed", 0), n_sim=n_sim) if rated else {}
    code = result.exit_code if result is not None else 0
    if args.json:
        out = {"ledger": str(ledger_path), "result": result.to_dict() if result else None,
               "summary": summary, "ratings": T.jsonable_ratings(ratings)}
        if header:
            out["provenance"] = header
        sys.stdout.write(json.dumps(out, sort_keys=True) + "\n")
    else:
        if result is not None:
            sys.stdout.write(f"study {result.study}: {result.played} played, "
                             f"{result.skipped} already ledgered, {result.abandoned} "
                             f"abandoned, {result.windows} window(s)\n")
        sys.stdout.write(f"ledger {ledger_path}\n")
        if header:
            sys.stdout.write(header + "\n")
        sys.stdout.write(T.format_report(summary, ratings) + "\n")
    return code


# ---- commands -----------------------------------------------------------------
def cmd_match(args: argparse.Namespace) -> int:
    root = runs_root(args.runs_root)
    ids = T.canonical_entrants(args.entrants, root)
    if not ids:
        raise ConfigError("match needs at least one entrant")
    game = _infer_game(args, ids, root)
    gm = load_game(game)
    if len(ids) < 2 and gm.max_seats > 1:
        raise ConfigError("match needs at least two seats (repeat an entrant to fill more "
                          "seats, e.g. a coop team: A A A)")
    specs = _specs(args, gm)
    comp = {e: ids.count(e) for e in dict.fromkeys(ids)}
    plan_args = {"game": game, "composition": comp, "specs": specs, "games": args.games,
                 "families": args.families, "max_rotations": args.max_rotations}
    study = args.study or _default_study("match", plan_args)
    plan = design.plan(list(comp), [], specs, args.games, table_sizes=(), study=study,
                       families=args.families, compositions=[comp],
                       max_rotations=args.max_rotations, seed=args.seed)
    if not plan.cells:
        raise ConfigError(f"no eval spec seats {len(ids)} players; pass --spec",
                          context={"families": list(specs)})
    eroot = _eval_root(args, _first_run(ids, root), root)
    res = T.run_study(study, plan, _tcfg(args), game=game, eval_root=eroot, runs_root=root)
    return _finish(args, gm, res.ledger_path, res)


def cmd_ladder(args: argparse.Namespace) -> int:
    root = runs_root(args.runs_root)
    ids = [c.canonical_id for c in list_checkpoints(args.run, root)]
    if not ids:
        raise ConfigError(f"run {args.run!r} has no checkpoints")
    anchors = T.canonical_entrants(args.anchors, root)
    game = _infer_game(args, ids, root)
    gm = load_game(game)
    specs = _specs(args, gm)
    plan_args = {"game": game, "entrants": ids, "anchors": anchors, "specs": specs,
                 "games": args.games, "sizes": args.table_sizes, "k": args.spine_k,
                 "chords": args.chords, "seed": args.seed}
    study = args.study or _default_study("ladder", plan_args)
    plan = design.plan(ids, anchors, specs, args.games, table_sizes=args.table_sizes,
                       study=study, families=args.families,
                       max_rotations=args.max_rotations, k=args.spine_k,
                       chords=args.chords, seed=args.seed)
    eroot = _eval_root(args, args.run, root)
    res = T.run_study(study, plan, _tcfg(args), game=game, eval_root=eroot, runs_root=root)
    return _finish(args, gm, res.ledger_path, res)


def cmd_abr(args: argparse.Namespace) -> int:
    from bgrl.eval import abr
    root = runs_root(args.runs_root)
    specs = None
    if args.spec:
        specs = _specs(args, None)
    cfg = abr.AbrConfig(cycles=args.cycles, warm=args.warm, games=args.games,
                        sets=tuple(args.set), run_id=args.run_id, specs=specs,
                        families=tuple(args.families) if args.families else None,
                        max_rotations=args.max_rotations, n_boot=args.n_boot, seed=args.seed)
    echo = sys.stderr if args.json else sys.stdout      # stage output; stdout stays JSON
    if args.series is not None:
        ev = abr.run_series(args.target, args.series, cfg, _tcfg(args), runs_root=root,
                            out=echo)
    else:
        ev = abr.run_abr(args.target, cfg, _tcfg(args), runs_root=root, out=echo)
    if args.json:
        sys.stdout.write(json.dumps(ev, sort_keys=True, default=str) + "\n")
    else:
        sys.stdout.write(abr.format_report(ev) + "\n")
    return 0


def cmd_ratings(args: argparse.Namespace) -> int:
    root = runs_root(args.runs_root)
    eroot = _eval_root(args, args.run, root)
    if args.pool:
        if args.study:
            raise ConfigError("pass either a STUDY or --pool, not both")
        return _ratings_pool(args, eroot)
    if not args.study:
        raise ConfigError("ratings needs a STUDY (or --pool)")
    path = eroot / args.study / L.LEDGER_NAME
    if not path.exists():
        raise ConfigError(f"no ledger at {path}")
    rows = L.read(path)
    game = args.game or (rows[0]["game"] if rows else None)
    if not game:
        raise ConfigError("empty ledger and no --game")
    return _finish(args, load_game(game), path, None)


def _ratings_pool(args: argparse.Namespace, eroot: Path) -> int:
    pf = Path(args.pool)
    if pf.is_file():
        spec = L.PoolSpec.load(pf)
        spec = dataclasses.replace(spec, exclude=spec.exclude + tuple(args.exclude))
    else:
        spec = L.PoolSpec(name=args.pool, roots=(str(eroot),), include=(args.pool,),
                          exclude=tuple(args.exclude))
    rows, prov = L.read_pool(spec)
    if not rows:
        raise ConfigError(f"pool {spec.name!r} selects no ledger rows",
                          context={"roots": list(spec.roots), "include": list(spec.include)})
    game = args.game or rows[0]["game"]
    header = L.format_provenance(prov)
    where = ", ".join(spec.roots) + f" [{' '.join(spec.include)}]"
    return _finish(args, load_game(game), where, None, rows=rows, header=header,
                   n_sim=200 if args.audit else 0)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s eval %(levelname)s %(name)s: %(message)s")
    cmd = {"match": cmd_match, "ladder": cmd_ladder, "abr": cmd_abr,
           "ratings": cmd_ratings}[args.cmd]
    try:
        return cmd(args)
    except (ConfigError, SchemaError) as exc:
        sys.stderr.write(f"bgrl-eval: config error: {exc}\n")
        return 2
    except (InfraError, BgrlError) as exc:
        sys.stderr.write(f"bgrl-eval: infra error: {exc}\n")
        return 3


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

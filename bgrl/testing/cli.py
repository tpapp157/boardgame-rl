"""bgrl-test: run the conformance kit on one game.

    bgrl-test --game mod:GAME [--only T1,T4] [--games N] [--seed S]
              [--max-seconds X] [--planning-bots auto|skip] [--json out.json]
    bgrl-test --run-config runs/my_run.json [...]

--run-config takes a run file (bgrl-run --run-file) or a run's config.json
and draws the specs with the generator params of its selfplay.specs
(scheduled params at their start and end values), so the kit tests what the
run plays. --game may be left out when the run file names the game.

Prints one line per check (PASS/FAIL, name, title, stats) and the failure
details under each failed check; exit status 1 on any failure, 2 on a
usage / load error. Runs CPU-only: CUDA is hidden before anything can
import torch.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from collections.abc import Sequence
from typing import Any


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bgrl-test", description=__doc__.split("\n\n")[0])
    p.add_argument("--game", default=None, help="the GameModule as 'module:attr' (required "
                                                "unless the run file names it)")
    p.add_argument("--run-config", default=None, metavar="FILE",
                   help="run file or a run's config.json: test its generator params "
                        "(selfplay.specs) instead of empty ones")
    p.add_argument("--only", default=None,
                   help="comma-separated check names (e.g. T1,T4); default all")
    p.add_argument("--games", type=int, default=None,
                   help="games per spec generator / eval spec (default 200)")
    p.add_argument("--seed", type=int, default=None, help="kit seed (default 0)")
    p.add_argument("--max-seconds", type=float, default=None,
                   help="soft time budget per check (default 300)")
    p.add_argument("--require-all-phases", action="store_true",
                   help="T1 fails when a declared phase is never reached (default: warn)")
    p.add_argument("--planning-bots", choices=("auto", "skip"), default=None,
                   help="'skip': leave greedy1 / minimax out of T1 and T9 (slow with hundreds "
                        "of legal moves); default auto")
    p.add_argument("--json", default=None, help="also write the results to this file")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"       # never "" (Windows deletes it)
    args = _parser().parse_args(argv)
    from bgrl.core.errors import ConfigError
    from bgrl.core.game import load_game
    from bgrl.core.mixture import validate_mixture
    from bgrl.testing import interactive  # noqa: F401 -- T14-T22 (check_names loads them too)
    from bgrl.testing.conformance import TITLES, KitConfig, check_names, run_conformance

    params: dict[str, list[dict]] = {}
    try:
        src = None
        if args.run_config is not None:
            from bgrl.runtime import runfile        # lazy: testing is below runtime
            src = runfile.load_run_source(args.run_config)
            args.game = args.game or (src.game if isinstance(src, runfile.RunFile) else None)
        if not args.game:
            raise ConfigError("--game not given (only a run file can name the game)")
        gm = load_game(args.game)
        if src is not None:
            cfg = runfile.resolved_config(gm, src)
            validate_mixture(gm, cfg.selfplay.specs)
            params = runfile.generator_params(cfg.selfplay.specs)
    except (ConfigError, TypeError) as exc:
        print(f"bgrl-test: {exc}", file=sys.stderr)
        return 2
    only = None
    if args.only:
        only = [s.strip() for s in args.only.split(",") if s.strip()]
        unknown = [s for s in only if s not in check_names()]
        if unknown:
            print(f"bgrl-test: unknown checks {unknown}; known: {check_names()}",
                  file=sys.stderr)
            return 2
    kw: dict[str, Any] = {"generator_params": params}
    if args.planning_bots is not None:
        kw["planning_bots"] = args.planning_bots
    if args.games is not None:
        kw["games"] = args.games
    if args.seed is not None:
        kw["seed"] = args.seed
    if args.max_seconds is not None:
        kw["max_seconds"] = args.max_seconds
    if args.require_all_phases:
        kw["require_all_phases"] = True
    kit = KitConfig(**kw)
    print(f"bgrl-test {args.game} ({gm.name}): games={kit.games} seed={kit.seed}", flush=True)
    for name, ps in params.items():
        print(f"  generator {name!r} params: {'; '.join(json.dumps(p) for p in ps)}", flush=True)
    if src is not None and cfg.game:
        print(f"  note: the kit uses the game's default config, not the run's game.* values "
              f"{json.dumps(cfg.game)}", flush=True)
    results = run_conformance(gm, kit, only)
    for r in results:
        print(r.line(TITLES.get(r.name, "")), flush=True)
        if r.details and not r.passed:
            for ln in r.details.splitlines():
                print(f"    {ln}")
        elif r.details:
            print(f"    note: {r.details}")
    n_fail = sum(not r.passed for r in results)
    print(f"{len(results) - n_fail}/{len(results)} checks passed")
    if args.json:
        payload = {"game": args.game, "kit": dataclasses.asdict(kit),
                   "passed": n_fail == 0,
                   "results": [dataclasses.asdict(r) for r in results]}
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1, default=str)
    return 1 if n_fail else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

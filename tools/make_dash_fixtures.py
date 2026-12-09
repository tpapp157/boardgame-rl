"""Write the synthetic dashboard test fixture under tests/fixtures/dash/.

  --asym      tests/fixtures/dash/asym_runs/: a SYNTHETIC runs_root (no real
              data) of the fixture game tests/fixtures/dash/
              asym_game.py (roles side_a / side_b, fixed seat -> role): runs
              asym_a and asym_b with per_role round blocks and mini ledgers
              (asym_a's slots log the role, asym_b's do not), plus one
              fixed-role tournament study _eval/sides_rr. Deterministic.

The other fixtures under tests/fixtures/dash/ (metrics/, ledgers/, runs/) are
recorded data; this tool does not write them.

Usage (from the bgrl project root):
  python -I tools/make_dash_fixtures.py --asym
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "dash"

def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                    newline="\n")


# ---- --asym: a synthetic asymmetric game ---------------------------------------------------
ASYM_GAME = "sidegame.game:GAME"          # tests/fixtures/dash/asym_game.py pins it
ASYM_ROLES = ("side_a", "side_b")         # fixed: seat 0 = side_a, seat 1 = side_b
ASYM_CYCLES = 8
ASYM_STEPS = 2000                         # steps per cycle
ASYM_TS0 = 1795300000.0                   # before the tests' NOW (1795400000)
ASYM_BOTS = ("bot:random", "bot:greedy")
# run -> (seed, skill at cycle 0 vs bot:random, gain per cycle, side_a edge in logits)
ASYM_RUNS = {"asym_a": (11, -0.5, 0.35, 0.5), "asym_b": (12, -0.8, 0.20, 0.3)}
ASYM_BOT_SKILL = {"bot:random": 0.0, "bot:greedy": 2.0}
ASYM_CELL_GAMES = 12                      # per mini-eval cell: 6 deals x 2 seatings
ASYM_STUDY = "sides_rr"                   # the fixed-role tournament (_eval/sides_rr)


def _sig(x: float) -> float:
    import math
    return 1.0 / (1.0 + math.exp(-x))


def _ci(m: float, n: int) -> list[float]:
    import math
    h = 1.96 * math.sqrt(max(m * (1 - m), 1e-9) / max(n, 1))
    return [m - h, m + h]


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
                            for r in rows), encoding="utf-8", newline="\n")


def _game_row(rng, study: str, cell: int, gic: int, rot: int, seats: list[str], p0: float,
              *, log_roles: bool, idx: int) -> dict:
    """One 2-seat ledger row: seat 0 (side_a) wins with probability p0."""
    w0 = float(rng.random() < p0)
    turns = int(rng.integers(20, 41))
    return {"cell": cell, "composition": dict(sorted({e: seats.count(e) for e in seats}.items())),
            "decisions": 2 * turns, "finished": True, "game": ASYM_GAME, "game_idx": idx,
            "game_in_cell": gic, "num_players": 2, "returns": {"win": [w0, 1.0 - w0]},
            "rotation": rot, "seed": int(rng.integers(0, 2**31)),
            "slots": [{"entrant": e, "seat": s,
                       **({"role": ASYM_ROLES[s]} if log_roles else {})}
                      for s, e in enumerate(seats)],
            "spec": {"num_players": 2}, "spec_family": "std", "study": study,
            "turns": turns, "v": 1}


def _skill(run: str, c: int) -> float:
    _seed, s0, gain, _edge = ASYM_RUNS[run]
    return s0 + gain * c


def _asym_run(dest: Path, run: str) -> None:
    import numpy as np
    seed, _s0, _gain, edge = ASYM_RUNS[run]
    rng = np.random.default_rng(seed)
    out = dest / run
    t_created = "2026-11-30T10:00:00+00:00"
    config = {"config_version": 1, "game": {},
              "selfplay": {"actors": 2, "k": 32,
                           "seating": [{"name": "mirror", "weight": 0.8, "learner_slots": "all",
                                        "others": []},
                                       {"name": "vs_bots", "weight": 0.2, "learner_slots": 1,
                                        "others": [{"agent": "bot:greedy"}]}],
                           "specs": [{"family": "std", "gen": "default",
                                      "params": {"num_players": 2}, "weight": 1.0}]},
              "eval": {"enabled": True, "anchors": list(ASYM_BOTS), "families": ["std"],
                       "games_per_cell": ASYM_CELL_GAMES, "include_prev": True, "n_boot": 100},
              "learner": {"lr": 0.0005, "c_ent": 0.01, "kl_stop": {"kl_target": 0.02}},
              "train": {"device": "cpu", "steps": ASYM_STEPS}}
    _write_json(out / "config.json", config)
    last = ASYM_CYCLES * ASYM_STEPS
    _write_json(out / "state.json", {"config_segment": 0, "created": t_created,
                                     "cycle": ASYM_CYCLES, "framework_version": "0.3.0",
                                     "game": ASYM_GAME, "parent": None, "round": ASYM_CYCLES,
                                     "run_id": run, "schema_hash": "0" * 64,
                                     "updated": "2026-11-30T14:00:00+00:00"})
    _write_json(out / "latest.json", {"path": f"archive/{last:08d}", "step": last,
                                      "weights_hash": "0" * 64})
    _write_json(out / "clocks.json", {"cycle": ASYM_CYCLES - 1, "epoch": ASYM_CYCLES,
                                      "step": last})
    _write_json(out / "segments.json", [{"config_segment": 0, "data_hash": "0" * 64,
                                         "reason": "initial", "started_round": 0}])
    for c in range(ASYM_CYCLES + 1):
        step = c * ASYM_STEPS
        _write_json(out / "archive" / f"{step:08d}" / "meta.json",
                    {"clocks": {"cycle": max(0, c - 1) if c else 0, "epoch": c, "step": step},
                     "config_segment": 0, "created": t_created, "framework_version": "0.3.0",
                     "game": ASYM_GAME, "parent": None, "run_id": run, "step": step,
                     "streams": ["win"], "weights_hash": f"{c:064x}"})
    ev: list[dict] = [{"kind": "event", "name": "fresh", "game": ASYM_GAME, "run": run,
                       "stage": "run", "step": None, "sets": [], "ts": ASYM_TS0}]
    idx = 0
    for c in range(ASYM_CYCLES):
        ts = ASYM_TS0 + 600.0 * (c + 1)
        # self-play round: the learner's result per GAME role (mirror games give
        # it both seats; side_a has the edge)
        a = _sig(edge * (1.0 - 0.06 * c) + rng.normal(0, 0.05))
        ga, gb = int(rng.integers(380, 420)), int(rng.integers(380, 420))
        vb = _sig(_skill(run, c) - ASYM_BOT_SKILL["bot:greedy"])
        ev.append({"kind": "round", "stage": "selfplay", "round": c, "step": c * ASYM_STEPS,
                   "clocks": {"cycle": c, "epoch": c, "step": c * ASYM_STEPS},
                   "config_segment": 0, "games": 400, "resolved_frac": 1.0, "abandoned": 0,
                   "minutes": 4.0 + float(rng.normal(0, 0.2)), "mixture": {"std": 1.0},
                   "action_mix": {"move/advance": 0.55 - 0.02 * c, "move/hold": 0.3,
                                  "setup/place": 0.15 + 0.02 * c},
                   "entropy_norm": {"move": 0.9 - 0.04 * c, "setup": 0.8 - 0.03 * c},
                   "per_family": {"std": {"games": 400, "rows": 24000,
                                          "median_len": 60.0 - c, "resolved": 1.0}},
                   "per_role": {"side_a": {"games": ga, "result_mean": a,
                                           "result_ci": _ci(a, ga)},
                                "side_b": {"games": gb, "result_mean": 1.0 - a,
                                           "result_ci": _ci(1.0 - a, gb)}},
                   "per_entry": {"mirror": {"games": 320, "result_mean": 0.5,
                                            "result_ci": [0.5, 0.5]},
                                 "vs_bots": {"games": 80, "result_mean": vb,
                                             "result_ci": _ci(vb, 80)}},
                   "per_other_agent": {"bot:greedy": {"games": 80, "result_mean": vb,
                                                      "result_ci": _ci(vb, 80)}},
                   "ts": ts - 300.0})
        ev.append({"kind": "epoch", "stage": "train", "cycle": c, "round": c,
                   "step": (c + 1) * ASYM_STEPS, "steps": ASYM_STEPS,
                   "clocks": {"cycle": c, "epoch": c + 1, "step": (c + 1) * ASYM_STEPS},
                   "config_segment": 0,
                   "parts_median": {"loss": 1.2 - 0.08 * c, "L_pol": 0.6 - 0.04 * c,
                                    "L_v:win": 0.24 - 0.01 * c},
                   "grad_norm": {"median": 0.9, "p99": 3.0 + float(rng.normal(0, 0.3)),
                                 "sd": 0.5},
                   "ratio": {"mean": 1.0, "n": 24000, "p05": 0.6, "p95": 1.4},
                   "kl_stop": {"kl_target": 0.02, "fired": False, "mode": "probe"},
                   "metrics": {"entropy": 1.1 - 0.05 * c, "probe_kl_end": 0.01 + 0.002 * c,
                               "sign_agreement": 0.7, "effective_lag": 1.0,
                               "trained_rows": {"by_role": {"learner": 24000}}},
                   "derived": {"rows_by_role": {"learner": 24000},
                               "rows_by_family": {"std": 24000},
                               "window_coverage": {"p10": 1.0, "median": 1.0, "overall": 1.0},
                               "value_presentations_per_seat_game": 12.0},
                   "held_out": {"win": {"brier": 0.24 - 0.01 * c, "bss": 0.02 + 0.03 * c}},
                   "ts": ts - 60.0})
        # mini-eval: the newest checkpoint vs each bot and the previous one, both
        # seatings (so both roles); asym_a's ledger slots log the role, asym_b's
        # do not (the dashboard then maps seats with role_of)
        latest, prev = f"{run}/{(c + 1) * ASYM_STEPS}", f"{run}/{c * ASYM_STEPS}"
        study = f"mini_c{c:04d}"
        rows = []
        opps = list(ASYM_BOTS) + [prev]
        for cell, opp in enumerate(opps):
            d = _skill(run, c) - (ASYM_BOT_SKILL[opp] if opp in ASYM_BOT_SKILL
                                  else _skill(run, c - 1))
            for gic in range(ASYM_CELL_GAMES // 2):
                for rot in (0, 1):
                    seats = [latest, opp] if rot == 0 else [opp, latest]
                    p0 = _sig(edge + (d if rot == 0 else -d))
                    rows.append(_game_row(rng, study, cell, gic, rot, seats, p0,
                                          log_roles=run == "asym_a", idx=idx))
                    idx += 1
        _jsonl(out / "eval" / study / "results.jsonl", rows)
        ratings = {latest: {"elo": 120.0 * _skill(run, c), "lo": 120.0 * _skill(run, c) - 90,
                            "hi": 120.0 * _skill(run, c) + 90, "games": len(rows)},
                   "bot:random": {"elo": 0.0, "lo": 0.0, "hi": 0.0, "games": 16},
                   "bot:greedy": {"elo": 144.0, "lo": 60.0, "hi": 230.0, "games": 16}}
        for k in range(c + 1):
            e = f"{run}/{k * ASYM_STEPS}"
            ratings.setdefault(e, {"elo": 120.0 * _skill(run, k - 1), "games": 16,
                                   "lo": 120.0 * _skill(run, k - 1) - 90,
                                   "hi": 120.0 * _skill(run, k - 1) + 90})
        ev.append({"kind": "event", "name": "eval", "stage": "mini_eval", "study": "mini",
                   "cycle": c, "step": None, "latest": latest, "prev": prev,
                   "anchor": "bot:random", "games": len(rows), "played": len(rows),
                   "abandoned": 0, "ratings": ratings,
                   "vs_prev": {"score": 0.55, "lo": 0.4, "hi": 0.7, "n": 8,
                               "score_lo": 0.4, "score_hi": 0.7},
                   "ts": ts})
    _jsonl(out / "logs" / "metrics.jsonl", ev)


def make_asym() -> int:
    """tests/fixtures/dash/asym_runs/: a runs_root of a synthetic asymmetric
    game (no real data): 2 runs (asym_a, asym_b) of ASYM_CYCLES cycles with
    per_role blocks in the round events, mini ledgers per cycle (2 seats,
    seat 0 = side_a, seat 1 = side_b; asym_a's slots log the role) and one
    fixed-role tournament study under _eval/ (slots log the role)."""
    import numpy as np
    dest = OUT / "asym_runs"
    if dest.exists():
        def _writable(fn, p, _exc):
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
            fn(p)
        shutil.rmtree(dest, onexc=_writable)
    for run in ASYM_RUNS:
        _asym_run(dest, run)
    # the tournament: every ordered pair, seat 0 (side_a) first, so each
    # entrant plays both roles; the seat check reads 'faction balance'
    rng = np.random.default_rng(53)
    last = ASYM_CYCLES * ASYM_STEPS
    half = (ASYM_CYCLES // 2) * ASYM_STEPS
    ents = {f"asym_a/{last}": _skill("asym_a", ASYM_CYCLES - 1),
            f"asym_a/{half}": _skill("asym_a", ASYM_CYCLES // 2 - 1),
            f"asym_b/{last}": _skill("asym_b", ASYM_CYCLES - 1),
            **ASYM_BOT_SKILL}
    rows, idx, cell = [], 0, 0
    names = sorted(ents)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for gic in range(3):
                for rot, seats in ((0, [a, b]), (1, [b, a])):
                    p0 = _sig(0.4 + ents[seats[0]] - ents[seats[1]])
                    rows.append(_game_row(rng, ASYM_STUDY, cell, gic, rot, seats, p0,
                                          log_roles=True, idx=idx))
                    idx += 1
            cell += 1
    _jsonl(dest / "_eval" / ASYM_STUDY / "results.jsonl", rows)
    total = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    print(f"{dest.relative_to(ROOT)}: {len(ASYM_RUNS)} runs, {len(rows)} tournament rows, "
          f"{total // 1024} KB")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--asym", action="store_true",
                    help="write the synthetic asymmetric runs_root (asym_runs/; no real data)")
    a = ap.parse_args(argv)
    if not a.asym:
        ap.error("nothing to do: pass --asym")
    return 1 if make_asym() else 0


if __name__ == "__main__":
    sys.exit(main())

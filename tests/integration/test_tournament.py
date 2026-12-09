"""The tournament engine on the Supervisor / actor / server stack
(spawned processes, CPU only; slow)."""

import ast
import json
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path

import pytest

from bgrl.core.game import load_game
from bgrl.eval import design, ledger as L, ratings as R, tournament as T
from bgrl.eval.cli import main as cli_main

pytestmark = pytest.mark.slow

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
TTT = "fixtures.tttbots:TTT_DET"
CFG = T.TournamentConfig(device="cpu", actors=2, k=4, poll_s=0.05)


def _cells_by_game(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["cell"], r["game_in_cell"])].append(r)
    return by


def test_goofspiel_bots(tmp_path):
    comp = {"bot:random": 2, "bot:match": 2}
    specs = {"six": [{"num_players": 4, "n_cards": 6}], "four": [{"num_players": 4, "n_cards": 4}]}
    plan = design.plan(list(comp), [], specs, 3, table_sizes=(), study="bots",
                       compositions=[comp], max_rotations=4)
    assert len(plan.cells) == 2 and all(len(c["rotations"]) == 4 for c in plan.cells)
    tasks = T.expand(plan, CFG)
    # O7: seating comes from the plan's rotations only, never a seating mixture
    for t in tasks:
        assert t.token["seating"]["entry"] == T.SEATING_ENTRY
        assert list(t.seats) == plan.cells[t.cell]["rotations"][t.rotation]
        assert t.token["seating"]["learner_seats"] == [] and t.token["action_salt"] == t.rotation
    tree = ast.parse(Path(T.__file__).read_text(encoding="utf-8"))
    imported = {(n.module or "") + ":" + a.name for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom) for a in n.names}
    imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any("mixture" in i or "OpponentSampler" in i for i in imported), imported

    res = T.run_study("bots", plan, CFG, game=GOOF, eval_root=tmp_path)
    assert res.exit_code == 0 and res.played == 24 and res.abandoned == 0
    rows = L.read(res.ledger_path)
    assert len(rows) == 24 and sorted(r["game_idx"] for r in rows) == list(range(24))
    for r in rows:
        assert abs(sum(r["returns"]["win"]) - 1.0) < 1e-6          # primary sums to 1
        assert r["composition"] == comp and r["finished"]
    for (cell, g), group in _cells_by_game(rows).items():
        assert len(group) == 4                                       # 4 rotations
        assert len({tuple(r["seed_key"]) for r in group}) == 1      # CRN: one seed key
        assert group[0]["seed_key"][1:] == [cell, g]
        assert len({r["seed"] for r in group}) == 1                  # same engine seed
        assert len({tuple(s["entrant"] for s in r["slots"]) for r in group}) == 4
    # each entrant sits in each seat exactly `copies` times per 4 rotations
    seat_counts = defaultdict(int)
    for r in rows:
        for s in r["slots"]:
            seat_counts[(s["entrant"], s["seat"])] += 1
    assert set(seat_counts.values()) == {2 * 3 * 2}
    summary = T.summarize(rows)
    ratings = T.rate(rows, n_boot=50)
    print(T.format_report(summary, ratings))
    sp = ratings["num_players=4|spec_family=six"]
    assert set(sp["entrants"]) == {"bot:random", "bot:match"}
    # resume: the same plan again plays nothing
    again = T.run_study("bots", plan, CFG, game=GOOF, eval_root=tmp_path)
    assert again.played == 0 and again.skipped == 24
    assert not mp.active_children()


def test_duplicate_flag(tmp_path):
    plan = design.plan(["bot:first", "bot:last"], [], {"default": [{}]}, 3, table_sizes=(),
                       study="dup", compositions=[{"bot:first": 1, "bot:last": 1}])
    res = T.run_study("dup", plan, T.TournamentConfig(actors=1, k=2, opening_plies=0,
                                                      poll_s=0.05),
                      game=TTT, eval_root=tmp_path)
    rows = L.read(res.ledger_path)
    assert len(rows) == 6 and res.duplicates == 4
    for r in rows:
        first = min(x["game_idx"] for x in rows if x["rotation"] == r["rotation"])
        assert r["duplicate_of"] == (None if r["game_idx"] == first else first)
    fit = R.fit(rows, n_boot=10)
    assert fit["_counts"]["duplicate"] == 4 and fit["_counts"]["used"] == 2


def test_F14_multicopy_composition(tmp_path):
    comp = {"bot:match": 2, "bot:random": 1}
    plan = design.plan(list(comp), [], {"three": [{"num_players": 3, "n_cards": 4}]}, 4,
                       table_sizes=(), study="f14", compositions=[comp])
    assert len(plan.cells[0]["rotations"]) == 3
    res = T.run_study("f14", plan, CFG, game=GOOF, eval_root=tmp_path)
    rows = L.read(res.ledger_path)
    assert len(rows) == 12
    assert all(r["composition"] == comp for r in rows)
    fit = R.fit(rows, n_boot=20)
    sp = fit["num_players=3|spec_family=three"]
    assert set(sp["entrants"]) == {"bot:match", "bot:random"}     # copies are ONE entrant
    assert sp["entrants"]["bot:match"]["games"] == 12
    assert "num_players=3|spec_family=three|composition=2+1" in fit


def _make_run(root, steps, seed=0):
    import torch

    from bgrl.games import goofspiel as G
    from bgrl.nn import checkpoint as ck
    from bgrl.nn.learner import Learner
    from bgrl.nn.model import build_for_game
    from bgrl.nn.model_config import ModelConfig
    for i, step in enumerate(steps):
        torch.manual_seed(seed + i)
        lrn = Learner(lambda: build_for_game(G.GOOFSPIEL, ModelConfig(dim=16, blocks=1,
                                                                      heads=2)),
                      G.SCHEMA, G.GOOFSPIEL.encoder.actions, G.GOOFSPIEL.streams)
        ck.save(lrn, root / "r", step=step, meta_extra={"game": GOOF})


def test_checkpoints_windows_and_cli(tmp_path, capsys):
    _make_run(tmp_path, [1, 2])
    ids = T.canonical_entrants(["r/1", "r/latest", "bot:random"], tmp_path)
    assert ids == ["r/1", "r/2", "bot:random"]
    plan = design.plan(ids, [], {"s": [{"num_players": 2, "n_cards": 4}]}, 2,
                       table_sizes=(), study="win", compositions=[{"r/1": 1, "bot:random": 1},
                                                                  {"r/2": 1, "bot:random": 1}])
    cfg = T.TournamentConfig(actors=1, k=4, max_resident_models=1, poll_s=0.05)
    ents = T.resolve_entrants(plan.entrants, load_game(GOOF), tmp_path)
    wins = T.dispatch_windows(T.expand(plan, cfg), ents, 1)
    assert [m for m, _ in wins] == [("r/1",), ("r/2",)]
    res = T.run_study("win", plan, cfg, game=GOOF, eval_root=tmp_path / "ev",
                      runs_root=tmp_path)
    assert res.exit_code == 0 and res.windows == 2 and res.played == 8
    rows = L.read(res.ledger_path)
    hashes = {s["entrant"]: s["weights_hash"] for r in rows for s in r["slots"]}
    assert hashes["r/1"] and hashes["r/2"] and hashes["r/1"] != hashes["r/2"]
    assert hashes["bot:random"] is None

    # bgrl-eval match <run>/latest bot:random
    code = cli_main(["match", "r/latest", "bot:random", "--runs-root", str(tmp_path),
                     "--games", "2", "--actors", "1", "--json", "--n-boot", "10"])
    assert code == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    # goofspiel's eval_specs hold one 2p spec: 1 cell x 2 rotations x 2 games
    assert out["result"]["played"] == 4 and out["result"]["exit_code"] == 0
    assert Path(out["ledger"]).parent.parent == tmp_path / "r" / "eval"
    assert set(out["summary"]["by_agent"]) == {"default|2p|r/2", "default|2p|bot:random"}
    assert set(out["ratings"]["num_players=2|spec_family=default"]["entrants"]) == {
        "r/2", "bot:random"}
    assert not mp.active_children()

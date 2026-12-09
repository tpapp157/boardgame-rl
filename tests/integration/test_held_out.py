"""held_out re-evaluation on the real tournament stack (spawned
processes, CPU only; slow)."""

import multiprocessing as mp

import pytest

from bgrl.eval import design, ledger as L, stats as S, tournament as T

pytestmark = pytest.mark.slow

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
CFG = T.TournamentConfig(device="cpu", actors=2, k=4, poll_s=0.05)


def test_held_out_goofspiel_bots(tmp_path):
    comp = {"bot:random": 1, "bot:match": 1}
    plan = design.plan(list(comp), ["bot:random"], {"four": [{"num_players": 2, "n_cards": 4}]},
                       6, table_sizes=(), study="h2h", compositions=[comp])
    res = T.run_study("h2h", plan, CFG, game=GOOF, eval_root=tmp_path)
    assert res.exit_code == 0 and res.played == plan.n_games
    ho = S.held_out("h2h", "bot:match", CFG, game=GOOF, eval_root=tmp_path, n_boot=20)
    assert ho.study == "h2h.heldout" and ho.result.played == plan.n_games
    assert set(ho.original) == set(ho.held_out) and ho.original
    old = {r["seed"] for r in L.read(tmp_path / "h2h" / L.LEDGER_NAME)}
    new = {r["seed"] for r in L.read(ho.result.ledger_path)}
    assert not old & new                                   # fresh seeds
    rows = L.read(ho.result.ledger_path)
    pairs = S.head_to_head(rows, "bot:match", "bot:random", paired=True)
    assert pairs.shape == (6, 2)
    assert S.sprt(pairs, 0, 50, paired=True).n == 6
    assert not mp.active_children()

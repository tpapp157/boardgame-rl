"""F3 overfit one game: one Goofspiel
record, 300 Learner steps on all of its rows (CPU, the default LR 5e-4):
value BCE on its value rows falls below 0.05 and pi(chosen) rises on the
rows with A > 0. Exercises the real pipeline: targets -> rows -> collate ->
Learner.train_step with the reference trunk."""

from __future__ import annotations

import numpy as np
import torch

from bgrl.core.agents import NNAgent, SeatAssignment
from bgrl.core.config import PlayConfig, RunClocks
from bgrl.core.play import play_game, run_sync, uniform_forward_for
from bgrl.core.rng import GameSeeds
from bgrl.games.goofspiel import GOOFSPIEL
from bgrl.learn.rows import Row, collate_rows
from bgrl.learn.targets import TargetConfig, build_targets, combine_streams
from bgrl.nn.learner import Learner, LearnerOptions, to_torch
from bgrl.nn.model import ModelConfig, build_for_game
from bgrl.nn.wrap import flat_cell_index

ENC = GOOFSPIEL.encoder
STEPS = 300


def decisive_record():
    """The first seeded 2-seat game whose 'win' return is a clean 0/1 (a
    soft tie target has BCE >= its entropy, never < 0.05)."""
    seats = SeatAssignment.mirror(NNAgent(GOOFSPIEL, "m"), 2)
    for i in range(50):
        g = play_game(GOOFSPIEL, {"num_players": 2, "n_cards": 6}, "default",
                      GameSeeds.for_game("f3", 0, i), seats, PlayConfig(),
                      context=0, game_idx=i, bootstrap_model="m")
        (rec,) = run_sync([g], uniform_forward_for(GOOFSPIEL))
        w = np.asarray(rec["returns"]["win"])
        if set(w.tolist()) == {0.0, 1.0}:
            return rec
    raise AssertionError("no decisive game in 50 seeds")


def chosen_probs(pv, b):
    with torch.no_grad():
        out = pv(b)
        idx = flat_cell_index(b, out["head_offsets"], [h.name for h in ENC.actions.heads])
        return (out["flat_probs"].gather(1, idx[:, None])[:, 0].numpy(),
                out["value"]["win"].numpy())


def test_F3_overfit_one_game():
    rec = decisive_record()
    recs = {(0, 0): rec}
    tg = build_targets(rec, GOOFSPIEL.streams, TargetConfig())
    adv = combine_streams({s: t.adv for s, t in tg.items()}, {"win": 1.0})
    T = len(rec["steps"]["player"])
    rows = [Row(game=(0, 0), step=t, adv=float(adv[t]),
                v_hat={s: float(x.v_hat[t]) for s, x in tg.items()},
                policy_w=1.0, value_w=1.0) for t in range(T)]
    batch = collate_rows(rows, recs, ENC.schema, ENC.actions, GOOFSPIEL.streams)

    torch.manual_seed(0)
    L = Learner(lambda: build_for_game(GOOFSPIEL, ModelConfig(dim=32, blocks=1, heads=4)),
                ENC.schema, ENC.actions, GOOFSPIEL.streams, LearnerOptions(), clocks=RunClocks())
    assert L.lr == 5e-4
    b = to_torch(batch, L.device)
    p0, _ = chosen_probs(L.model, b)
    for _ in range(STEPS):
        L.train_step(batch)
    p1, v1 = chosen_probs(L.model, b)

    y = batch["v_hat:win"].astype(np.float64)
    v = np.clip(v1.astype(np.float64), 1e-7, 1 - 1e-7)
    bce = float(np.mean(-(y * np.log(v) + (1 - y) * np.log(1 - v))))
    assert bce < 0.05, bce
    pos = batch["adv"] > 0
    assert pos.any()
    assert (p1[pos] > p0[pos]).all(), (p0[pos], p1[pos])

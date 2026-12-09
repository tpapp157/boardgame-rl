# Getting started

[Docs index](README.md)

These steps use the bundled toy game Goofspiel and run on CPU. Install
first ([Installation](install.md)).

## 1. Run the fast tests

```bash
python tools/precommit.py      # lint (if ruff is installed) + layering + fast CPU tests
```

## 2. Play the game yourself

```bash
bgrl-play --game bgrl.games.goofspiel:GAME --vs bot:random
```

Type `help` in the loop for the commands (`legal`, `move <id>`, `undo`,
`quit`, ...).

## 3. Train a tiny model

This is the configuration of the end-to-end test
`tests/framework/test_F10_toy_pipeline.py`. Two cycles take about 30 s on
CPU.

```bash
export CUDA_VISIBLE_DEVICES=-1
bgrl-run --game bgrl.games.goofspiel:GAME --run goof_smoke --cycles 2 \
  --runs-root ./scratch_runs \
  --set train.device=cpu --set selfplay.server.device=cpu --set eval.enabled=false \
  --set model.dim=32 --set model.blocks=1 \
  --set selfplay.actors=2 --set selfplay.k=16 --set selfplay.target_rows=4096 \
  --set learner.batch_size=64 --set learner.steps_per_epoch=300 \
  --set learner.lr=0.001 --set learner.probe_rows=64 \
  --set 'selfplay.specs=[{"family":"default","gen":"default","params":{"num_players":2,"n_cards":4}}]'
```

Each cycle runs a self-play round, a training epoch and, when
`eval.enabled` is true, a mini-eval. The driver then prints a cycle report.
Everything goes into `./scratch_runs/goof_smoke/` (see
[Run directory layout](running.md#run-directory-layout)).

### Look at the run

The training dashboard reads the run directory (CPU only, read-only; it
needs the `dash` extra, see [Installing](install.md)):

```bash
bgrl-dash status --game bgrl.games.goofspiel --runs-root ./scratch_runs   # text summary
bgrl-dash serve  --game bgrl.games.goofspiel --runs-root ./scratch_runs   # in the browser
```

See [Training dashboard](dashboard.md) for the views, and
`bgrl-dash export` for a snapshot file.

## 4. Evaluate it

```bash
bgrl-eval match goof_smoke/latest bot:random --runs-root ./scratch_runs \
  --spec '{"num_players": 2, "n_cards": 4}' --games 100
```

This plays every seat rotation, writes a ledger under
`scratch_runs/goof_smoke/eval/<study>/` and prints Elo ratings with
confidence intervals. In the end-to-end test, the trained checkpoint beats
random in about 70-80% of games.

## Next steps

- Make the run bigger, or run it on GPU: [Running training](running.md)
- Learn how the pieces fit: [Concepts and architecture](concepts.md)
- Bring your own game: [Adding a game](adding_a_game.md)

# Concepts and architecture

[Docs index](README.md)

## Games and specs

A game is a Python package that exports one frozen `GameModule`, addressed
as `"package.module:attr"` (for example `bgrl.games.goofspiel:GAME`). It
declares:

- the rules engine (`new_state` and a `GameState`);
- an encoder (a `TensorSchema` of inputs and an `ActionSchema` of policy
  heads);
- its reward **streams** (for example `win` as a probability, plus `margin`
  as a real-valued score);
- optional bots and hooks.

A **spec** is a JSON dict that picks one variant of a game, such as the
player count or a rules option. Named **spec generators** produce specs,
and a run mixes them through `selfplay.specs`.

## The run cycle

`bgrl-run` drives a run as a sequence of cycles. Each stage runs as a
separate `python -u -m <module>` subprocess, and its output is tee'd to
`logs/<stage>_<cycle>.log`. The driver itself never imports torch.

```mermaid
flowchart LR
    subgraph cycle["one cycle (bgrl-run)"]
        SP["self-play stage<br/>bgrl.runtime.selfplay"] --> SH[("experience/<br/>shard_RRRRRR.bgrl.gz")]
        SH --> TR["train stage<br/>bgrl.runtime.train"]
        TR --> CK[("archive/STEP/<br/>latest.json")]
        CK --> ME["mini-eval<br/>bgrl.eval.mini"]
        ME --> LG[("eval/mini_cN/<br/>results.jsonl")]
        LG --> RP["cycle report<br/>+ alarms"]
    end
    CK -. "next cycle's policy" .-> SP
    PAUSE{{"runs/ID/PAUSE ?"}} -. "checked before each cycle" .-> SP
```

### Self-play

```
supervisor (stage parent: routing, error policy, metrics writer, shutdown)
 ├── inference server   one process; batches requests from all actors,
 │                      holds the learner model + pool/fixed checkpoints,
 │                      empties the CUDA cache every pass
 └── actors x P         K games each, multiplexed; bots run inline;
                        records -> one shard per round
```

- `selfplay.specs` (the spec mixture) chooses which game variants are
  played.
- `selfplay.seating` (the seating mixture) chooses who sits in each seat:
  - mirror self-play;
  - fixed bots;
  - pools of earlier checkpoints, selected `recent`, `spread` or `band`
    (by mini-eval Elo), optionally weighted with PFSP.
- The behaviour policy `mu` is logged exactly, and every game's moves are
  stored, so any game can be replayed from `(spec, seed, moves)`.
- An actor that hits an engine error writes a crash dump and abandons the
  game. Abandoned games are never written to a shard.

### Training

The train stage reads a window of shards from the current config segment
and does the following:

1. **Targets.** Computes targets once per epoch, per stream: V-trace
   (default), GAE or Monte-Carlo. Lambda can be set per stream, and counted
   per decision, per turn or in game time (`learner.time_unit`).
2. **Rows.** Samples rows with per-game caps and value rows per seat-game.
3. **Learner steps.** Runs `learner.steps_per_epoch` optimiser steps.
4. **Checkpoint.** Writes a checkpoint to `archive/<step>/` and moves
   `latest.json`.

The loss (`bgrl/nn/loss.py`) combines these terms:

- **Policy operator:** `neurd` (default), `ppo_mmd` or `pg`.
- **KL to reference policies:** reverse KL to one or more references. The
  default is an EMA "magnet" (`learner.refs`). Other kinds are
  `rnad_discrete`, `mix`, `frozen` and `teacher`.
- **Value losses, one per stream:**
  - BCE on a sigmoid head for `prob` streams;
  - MSE or HL-Gauss for `real` streams.

  `learner.stream_weights` sets how much each stream contributes to the
  advantage.
- **Optional terms:** aux heads, a seat head, an entropy floor and a
  proximal term.

A trust-region probe measures how far the current policy has drifted from
the logged `mu` (`learner.ratio_tol`). Rows sampled at a temperature other
than 1 are ratio-corrected.

### Mini-eval and report

The newest checkpoint plays three kinds of opponent:

- the previous checkpoint;
- the `eval.anchors` bots;
- the fixed agents of the seating mixture.

Ratings are refit over every mini-eval ledger of the run, so all of a run's
checkpoints share one Elo scale. The `band` checkpoint pools read these
ratings. The driver then prints a cycle table, any alarms, and a footer
with the files to read.

## Package map

```
bgrl/
  core/      torch-free. Game contract, schemas, policy/masks, play loop,
             agents and free bots, records and shards, GameLog, config
             machinery, mixtures, RNG, atomic IO, metrics, wire protocol
  learn/     numpy only. V-trace / GAE / MC targets, row sampling, batches
  nn/        torch. Model builders, reference trunk, heads, wrapper, loss,
             learner, epoch loop, reference policies, inference server,
             LocalInference, checkpoints, converters
  runtime/   run driver, stages (selfplay, train), supervisor, actors,
             RunConfig, config change / fork, seating, report, GPU monitor
  eval/      tournaments, ledger, designs, ratings, statistics, mini-eval,
             ABR, cross-seed
  analysis/  diagnostics over runs and shards
  render/    SVG / PNG rendering engine
  play/      interactive sessions, CLI, HTTP server + web client, external
             agents, replay CLI, fixtures
  testing/   conformance kit, layering check, algorithm bench
  dash/      the training dashboard (bgrl-dash): run health, strength,
             cycling, checkpoint picking and run comparison in a browser
  games/     bundled toy games: goofspiel, kuhn, leduc
```

### Layering

Imports follow `core <- learn <- nn <- runtime <- eval <- analysis`:

- `render` depends on `core` only.
- `play` depends on `core` and `render`, and imports `nn.local` lazily.
- `core`, `learn`, `render` and game modules import no torch at module
  scope, so actor processes stay light.
- `dash` sits above `analysis` and may import any layer. Nothing imports
  it: games describe themselves to it through `GameHooks.dash`, which is
  plain data. It also imports no torch at module scope; its checkpoint jobs
  import `nn` lazily.

`bgrl/testing/layering.py` checks these rules, and the tests run it.

## Design principles

- **No registries.** Games, model builders, server entry points and agents
  are named by `"module:attr"` strings. Seams are plain functions and
  protocols selected by config.
- **One config object.** Every setting is a typed, documented knob with a
  change class (`free` / `data` / `structural`) that decides what may
  change when a run is resumed ([Configuration](running.md#configuration)).
- **One run, one directory.** Checkpoints and shards describe themselves.
  All writes are atomic and retried, which keeps run data safe on synced
  folders.
- **Determinism at the engine level.** Every random draw comes from an
  explicitly seeded per-purpose stream. Global `np.random` and `random` are
  not used in library or game code.

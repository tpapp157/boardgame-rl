# Concepts

[Map](../README.md) · Previous: [Quickstart](quickstart.md) · Next: [1. Game engine](../guide/01_game_engine.md)

This page gives you the mental model and the vocabulary for the rest of the
documentation. Each part links to the chapter that explains it.

## The pieces

You write a **game module**; bgrl does the rest.

- **Game engine:** your rules as Python code. A state knows whose turn it
  is, which moves are legal, what a move does and who won.
  [1. Game engine](../guide/01_game_engine.md)
- **Encoder:** turns a state, as one player sees it, into arrays of numbers
  for the network, and maps each legal move to one output of the network.
  [2. Encoder](../guide/02_encoder.md)
- **Model:** the neural network. bgrl builds a suitable one from your
  encoder's description, so you normally write no network code.
  [3. Model](../guide/03_model.md)
- **Run:** one training experiment. It lives in one directory and is
  described by a run file. [5. First training run](../guide/05_first_run.md)

The game module also declares the game's **variants** (a **spec** is a small
JSON dict such as `{"num_players": 3}`), its **reward streams** (the results
it reports: `win` at least, maybe a score `margin`), and optional **bots** and
**hooks** (functions that add diagnostics, drawing or checks).

Game modules import only `bgrl.core`, which does not need torch. Your game
package stays light, and it can be tested and played without a GPU.

## The training cycle

`bgrl-run` repeats one **cycle**:

```mermaid
flowchart LR
    SP["Self-play<br/>the model plays itself"] --> SH[("game records<br/>(shards)")]
    SH --> TR["Training<br/>learn from those games"]
    TR --> CK[("checkpoint")]
    CK --> ME["Mini-eval<br/>quick strength check"]
    ME --> RP["Cycle report<br/>+ alarms"]
    CK -. "next cycle plays with it" .-> SP
```

- **Self-play** runs many games at once in worker processes. One inference
  server evaluates the network for all of them. Which variants are played and
  who sits in each seat (the model, earlier checkpoints, bots) is set by the
  run. [8. Self-play setup](../guide/08_selfplay.md)
- **Training** learns a policy (which move to play) and a value per reward
  stream (how the game is likely to end) from those games, then saves a
  **checkpoint**. [9. The learner](../guide/09_learner.md)
- **The mini-eval** plays the new checkpoint against the previous one and
  against fixed bots. It shows a trend, not a precise rating.
  [10. Evaluation](../guide/10_evaluation.md)
- **The cycle report** prints one line per cycle and any **alarms**.
  [6. Reading a run](../guide/06_reading_a_run.md)

## How the parts connect

```mermaid
flowchart TB
    GM["your game module<br/>engine + encoder + hooks"]
    GM --> SP["self-play"]
    GM --> EV["evaluation<br/>bgrl-eval"]
    GM --> PL["play and replays<br/>bgrl-play, bgrl-serve, bgrl-replay"]
    GM --> KIT["conformance kit<br/>bgrl-test"]
    SP --> SH[("shards")] --> TR["training"] --> CK[("checkpoints")]
    CK --> SP
    CK --> EV --> LG[("ledgers")]
    CK --> PL
    SH & CK & LG --> DB["dashboard<br/>bgrl-dash (read only)"]
```

Before training, the **conformance kit** checks that your game follows the
rules bgrl relies on ([4. Check and play](../guide/04_check_and_play.md)).
After training, you **evaluate** checkpoints in matches with seat rotation
([10. Evaluation](../guide/10_evaluation.md)), watch runs in the
**dashboard** ([11. Dashboard](../guide/11_dashboard.md)), and **play**
or replay games, with or without a board drawing
([12](../guide/12_rendering_and_ui.md), [13](../guide/13_play_and_inspect.md)).

## Clocks

| Clock | Counts | Used for |
| --- | --- | --- |
| step | training updates of the network | the x axis of every chart; schedules |
| epoch | training passes (one per cycle by default) | schedules |
| cycle | self-play + training + mini-eval | the cycle report; schedules |
| round | self-play rounds, one per cycle | the names of game record files |

## Settings

A run has one configuration. Every setting (a **knob**) has a default, a
documented meaning and a **class** that decides whether it may change when
you resume a run: `free` (any time), `data` (starts a new data segment) or
`structural` (fork a new run instead). `bgrl-config explain` lists them all.
[7. Managing runs](../guide/07_managing_runs.md)

## Design principles

- **Names, not registries.** Games, models and agents are named by
  `"module:attribute"` strings, such as `bgrl.games.goofspiel:GAME`.
- **One run, one directory.** Checkpoints and game records describe
  themselves, and every write is atomic, so a run directory can be moved,
  copied or synced safely.
- **Reproducible games.** Every random draw comes from a seeded stream, so
  any game can be replayed exactly from its spec, seed and moves.

## Glossary

| Term | Meaning |
| --- | --- |
| anchor | a fixed opponent, usually a bot, that strength is measured against |
| bot | a scripted player: `bot:random`, `bot:greedy1` or one your game declares |
| cell | one output of a policy head; every legal move maps to its own cell |
| checkpoint | a saved model, named `<run>/<step>` or `<run>/latest` |
| controller | what plays a seat in an interactive game: a human, a bot, a checkpoint or a program |
| conformance kit | `bgrl-test`: the checks your game must pass before training |
| cycle | one self-play round, one training epoch and one mini-eval |
| decision | one choice by one player; a turn can hold several |
| encoder | turns a state into tensors and moves into cells |
| entrant | a player in an evaluation: a checkpoint or a bot |
| entity set | an encoder tensor with one row per item (cards in a hand, units) |
| fork | a new run that starts from a checkpoint of another run |
| game module | the `GameModule` your package exports: engine, encoder, streams, hooks |
| head | a group of policy outputs (cells), such as "play a card from the hand" |
| hook | an optional function of your game that bgrl calls (diagnostics, drawing, checks) |
| infoset | what one player knows; the encoder encodes the infoset, never the hidden truth |
| knob | one setting of the run configuration, set with `--set` or a run file |
| ledger | the file of results of an evaluation study |
| mini-eval | the short evaluation at the end of each cycle |
| phase | a named stage of a turn or game, declared by your game |
| policy | the probabilities the model gives the legal moves |
| role | a fixed side in an asymmetric game (`side_a`, `side_b`); not a tensor role |
| run | one training experiment: a run file, a run directory, its checkpoints |
| run file | a JSON file with the game, the run name and the settings of a run |
| runs root | the folder that holds run directories (`--runs-root`) |
| seat | a player's position at the table: 0 to N-1 |
| shard | the file of game records of one self-play round |
| slot | a seat counted from the player being encoded: slot 0 is that player |
| spec | a JSON dict that selects a variant of the game |
| spec generator | a function of your game that produces specs for self-play |
| step | one training update of the network |
| stream | one kind of result the game reports per seat: `win` (a probability) or a score |
| study | one evaluation: its plan and its ledger |
| tensor role | what an encoder tensor represents (global, entities, grid, ...) |
| value | the model's estimate of a stream's final result from a position |

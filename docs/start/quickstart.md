# Quickstart

[Map](../README.md) · Previous: [Installation](install.md) · Next: [Concepts](concepts.md)

In about ten minutes you play a small card game, train a model for it on
the CPU, look at the run and measure the model against a random player.
The game is Goofspiel, which comes with bgrl. Install first
([Installation](install.md)). Run every command from the repository root.

## 1. Play the game yourself

```bash
bgrl-play --game bgrl.games.goofspiel:GAME --vs bot:random
```

Each round a prize card is revealed and every player secretly bids one card
from their hand; the highest bid that nobody else matched wins the prize. Type `help` for the commands, `legal` to list your moves and
`move <id>` to play one. Every game works like this as text, before you
write any drawing code.

## 2. Train a tiny model

A training run is described by a **run file**: the game, a name for the
run, and the settings that differ from the defaults. The quickstart file
[`docs/examples/quickstart_cpu.json`](../examples/quickstart_cpu.json)
makes everything small enough for a CPU: a tiny network, two worker
processes, a 2-player game with 4 cards.

```bash
export CUDA_VISIBLE_DEVICES=-1                 # PowerShell: $env:CUDA_VISIBLE_DEVICES = "-1"
bgrl-run --run-file docs/examples/quickstart_cpu.json --cycles 2 --runs-root ./scratch_runs
```

A run is a series of **cycles**. In each cycle the current model plays
games against itself (self-play), the games are used for one round of
training, and a new checkpoint is saved. Two cycles take about a minute.

## 3. Read what it printed

At the end of each invocation, `bgrl-run` prints a cycle report:

```
 cyc round  games  res%  trunc    rows  cover  pres      kl   r05   r95 ...
   0     0    688 100.0  0.000    4128  1.000 12.00  0.5571 0.014 2.881 ...
   1     1    688 100.0  0.000    4128  1.000 12.00  2.0788 0.017 2.434 ...
```

One line per cycle: how many games self-play finished (`games`), how many
training rows they gave (`rows`), and how far the policy moved in training
(`kl`). Below it, the report lists **alarms**. This tiny run trains hard on
little data, so it raises a few (`probe_kl_max`, `shortfall`): expected here.
[Reading a run](../guide/06_reading_a_run.md) explains every column and
alarm, and when to act on one.

Everything the run wrote is in `./scratch_runs/quickstart/`: checkpoints,
game records and logs.

## 4. Look at the run in the dashboard

The dashboard needs the `dash` extra ([Installation](install.md#extras)).
It only reads the run, so it is safe to open while training continues.

```bash
bgrl-dash status --game bgrl.games.goofspiel --runs-root ./scratch_runs   # a text summary
bgrl-dash serve  --game bgrl.games.goofspiel --runs-root ./scratch_runs   # in the browser
```

## 5. Measure the model

```bash
bgrl-eval match quickstart/latest bot:random --runs-root ./scratch_runs \
  --spec '{"num_players": 2, "n_cards": 4}' --games 100
```

This plays 100 games with each seating (200 in all) and prints the share of
games each side won and an Elo rating with a confidence interval. After two
cycles the model wins about 80% of the games against the random player.

## What you just did

| Step | The part of bgrl | Where it is explained |
| --- | --- | --- |
| Played the game as text | interactive play | [13. Play and inspect](../guide/13_play_and_inspect.md) |
| Trained from a run file | the run driver | [5. First training run](../guide/05_first_run.md) |
| Read the cycle report | run health | [6. Reading a run](../guide/06_reading_a_run.md) |
| Opened the dashboard | monitoring | [11. Dashboard](../guide/11_dashboard.md) |
| Played a match against a bot | evaluation | [10. Evaluation](../guide/10_evaluation.md) |

Goofspiel came ready made: a game engine, an encoder and bots. To bring
your own game, read [Concepts](concepts.md), then start with
[1. Game engine](../guide/01_game_engine.md).

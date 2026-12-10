# 8. Self-play setup

[Map](../README.md) · Previous: [7. Managing runs](07_managing_runs.md) · Next: [9. The learner](09_learner.md)

By the end of this chapter your run plays the variants you care about,
against the opponents you choose.
Before this: [5. First training run](05_first_run.md).

**At a glance**

- Self-play generates the training data: the current model plays many
  games at once in worker processes.
- `selfplay.specs` (the **spec mixture**) says which variants are played,
  and how often.
- `selfplay.seating` (the **seating mixture**) says who sits in the seats
  the learner does not take: the model itself, bots, or earlier
  checkpoints.
- With neither set, the run plays the game's spec generator named
  `default`, with the model in every seat (**mirror** self-play).
- Both are `data` settings: changing them starts a new data segment.

## Why

The model learns only from the games it plays. If it only meets copies of
itself, it can drift into habits that a different opponent would punish.
If it only plays two-player games, it knows nothing about three players.
The two mixtures let you shape this data: which variants, which player
counts, and which opponents, each with a weight.

## How it works

```
self-play stage
 ├── inference server   one process: evaluates the network for every game,
 │                      in batches; holds the learner model and any
 │                      checkpoints used as opponents
 └── actors x N         each runs K games at once; bots play inside the
                        actor; finished games go to one shard per round
```

For each game, an actor first draws a **spec** from the spec mixture, then
a **seating** from the seating mixture: which seats the learner takes, and
who fills the others. It plays the game and stores every decision with the
probabilities the model used. The round ends when enough training rows
are collected (`selfplay.target_rows`, by default enough for one epoch of
training).

**Interfaces.** Self-play reads the game module, the newest checkpoint and
the run's config. It writes shards (`experience/shard_<round>.bgrl.gz`)
and a round summary, which training and the dashboard read.

## The minimum: mirror self-play on one variant

With no `selfplay.specs` and no `selfplay.seating`, every game comes from
the game's spec generator named `default`, with empty parameters, and the
model plays every seat. A game whose generators have other names, like
mygame (`base`, `long`), must list them in `selfplay.specs`; the run is
refused otherwise.

## Mixing variants and player counts

The spec mixture is a list of entries. Each names a **family** (a label
that reports and the dashboard split by), a generator, a weight, and the
generator's parameters. mygame's run file trains on two- and three-player
games:

```json
"selfplay.specs": [
  {"family": "2p", "gen": "base", "weight": 0.7, "params": {"num_players": 2}},
  {"family": "3p", "gen": "base", "weight": 0.3, "params": {"num_players": 3}}
]
```

- `family` names must be unique, even when two entries share a generator.
- Weights are relative; they need not sum to 1.
- `params` go to the generator unchanged. Check them with
  `bgrl-test --run-config <run file>` before a long run.
- `weight_schedule` and `param_schedules` change weights and parameters
  over the run ([Curricula](../topics/curricula.md)).

One model plays all player counts, because the encoder writes seats
relative to the player ([chapter 2](02_encoder.md#seats-relative-to-the-player)).
Give the counts you care about most the larger weights.

## Choosing opponents

Each seating entry says how many seats the learner takes
(`learner_slots`) and where the other seats come from (`others`):

```json
"selfplay.seating": [
  {"name": "mirror", "weight": 0.8},
  {"name": "vs_high", "weight": 0.1, "learner_slots": 1,
   "others": [{"agent": "bot:high"}]},
  {"name": "vs_past", "weight": 0.1, "learner_slots": 1,
   "others": [{"pool": {"select": "spread", "n": 4}}]}
]
```

| Opponent | Use it when | Cost |
| --- | --- | --- |
| mirror (no `others`) | always, as the main entry | none |
| a fixed agent: `bot:<name>`, or a checkpoint `<run>/<step>` | a known strategy should never beat the model; or to keep the model honest against a fixed reference | bots run in the actors; checkpoints use server memory |
| a pool of earlier checkpoints | the model forgets how to beat its older selves (results cycle in the dashboard) | one model per member in the server |

Pools choose their members once per round:

| `select` | Members | Use it when |
| --- | --- | --- |
| `recent` | the newest `n` checkpoints | you want slightly older, similar opponents |
| `spread` | `n` checkpoints spread over the whole run | you want variety across the run's history |
| `band` | checkpoints rated between `elo_lo` and `elo_hi` in the mini-eval | you want opponents of a chosen strength |

`"pfsp": "hard"` (or `"var"`, `"linear"`) picks pool members the model
scores worst against more often; it reads the run's evaluation results.
Use it when a pool holds a few opponents the model still loses to.

Other entry fields: `families` and `num_players` limit an entry to some
specs; `fill: "shared"` puts one opponent in every other seat; `paired`
plays two games with the same cards and the seats swapped, which reduces
luck in the comparison.

Keep the mirror entry large: games against fixed opponents teach the model
to beat them, which is not the same as playing well.

## Sampling and exploration

| Setting | What it does | Use it when | Default |
| --- | --- | --- | --- |
| `selfplay.play.temperature` | flattens (above 1) or sharpens (below 1) the model's move choice | play is too repetitive early on | 1.0 |
| `selfplay.play.random_opening_plies` | the first N decisions of a game are random | games all start the same way | 0 |
| `selfplay.play.symmetry` | encodes each decision under a random symmetry | the encoder declares symmetries ([Symmetries](../topics/symmetries.md)) | off |
| `selfplay.play.turn_cap` | cuts games off after this many turns | games can run very long | the game's `turn_cap` |

The learner corrects for the temperature, so training stays consistent.

## Throughput

| Setting | What it does | Default |
| --- | --- | --- |
| `selfplay.actors` | worker processes | physical cores minus 2 |
| `selfplay.k` | games each actor plays at once | chosen from `selfplay.target_inflight` (512 games in flight) |
| `selfplay.target_rows` | rows per round | enough for one epoch |
| `selfplay.min_games`, `max_games`, `wall_minutes` | other limits on a round | none |

More games in flight make bigger batches for the inference server, which
is faster on a GPU. [Performance](../topics/performance.md) shows how to
measure and tune it.

## Check it

- The **round summary** in the cycle report shows games, rows and the
  share of each family and seating entry ([chapter 6](06_reading_a_run.md)).
- `pool_manifest.jsonl` in the run directory lists the pool members drawn
  each round.
- The dashboard splits results by family and seating entry.

## Going further

- If you want to move from easy variants to hard ones over a run:
  [Curricula](../topics/curricula.md).
- If the board or colors are symmetric:
  [Symmetries](../topics/symmetries.md).
- If self-play is slow: [Performance](../topics/performance.md).

## Reference

- [Config reference](../reference/config.md#self-play): every
  `selfplay.*` setting.
- The docstrings of `bgrl/core/mixture.py` and `bgrl/runtime/seating.py`.

## Next

[9. The learner](09_learner.md): what training does with these games.

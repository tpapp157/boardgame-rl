# 10. Evaluation

[Map](../README.md) · Previous: [9. The learner](09_learner.md) · Next: [11. Dashboard](11_dashboard.md)

By the end of this chapter you can measure a checkpoint against bots and
other checkpoints, read the result, and pick the best checkpoint of a run.
Before this: [5. First training run](05_first_run.md).

**At a glance**

- `bgrl-eval match A B` plays every seat rotation of one table and prints
  each entrant's results and an Elo rating with a 95% interval.
- An **entrant** is a checkpoint (`mg_v1/400`, `mg_v1/latest`) or a bot
  (`bot:random`, `bot:high`).
- Elo is relative: one entrant, the **anchor**, is fixed at 0. Read the
  interval, not just the number.
- The per-cycle mini-eval shows a trend. To pick a checkpoint, play a few
  hundred games per candidate.
- Every game goes to an append-only **ledger**, so a rerun resumes and
  later fits can pool studies.

## Why

Self-play numbers are relative to the model itself: a run whose copies
beat each other evenly can be getting stronger or weaker. Only games
against fixed opponents, such as bots or earlier checkpoints, say how
strong a model is. Board games are also noisy: luck in the draw and the
advantage of a seat both decide games, so a handful of results says
little. Evaluation plays enough games, with every seat rotation, to put a
number with an honest interval on strength.

## How it works

A **study** is one tournament: a list of **cells** (a table composition,
such as one copy of A and one of B, on one spec), each played `--games`
times in every seat rotation. The rotations of one game share a seed, so
both sides get the same cards. Results are appended to the study's
ledger, and ratings are fitted to the ledger.

**Interfaces.** Evaluation reads checkpoints from the run directory and
the game's `eval_specs` (the variants to play) and bots. It writes
ledgers under `<run>/eval/<study>/`, which the mini-eval report, the
dashboard and later fits read. It runs on the CPU by default.

## The minimum: a match against a bot

mygame's run from [chapter 5](05_first_run.md) against its scripted bot,
50 games in each of the two seatings:

```bash
CUDA_VISIBLE_DEVICES=-1 bgrl-eval match mg_v1/latest bot:high --games 50
```

```
study match_e3d20505: 100 played, 0 already ledgered, 0 abandoned, 1 window(s)
ledger .../runs/mg_v1/eval/match_e3d20505/results.jsonl
games 100  truncated 0  duplicates 0 (excluded from fits)
by agent (mean primary return):
  base|2p|bot:high                                 0.640  [0.550, 0.730]  n=100
  base|2p|mg_v1/400                                0.360  [0.270, 0.450]  n=100
by absolute seat (rotation check):
  base|2p|seat 0                                   0.550  [0.456, 0.644]  n=100
  base|2p|seat 1                                   0.450  [0.356, 0.544]  n=100
ratings (Elo; rows 100, used 100, duplicates 0, truncated 0, excluded 0):
  [num_players=2|spec_family=base] games 100  components 1  null_p None
    bot:high                                         +0.0  [+0, +0]  games=100
    mg_v1/400                                      -109.2  [-201, -38]  games=100
```

It took 6 seconds on a CPU. After four short cycles the model still loses
to `bot:high`.

## Reading the output

Each line is labeled `family|table size|entrant`.

- **by agent**: the mean of the primary stream per entrant: the share of
  games won for a `prob` stream like mygame's `win`. Brackets are 95%
  intervals.
- **by absolute seat**: the same by seat number, over all entrants. With
  rotated seating this measures the seat advantage: here seat 0 wins 55%,
  an interval that includes 50%. A large gap is a property of the game,
  or a sign of a bug in the encoder.
- **ratings**: one fit per player count and spec family. The anchor
  (`+0.0`) is the first entrant in alphabetical order, here the bot; set
  it with `--anchor`. `-109 [-201, -38]` means mygame's model is about 100 Elo
  weaker than `bot:high`, and since the interval excludes 0, it is a real
  difference, not luck.

An interval that includes 0 means the games cannot tell the two apart.
An Elo marked `>` or `<` belongs to an entrant that never lost (or never
won): its true rating lies beyond the number.

## Entrants

| Id | Entrant |
| --- | --- |
| `<run>/<step>`, `<run>/latest` | a checkpoint of a run |
| `bot:random` | uniform random legal moves |
| `bot:greedy1` | the move with the best `heuristic_value` one ply ahead (needs the state's `heuristic_value`) |
| `bot:minimax_<k>` | a depth-k search on `heuristic_value` (two seats, no hidden information) |
| `bot:<name>` | a bot the game declares (`GameModule.bots`) |

Repeat an id to seat copies: `match A A B` plays three-seat tables with two
copies of A. The number of entrants sets the table size, and only the
game's `eval_specs` with that player count are played.

## What the mini-eval can and cannot tell you

The mini-eval at the end of every cycle
([chapter 6](06_reading_a_run.md#the-mini-eval-line)) plays the newest
checkpoint against the previous one, the `eval.anchors` and the fixed
opponents of the seating mixture, with `eval.games_per_cell` games each
(8 by default). Its Elo is refit over every cycle's results, so all of a
run's checkpoints share one scale.

With 8 games per seat rotation, 16 to 32 games per opponent, an interval
is about ±0.2 around an even score. That is enough to see a trend over 5 to 10 cycles. It is not
enough to tell two neighboring checkpoints apart, and the best-looking
checkpoint in the mini-eval is often only the luckiest.

## Picking a checkpoint

1. Shortlist three to five candidates: the newest, and the best few by the
   mini-eval trend or the dashboard's **Pick checkpoint** view.
2. Play the candidates against each other, and each against the same
   bot, a few hundred games per pair:

   ```bash
   bgrl-eval match mg_v1/300 mg_v1/400 --games 100
   ```

3. Keep the best by its interval, not its point value. If intervals
   overlap, the candidates are tied at this number of games.

How many games? Two checkpoints 100 Elo apart need about 100 games to
tell apart, 50 Elo about 400, and 20 Elo about 2,400
(`bgrl.eval.stats.games_needed`). A small difference is expensive to
confirm, and rarely worth it.

## More than two players

With three or more seats, each game is a ranking of its seats, and the
rating fit uses all of it. The same mygame run in three-seat games:

```
by agent (mean primary return):
  base|3p|bot:high                                 0.617  [0.532, 0.701]  n=120
  base|3p|bot:random                               0.108  [0.056, 0.160]  n=120
  base|3p|mg_v1/400                                0.275  [0.200, 0.350]  n=120
```

- A fair share is 1/N of the wins: 0.33 at three seats.
- Each player count has its own Elo scale. Compare entrants within one
  count, not across counts.
- The mini-eval prints a **rank score** for three or more seats: the share
  of (A seat, B seat) pairs in which A finished ahead. 0.5 is even at any
  table size; it is not a win rate.
- Ties are broken by the game's `rank_key`, if it has one
  ([Players, seats and roles](../topics/players_seats_roles.md#tie-breaks)).

## Co-op games and roles

**Co-op games** (`outcome="coop"`) share one result, so there is no
ranking and no Elo. `bgrl-eval` reports each entrant's mean primary return
with an interval, and `match A` with one entrant is allowed for a solo
game.

**Roles.** When the game declares `role_of`, the report adds a table by
game role: each entrant's mean result per role. In a game where one side
wins most games by design, read this table, not the overall Elo.

## Ledgers and studies

A study's games go to `<runs_root>/<run>/eval/<study>/results.jsonl`, or
to `<runs_root>/_eval/<study>/` when no entrant belongs to a run. The
study name is derived from the design, so the same command resumes the
study and plays only the missing games. Ledger rows identify a checkpoint
by its weights, so a renamed run still matches its rows. Refit a study
without playing:

```bash
bgrl-eval ratings match_e3d20505 --run mg_v1
```

## Common options

| Option | What it does | Use it when | Default |
| --- | --- | --- | --- |
| `--games N` | games per cell and seat rotation | intervals are too wide | 10 |
| `--spec JSON` | plays this spec instead of `eval_specs` (repeatable) | you test one variant | the game's `eval_specs` |
| `--families F ...` | plays only these `eval_specs` families | the game has several | all |
| `--anchor ID` | the entrant at Elo 0 | you want a fixed reference | the first id in alphabetical order |
| `--sample [--temperature T]` | checkpoints sample moves instead of playing their most likely move | you want to measure the policy as it plays in self-play | greedy |
| `--truncated-as tie\|exclude` | how games cut off by the turn cap count | truncation is common | `tie` |
| `--device cpu\|cuda` | where checkpoints run | many games of a large model, with a free GPU | `cpu` |
| `--json` | prints one JSON object | a script reads the result | off |

## Going further

- If you want a whole run's checkpoints on one scale, a measure of
  exploitability, or a check for cycling:
  [Tournaments and ratings](../topics/tournaments_and_ratings.md).
- If you want to look at runs and game records in a script or notebook:
  [Analysis tools](../topics/analysis_tools.md).
- If you want to see strength over a run, and compare runs:
  [11. Dashboard](11_dashboard.md).

## Reference

- [Evaluation statistics](../reference/eval_statistics.md): what each
  number measures.
- [Command line reference](../reference/cli.md#bgrl-eval): every flag.
- [Config reference](../reference/config.md#mini-eval): `eval.*`.
- [Run directory reference](../reference/run_directory.md#ledgers): the
  ledger format.

## Next

[11. Dashboard](11_dashboard.md): watch runs and compare them over time.

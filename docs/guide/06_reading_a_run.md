# 6. Reading a run

[Map](../README.md) · Previous: [5. First training run](05_first_run.md) · Next: [7. Managing runs](07_managing_runs.md)

By the end of this chapter you can tell from the cycle report whether a run
is healthy, and which file to open when it is not.
Before this: [5. First training run](05_first_run.md).

**At a glance**

- After each cycle, `bgrl-run` prints the **cycle report**: one row per
  cycle, a line on how the epoch drew its rows, the mini-eval, and any
  **alarms**.
- The footer says which files to read for each alarm that started.
- Strength is the mini-eval's trend over many cycles, not one cycle's
  number.
- Everything in the report is also in `logs/metrics.jsonl`, which the
  dashboard reads.

## Why

A training run can go wrong quietly: games that never end, a learner that
moves too fast, self-play that cannot keep up. The report puts the few
numbers that reveal these problems on one line per cycle, and turns the
known failure patterns into alarms with a pointer to the file that
explains them.

## The cycle table

```
 cyc round  games  res%  trunc    rows  cover  pres      kl   r05   r95 entF   shMB   loss parts
   0     0   1770 100.0  0.000   30890  1.000 12.00  0.5753 0.066 3.112    0    100   L_pol=-0.03879 ...
  2p         1235 100.0      -   21246
  3p          535 100.0      -    9644
```

| Column | Meaning | Healthy |
| --- | --- | --- |
| `cyc`, `round` | cycle and self-play round | |
| `games` | games played this round | |
| `res%` | share of games that ended normally | 100 |
| `trunc` | share of games cut off by the turn cap | near 0 |
| `rows` | training rows the round produced | |
| `cover` | share of the training window's rows that are present (median) | 1.0 |
| `pres` | how often each seat-game is shown to the value head over its life (estimate) | stable |
| `kl` | how far the epoch moved the policy, measured at its end | below 1 |
| `r05`, `r95` | 5th and 95th percentile of the ratio between the trained policy and the one that played | near 1; `r95` below 2.5 |
| `entF` | entropy-floor breaches | 0 |
| `shMB` | shared GPU memory in MB (Windows): memory that spilled into system RAM | small and steady |
| `loss parts` | the median loss terms of the epoch | falling, then flat |

With more than one spec family, each family gets a sub-row with its games,
results and rows. A game can add its own columns
(`GameHooks.cycle_report_columns`).

Below the table:

- **epoch draw**: the games the epoch drew from, the rows it could use,
  and the share it never drew ([Row sampling](../topics/row_sampling.md)).
- **mini-eval**: the new checkpoint's rating, then one line per player
  count.

## The mini-eval line

```
mini-eval: mg_v1/200 Elo +144 [+63, +243] (anchor bot:random; pooled over 2p, 3p, 4p)
  2p: Elo +290 [+153, +538]; vs prev -44 [-256, +138] score 0.44 [0.23, 0.67] (16); vs bot:high 0.69 ...
  3p: Elo +51 [-46, +223]; vs prev rank score 0.35 [0.19, 0.52] (24); vs bot:high rank score 0.32 ...
```

- **Elo** is relative to the first anchor (`bot:random` = 0), refit each
  cycle over every mini-eval of the run, so all its checkpoints share one
  scale. Brackets are 95% intervals.
- **score** (two players) is the share of games won against that opponent;
  0.5 is even. **rank score** (three or more) rates finishing places; it
  is not a win rate.
- The mini-eval plays the game's evaluation variants (`eval_specs`), which
  may include player counts the run does not train on (mygame's include
  four players).
- With 8 games per cell, a single cycle's numbers are noisy. Watch the
  trend over 5 to 10 cycles, or run a proper evaluation
  ([chapter 10](10_evaluation.md)).

## Alarms

An alarm is printed in full when it starts, as one line per cycle while it
lasts, and once when it clears:

```
  ALARM ratio_p95_max: 3.033 (threshold 2.5)
  still on since c0: ratio_p95_max 2.829
  cleared: ratio_p95_max (on since c0)
```

| Alarm | Fires when | What to do |
| --- | --- | --- |
| `abandoned` | a game crashed in the engine | must be 0: replay the crash dump in `crash_logs/` with `bgrl-replay --crash FILE --text` |
| `shortfall` | self-play supplied fewer rows or games than the learner needs, and the learner fell back (it names the fallbacks it took) | raise `selfplay.target_rows` or `selfplay.min_games`, or check truncation |
| `probe_kl_max` | the epoch moved the policy far (KL above 1) | if it stays on and strength falls: lower `learner.lr` or set `learner.kl_stop` |
| `ratio_p95_max` | trained rows are far off the policy that played them | common in the first cycles; act only if it stays on |
| `token_std_min` | the network can no longer tell the members of an entity set apart | check the encoder ([Learner diagnostics](../topics/learner_diagnostics.md)) |

Learner alarms mark unusual epochs; healthy runs cross them now and then.
Act on an alarm that stays on for many cycles while strength falls.

Change a threshold with `--set learner.alarms.probe_kl_max=0.5`, or turn it
off with `null`. `report.alarms` adds your own alarms on table columns, for
example `{"trunc": [">", 0.2]}`.

## The footer

When `bgrl-run` exits, it prints where the run's files are, notes (such as
streams that do not move the policy), and for each alarm that started what
to read:

```
note: streams with a value head but no policy weight: margin (learner.stream_weights; unset = first stream only)
alarms started (1):
  ratio_p95_max (cycles 0-1): read the train log's pi/mu quantiles: the learner trains off-policy (stale or tempered rows)
```

## Going further

- For charts of every number over the whole run, comparisons between runs,
  and replays: [11. Dashboard](11_dashboard.md).
- For the learner's internal measurements:
  [Learner diagnostics](../topics/learner_diagnostics.md).
- For the round summary (time per phase, results per role):
  [Run directory reference](../reference/run_directory.md#round-summary).

## Reference

- [Metrics and events reference](../reference/metrics_and_events.md).
- [Config reference](../reference/config.md#cycle-report): `report.*`.

## Next

[7. Managing runs](07_managing_runs.md): pause, change, fork and roll back
a run.

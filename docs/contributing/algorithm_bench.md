# Algorithm bench

[Map](../README.md) · [Contributing](README.md)

The bench measures how well a learner setup finds equilibria, on small
games where that can be computed exactly. Use it when you change the
learner (losses, operators, value heads, defaults) and need to know
whether learning got better or worse.

## Why

On a real game, strength is measured against other agents, so a change to
the learner is hard to judge: the numbers move with the opponents, and runs
take hours. The bench games are small enough to compute **NashConv**
exactly: how much each player could gain by switching to its best
response, summed over players. A policy at a Nash equilibrium has
NashConv 0. A bench cell trains a few seeds on CPU in seconds to minutes
and records the NashConv curve.

## Games and compositions

| Game | What it is |
| --- | --- |
| `kuhn2` | 2-player Kuhn poker (12 information sets) |
| `kuhn3` | 3-player Kuhn poker (48 information sets) |
| `leduc` | 2-player Leduc poker (288 information sets) |

A **composition** is a named set of learner settings. `default` is the
framework's defaults; the others change one thing, such as the operator
(`ppo_mmd`, `pg_mmd`), the magnet, advantage normalization, a KL limit,
or the value head. `bgrl-bench list` shows them all with a one-line
description. The compositions live in `bgrl/testing/bench/compositions.py`.

These games are sanity checks for the learner, not a guide to settings
for real games: a composition that wins here may not win on a large game.

## Running it

```bash
bgrl-bench list
bgrl-bench run --game kuhn2 --composition default --seeds 3
bgrl-bench grid --games kuhn2,kuhn3,leduc --compositions all --applicable \
    --seeds 5 --minutes 20 --out DIR
bgrl-bench table DIR
```

- `run` trains one composition on one game, for each seed, and writes its
  NashConv curve. A cell runs for `--epochs` (default 30) unless you give
  `--minutes` or `--seconds`; an epoch budget is deterministic, a time
  budget is not.
- `grid` runs every game × composition. `--applicable` skips compositions
  meant for one game only; `--skip-existing` resumes a grid.
- `table` aggregates a results folder: the interquartile mean over seeds
  with a bootstrap interval, of the final or the tail NashConv (the mean
  over the last quarter of the run).

Results go to `<runs_root>/bench_results/<date>/` unless `--out` is
given. Everything runs on CPU; `--threads` sets the thread count.

## The regression gate

```bash
bgrl-bench gate
```

runs a fixed set of short cells (3 seeds each, about 7 minutes on 4
threads) and compares each cell's tail NashConv to the committed
baseline, `bgrl/testing/bench/bench_baseline.json`. A cell **regresses**
when its mean is worse than the baseline by more than twice the seeds'
standard deviation and more than 10%; it is **improved** when better by
the same margin. A cell missing from the baseline is reported as new and
does not fail.

Run the gate after any change to the learner. When a change is meant to
alter the results, check the improvement, then record a new baseline:

```bash
bgrl-bench gate --write-baseline --note "what changed"
```

and commit the file with the change.

## Performance

`bgrl-bench perf` and `bgrl-bench throughput` measure speed, not learning:
see [Performance](../topics/performance.md).

## Reference

- [Command line reference](../reference/cli.md#bgrl-bench): every flag.
- [The learning algorithm](../reference/learning_algorithm.md): what the
  compositions change.
- The docstrings of `bgrl/testing/bench/` (`gate.py` has the exact
  regression rule).

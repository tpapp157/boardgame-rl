# 5. First training run

[Map](../README.md) · Previous: [4. Check and play](04_check_and_play.md) · Next: [6. Reading a run](06_reading_a_run.md)

By the end of this chapter you have trained mygame for a few cycles and
know where the run keeps its files.
Before this: [4. Check and play](04_check_and_play.md) (the kit passes).

**At a glance**

- `bgrl-run` trains in **cycles**: self-play, then training, then a short
  evaluation (the mini-eval), then a one-line report per cycle.
- Keep a run's settings in a **run file** (JSON) next to your game.
- A run lives in one directory, `runs/<run id>/`. Rerunning the same
  command resumes it.
- Exit code 0 means finished or paused; 2, a config or schema problem;
  3, an infrastructure failure.

## Why

Training is a loop: the model plays itself, learns from those games, and
plays again with what it learned. `bgrl-run` runs that loop as separate
stages, so a crash in one stage never corrupts the others, and every
cycle's games, checkpoint and evaluation stay on disk.

## How it works

```mermaid
flowchart LR
    SP["self-play"] --> SH[("games<br/>(shards)")]
    SH --> TR["train"]
    TR --> CK[("checkpoint")]
    CK --> ME["mini-eval"]
    ME --> RP["cycle report"]
    CK -. "next cycle" .-> SP
```

Each stage runs as its own process and writes a log,
`logs/<stage>_<cycle>.log`. The driver, `bgrl-run`, starts the stages in
order and prints the cycle report after each cycle.

The first cycle starts from a fresh model (step 0); the mini-eval then
compares each new checkpoint with the one before it and with fixed bots.

## The minimum

mygame ships a run file, `docs/examples/mygame/runs/mg_v1.json`:

```json
{
  "_doc": "mygame baseline: 2 and 3 players, measured against the high bot.",
  "game": "mygame.game:GAME",
  "run": "mg_v1",
  "set": {
    "selfplay.specs": [
      {"family": "2p", "gen": "base", "weight": 0.7, "params": {"num_players": 2}},
      {"family": "3p", "gen": "base", "weight": 0.3, "params": {"num_players": 3}}
    ],
    "eval.anchors": ["bot:random", "bot:high"]
  }
}
```

| Key | Meaning |
| --- | --- |
| `game` | the game module, as `module:attribute` |
| `run` | the run id: the directory under the runs root |
| `set` | settings, as `{"dotted.path": value}` ([config reference](../reference/config.md)) |
| `_doc`, `tags` | optional: what the run is for; the dashboard shows them |

Any other top-level key is refused.

Run three cycles. mygame is small, so this example uses a small model and
the CPU; a real game on a GPU needs none of the `--set` lines:

```bash
CUDA_VISIBLE_DEVICES=-1 bgrl-run --run-file docs/examples/mygame/runs/mg_v1.json --cycles 3 \
    --set train.device=cpu --set selfplay.server.device=cpu --set eval.device=cpu \
    --set model.dim=64 --set model.blocks=2 --set learner.steps_per_epoch=100
```

In PowerShell, set `$env:CUDA_VISIBLE_DEVICES = "-1"` first. Use `-1`: on
Windows, an empty value deletes the variable and the GPU stays visible.

The command line overrides the run file: `--game` and `--run` replace the
file's values, and `--set` is applied after the file's `set`. So
`--run mg_v1b --set learner.lr=1e-4` starts a variant of the same file.

## Check it

The run prints one log line per stage event, and after each cycle a report
like this (shortened):

```
CYCLE REPORT (cycles 0-1):
 cyc round  games  res%  trunc    rows  cover  pres      kl   r05   r95 entF   shMB   loss parts
   0     0   1770 100.0  0.000   30890  1.000 12.00  0.5753 0.066 3.112    0    100   L_pol=-0.03879 ...
  2p         1235 100.0      -   21246
  3p          535 100.0      -    9644
   1     1   1565 100.0  0.000   30988  1.000 12.00  0.3838 0.099 2.829    0    101   L_pol=-0.07555 ...
epoch draw: 1565 games, 30988 eligible learner rows, 0.0% discarded (cap 64 per game)
mini-eval: mg_v1/200 Elo +144 [+63, +243] (anchor bot:random; pooled over 2p, 3p, 4p)
  2p: Elo +290 [+153, +538]; vs prev -44 [-256, +138] score 0.44 [0.23, 0.67] (16); vs bot:high 0.69 ...
```

Things to confirm on a first run:

- `games` and `rows` are non-zero, and both families appear.
- `res%` is 100: every game ended normally.
- The mini-eval rates the checkpoint above `bot:random` within a few
  cycles.

[6. Reading a run](06_reading_a_run.md) explains every column, the
alarms and the footer.

**When a stage fails**, the driver stops with a one-line reason. The full
message is in the stage's log, `logs/<stage>_<cycle>.log`, and in the
`stage_fail` event of `logs/metrics.jsonl`. A failing mini-eval only
prints a warning: it is a diagnostic, and the run goes on.

## Where things are

```
runs/mg_v1/
  config.json          the settings the run uses
  run_file.json        a copy of the run file
  archive/<step>/      checkpoints; latest.json points to the newest
  experience/          the games (shards) and a summary per round
  eval/                mini-eval results
  logs/                stage logs and metrics.jsonl
```

Runs go to `runs/` beside the bgrl checkout, or to `$BGRL_RUNS` if set, or
to `--runs-root`. The [run directory reference](../reference/run_directory.md)
lists every file.

## Common options

| Option or setting | What it does | Default |
| --- | --- | --- |
| `--cycles N` | cycles to run now | required |
| `--fresh` | moves the existing run aside and starts over | off |
| `--no-mini-eval` | skips the mini-eval for this invocation | off |
| `train.device`, `selfplay.server.device`, `eval.device` | `cuda` or `cpu` | `cuda`, `cuda`, `cpu` |
| `selfplay.server.memory_fraction`, `train.memory_fraction` | GPU memory cap per process; an overrun fails instead of spilling into shared memory | 0.25, 0.5 |
| `retention.keep_shards` | finished shards kept on disk | 4 |

## The dash stage

With `dash.enabled`, each cycle ends with a fourth stage: the dashboard's
checkpoint jobs (`dash.jobs`, by default `probe`) for the new checkpoint.
It runs on the CPU with capped threads while self-play is idle, writes only
to the dashboard's store, and, like the mini-eval, never stops the run when
it fails. `dash.every` runs it on every Nth cycle; `--no-dash` skips it
for one invocation. Checkpoints it skipped are computed later with
`bgrl-dash compute RUN --missing` ([11. Dashboard](11_dashboard.md)).

## Going further

- If you share the GPU with other work: keep the memory fractions, and run
  evaluation on the CPU (`eval.device`, the default).
- If the run is slow: [Performance](../topics/performance.md).

## Reference

- [Command line reference](../reference/cli.md#bgrl-run).
- [Config reference](../reference/config.md).
- [Run directory reference](../reference/run_directory.md).

## Next

[6. Reading a run](06_reading_a_run.md): what the report says about your
run.

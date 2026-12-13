# bgrl.runtime

The run driver and its stages: self-play rounds (supervisor, actors,
inference server) and training, plus run configuration, config changes,
forks and the cycle report. Torch is imported only inside the server and
learner entry points. The driver process never imports it. This page maps the code for [contributors](../../docs/contributing/README.md);
to use it, read [5. First training run](../../docs/guide/05_first_run.md).

## Entry points

| Command | Module |
| --- | --- |
| `bgrl-run` | `run.py`: cycles of selfplay -> train -> mini-eval -> dash (opt-in, `dash.enabled`; `bgrl.dash.stage` by module string, non-fatal, `--no-dash`) -> report; resume, `PAUSE`, `--fresh`, `--run-file`, `--init-from` forks, `--rollback-to` |
| `bgrl-config explain / diff` | `config_cli.py` |
| `bgrl-bench throughput` | `throughput.py`: self-play throughput sweep and gate |
| stage subprocesses | `python -m bgrl.runtime.selfplay` / `python -m bgrl.runtime.train` with `--run-dir D --cycle C [--round R]` (started by `bgrl-run`, not usually run by hand) |

## Key modules

| Module | Contents |
| --- | --- |
| `run.py` | the driver loop, stage launching, PAUSE handling, exit codes (0 ok, 2 config/schema refusal, 3 infra) |
| `stage.py` | stage subprocess with a line-buffered tee to `logs/<stage>_<cycle>.log` |
| `selfplay.py` | one round = supervisor + actors + server -> one shard |
| `supervisor.py` | spawns the server and P actors, routes work and events, applies the error policy, the one shutdown sequence |
| `actor.py` | K multiplexed games per process, refilled from work tokens |
| `train.py` | shard window selection, refusal of other config segments, aux targets for the model's aux heads, learner epochs, checkpoint |
| `config.py` | `RunConfig` (sections `selfplay`, `learner`, `model`, `train`, `eval`, `retention`, `report`, `gpumon`, `game`), fresh-config construction, hashes |
| `runfile.py` | run files (`--run-file`): parse and validate, the override strings, the generator params of a spec mixture (`bgrl-test --run-config`) |
| `configchange.py` | config change on an existing run: class diff, `config_history/`, new config segments |
| `fork.py` | a new run seeded from any checkpoint |
| `rollback.py` | in-place rollback of a run to an earlier checkpoint (`--rollback-to`); moves, never deletes |
| `codehash.py` | game / bgrl code fingerprints (`code.json`) and the per-stage drift check |
| `seating.py` | seating mixture at run time: checkpoint pools (`recent`, `spread`, `band`), PFSP, opponent sampler |
| `mixture.py` | runtime view of the spec mixture |
| `rundir.py` | the run directory layout and `state.json` / `segments.json` |
| `report.py` | the per-cycle table, alarms and the footer; `CycleFold`, the incremental fold of `metrics.jsonl` (see below) |
| `gpumon.py` | dedicated and **shared** GPU memory counters (Windows performance counters) |

For the run-directory layout and `--set` usage, see
[5. First training run](../../docs/guide/05_first_run.md) and the
[run directory reference](../../docs/reference/run_directory.md).

## CycleFold: reading metrics.jsonl

`report.CycleFold` folds the events of `logs/metrics.jsonl` into one slot per
cycle. The cycle report (`report.collect`) and the training dashboard
(`bgrl-dash`) both read the log through it, so they agree on what a
cycle contains.

| Slot | Contents |
| --- | --- |
| `round` | the last `round` event of the cycle (`clocks.cycle`) |
| `epochs` | the epoch events of the cycle's latest run |
| `gpu` | every `gpu` event |
| `eval` | the last mini-eval event (study `mini`) |
| `evals` | every other `eval` event that carries a cycle |
| `alarms` | every `alarm` event that carries a cycle |

- **Rollback.** A `rollback` event (`--rollback-to`) drops every slot at or
  after its `to_cycle`. The re-run cycles logged afterwards fill those
  slots again.
- **Re-run cycle.** An epoch whose `round` differs from the previous epoch
  of the same cycle (a cycle re-run after a failed stage) replaces that
  cycle's earlier epochs.
- **Fresh.** `--fresh` moves the old run directory away, so a new log starts a
  new fold.
- **Timeline.** Every other event (`fresh`, `resume`, `fork`,
  `config_change`, `segment_start`, `paused`, `code_change`, `stage_fail`,
  `rollback`, and alarm or eval events without a cycle) goes to
  `fold.timeline` in log order.
- **Duplicates.** A line repeated exactly (same content digest) is folded
  once and counted in `fold.duplicates`.

`feed(events)` takes consecutive chunks of the log and returns the cycles
that changed. Feeding the log in chunks gives the same result as feeding it
whole. `snapshot()` and `CycleFold.restore()` save and reload the fold as
JSON, so a reader can continue from a byte offset without re-reading the
log.


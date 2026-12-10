# Running training

[Docs index](README.md)

## bgrl-run

```
bgrl-run --game MOD:ATTR --run ID --cycles N [--run-file F.json] [--set PATH=VALUE ...]
         [--runs-root PATH] [--fresh] [--no-mini-eval] [--no-dash] [--skip-selfplay-first]
         [--init-from CKPT [--init model,refs,snapshot,optim] [--clock continue|reset]]
         [--rollback-to STEP [--dry-run]]
```

| Flag | Meaning |
| --- | --- |
| `--run-file` | JSON file with the game, the run id and the overrides (see [Run files](#run-files)) |
| `--game` | the `GameModule` as `module:attr` (may come from the run file) |
| `--run` | run id: the directory under the runs root (may come from the run file) |
| `--cycles` | cycles to run in this invocation |
| `--set` | config override, repeatable (see [Configuration](#configuration)) |
| `--runs-root` | runs root (default `$BGRL_RUNS`, else the `runs` folder next to the project) |
| `--fresh` | move an existing run aside into `_archived_<stamp>/` and start over (nothing is deleted) |
| `--no-mini-eval` | skip the per-cycle mini-eval for this invocation |
| `--no-dash` | skip the dashboard stage (when `dash.enabled`) for this invocation |
| `--skip-selfplay-first` | train the first cycle on the existing shards |
| `--init-from` | fork a new run from a checkpoint id (`<run>/<step>` or `<run>/latest`) |
| `--init` | what a fork copies from the parent (default `model,refs,snapshot`) |
| `--clock` | a fork keeps the parent's step / epoch / cycle clocks (`continue`, default) or starts at 0 (`reset`) |
| `--rollback-to` | rewind this run to checkpoint `archive/STEP` before running (see [Roll back](#pause-resume-change-fork-roll-back)) |
| `--dry-run` | with `--rollback-to`: print the plan and change nothing |

Exit codes:

- **0:** finished or paused.
- **2:** config or schema refusal.
- **3:** infrastructure failure.

A failing stage stops the run with a one-line reason, and every artifact
stays in place. A failing mini-eval or dash stage only prints a warning
(and logs a `stage_fail` event), because both are diagnostics.

### The dash stage

A cycle is selfplay, then train, then the mini-eval, then (opt-in) the
**dash** stage: the [dashboard's checkpoint jobs](dashboard_reference.md#checkpoint-jobs)
for the cycle's newest checkpoint. It runs while self-play is idle, so it
never competes with the actors for the CPU; for a board game with ~32 min
cycles it adds seconds to tens of seconds.

| Knob | Default | Meaning |
| --- | --- | --- |
| `dash.enabled` | `false` | run the stage after each mini-eval |
| `dash.jobs` | `["probe"]` | the checkpoint jobs to compute |
| `dash.every` | `1` | only on cycles divisible by this |
| `dash.threads` | `4` | CPU thread cap |

All four are FREE knobs: turning the stage on or off never changes what the
run trains on. The stage is CPU only (`CUDA_VISIBLE_DEVICES=-1`, threads
capped), writes to the dashboard's store (`<runs_root>/_dash/<pkg>/`), and
logs to `logs/dash_<cycle:04d>.log`. When a manual `bgrl-dash compute` holds
the job lock, the stage skips that cycle with a note instead of waiting.
Checkpoints a stage skipped (`dash.every`, `--no-dash`, the lock) are
computed later with `bgrl-dash compute RUN --missing`; on a long run
`--stride 4` computes only every 4th archived checkpoint (counted from the
oldest, so a repeat reuses what exists). The default job,
`probe`, feeds the dashboard's Cycling recurrence matrix and return ratio;
its first run builds the probe set from the run's newest shard.

## Run files

Long `--set` lists are easier to keep in a JSON run file next to the game:

```bash
bgrl-run --run-file runs/mg_v5.json --cycles 40
```

```json
{
  "_doc": "v5: adds the long variant at 20%; compare with mg_v4",
  "tags": ["long-variant"],
  "game": "mygame.game:GAME",
  "run": "mg_v5",
  "set": {
    "selfplay.specs": [
      {"family": "base", "gen": "base", "weight": 0.8, "params": {"hand_size": 8}},
      {"family": "long", "gen": "long", "weight": 0.2, "params": {"hand_size": 10}}
    ],
    "selfplay.seating": [
      {"name": "mirror", "weight": 0.9},
      {"name": "vs_greedy", "weight": 0.1, "learner_slots": 1, "others": [{"agent": "bot:greedy1"}]}
    ],
    "selfplay.actors": 8,
    "selfplay.k": 128,
    "learner.targets": "gae",
    "learner.lam": {"win": 0.8, "margin": 0.8},
    "learner.stream_weights": {"win": 1.0, "margin": 1.0},
    "learner.optimizer": "adamw",
    "learner.weight_decay": 0.05,
    "eval.anchors": ["bot:random", "bot:greedy1"],
    "eval.games_per_cell": 16
  }
}
```

This example, a two-player card game with `win` and `margin` streams, does
the following:

- mixes two rule variants;
- puts 10% of the games against a scripted bot;
- trains with GAE (lambda 0.8) on both streams;
- evaluates every cycle against two bots.

| Key | Meaning |
| --- | --- |
| `game`, `run` | as `--game` and `--run` |
| `set` | `{"dotted.path": value}`: each entry is one `--set`, with the value as plain JSON |
| `_doc` | optional text: what the run is for. The dashboard shows it |
| `tags` | optional list of strings, also shown by the dashboard |

Any other top-level key is refused, so a config value outside `set` does
not go unnoticed.

A run file is the same as typing its flags:

- **The command line wins.** `--game` and `--run` replace the file's values,
  and `--set` is applied after the file's `set`. `--run mg_v5b --set
  learner.lr=1e-4` starts a variant of the same file.
- **Everything else stays on the command line:** `--cycles`, `--fresh`,
  forks (`--init-from`) and rollbacks.
- **Resuming** with `--run-file` applies the file to the stored config, under
  the usual [rules for config changes](#knob-classes). So you can edit the
  file between two invocations. An earlier change that you made only with
  `--set` is set back if the file has that key; put lasting changes in the
  file. Resuming without `--run-file` keeps the stored config.
- **The copy.** The driver copies the file to `<run>/run_file.json`, as
  given: command-line overrides are not in it. `config.json` holds the config
  the run uses.

A run file does not hide or enable the GPU. To run on the CPU, set the
devices and hide the GPU (use `-1`: on Windows an empty value deletes the
variable):

```bash
CUDA_VISIBLE_DEVICES=-1 bgrl-run --run-file runs/mg_v5.json --run mg_cpu --cycles 1 \
    --set train.device=cpu --set selfplay.server.device=cpu --set eval.device=cpu
```

In PowerShell, run `$env:CUDA_VISIBLE_DEVICES = "-1"` first.

Test the specs that the file uses before you start a long run:
`bgrl-test --run-config runs/mg_v5.json` (see
[Check and play](guide/04_check_and_play.md#common-options)).

## Pause, resume, change, fork, roll back

- **Pause.** Create the file `<runs_root>/<run>/PAUSE`. Before each cycle,
  the driver checks for it. If it is there, the driver deletes it, prints
  `PAUSED before cycle N` and exits 0, so the current cycle always
  finishes first.
  ```bash
  touch runs/mg_v5/PAUSE                         # bash
  New-Item runs/mg_v5/PAUSE -ItemType File       # PowerShell
  ```
- **Resume.** Rerun the same command. An existing run resumes by default.
  `--cycles` counts the cycles to run now.
- **Change config.** Add `--set` when you resume. The change is recorded in
  `config_history/` and logged as a `config_change` event. What happens
  next depends on the knob's class (below). `bgrl-config diff RUN` shows
  the history.
- **Fork.** `--init-from <run>/<step>` creates a new run from any
  checkpoint. Use a fork for structural changes such as a different model
  size. Rerunning the same command without `--init-from` resumes the fork.
- **Roll back.** `--rollback-to STEP` rewinds the same run to
  `archive/STEP`. Nothing is deleted. These are moved to
  `_rollback/to_<STEP>_<stamp>/` (same relative paths):
  - the later checkpoints;
  - the shards those checkpoints generated;
  - the mini-evals of the discarded cycles.

  `state.json` and the latest pointers are rewritten, and a `rollback`
  event makes the cycle report drop the discarded rows. Shards generated by
  STEP itself are kept, so `--skip-selfplay-first` retrains the next cycle
  on the same data. The config is not rewound; undo a config change with
  `--set`. Use `--dry-run` first to see the plan, and `--cycles 0` to only
  roll back.
  ```bash
  bgrl-run --game G --run mg_v5 --cycles 0 --rollback-to 12000 --dry-run
  bgrl-run --game G --run mg_v5 --cycles 1 --rollback-to 12000 --skip-selfplay-first
  ```
- **Code changes during a run.** Every stage is a fresh process that
  imports the game, so with an editable install an edit reaches the next
  stage of a running run. The driver records a fingerprint of the game
  package and of bgrl in `code.json` (version + a hash of every `.py`
  file). Each stage compares the code it imported with that record and logs
  a `code_drift` event and a WARNING when they differ. A change between two
  invocations is logged as `code_change` and printed. Nothing is refused,
  but the change shows up in the run history. Develop in a copy if a run
  must not see your edits.

## Configuration

A run has one frozen `RunConfig` (`bgrl/runtime/config.py`). Its sections
are `selfplay`, `learner`, `model`, `train`, `eval`, `retention`,
`report`, `gpumon` and `game` (the game's own `config_cls`).

- A **new run** starts from the framework defaults, then applies the
  game's `defaults`, then `--set`.
- A **resumed run** starts from its stored `config.json`, then applies
  `--set`.

### `--set` syntax

`--set dotted.path=VALUE` can be repeated. `VALUE` is parsed as JSON. If
it is not valid JSON, it is kept as a bare string. All overrides are
applied before validation, so knobs that depend on each other can change
together. An unknown path raises a `ConfigError` that names it.

```bash
--set learner.lr=3e-4
--set 'learner.lam={"win": 0.8, "margin": 0.8}'
--set 'eval.anchors=["bot:random","bot:greedy1"]'
--set selfplay.specs.0.weight=0.5            # list items by index
```

### Schedules and curricula

Numeric knobs typed `float | Schedule` take a piecewise-linear schedule
over a run clock (`step`, `epoch` or `cycle`):

```json
{"clock": "cycle", "at": [0, 10], "value": [1.0, 0.5]}
```

Spec and seating entries can schedule their weights (`weight_schedule`).
Spec entries can also schedule generator parameters (`param_schedules`),
which is how curricula are expressed.

### Knob classes

Every config field is declared with `knob(..., cls=...)`. The class
decides what happens when its value changes on an existing run:

| Class | On change | Examples |
| --- | --- | --- |
| `free` | applied at the next stage boundary | most `learner.*`, `selfplay.server.*`, `eval.*`, `train.*` |
| `data` | opens a new **config segment**; the train stage only uses shards of the current segment, unless `learner.cross_segment` is set and the changed fields are declared compatible | `selfplay.specs`, `selfplay.seating`, `selfplay.play.bootstrap`, `game.*` |
| `structural` | refused on resume; fork with `--init-from` instead | `model.*` |

A nested field takes the stricter of its own class and the classes of the
sections that contain it.

### Discovering knobs

```bash
bgrl-config explain                          # every knob: default, class, unit / choices, rationale
bgrl-config explain learner                  # one section
bgrl-config explain learner.refs             # one field
bgrl-config explain --game mypkg.game:GAME   # including a game's defaults and its game.* section
bgrl-config diff RUN                         # a run's config history
```

### Frequently used keys

| Key | Default | Meaning |
| --- | --- | --- |
| `selfplay.actors`, `selfplay.k` | auto | actor processes (physical cores - 2); games in flight per actor |
| `selfplay.target_rows`, `min_games`, `max_games`, `wall_minutes` | - | self-play round quota |
| `selfplay.specs` | `[]` | spec mixture: `{family, gen, weight, params, ...}` |
| `selfplay.seating` | `[]` (mirror) | seating mixture: `{name, weight, learner_slots, others: [{agent} or {pool}]}` |
| `selfplay.server.device`, `train.device` | `cuda` | inference / learner device |
| `selfplay.server.memory_fraction`, `train.memory_fraction` | 0.25, 0.5 | per-process CUDA memory cap |
| `learner.operator` | `neurd` | `neurd`, `ppo_mmd` or `pg` |
| `learner.targets` | `vtrace` | `vtrace`, `gae` or `mc` |
| `learner.lam` | `{}` | lambda per stream |
| `learner.time_unit` | `decision` | what lambda and gamma are counted in: `decision`, `turn` or `game` (see [Long turns](#long-turns)) |
| `learner.stream_weights` | null | advantage weight per stream; null: only the game's first stream moves the policy. The train log and the footer of `bgrl-run` name the streams with no weight |
| `learner.k_shape` | 0 | reward-shaping strength: a number, a schedule, or `{stream: number or schedule}` with 0 for unlisted streams (see [Reward shaping](topics/long_games.md#reward-shaping)) |
| `learner.cap`, `learner.cap_unit` | 64, `game` | most learner rows drawn per game, or per learner seat with `seat` (see [Rows per game](#rows-per-game)) |
| `learner.balance` | `{"mode": "off", ...}` | draw rare kinds of decision more often (see [Rare decisions](#rare-decisions)) |
| `learner.refs` | EMA magnet (alpha 0.05, lag 2000 steps) | reference policies for the KL terms |
| `learner.lr`, `learner.optimizer`, `learner.weight_decay` | 5e-4, `adam`, 0 | optimiser |
| `learner.batch_size`, `learner.steps_per_epoch` | 256, 2000 | epoch size |
| `learner.ratio_tol` | 0.02 | trust-region tolerance on the `pi / mu` drift |
| `model.builder` | `bgrl.nn.trunk:build_reference_model` | model builder `module:fn` |
| `model.dim`, `model.blocks`, `model.heads` | 128, 3, 4 | reference trunk size |
| `model.kernel`, `model.grid_kernel` | 3, `{}` | GridBlock kernel; per grid `{grid: k or [kh, kw]}` (1 on an axis = no mixing along it) |
| `model.aux` | `[]` | aux heads; each `name` must have a target (see [Aux heads](topics/aux_heads.md#aux-targets)) |
| `learner.forward_batch` | 2048 | rows per forward when the snapshot re-scores off-policy games (spans games) |
| `eval.enabled`, `eval.anchors`, `eval.games_per_cell` | true, `["bot:random"]`, 8 | per-cycle mini-eval |
| `retention.keep_shards` | 4 | finished shards kept on disk |
| `report.alarms` | `{}` | cycle-report alarms |

### Rows per game

`learner.cap` limits how many decisions of one game an epoch can train on.
With `learner.cap_unit=game` (the default) all learner seats of a game share
the cap, so long games and games with several learner seats lose many rows.
With `seat`, each learner seat has its own cap. `other_cap` and `phase_cap`
always count per game.

To choose a value, use `seat` and set `cap` near the number of decisions one
seat makes in a game. Do not go far above 256: rows of the same seat and game
share one outcome and are strongly correlated.

**More rows per game means fewer games.** Self-play stops at a row quota
(`selfplay.target_rows`), so when each game yields more rows, fewer games are
played. The round is shorter, but the epoch sees fewer independent outcomes.
For example, in one 3-player run a game had about 175 eligible rows and a cap
of 64 per game kept about 61. With 64 per seat nearly all are kept, and the
same quota needs about 1,800 games instead of 5,100. To keep the number of
games, raise `selfplay.min_games` (or `selfplay.target_rows`). An epoch still
trains on at most `learner.steps_per_epoch * learner.batch_size` rows, so
raise `steps_per_epoch` too if you want to use the extra rows.

A cap drops rows at random, so changing it does not change the share of rare
decisions. For that, see [Rare decisions](#rare-decisions).

The `epoch draw` line of the cycle report shows the effect: the number of
games the epoch drew from, and the share of eligible learner rows it never
drew. In `report.alarms` they are `ep_games` and `disc`; on the dashboard,
`plan.games_drawn` and `plan.discarded_frac`.

### Rare decisions

In many games the most important decisions are rare: a game may have a hundred
ordinary moves and one decision to end the round. Rows are drawn at random, so
such decisions make up a tiny part of every batch and are learned slowly.
`learner.balance` draws them more often. It is off by default. To try it:

```bash
--set learner.balance.mode=log
```

**How it works.** Decisions are grouped by kind: the phase, and the head of the
chosen move. The options inside a head are not separated. Rare kinds are drawn
more often and common kinds less often. Each row gets a weight that cancels
this in the policy loss, so the average update stays the same; only its noise
changes. The estimate for rare decisions gets less noisy, the one for common
decisions a little noisier.

**What stays the same.** The number of rows per game, all caps, the self-play
quota and the cost of a training step. The value head trains on the same
random sample as without balance.

| Key in `learner.balance` | Default | Meaning |
| --- | --- | --- |
| `mode` | `off` | `log` (recommended): large differences in frequency shrink a lot, small ones a little. `temperature`: all differences shrink by the same power. `inverse`: aims at equal shares, with many repeats of the rarest rows |
| `n0` | 1.0 | strength of `log`, in decisions per seat and game. Smaller is stronger |
| `tau` | 0.5 | strength of `temperature`: 0 keeps the natural mix, 1 equals `inverse` |
| `by_seat` | false | also treat each seat as its own kind, for games where the seats play very different roles. Rows move between seats only with `learner.cap_unit=game` |
| `min_rows` | 8 | kinds with fewer rows than this in the window are not drawn more often: repeating a few rows teaches little |
| `weight_cap` | null | largest weight of a row. A cap lowers the noise but favours rare decisions in the average update. null: no cap, no bias |
| `value_rows` | `uniform` | `balanced`: the value head also sees rare decisions more often, with weights that cancel it. Its loss gets noisier, so keep the default unless the values of rare states are poor |

As an example, four kinds of decision with 1000, 100, 10 and 1 rows per seat
and game aim at these shares of the batch:

| | 1000 | 100 | 10 | 1 |
| --- | --- | --- | --- | --- |
| natural (`off`) | 90.0% | 9.0% | 0.9% | 0.1% |
| `temperature`, `tau` 0.5 | 69.1% | 21.8% | 6.9% | 2.2% |
| `log`, `n0` 1 | 47.3% | 31.6% | 16.4% | 4.7% |
| `inverse` | 25.0% | 25.0% | 25.0% | 25.0% |

The real shares stay below the target, for two reasons. Rows are only exchanged
within a game (within a seat with `learner.cap_unit=seat`), so a game without a
rare decision cannot supply one. And the value rows
(`learner.value_rows_per_seat_game`, 12 per seat) are never exchanged. With a
cap per game, keep `learner.cap` well above 12 times the number of learner
seats: if the value rows fill the cap, balance has no effect.

**What to check.** With balance on, the cycle report has a table with one line
per kind of decision, rarest first: its natural rows and share, the trained
rows and share, the range of weights, and `repeat`, the number of draws per
distinct row. The dashboard has the same numbers as `metrics.balance.*`.

- The trained share of rare kinds should be clearly above the natural share.
- If `repeat` is above about 4, the epoch reuses the same few decisions and can
  overfit them: raise `n0`, use `log` instead of `inverse`, or play more games.
- If weights are far above 5, single rows dominate a batch: use a milder
  setting or a `weight_cap`.

### Long turns

With lambda or gamma below 1, credit for the result fades with every decision
between a move and the end of the game. By default each decision counts as one
step. If a turn consists of many small decisions, credit then fades within a
single turn, and it fades faster in turns with more decisions.
`learner.time_unit` changes what counts as a step. It is measured between a
seat's own consecutive decisions:

| `learner.time_unit` | Time between two own decisions | Use it when |
| --- | --- | --- |
| `decision` (default) | always 1 | turns have one or a few decisions |
| `turn` | 0 if both belong to the same turn (`state.turn`), otherwise 1 | turns have many decisions, or their number varies a lot |
| `game` | the difference in the game's own clock | turns differ in length, or you want some fading within a turn. The game must [provide a clock](topics/long_games.md#a-game-clock) |

- It has no effect while lambda and gamma are 1, which is the default unless
  the game or the run sets them.
- **Choose lambda again when you switch.** It now applies per turn (or per unit
  of game time), so the same number looks further ahead than before.
- With `turn`, all decisions of one turn are judged by the same estimate of how
  the game went on after that turn. The credit is not divided among them.
  V-trace still corrects each decision for changes in the policy.
- The result of a finished game counts as received with the seat's last
  decision.

Whether `turn` learns faster than `decision` depends on the game: compare both,
with more than one lambda.

**Discounting.** `learner.gamma` below 1 also lowers the value targets, so
values are then discounted results, not win probabilities. `seat_vector` value
heads always learn the undiscounted result, so `bgrl-run` warns about them when
gamma is below 1.

### Alarms

The cycle report prints an alarm in full when it starts, then one line per
cycle while it lasts, and one line when it ends:

```
  ALARM probe_kl_max: 1.38 (threshold 1)
  still on since c12: probe_kl_max 1.52
  cleared: probe_kl_max (on since c12)
```

The footer of `bgrl-run` says what to read for each alarm that started in this
session. Three learner alarms are on by default:

| Alarm | Default | Fires when |
| --- | --- | --- |
| `probe_kl_max` | 1.0 | the policy moved further than this KL from its snapshot in one epoch |
| `ratio_p95_max` | 2.5 | the 95th percentile of the `pi / mu` ratio of the trained rows is above it |
| `token_std_min` | 0.02 | the trunk made the tokens of a set nearly identical (see [Token distinctness](#token-distinctness)) |

The first two mark unusual epochs, not a limit to tune against: healthy runs cross them
now and then. An alarm that stays on for many cycles while strength falls is
the one to act on (lower `learner.lr`, or set `learner.kl_stop`). Change a
threshold for one run with `--set learner.alarms.probe_kl_max=0.5` (null turns
it off), or for every run of a game in its `defaults`. `report.alarms` adds
alarms on columns of the cycle table, e.g. `{"trunc": [">", 0.2]}`.

Every alarm is logged each cycle it holds. The training dashboard folds them
into one episode per alarm (new, chronic, cleared, acked) and separates hard
failures from soft thresholds; see
[Training dashboard](dashboard_reference.md#alarms).

### Token distinctness

Each epoch, the learner measures on its fixed probe set how different the
tokens of one state still are when the heads read them, per entity set and
grid (`metrics.tokens.<set>` in the epoch event). `token_std` is the spread
between a state's tokens divided by their overall size: 0 means they are all
the same vector, so a pointer head cannot tell its options apart.
`token_std_in` is the same number where the tokens enter the network.

The alarm `token_std_min` (default 0.02) fires when the median state of a set
is below it, counting only states whose tokens entered distinct (input spread
at least 0.1, at least 16 such states). Identical inputs, such as a row of
empty slots, never fire it.

- **It fires:** the network has lost the set. A pointer head on it is then
  close to uniform; a pair head can still choose by its pair features, so play
  may look fine. A `resid_rms` that has grown into the hundreds or thousands
  is a common companion. The reference trunk is built to prevent this: if it
  fires there, check the encoder first.
- **Change or switch it off:** `learner.alarms = {"token_std_min": 0.01}`, or
  `None`.
- **Nothing is reported:** the game has no entity sets or grids, or a custom
  network does not return `token_streams` (see `bgrl/nn/model.py`).

`tools/probe_checkpoints.py` gives the same numbers for the checkpoints of an
older run.

### Inside the trunk

`metrics.trunk.<block>.<set>` has numbers for each block of the reference trunk
on the same probe set. `<set>` is an entity set, a grid or `global`.

| Number | Meaning |
| --- | --- |
| `resid_rms` | size of the stream after the block |
| `resid_growth` | last block only: its `resid_rms` divided by the first block's |
| `self_entropy`, `bridge_entropy`, `relation_entropy` | how evenly a token attends within its set, to the other sets and grids, or to a related set: 1 = evenly, 0 = one token |
| `self_query_diff`, `bridge_query_diff`, `relation_query_diff` | how much that attention differs between tokens: 0 = every token reads the same mix |

They have no alarm. Use them to find the block where things go wrong when
`token_std` falls.

### Policy width

`metrics.policy_width.<phase>.<head>.<width>` has the probability of the most
likely move on the probe set (`p_top`, `p_top_p90`), per number of legal moves
(`2-4`, `5-8`, `9-16`, `17-32`, `33+`, and `all`). `logit_std` is the spread of
the logits over the legal moves. The head `joint` covers all heads together. With the NeuRD operator, `gate_top` is the share of states
whose top move has reached `learner.neurd_beta`. There NeuRD stops raising that
logit directly. Lowering the other moves still raises its probability, so this
is not a cap, but with many legal moves it is much slower. A high `gate_top`
with a low `p_top` in the wide buckets can mean that the gate holds learning
back, or that the policy is rightly mixed: only a comparison run with a larger
`learner.neurd_beta` tells them apart. There is no alarm for it.

## Run directory layout

```
<runs_root>/<run_id>/
  config.json                  the current RunConfig
  run_file.json                copy of the last --run-file (if any)
  config_history/NNNN.json     what each config change replaced
  state.json                   game, schema hash, cycle, next round, config segment, parent (forks)
  code.json                    game / bgrl code fingerprints of this invocation
  segments.json                config segments
  clocks.json                  step / epoch / cycle that schedules see this cycle
  latest.json, latest.prev.json   pointer to the newest checkpoint (+ the previous one)
  archive/<step:08d>/          checkpoint: model.safetensors, refs/<name>.safetensors,
                               learner_state.pt, meta.json, manifest.json
  experience/
    shard_<round:06d>.bgrl.gz          self-play records (.partial while being written)
    shard_<round:06d>.summary.json     round summary
  logs/
    metrics.jsonl              all metrics and events
    <stage>_<cycle:04d>.log    stage output (selfplay, train, mini_eval, dash)
  crash_logs/<round>_<game>_<kind>.json   crash dumps (each contains a replayable GameLog)
  pool_manifest.jsonl          checkpoint-pool draws per round
  eval/<study>/                results.jsonl (ledger) and plan.json; mini-evals are mini_c<cycle>
  PAUSE                        created by you: stop before the next cycle
  _archived_<stamp>/           earlier contents moved aside by --fresh
  _rollback/to_<step>_<stamp>/ what --rollback-to moved aside
```

Beside the run dirs, `<runs_root>/_dash/<pkg>/` is the training
dashboard's store (derived tables, computed checkpoint results and fits,
your dashboard settings, `jobs.lock`); `<runs_root>/_eval/` holds studies
that belong to no single run. Neither is a run: `bgrl-run` never reads
them, and the dashboard never writes into a run dir. See
[the dashboard](dashboard_reference.md#checkpoint-jobs). Its `derived/` part is
about the size of the runs' `metrics.jsonl` files together (the
collector's journal; it grows by about one cycle of log per cycle, not per
refresh) and can be deleted at any time; `computed/` grows with checkpoint
results and study fits until `bgrl-dash gc` prunes it.

The round summary (`shard_<round>.summary.json`, and the `round` event in
`metrics.jsonl`) includes, besides the action mix and normalised entropy
per phase:

- `per_phase`: for each phase, its share of logged decisions, the mean
  number of legal moves, and the mean encode / cell-mapping / engine
  `apply` time per call in ms (`encode_ms`, `cells_ms`, `apply_ms`). This
  is the first place to look when a heavy game is slow: which phase eats
  the wall clock, and whether it is the encoder or the engine.
- `per_role` (games with `role_of`): the learner's mean primary return per
  game role, with an interval.

Every write is atomic: a temporary file, then `os.replace`, retried on
Windows sharing violations. Readers never see partial JSON. Checkpoints
record the framework version, the builder and its config, and a
`weights_hash`. A checkpoint id stays valid after a run directory is
moved or renamed.

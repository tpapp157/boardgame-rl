# 7. Managing runs

[Map](../README.md) · Previous: [6. Reading a run](06_reading_a_run.md) · Next: [8. Self-play setup](08_selfplay.md)

By the end of this chapter you can pause and resume a run, change its
settings, branch it into a new run, and rewind it.
Before this: [5. First training run](05_first_run.md).

**At a glance**

- To resume, rerun the same command. A run continues where it stopped.
- To change a setting, resume with `--set` or edit the run file. Whether
  the change is allowed depends on the setting's **class**.
- `free` settings change at once; `data` settings start a new data segment;
  `structural` settings (the model's shape) are refused: start a new run.
- A **fork** is a new run that starts from any checkpoint, with the same
  model shape; use it to branch an experiment.
- `bgrl-config explain` lists every setting; `bgrl-config diff RUN` shows a
  run's changes.
- Nothing is ever deleted: `--fresh` and `--rollback-to` move files aside.

## Why

Training runs last hours or days, and most experiments are a change to a
run that already works: a lower learning rate after cycle 30, a bigger
model starting from the current one, another variant mix. Doing that by
hand risks mixing data from two settings, or losing the run you started
from. bgrl tracks every change and refuses the ones that would make a run
inconsistent.

## Pause and resume

**Pause.** Create the file `PAUSE` in the run directory. Before each cycle,
the driver looks for it. If it is there, the driver deletes it, prints
`PAUSED before cycle N` and exits with 0, so the current cycle always
finishes first.

```bash
touch runs/mg_v1/PAUSE                         # bash
New-Item runs/mg_v1/PAUSE -ItemType File       # PowerShell
```

**Resume.** Rerun the same command. `--cycles` counts the cycles to run
now, not in total:

```bash
bgrl-run --run-file docs/examples/mygame/runs/mg_v1.json --cycles 10
```

## Change a setting

Add `--set` when you resume, or edit the run file:

```bash
bgrl-run --run-file docs/examples/mygame/runs/mg_v1.json --cycles 10 --set learner.lr=2e-4
```

The change is recorded in the run's `config_history/` and printed above
the next cycle report.

- **With a run file,** resuming applies the file to the stored config. A
  change you made only with `--set` is set back if the file has that key,
  so put lasting changes in the file.
- **Without a run file,** the stored config is kept, plus any `--set`.

### Which settings can change

Every setting has a class:

| Class | On change | Examples |
| --- | --- | --- |
| `free` | applied at the next stage | most `learner.*`, `selfplay.server.*`, `eval.*`, `train.*` |
| `data` | starts a new **config segment**: training uses only games played under the new setting | `selfplay.specs`, `selfplay.seating`, `game.*` |
| `structural` | refused; start a new run | every `model.*` |

A data change keeps training honest: games played under the old variant
mix are not mixed with the new ones. Expect the first cycle after it to
start from fresh games only. `learner.cross_segment` lets training read
across segments when the changed settings are declared compatible.

### Finding settings

```bash
bgrl-config explain                            # every setting: default, class, meaning
bgrl-config explain learner.lr                 # one setting
bgrl-config explain --game mygame.game:GAME    # with mygame's defaults
bgrl-config diff mg_v1                         # what changed in a run, and when
```

The [config reference](../reference/config.md) has the same list as one
page.

### The --set syntax

`--set dotted.path=VALUE` can be repeated. `VALUE` is read as JSON; if it
is not valid JSON, it is kept as a plain string. All changes are applied
before the config is checked, so settings that depend on each other can
change together. An unknown path is an error that names it.

```bash
--set learner.lr=3e-4
--set 'learner.lam={"win": 0.8, "margin": 0.8}'
--set 'eval.anchors=["bot:random","bot:high"]'
--set selfplay.specs.0.weight=0.5            # list items by index
```

In a run file, the same entries go in `"set"` with plain JSON values.

## Fork a run

A fork is a new run that starts from a checkpoint of another. Use it to try
a change without touching the original, such as another variant mix from
the same trained model:

```bash
bgrl-run --game mygame.game:GAME --run mg_v2 --init-from mg_v1/latest \
    --cycles 10 --set learner.lr=2e-4
```

- `--init-from` takes `<run>/<step>` or `<run>/latest`.
- The fork starts from the parent's config at that checkpoint, plus your
  `--set`. A structural change is refused, because the weights are loaded
  exactly; a different model size needs a new run.
- `--init` says what to copy: `model,refs,snapshot` by default; add
  `optim` to keep the optimizer state.
- `--clock continue` (default) keeps the parent's step, epoch and cycle
  counts, so schedules continue; `--clock reset` starts them at 0.

Rerunning the same command without `--init-from` resumes the fork.

## Roll back

`--rollback-to STEP` rewinds a run to its checkpoint `archive/STEP`, for
example when a change made it worse:

```bash
bgrl-run --game mygame.game:GAME --run mg_v1 --cycles 0 --rollback-to 12000 --dry-run
bgrl-run --game mygame.game:GAME --run mg_v1 --cycles 1 --rollback-to 12000 --skip-selfplay-first
```

- `--dry-run` prints the plan and changes nothing; `--cycles 0` only rolls
  back.
- The later checkpoints, the games they produced and their mini-evals are
  moved to `_rollback/to_<STEP>_<stamp>/`. Nothing is deleted.
- The config is not rewound. Undo a config change with `--set`.
- `--skip-selfplay-first` retrains the next cycle on the games kept from
  STEP.

## Start over

`--fresh` moves the whole run directory aside into `_archived_<stamp>/`
and starts a new run with the same id.

## Schedules

A numeric setting whose type allows it takes a schedule instead of a
number: values at points of a run clock, joined by straight lines.

```json
{"clock": "cycle", "at": [0, 10], "value": [1.0, 0.5]}
```

The clock is `step`, `epoch` or `cycle`. The value holds before the first
point and after the last. Spec and seating entries can schedule their
weights (`weight_schedule`) and spec entries their generator parameters
(`param_schedules`); see [Curricula](../topics/curricula.md).

## Editing code during a run

Every stage is a new process that imports your game, so with an editable
install an edit reaches the next stage of a running run. The run records a
fingerprint of the game and of bgrl in `code.json`; a stage whose code
differs logs a `code_drift` warning, and a change between two invocations
is printed as `code_change`. Nothing is refused, but the change shows in
the run's history. Develop in a copy of the game if a run must not see your
edits.

## Reference

- [Config reference](../reference/config.md): every setting with its
  class.
- [Command line reference](../reference/cli.md#bgrl-run): `bgrl-run` and
  `bgrl-config`.
- [Run directory reference](../reference/run_directory.md): where
  checkpoints, history and moved-aside files live.

## Next

[8. Self-play setup](08_selfplay.md): choose what your run plays and
against whom.

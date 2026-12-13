# 11. Dashboard

[Map](../README.md) · Previous: [10. Evaluation](10_evaluation.md) · Next: [12. Rendering and UI](12_rendering_and_ui.md)

By the end of this chapter you can watch your runs in the browser, pick a
checkpoint and compare runs.
Before this: [6. Reading a run](06_reading_a_run.md) and
[10. Evaluation](10_evaluation.md).

**At a glance**

- `bgrl-dash serve --game mygame` opens a local dashboard over every run of
  a game package; `bgrl-dash status` prints the same overview as text.
- It answers three questions: is my run healthy, which checkpoint should I
  keep, and how do these runs compare?
- It only reads runs. Anything that changes a run is a `bgrl-run` or
  `bgrl-eval` command it shows for you to copy.
- The headline strength is the **anchor score** against a fixed bot, which
  means the same in every run; a run's own Elo does not.
- Every chart, column and number has a **(?)** icon that says what it
  measures and how to read it.

## Why

The cycle report shows one run, one cycle at a time. A run's problems
often show only over many cycles: a slow collapse, a policy that goes
round in circles, an alarm that never clears. And the question that
matters most after a few runs is comparative: did the change help? The
dashboard draws every number a run logs over the whole run, side by side
for up to four runs, with the statistics needed to tell a real difference
from noise.

## How it works

The dashboard is a local web server. A background reader re-reads the
runs every few seconds, so pages always show the newest cycle without
slowing the training job. It runs on the CPU.

**Interfaces.** It reads run directories (`metrics.jsonl`, checkpoints,
shards) and evaluation ledgers, and never writes into them. It keeps its
own derived data in `<runs_root>/_dash/<package>/`. A game can declare
names, panels and functions for it in `GameHooks.dash`.

## The minimum: open it

The dashboard needs the `dash` extra ([Installation](../start/install.md#extras)):

```bash
bgrl-dash serve --game mygame        # opens the browser
bgrl-dash status --game mygame       # the same overview as text
```

`--game` is your game package; every module in it is included (or name
one module, `mygame.game`). Runs are read from `--runs-root`, by default
`$BGRL_RUNS`, else the `runs/` folder beside the bgrl checkout. The server
listens on 127.0.0.1 only and prints a URL with a secret key; open that
URL. Leave it open while you train: it refreshes itself.

The **Runs** page lists every run with its last activity, strength
against the anchor bots per table size, and alarms (new ones red, chronic
ones amber). A run's name opens its **Run page**: its settings, events,
alarms and notes.

## Check it

- A run you just started appears on the Runs page within seconds, with
  the status **collecting** until it is read.
- "0 runs" usually means `--runs-root` points at a folder of run files
  (`runs/mg_v1.json`), not at the run directories `bgrl-run` wrote.

## Watching a run

Select one to four runs in the run bar at the top; every chart on a page
shows the selected runs, each in its own color.

| View | Use it to |
| --- | --- |
| Runs | see every run: activity, strength against the bots, alarms |
| Health | read a run's training signals in six areas: strength, data, learner, value, policy, system |
| Strength | follow anchor scores and Elo over training, per table size and role |
| Cycling | see whether the policy goes round in circles |
| Curves | plot any logged metric, split by family, phase or role |
| Pick | rank a run's checkpoints and find the ones tied for best |
| Compare | decide whether run B beat run A, and what differs between them |
| Studies | read tournaments and put runs on one rating scale |
| Gallery | look at chosen positions and what each checkpoint plays there |
| Game | your game's own panels and functions |

**Health** is the place to start when something looks wrong: each area
has a verdict and the charts behind it, and alarm episodes are tinted on
the time axis. **Cycling** needs the dashboard's probe job for each
checkpoint: during training with the dash stage
([chapter 5](05_first_run.md#the-dash-stage)), or afterwards:

```bash
bgrl-dash compute mg_v1 --game mygame --missing
```

## Picking a checkpoint

**Pick** ranks a run's checkpoints on one rating scale and says how many
are statistically tied for best, with each one's chance of being the best
(P(best)). **Confirm the pick** lists the `bgrl-eval match` commands of a
tournament that would separate the tied ones
([chapter 10](10_evaluation.md#picking-a-checkpoint)). Run them; their
studies then appear in Studies and on Pick's list of scales.

When a run's strength fell, the **down from peak** flag on the Runs page
names the checkpoint at the peak: a candidate for a rollback
([chapter 7](07_managing_runs.md)).

## Comparing runs

Tick 2 to 4 runs on the Runs page and press **Compare**. It says what
differs between them (settings, code, game module), then gives a strength
verdict by the method their differences allow:

| The runs differ in | Compared by |
| --- | --- |
| learner, self-play or model settings | games between their checkpoints |
| the encoder or game module, same rules | their scores against shared bots |
| the rules | training dynamics only; strength is not comparable |

It lines up their Health metrics at a matched budget (steps, games or
hours). When the evidence is missing, it prints the commands that would
produce it. Which settings count as rules can be declared
([Dashboard declarations](../topics/dashboard_declarations.md)).

## Common options

| Option | What it does | Use it when | Default |
| --- | --- | --- | --- |
| `--runs-root DIR` | where the run directories are | runs are not under the default root | `$BGRL_RUNS`, else `runs/` beside bgrl |
| `--port N` | the server port | you want a fixed URL | 0: a free port |
| `--no-browser` | prints the URL without opening a browser | on a remote machine | off |
| `--rebuild` | drops the derived store and re-reads every run | the store is corrupt | off |
| `bgrl-dash export` | writes a snapshot of one view as a file | you want to send a view to someone | |
| Notes (Run page) | free-text notes on a run, a checkpoint or a cycle | you want to remember what you saw | |
| Save view | names the current page and its settings | you check a page often | |

## Questions

**Why anchor scores instead of Elo on the Runs page?** A run's mini-eval
Elo is fitted on that run's own checkpoints, so +300 in one run says
nothing about +300 in another, and it drifts as checkpoints are added.
The score against a fixed bot means the same in every run at every step:
1.0 is a fair share at any table size. Elo is still shown, labeled
run-local, and Studies puts runs on one shared scale once they have
played each other.

**Why is the x axis training steps?** Steps (learner updates) mean the
same thing across runs. Cycles differ in length between runs, and wall
time depends on the machine. Every chart can switch to games, cycles or
hours, and a fork's curve continues from its parent's step.

**Why are alarms shown as episodes?** An alarm fires every cycle its
condition holds, so a standing condition would stay red forever and hide
a new problem. The dashboard folds each alarm into episodes: new (red),
chronic (amber), cleared, and new again when the value gets much worse.

**Why can't I put two metrics on one axis?** Each axis has one scale.
Numbers on a shared axis look comparable; Elo from two fits, or a rate
next to a count, are not. Charts that need several scales are stacked
panels with a shared x axis.

**I edited my game's `GameHooks.dash` and nothing changed.** The server
loads the game module once. Restart `bgrl-dash serve`.

> [!NOTE]
> Strength views support `outcome` `"ffa"` and `"coop"`. Team outcomes
> are not implemented; their strength views say so instead of showing
> numbers.

## Going further

- If your game logs its own metrics, or has pass moves or rule variants:
  [Dashboard declarations](../topics/dashboard_declarations.md).
- If your game has asymmetric roles: the role axis needs only
  `GameModule.role_of` ([Players, seats and roles](../topics/players_seats_roles.md#asymmetric-sides)).
- If you want to fit tournaments across runs: Studies, and
  [Tournaments and ratings](../topics/tournaments_and_ratings.md).
- If you want the same analyses in a script:
  [Analysis tools](../topics/analysis_tools.md).

## Reference

- [Dashboard reference](../reference/dashboard.md): every view, chart
  rule, command and file of the store.
- [Evaluation statistics](../reference/eval_statistics.md): what the
  strength numbers measure.
- [Command line reference](../reference/cli.md#bgrl-dash): every flag.

## Next

[12. Rendering and UI](12_rendering_and_ui.md): draw your game and make
its moves clickable.

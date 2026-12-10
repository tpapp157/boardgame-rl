# Training dashboard

[Docs index](README.md)

`bgrl-dash` is a local browser dashboard over the runs of one game package.
It answers three questions:

1. **Is my run healthy?** Last activity, alarms, strength against fixed bots,
   cycling.
2. **Which checkpoint should I keep?**
3. **How do these runs compare?** Two to four runs at a time.

It only reads run directories and evaluation ledgers. It never starts,
stops or changes a run: a command that would (an evaluation, a fork) is
shown for you to copy. It runs on the CPU and is safe to leave open next
to training.

```bash
pip install -e ".[nn,dash]" -c constraints.txt    # the dash extra adds plotly
bgrl-dash serve --game mygame                     # opens the browser
bgrl-dash status --game mygame                    # the same overview as text
```

`--game` is your game package; the runs are read from `--runs-root`
(default `$BGRL_RUNS`, else a `runs/` folder beside the bgrl checkout).
The details of every page and command are in the
[reference](dashboard_reference.md).

## Tutorial: a new game to a picked checkpoint

The flow is: integrate a game, run variants, watch them, pick a
checkpoint, compare runs, note what you saw. The commands use a game
package `mygame` with its `GameModule` at `mygame.game:GAME`.

**1. Integrate.** Write the game ([Game engine](guide/01_game_engine.md)), pass
the conformance kit and make a short smoke run. The dashboard shows the
run straight away; no declaration is needed.

```bash
bgrl-test --game mygame.game:GAME
bgrl-run --game mygame.game:GAME --run mg_smoke --cycles 2
bgrl-dash status --game mygame
```

**2. Declare (optional).** `GameHooks.dash` names your game's metrics,
"do nothing" moves, rules, gallery states and extra panels
([Dashboard declarations](dashboard_reference.md#game-declarations-gamehooksdash)).
Check it against the runs' logged keys:

```bash
bgrl-dash panels --check --game mygame
```

**3. Run variants.** A variant is a run with other config values, or a
fork of a checkpoint. Long `--set` lists go in a
[run file](guide/05_first_run.md#the-minimum).

```bash
bgrl-run --game mygame.game:GAME --run mg_base --cycles 40
bgrl-run --game mygame.game:GAME --run mg_wide --cycles 40 --set model.dim=256
bgrl-run --game mygame.game:GAME --run mg_lowlr --cycles 20 \
  --init-from mg_base/latest --set learner.lr=0.0003
```

What kind of variant it is decides how runs can be compared
([Variants and comparability](dashboard_reference.md#variants-and-comparability)): learner,
seating and model changes play head to head; another encoder compares
through the fixed bots; another rule set compares training dynamics only.

**4. Watch.** Open the dashboard and leave it open:

```bash
bgrl-dash serve --game mygame
```

**Runs** shows each recent run's last activity, its strength against the anchor
bots per table size, and its alarms (new ones red, chronic ones amber).
A run name opens its **Run page**. **Health** groups the training signals
into six areas, and **Cycling** shows whether the policy goes round in
circles. Cycling's recurrence matrix needs the probe job, either during
training (`--set dash.enabled=true` on `bgrl-run`, the
[dash stage](guide/05_first_run.md#the-dash-stage)) or afterwards:

```bash
bgrl-dash compute mg_base --game mygame --missing
```

**5. Pick a checkpoint.** **Pick checkpoint** ranks the run's
checkpoints on one rating scale and says how many are statistically tied
for best. **Confirm the pick** lists the `bgrl-eval` commands of a
tournament that would separate them. Copy and run them; the new studies
appear on **Studies** and on Pick's scale list. The dashboard never runs
them for you.

**6. Compare runs.** Tick 2 to 4 runs in the Runs table and press
**Compare**. It says what differs between them, gives a strength verdict
by the method their comparability allows as one runs x runs matrix (click
a cell for the pair's tables), and lines up their Health metrics at a
matched budget (steps, games or hours). Tournaments that seat both runs
but are not fitted yet are counted, with a Fit button; when the evidence is
missing it prints the commands that would produce it (every table
composition).

**7. Note what you saw.** The Run page's **Notes** card keeps free-text
notes about a run, a checkpoint or a cycle, with a link to the page you
wrote them on. **Save view** names a page you check often, and
`bgrl-dash export` writes a snapshot file to send to someone. Decisions
about the run (stop it, fork it, roll it back) are made outside the
dashboard, with `bgrl-run`.


## The views

| View | Use it to | Reference |
| --- | --- | --- |
| Runs | see every run: status, strength against the bots, alarms; open a run's page | [Runs](dashboard_reference.md#runs-is-my-run-healthy), [Run page](dashboard_reference.md#run-page) |
| Health | read a run's training signals in six areas (strength, data, learner, value, policy, system) | [Health](dashboard_reference.md#health) |
| Strength | follow anchor scores and Elo over training | [Strength](dashboard_reference.md#strength) |
| Cycling | see whether the policy goes round in circles | [Cycling](dashboard_reference.md#cycling) |
| Curves | plot any logged metric | [Curves](dashboard_reference.md#curves) |
| Pick | rank a run's checkpoints and find the ones tied for best | [Pick checkpoint](dashboard_reference.md#pick-checkpoint) |
| Compare | decide whether run B beat run A, and what differs | [Compare](dashboard_reference.md#compare) |
| Studies | read tournaments and put runs on one rating scale | [Studies](dashboard_reference.md#studies) |
| Gallery | look at positions and what each checkpoint plays there | [Gallery](dashboard_reference.md#gallery) |
| Game | your game's own panels and functions | [Game](dashboard_reference.md#game), [declarations](dashboard_reference.md#game-declarations-gamehooksdash) |

Every chart follows the same reading rules (colour is the run, one time
axis per page, splits as small panels): see
[Reading the charts](dashboard_reference.md#reading-the-charts).

Every chart, column and number has an info icon **(?)**: hover or focus it
for what it measures and how to read it (which way is good, a typical
value, a warning sign).

## FAQ

**Why can't I put two metrics on one axis?** Every y axis has one scale
(a probability, a count, Elo on one rating scale, a game's own unit), and
the figures refuse to mix scales. Two numbers that share an axis look
comparable; Elo from two different fits, or a rate next to a count, is
not. Charts that need several scales are drawn as stacked panels with a
shared x axis.

**Why anchor scores instead of Elo on the Runs page?** A run's mini-eval
Elo is fitted on that run's own checkpoints, so 1500 in one run says
nothing about 1500 in another, and it drifts as new checkpoints are
added. The score against a fixed bot (the anchor) means the same thing in
every run of the game and at every step: a fair share is 1.0 at any table
size. That makes it the headline number for "is it getting stronger" and
for comparing runs of different modules. Elo is still shown, labelled
run-local, and Studies puts runs on one shared scale when you have played
them against each other.

**Why a "recent" trend, and what is "down from peak"?** A slope over the
whole run answers "is the end higher than the start?". A run that climbed
for 60k steps and then collapsed still has a positive whole-run slope, so
the cards and the table show the trend over the trailing window (the last
10 cycles or the last 25% of steps, whichever is more); the Strength tab
keeps the whole-run trend beside it as context. A trend needs a steady
slope, though, and a collapse is often a step down. That is what the
**down from peak** flag catches: the rolling median of the last 3 cycles
is more than 3 SE below the best rolling median the run has reached. The
SE includes the run's own cycle-to-cycle swing, so a run that merely
oscillates around a flat level is not flagged; on a flat noisy series the
flag fires in under 1% of cases. When it fires, Pick checkpoint and the
peak step in the flag tell you where to roll back to.

**Why are alarms shown as episodes?** A training alarm fires every cycle
its condition holds. A run with a standing condition (a trust-region
alarm on a run that never stops on KL) would be red forever and hide a new
problem. The dashboard folds an alarm into one episode per run: NEW (red
or amber), CHRONIC (fired in most recent cycles: amber, never red),
CLEARED, and escalated back to NEW when the value gets much worse than its
own history ([Alarms](dashboard_reference.md#alarms)).

**Why is the x axis training steps and not cycles or time?** Steps
(learner updates) are the one clock that means the same thing across
runs. Cycles differ in length between runs and change when a config
changes; wall time depends on the machine and on what else ran. Every
chart can switch to games, cycles, wall hours or active hours, and a
fork's curve continues from its parent's step.

**Why does the dashboard not stop or fork a run?** It is for watching
and comparing. Anything that changes a run is a `bgrl-run` command, so
there is one place that does it and the dashboard can stay open on any
machine without risk.

**The page says "not in this snapshot".** You are looking at an export:
it holds only the view and runs it was made for. Export the other view, or
open the live dashboard.

**I edited my game's `GameHooks.dash` and nothing changed.** The server
loads a game's declaration once (with the game module itself) and keeps
it for its lifetime. Restart `bgrl-dash serve` after editing the
declaration or the functions it names; `bgrl-dash panels --check` always
starts fresh.

**A team game shows no strength numbers.** Strength surfaces read the
GameModule's `outcome`. FFA and coop outcomes are supported; for `teams`
every strength surface says "team outcomes are not supported yet" rather
than show FFA shares that would be wrong.

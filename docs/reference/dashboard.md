# Dashboard: reference

[Map](../README.md) · Guide: [11. Dashboard](../guide/11_dashboard.md)

Everything `bgrl-dash` shows and does, page by page, plus the commands,
the store and the game declarations. Start with
[11. Dashboard](../guide/11_dashboard.md) if you have not used the
dashboard yet.

## Launching

```bash
bgrl-dash serve --game mygame                     # every mygame run under the runs root
bgrl-dash serve --game mygame.variant             # one module only
bgrl-dash serve --game mygame --runs-root D:/runs --port 8765 --no-browser
```

| Option | Meaning |
| --- | --- |
| `--game` | required: a game package (one dashboard per package), a module, or one `module:GAME` as the runtime writes it in `state.json` |
| `--runs-root` | where the run DIRECTORIES are (default `$BGRL_RUNS`, else a `runs/` folder beside the bgrl checkout). Run files are not run dirs: a game folder's `runs/` holding run files and driver logs gives "0 runs" |
| `--port` | 0 (default) picks a free port |
| `--rebuild` | drop the derived store first, so every run is re-read from scratch |
| `--no-browser` | print the URL without opening a browser |

The server listens on 127.0.0.1 only. It prints a URL carrying a launch
secret (`http://127.0.0.1:<port>/?k=...`); open that URL, and the secret
becomes a cookie for the session. Requests from another host name or
another origin are refused. The dashboard reads run directories and never
writes into them. Its own files go to `<runs_root>/_dash/<package>/`, or
`$BGRL_DASH_STORE/<package>` when that variable is set. Ctrl+C stops it.
The page header names the game: the declared `display_name`
([dashboard declarations](../topics/dashboard_declarations.md)),
else the GameModule's `name`, else the package as written (`mygame`).

**First load and refreshing.** The URL prints at once. A background
refresher reads the runs (two at a time) and then re-checks every
run every 2 seconds; pages always show the data it read last, so a page
never waits for a read it did not need. On the first load, a run that has
not been read yet is listed on the Runs page with the status
**collecting** and fills in by itself a moment later. A chart of such a
run waits for its first read (about a second per run of a few hundred cycles; a store
built by an earlier session restores in a fraction of that). The
**Refresh** button asks the refresher to check every run now and shows
what changed. Pages that did not change cost almost nothing to re-check
(the browser revalidates them and the server answers "not modified"
without rebuilding), so auto-refresh is cheap even with many runs open.

**Auto-refresh** (re-read every 60 s while the tab is visible) is on by
default. Once you tick or untick it, your choice is kept in the URL
(`ar=1` / `ar=0`).

**Loading.** A page draws its titles first. Until a chart's figure
arrives, the chart shows a skeleton (axes and gridlines in the rule
colours), with a spinner in its centre after 300 ms, so a fast answer
never flashes one. A chart that is already drawn keeps its figure while
it is re-read.

## The nav

The views are in three groups, with a separator between them:

| Group | Views | For |
| --- | --- | --- |
| Monitor | Runs, Health, Strength, Cycling, Curves | Is my run healthy? |
| Decide | Pick, Compare | Which checkpoint do I keep; did B beat A? |
| Inspect | Studies, Gallery, Game | Tournaments, positions, the game's own panels |

**Pick** is the Pick checkpoint page. The Run page of one run is not in
the nav: open it from any run name.

**Narrow windows.** Below 1400 px the header's controls (Refresh,
Auto-refresh, Copy link, Save view) fold into a **…** menu; the group
labels are hidden, the separators stay. The nav never wraps: when it does
not fit, it scrolls sideways and keeps the open view in sight. Below
1000 px the nav takes its own row, chart and card grids are one column
(Health's small multiples too: the page asks for one-column figures), and
wide tables scroll inside their card, so the page itself never scrolls
sideways. The page is centred at its 1680 px maximum width.

## Keyboard and accessibility

- Every control is a real button, link, checkbox or select: **Tab** moves
  through them, **Enter** / **Space** press them, and a 2 px focus ring
  shows where you are. The active nav link carries `aria-current="page"`.
- **Run bar.** Each selected run is one tab stop. In a one-run view (Pick,
  Cycling, Gallery) the chips are a radio group: **←/→** (or **↑/↓**)
  move the focus run. **Delete** (or Backspace) on a chip removes that run
  from the selection; the **×** is for the mouse. **+ Add run**: type to
  filter, **↓** enters the list, **↑/↓/Home/End** move, **Enter** picks,
  **Escape** closes. With "Group by" on, each group is a labelled group of
  options.
- A **…** menu, a (?) popover and the Save view box close on **Escape**.
  Folds such as "n notes" and "List (n)" are `<details>`: **Enter**
  opens them.
- A table row that opens a run (Runs) takes **Enter**.
- **Charts** are figures named by their card title and described by the
  card's subtitle lines (`aria-labelledby` / `aria-describedby`), so a
  screen reader reads the current values with the chart. The chart toolbar
  appears only on hover and holds two buttons: reset the axes and save a
  PNG.
- **Contrast.** Text is at least 4.5:1 on every background it sits on;
  the outlines of buttons, inputs and chips are at least 3:1
  (`--border-control`). Status is never colour alone: each status has a
  shape and a word. A **new** alarm is a filled ▲ (or ■ when hard) with
  its words in bold; a **chronic** one is a half-filled ◐ in regular
  weight. Compare's comparability classes use their own glyphs (⇄ ◇ ∅ ≈),
  never a status shape.
- **Dates** read one way everywhere: local time, `2026-11-28 23:34`.
- Filter boxes (Runs, Studies, + Add run) have a visible label.
- There is no dark theme yet.

## Selecting runs and run colours

Every page that shows runs has one **run bar** under the header: the
selected runs (1-4), each a chip with its colour, name and status. It is
the legend of every chart on the page, and the only place where runs are
chosen: no page has a run picker of its own. The selection is in the URL
(`r=`), so it stays when you switch pages and travels with Copy link.
With nothing selected, the two most recently active runs are selected. Runs and Studies take no runs and show no bar.

Each page takes a set number of runs:

| Page | Runs | The bar |
| --- | --- | --- |
| Health, Strength, Curves, Game | 1-4 | Every selected run is shown. Click a chip or its × to remove it; add one from the grey chips or **+ Add run**. |
| Compare | 2-4 | The bar is the picker. With one run selected it says "Compare needs 2–4 runs: add 1 more"; adding a run opens the comparison. |
| Pick, Cycling, Gallery | exactly 1 | The chips work like radio buttons: the **focus** run (◉) is shown, the other selected runs stay in the bar greyed as context. Click a greyed chip to show that run instead (`cr=` in the URL); a grey (unselected) chip joins the selection and becomes the focus, replacing the old focus when 4 runs are already selected. |

So going from Health with 4 runs to Pick shows the focus run (the first,
unless you chose another) with the other three greyed; going back to
Health shows all 4 again. The focus is shared by Pick, Cycling and the
Gallery.

**+ Add run** appears when there are more than 6 runs (or when no grey
chip fits). Its search matches run names **and facet values** (what
differs between the runs, as "label=value", so `0.001` or `lr=0.001`
both find a run), seed groups and status words, and it can group the
list like the Runs table (by seed group or by one facet's value). Hover
a run in the list for its facet values.

A run gets a colour when it is first selected, from the colours not
taken in that selection, and keeps it as a preference: whenever that
colour is free in a later selection the run gets it back. The preference
is saved when you change the selection in the run bar. A link or a
default selection only shows the colours and does not save them. Two selected
runs never share a colour. Runs that are not selected are grey
everywhere, including the Runs page.

## Reading the charts

Every chart on every page follows the same rules, so one reading carries
over.

- **Colour is the run.** The run bar is the legend: no chart has a legend
  entry for a run. With 2 to 6 runs on a chart, each run's line ends in a
  label with its name in the right margin. A single-run chart has no end
  labels.
- **Labels sit in the right margin, never on the data.** Run names and
  reference lines (thresholds, the fair-share 1.0, a ceiling, an anchor
  bot) share the margin. When two would collide they are stacked, and a
  thin leader points from each label to its value. A run whose line ends
  early (a fork's parent, a stopped run) is labelled only if there is
  room next to its last value; otherwise the run bar names it.
- **A split is its own panel.** When a metric is split (by table size N,
  phase, family, or metric), each value usually gets its own small panel,
  titled with that value. When up to 3 values share one panel, the dash
  style marks the value: solid, dashed, dotted, in that order (e.g. 3p,
  4p, 5p). A value has the same dash in every run, and the key in the
  card header says which dash is which. With more than 3 values, each one
  gets its own panel.
- **Small panels share a y axis only when that reads true.** Panels of
  one unit share their y axis so they can be compared by eye, unless one
  panel's values would fill less than a quarter of the shared range (a
  count of 3 next to a count of 3,000). Then each panel keeps its own y
  and the chart says "y scales differ per panel". Panels with a fixed
  range (a probability from 0 to 1) always share.
- **Titles start with what differs.** A panel title puts the varying part
  first ("3p · bot:clock"); what all panels share is in the card header.
  A long title wraps onto a second line, and only a very long one is
  shortened in the middle ("…"). Hover a shortened title for the full
  text.
- **One time axis per page.** Every stacked chart on a page covers the
  same x range, so the same step sits at the same place on every chart.
- **x range: all, last 20 or last 50 cycles.** Health, Strength, Curves
  (on a step or cycle axis) and the Health charts on Compare have an
  **x range** control. The window is the last 20 (or 50) cycles of the
  run that reaches furthest on the x axis; every run's points before it
  are dropped, so the y axis fits what is shown. A run that ended before
  the window shows nothing in it. The choice is in the URL (`xr=20`) and
  is shared by these pages; a run with fewer cycles than the window is
  shown whole.
- **Ratios to a target are on a log axis.** The probe KL (as a multiple
  of `kl_target`) and ratio p95 panels on Health use a log y axis, so 0.5x
  and 2x are equally far from the threshold line at 1. The **Ratio axis**
  chips switch to **Linear**, or **Clip p99** (linear, with the y range
  cut at the 99th percentile so one spike does not flatten the rest; the
  panel says so when it clips).
- **Many runs: thinner marks.** With 3 or 4 runs on a chart, checkpoint
  dots are smaller and error bars are 1 px, so one run does not hide
  another.
- **Tints.** A tinted x range is an alarm episode (red HARD, amber SOFT)
  or a stretch out of bounds. Overlapping tints from several runs are
  drawn once, not darker. A tint that would cover more than 80% of the
  chart is left out, and the title says so instead ("above limit on 92%
  of points", "alarm episode over 85% of the range").
- **The event lane says why a curve moved.** A thin row above the panels
  of every chart that shares the x axis (each Health area, Curves, the
  Strength grids, the Health charts on Compare) holds one line per run,
  top to bottom in run-bar order, with a glyph in the run's colour for
  each lifecycle event: config change (diamond), fork (triangle up),
  rollback (x), resume (triangle right), code change (square) and stage
  failure (circle with a red outline). A grid with several columns has one
  strip above each column. On Health, the area's alarm episodes are thin
  bars in the run's line of the lane. Config changes, forks and rollbacks
  of the highlighted runs also draw a faint dotted vertical guide through
  every panel. Hover a glyph, or the guide in any panel, for the event,
  its cycle and step, and the changed config keys. An event logged
  without a step (a stage failure shown as "c86 · step -") sits at its
  cycle's step ("(the cycle's step)" in the hover); one without a cycle
  either is counted as **unplaced (n)** above the lane's right end, and
  hovering that text lists them. On Curves with x = games or wall time,
  an event sits at the last logged cycle at or before its step; a
  schedule x has no lane. The Run page keeps its own, larger lane.
- **Hover reads one x across everything.** Hovering a chart shows one box
  for that x: a header with the metric and the step (or cycle), then each
  run's value. A vertical line marks the same x on every other chart of
  the page.

## Runs (is my run healthy?)

The landing page. The top strip has a **card** for each of the 3 most
recently active runs. Below it, a **table** lists every run in the game
package. The dashboard shows when a run was last active; it does not
guess whether the run is still running.

A run the dashboard cannot read (for example a corrupt `state.json`, or an
error while its tables or strength are built) does not break the page. It
stays listed with a red-outlined **collect failed** chip on its card and
row; hover the chip for the error and how old the data shown is. The run
keeps its last good data, sorts first, and its Run page lists the full
message first among its warnings. The other runs are not affected. The
server log has the traceback, `bgrl-dash status` lists such runs at the
end, and the run is read again when its files change (or after 30 s).

### The card

| Field | What it means |
| --- | --- |
| colour edge | The run's alarm light: red for an active HARD alarm (abandoned games, a stage failure, GPU spill), amber for a NEW soft alarm. Chronic soft alarms never turn it red. The run bar shows the same light after each run's name. |
| square before the name | Empty unless the run is selected in the run bar; then it is filled with the run's colour in every chart. |
| `c90 · step 182k` | The last logged cycle and training step. |
| last cycle … ago (typical …) | Time since the last cycle's round started, and the run's typical cycle length (the median of its last 10 cycles). A first number much larger than the second means the run has stopped or is stuck. |
| Strength | Fair-share scores (1.0 = a fair share at any table size) for each player count N, in two designs. **1 learner vs bots** is the learner in one seat against bots (from the round events, `per_entry.vs_bots`, multiplied by N). With several N in self-play this is one pooled row, "pooled N", divided by the same cycle's mirror share (all-learner games, whose mean seat share is the fair share E[1/N] of the run's table-size mix); this assumes the vs-bots games follow the self-play N mix. Without mirror games the pooled row is a raw share and has no 1.0 line. **`<bot>` vs learners** is one bot against N-1 copies of the newest checkpoint (from the `mini_c*` ledgers), shown as the learners' share. The bot is the strongest anchor: the one with the lowest learner scores, because a weak bot's series sits at its ceiling. Hover the heading to see the other anchors. Next to each score: its 95% CI and the **recent trend**: the Theil-Sen slope over the last 10 cycles or the last 25% of the run's steps, whichever is more. **↑ up** / **↓ down** appear only when the slope's CI excludes 0; otherwise you see "~ flat". "at ceiling" means the series is saturated. A CI never leaves [0, ceiling]: a cycle in which every game was lost (or won) gets a Wilson interval instead of [0, 0]. |
| ▲ down from peak | The **drawdown flag** (amber): "down from peak at 12k: 0.09 → 0.01" means the rolling median of the last 3 cycles of the headline series is more than 3 SE below its best rolling median, reached around checkpoint 12k. A median of 3 ignores one bad cycle, so at least 2 of the last 3 cycles must be low. The SE counts the series' own cycle-to-cycle swing as well as the evaluation noise, so a run that oscillates around a flat level is not flagged. Hover it for the gap, its CI and how many SE it is. It raises no alarm; it is the number to look at before deciding to roll back. |
| Elo … · run-local | The mini-eval Elo (the latest refit), as a rolling median of the last 5 checkpoints with its IQR. Each run has its own Elo scale, so never compare this number across runs. |
| Stability | The instability ratio of the anchor score: the SD of its cycle-to-cycle changes divided by √2 and by the median within-cycle SE (first differences, so a learning curve does not inflate it). Below 1.5 it reads "≈ noise", from 1.5 to 3 "moving", and above 3 "oscillating" (the policy changes more from cycle to cycle than evaluation noise explains). |
| Alarms | `n new · n chronic (n acked)`, with the alarm episodes listed below (state, onset cycle, current and worst value as a multiple of the threshold). Hover a line for the cycle report's "what to read" hint. A "trust region: monitored only (kl_stop off)" badge means trust-region alarms fire but `kl_stop` is off. |
| GPU | Shared GPU memory (the spill into system RAM) in the latest sample, against the run's baseline (the median of its first 3 cycles). ■ means the peak went more than 200 MB above the baseline. |
| Per role | Only for a game with `role_of` ([Roles](#roles-asymmetric-games)): one cell per game role for the headline bot at the smallest N with per-role scores, "per role · 2p · vs bot:x". Each cell is the role's fair share × N with its CI, the recent-trend arrow and the drawdown flag, next to the **role's** fair share (its self-play share × N, or 1.0 when that is not logged). At 2 players this is the learner among bots per role; at more players, the newest checkpoint's seats of that role against one bot (hover the row). |
| Since last look | What changed since you last pressed **mark seen**: new cycles, a new best candidate (the top checkpoint of the latest refit) and new alarms. Refreshing the page does not count as a visit. The marker is stored per run in `user/dash.json` (`last_seen`). |

### The table

| Column | What it means |
| --- | --- |
| Run | The first column; it stays in place when the table scrolls sideways. It holds the **Compare tick box** (always visible), the colour square (filled only for a run selected in the run bar) and the name. Click a row (or its name) to open its Run page. |
| Cycle, Step, Games | The last cycle and step, and the sum of games logged per cycle. |
| Last update | The newest activity: an event, the metrics log or a stage log. |
| Fair share · … | The headline score: 1 learner vs bots, or failing that the anchor bot vs learners at the run's first N; coop games show the mean return. There is **one column per quantity**: "Fair share · 1 learner vs bots" and "Fair share · bot:x vs learners" are different numbers and never share a column (a run shows "–" in a column it has no score for). Every cell carries its **N cue**: "pooled N" (one share normalised over the run's table sizes) or "3p" (tables of three). Next to the score: the 95% CI, an arrow only when the recent trend is significant, "at ceiling" for a saturated series, ▲ **down from peak** when the drawdown flag is set (hover it for the peak step and values), and a sparkline of the last 12 evaluations with a dot at the newest value and its **min–max** written beside it. Hover the header for the unit. |
| Alarms | As on the card; hover for the one-line summaries. |
| GPU shared peak | The largest shared-memory sample over the last 10 logged cycles (the column is hidden when no run has samples). |
| Notes | Data-quality warnings as a collapsed **n notes** chip. Open it for one plain line per warning ("a per-game breakdown has only one group, so it splits nothing"); the (?) next to a line holds the technical text and the fix. |

**Many runs: filter and group.** Above the table, a **filter** box keeps
the runs whose name, facet values ("lr=0.001"), seed group, parent or
tags contain the typed text ("1 of 12" beside it); while text is
typed every match shows, even inside a closed group.
**Group by** groups the rows by seed group (replicates; a run without one
is under "no replicate") or by the value of one facet that differs
between the runs (e.g. "lr = 0.001"). Click a group's header row to fold
it. The filter (`rf=`) and the grouping (`rg=`) are in the URL; the
folded groups are remembered in this browser. The run bar's **+ Add run**
list uses the same grouping.
| Tags | `run_file.json` tags (hidden when no run has any). |
| Pin (on hover) | A pinned run stays at the top of the table (`user/dash.json` `pinned`). The pin button shows when you hover a row, and always on a pinned run. |
| What differs (toggle) | The facets of the listed runs: one column per thing that differs, module first, then encoder, model, self-play specs, rules, learner, seating, evaluation (see [Variants and comparability](#variants-and-comparability)). A value ending in `*` changed after the run started training. Hover a header for its group. |
| Seed groups (toggle) | Runs equal in every facet apart from seed keys (replicates). When no configuration has a replicate, the toolbar says so once ("one seed per configuration"). |
| Lineage (toggle) | The fork parent (`run/step`). |

Runs the dashboard cannot read come first, then pinned runs, then the
rest; within each, the most recently active first.

Columns that are the same on every row are not repeated: they become a
one-line caption above the table, e.g. "all: 0 new · 2 chronic
alarms". A warning that every run has is said once, as the
"every run: n notes" chip next to that caption; the Notes column then
only holds a run's own warnings. With fewer than 8 columns the table is
only as wide as its content. Tick 2-4 runs in the Run column; the button
reads **Compare (select 2-4)** until two are ticked, then **Compare (n)**.

## Run page

Click a run's name (or its row in the Runs table) to open its **Run
page** (`#v=run&run=<id>`). It does not change the run selection and is
not a tab. From top to bottom:

- the run's status, cycle and step, games, last cycle vs its typical
  length, its fork parent (a link to the parent's Run page) and module;
- a **health strip**: one cell per Health area with its status and the
  same one fact as the Health matrix (see [Health](#health)), never cut
  short; hover a cell for the full line, click it to open that area of
  Health for this run alone;
- **Strength**: the fair-share scores per table size N and design (an
  arrow only for a significant recent trend; "at ceiling" when saturated;
  ▲ "down from peak" on every series whose drawdown flag is set, with the
  headline series' full "down from peak at <step>: <peak> → <now>" line
  below the table), the stability ratio and the refit Elo rolling median
  (run-local scale);
- a **synthesis line** when the data call for it: "large per-cycle policy
  moves AND strength oscillation: the trust region is the first suspect
  (kl_stop off)". It shows when a strength series' instability is above 3
  AND probe KL is above 3× kl_target (now, or as the worst / current
  value of an active probe-KL episode). Hover it for the inputs;
- **Alarms**: active episodes with what to read, the cleared count, the
  number of escalations over the run, and the kl_stop badge;
- **Recent checkpoints**: the newest 8 in the index with step, cycle, a
  short weights hash, whether the file is present (or pruned), when it was
  written, and its refit Elo with CI;
- **Since last look** (with Mark seen) and the data-quality warnings, in
  plain words with the technical text and the fix behind (?);
- **Events**: the event lane. Below it, a folded **List (n)** names every
  lifecycle change in words, newest first: fresh start, fork, config
  changes with the keys that changed, new segments, code changes,
  rollbacks, stage failures. An event logged without a step is listed at
  its cycle's step ("(the cycle's step)"), as on the lane; one with
  neither a step nor a cycle is listed apart under **Unplaced (n)**. The
  list's open state is kept in the URL (`evl=1`);
- **Notes** and **Replays** ([below](#notes-saved-views-and-replay-links)).
  With no note yet, the Notes card is one line with an **Add a note**
  button that opens the form.

## Health

The Health tab answers "is this run healthy?" in one screen. On top is a
**status matrix**: one row per selected run (the run bar), one column per
area (Strength, Data, Learner, Value, Policy, System). Each cell shows the
status shape and colour and **one fact**, written out in full (it wraps
rather than being cut):

- not OK: the worst measure against its threshold, e.g. "probe_kl_max
  0.317 (limit 0.1)" ("floor" for a lower bound), "+1 more" when several
  alarms are active (hard first, then new, then standing, then the largest
  ratio); for Strength, the family-gated verdict (below);
- OK: Strength's Elo headline (below), else the area's first current
  value ("682 games/min", "resolved 100.0%").

Everything else (the other values and the status words, such as
"standing violation, not noise: probe_kl_max 10×") is in the area's
subtitle below the matrix; hover a cell for that full line too.

**The Strength headline** is the refit Elo's **rolling median** over the
last 5 rated checkpoints with its IQR, "median +528 (IQR +487–+554, last
5)" (fewer checkpoints: "last 3"). It is never the newest checkpoint's
Elo: one checkpoint's rating swings by more than the run moves between
cycles.

**When is Strength amber?** Only when the run's **primary series** is
down (its recent trend is down, or its drawdown flag is set), or when a
series is down with a Benjamini-Hochberg **q < 0.05** over all the run's
anchor series. The primary series is the learner among bots at the
most-played N (most games). Without one, it is the strongest bot vs
learners at its most-played N. Otherwise the cell stays OK (its fact is
the Elo headline) and the area subtitle names the subjects and the chance
count, for example "median +528 (…) · Elo flat · bot:clock
4p down · 1 of 10 series down (expected by chance: 0.25)". The expected
count is n × 0.025, the chance that a 95% interval of a flat series falls
below 0. Before this rule, any one of ~10 series trending down turned the
cell amber, which happens to about one healthy run in five.

Below the matrix are the charts of **one area at a time**. The worst area
opens first; click a matrix cell or a column head to switch (`ha=` in the
URL). The **More health** button under the matrix opens the fold that has
no column. An area whose series are all within bounds and
constant is one line ("All within bounds and constant: resolved % 100% ·
…") with sparklines instead of charts. Switch x between `step` (default)
and `cycle`.

| Area | Sub-panels (one scale each) |
| --- | --- |
| Strength | the headline score per N only: the learner-among-bots fair share when logged, else the fair share against the strongest bot. The other anchors and the Elo are on the Strength page |
| Data | resolved %, truncated share per N (`1 − per_family.resolved`, games-weighted over a table size's families; N per family from `selfplay.specs.<i>.params.num_players`), window coverage p10, shortfall rung, **median game length per N** (`per_family.median_len`: the learner seats' logged decisions per game), and **seat share × N per N** (1 = a fair seat) for every key the game declares with label kind `per_seat_share` in `GameHooks.dash` (no sub-panel otherwise): dots with the Wilson 95% interval over that size's games in the cycle, a rolling median, and the game count in the hover. With `role_of`, **win share × N per role** (self-play; 1 = an equal share): one sub-panel per game role, runs overlaid, Wilson band, one level per role · family when the run trains several families; above 4 roles a role × cycle heatmap under the area instead ([Roles](#roles-asymmetric-games)). Also **game length p90 / p10** (`per_family.p90_len / p10_len`) and the **tie share** (`per_family.tie_frac`: finished games whose best result is shared; not logged for cooperative games) per N |
| Learner | probe KL as a multiple of `kl_stop.kl_target` (the subtitle says whether kl_stop is on), ratio p95, **ratio p05** (`ratio.p05`: the low tail of π/μ; near 0 means stale or over-tempered rows), sign agreement, magnet KL, effective lag, **token distinctness** (`metrics.tokens`: the least distinct entity set or grid; see [Learner diagnostics](../topics/learner_diagnostics.md)) |
| Value | held-out BSS per probability stream, **BSS early vs late in the game** (the mean of progress deciles 1-3 and 8-10 of `held_out.<stream>.bss_by_decile`), explained variance per real stream, and the **value bias** mean(v − y) per stream (`held_out.<stream>.bias`, in the stream's scaled units; explained variance does not see a constant offset). Under the charts: the **reliability** panel (latest epoch, 10 equal-width forecast bins, observed vs forecast with the diagonal). On the Curves page: the bias per table size and per game role (`bias_by_n`, `bias_by_role`) and `bss_stratified`, the BSS against the mean outcome of the row's (table size, role) group. The pooled BSS of a run with mixed table sizes includes free skill from the base rates 1/N; the stratified one does not |
| Policy | normalised entropy per phase (with the entropy floor when set), action-mix total variation to the previous cycle per phase, and **vs previous checkpoint (fair = 1)** per N > 2 (see [Strength](#strength)); when the upper end of the 95% CI is below 1 at 3 or more evals in a row, the sub-panel title says "below 1 for k evals" and the Policy cell turns amber |
| System | games / min per self-play round minute and per **cycle wall minute** (the time between consecutive epoch ends: self-play + train + eval + start-up), **mean inference batch size** per forward (`perf.server.items / forwards`; else the `perf.server.fill` histogram), **sample reuse** (value presentations per seat-game), GPU dedicated MB, GPU shared MB with the baseline and the spill line (baseline + 200 MB). Under the charts: **wall time per cycle by stage**, a stacked bar of self-play, train, eval, dash and "other" (the rest of the cycle wall: start-up). Eval and dash come from the driver's `cycle_time` event; a bar runs from epoch end to epoch end, so it holds the eval and dash stages that followed the previous epoch. Cycles without that event (older runs) count both under other |

Every win-share hover (the Strength headline, vs previous, seat share)
shows the number of games behind the point. When the runs on one Value
chart train on different spec mixes, a note says "Not comparable across
data distributions": a 3p-only run and a 3/4/5p mix have different base
rates, so their BSS differ for reasons other than the value head. A
game's Health panel that only shows `per_seat_share` keys is not promoted
any more (the Data area draws them); it stays on the Game tab.

- **Sub-panels.** Up to 4 sub-panels stack; more form a grid of equal
  panels. With several runs, the levels of a series (e.g. phases) are dash
  styles named in the card's key; past 3 levels each gets its own panel.
- **Subtitles.** Each area has one line per run with its current value and
  a status word. *hard* (red square) means an active HARD episode. *new*
  (amber triangle) means a new or escalated episode. *chronic* or *acked*
  (grey) episodes are listed but never turn red. A chronic episode whose
  worst or current value is more than 3× its threshold stays amber:
  "standing violation, not noise: probe_kl_max 18×".
- **Thresholds** are a dashed line; only the stretches where a series is
  out of bounds are tinted, and a series out of bounds almost everywhere
  says "above limit on N% of points" in its title instead. The
  run's logged alarm threshold is used first, then
  `learner.alarms.<name>`, then the framework defaults (probe KL 1.0,
  ratio p95 2.5, token distinctness 0.02). `report.alarms.res` draws on resolved %.
- **Episodes** of a cell's alarms tint their x range, red for HARD and
  amber for SOFT. An alarm with its own sub-panel tints that sub-panel.
  Others, such as `stage_fail` and `abandoned`, tint the whole cell.
- **One time axis.** Every area has the same x range, so switching areas
  keeps your place in time; zooming x in one sub-panel zooms all of them.
- **More health** (the button under the matrix): median loss parts, grad norm
  p99, per-phase ms (encode + apply + cells). Sample reuse moved to
  System.
- **Empty cells** say why and what fills them. The in-window vs
  fresh-set gap is computed by the [value job](#value-job) and drawn on
  the [Gallery](#gallery). A passive share appears
  once the game labels one.

### Glossary

The **Glossary** button next to the Health title explains the
abbreviations the subtitles use. Each entry is the first sentence of its
metric key's help, the same text the Curves picker shows for that key:

| Term | Key | Meaning |
| --- | --- | --- |
| kl_stop | `kl_stop.kl_target` | the trust region that ends a training epoch early once the probe KL passes kl_target (mode 'off': monitored only) |
| BSS | `held_out.<stream>.bss` | Brier skill score of a probability head vs the base rate on held-out rows |
| EV | `held_out.<stream>.explained_variance` | explained variance of a real-valued head on held-out rows |
| rung | `plan.rung` | the step of the self-play shortfall ladder taken this round (0 = the planned games arrived) |
| coverage p10 | `derived.window_coverage.p10` | 10th percentile, over the shards in the window, of the share of each shard the learner sampled |
| magnet | `metrics.ref_kl` | KL from the policy to its magnet, the reference policy the regulariser pulls towards |

## Strength

A run's strength is read from its own logs, in views that never share an
axis:

- **Refit (default).** The latest mini-eval refit rates every checkpoint
  of the run in one fit. The title says which one ("refit @ c109").
  Compare checkpoints within one refit. Every new cycle refits, so values
  from different refits are on different scales.
- **As estimated at the time** (the toggle). Each eval's newest
  checkpoint, as rated then. It shows what the run reported live. The
  pool and its anchoring have moved since, so an old checkpoint's as-of
  value differs from its refit value.
- **Anchor scores.** Fair-share scores against fixed bots. A **dot plot**
  of the latest scores comes first: one row per (anchor, N), one dot with
  its 95% CI per run in the run's colour, the dotted line at 1.0 (a fair
  share); a row at its ceiling says "(at ceiling)". The full **summary
  table** sits below it, folded ("Full table: …"; it stays open while
  `sa=1` is in the URL): one row per (anchor, N, design), and per run the
  current value with its CI, the **recent trend** (an arrow only when
  significant) followed by the whole-run trend as context ("(whole run:
  up)"), the ▲ **down from peak** flag with its peak step and values, and
  the instability ratio. Below it a **grid** of charts: one row per
  anchor (bots vs learners first, the learner among bots last), one column
  per table size N; the panels of one design share their y axis, empty
  cells stay empty. A series at its ceiling in every selected run is not
  charted; one line lists them ("At ceiling (not charted): bot:random · 3p
  …"). 1.0 is a fair share at any N, and the dashed line is the ceiling
  (N/(N−1) for bots vs learners); both are labelled in the right margin.
  These are the numbers to compare across cycles and runs. See
  [Evaluation statistics](eval_statistics.md#over-the-course-of-a-run).
- **Context gap** (runs that play one table size N): the learners' fair
  share as N-1 clones against the strongest bot MINUS the fair share of
  one learner among bots, at the same checkpoint. 0 means the policy does
  as well alone among bots as with copies of itself. A gap that grows
  while the learner-among-bots score falls suggests the clones help each
  other (or play a style that only works against themselves) rather than
  getting stronger. Error bars combine the two scores' intervals
  (Newcombe); it raises no alarm. A run whose learner-among-bots share is
  pooled over N has no per-N gap.
- **Score vs the previous checkpoint.** Is the newest checkpoint better
  than the one before it? For N > 2 the mini-eval plays games with N-1
  seats of the newest checkpoint and 1 seat of the previous one; the panel
  shows the newest seats' fair share × N per table size (1.0 = as strong,
  the dashed ceiling N/(N−1) = it won every game), runs overlaid, with the
  games and the predecessor's step in the hover. "below 1 for k evals in a
  row" in a panel title means the upper end of the 95% CI was below 1 at
  each of the last 3 or more evals: the run is getting worse, not noisy.
  **Rank score** panels follow for N > 2 when the mini-eval logged one:
  how often a seat of the newest checkpoint finished ahead of the previous
  one's, a tie counting half. There 0.5 = even, so it has its own axis; it
  uses every finishing place, while the fair share counts only wins. See [10. Evaluation](../guide/10_evaluation.md#more-than-two-players).
  **2-seat runs** show the score the mini-eval logged, one panel per run
  (0.5 = even).
  **Coop runs** show the mean primary return instead of Elo.
- **Per role** (games with `role_of` only): anchor scores split by game
  role, with a per-role summary table. See
  [Roles](#roles-asymmetric-games).

**Why dots, not lines.** Each checkpoint is an independent estimate with
its own 95% error bar, which is measurement error. Joining the dots would
suggest that values between them were measured. Variation across
checkpoints is drawn differently: a rolling median (window 5) and a
shaded rolling IQR labelled **checkpoint spread**. Nothing on this tab is
smoothed, and the page's EMA never applies to it. The bots of the refit
are labelled horizontal lines. A trend word ("up" / "down") appears only
when its interval excludes zero. An instability ratio well above 1 flags
a policy that moves from cycle to cycle. A series pinned at its ceiling
is marked *saturated* instead.

**Pooled over N.** For a run that trains on several table sizes, this tab
shows the Elo pooled over them. The title says "pooled over N (3, 4, 5)".
The per-N Elo is in the cycle report and in the `eval` event
(`ratings_by_n`), and the Studies tab refits the mini-evals per N. The
per-N anchor scores are computed from the `mini_c*` ledgers by the
dashboard.

## Roles (asymmetric games)

A game that declares `GameModule.role_of(spec, seat)` has **roles**: the
side or faction a seat plays. Everywhere in the dashboard, "role" means
this game role. (The learner / other split of training rows is a different
dimension, `row_role`.) A game without `role_of` shows none of what
follows.

- **Curves.** Self-play's per-role results are the keys
  `per_role.result_mean` and `per_role.games` with the dimension `role`;
  split by role to see each side.
- **Strength, per role.** For each bot and table size N, the newest
  checkpoint's seats of ONE role against the bot score fair share × N over
  the games where it held that role (the dashboard maps the mini-eval
  seats to roles with `role_of`). Small multiples: one row per (bot, N),
  one column per role, runs overlaid in their colours. The dotted line is
  the **role's fair share**, which is not 1.0 in an asymmetric game: the
  role's self-play share × N in the same cycle (what an equally strong
  opponent leaves a seat of that role), or 1.0 when the run trains several
  N or did not log per-role results; the line's key says which
  ("self-play" or "equal"). Above the line
  the checkpoint beats the bot by more than the side's advantage explains.
  At 2 players a role's series is also the learner among bots per role.
  The per-role summary table above the charts gives each series' latest
  value, CI, fair share, trend and drawdown flag. With more than 4 roles
  the panel is one heatmap per (run, bot, N): role × cycle, the score
  divided by the role's fair share, on a diverging scale centred on 1.
- **Runs card.** A **per role** row: the headline bot's per-role scores at
  the smallest N ([The card](#the-card)).
- **Health, Data.** Win share × N per role from self-play: 1 = an equal
  share, so a role that stays above 1 is the side the game (or the current
  policy) favours. One sub-panel per role, runs overlaid, a Wilson band on
  each cycle's games; a run with several families splits each role by
  family. More than 4 sub-panels (roles, or role × family): a role ×
  cycle heatmap per run (diverging, centred on 1) under the Data charts.
- **Studies.** See [A study's page](#a-studys-page): **Faction balance**
  instead of the rotation check when every seat plays one fixed role, and
  the results per role and entrant.

Roles never take the seat colours of the game's boards: in every chart
the colour is the run, and the role is the panel (or the heatmap row).

## Cycling

In complex games self-play often cycles: the policy swings between
conventions and each swing reverts within a cycle or two. The Cycling tab
looks for that in what the run already logged. It needs no jobs. It shows
one run of the selection: the focus chip marked ◉ in the run bar (the
other selected runs are greyed); click a greyed chip to switch.

**Oscillation ranking.** One row per series: every anchor score and every
`game_diag` key (tick *per family / split series* to add the per-family
and per-split versions; splits whose only value is `None` are left out).
**Findings come first**: the series read as oscillating or drifting,
confirmed readings before tentative ones, the strongest evidence (how far
the lag-1 CI clears 0) first. The rest (noise-like, constant, too short)
are folded under "n series look like noise…". The # column numbers the
rows as shown.

| Column | How to read it |
| --- | --- |
| lag-1 | Lag-1 autocorrelation over the cycles. **Below 0**: a high cycle tends to follow a low one, so the series zigzags. This is the signature of alternating best responses. **About 0**: noise. **Above 0**: slow drift. It needs at least 4 cycles. |
| 95% CI | A moving-block bootstrap interval for lag-1 (shown from 8 cycles). |
| q | The Benjamini-Hochberg q-value of the lag-1 test over **all series of the run**. The p-value comes from a permutation null: the cycles are shuffled 999 times. With ~25 series, one 95% CI below 0 is expected by chance. At 45 cycles the block bootstrap CI covers a true lag-1 of 0 only ~90% of the time, so its own verdict is too eager. The permutation test holds its 5% level. |
| reading | *oscillating* when the CI is below 0, **q < 0.1** and lag-1 ≤ −0.1; *drifting* when the CI is above 0, q < 0.1 and lag-1 ≥ 0.1; otherwise *noise-like*. A row whose CI cleared 0 but whose q did not says so in the reading's tooltip. With no CI yet, a `?` marks a tentative reading. |
| swing | Relative SD (SD / \|mean\|, capped at 1) × max(0, −lag-1), two significant digits; "–" when 0. It orders the folded rows. |
| range, recent cycles | Smallest .. largest value (both with the same number of decimals), and a sparkline of the last 120 cycles. |

The volatility index SD / \|lag-1\| (sign of lag-1 kept) is in the lag-1
cell's tooltip: it is in the key's own units and grows without bound as
lag-1 nears 0, so it does not compare across rows.

Example: a game diagnostic such as a first-seat win rate that moves between
0.19 and 0.75 with lag-1 −0.26 (CI −0.45 to −0.04) ranks first: the seat advantage
swings back and forth between cycles.

**Anchor scores: instability.** For each anchor score, the instability
ratio is the SD across cycles divided by the median within-cycle standard
error. About 1 means the movement is measurement noise. Well above 1
means the policy itself moves between cycles. lag-1 then tells which way:
negative means it oscillates, positive means it drifts. A series pinned
at its ceiling is marked *saturated* and gets no ratio. The ratio is
shown as a small bar in its unit, "× noise SD" (the tick marks 1, the bar
is full at 8), and its **Reading** sits on one ordinal scale, drawn as a
legend above the table, each step darker: **noise** (below 1.5) <
**drift** (more than noise, lag-1 above 0.1) < **moves more than noise** <
**oscillating** (3 or more with lag-1 below −0.1). The chart below
shows each anchor score with its CI. A ringed point is a **significant
turn**: the score moved by more than 1.96 combined standard errors into
it and back out of it.

### Probe records: recurrence, return ratio, contested states

The anchor scores show *that* a run oscillates; the second half of the tab
shows *how the policy itself moves*, from each checkpoint's policy on a
fixed set of logged states, the **probe set**.

**Probe records.** The *probe* [checkpoint job](#checkpoint-jobs) runs every
archived checkpoint once on the probe set (CPU) and stores its policy over
the legal moves, entropies and values. The card says how many checkpoints
have a record; **Compute N missing** starts the job in the background and
the page fills in when it ends. On a long run, **Compute every 4th
checkpoint (n)** computes only every 4th archived checkpoint, counted from
the oldest so a later click reuses what exists; it is shown when it does
less than "all missing" (or run the command shown, `--stride 4`;
`dash.enabled=true` computes each new checkpoint during training). The
probe set is the run's own `probe/` when it has one, otherwise the
dashboard builds one **once** from the run's newest shard: 256 states split
evenly over the game's phases, kept in the dashboard store and shared by
every run of the same module and encoder schema, so their policies are
measured on the same states. Everything below is computed from the stored
records when the page is drawn. Until the run has a record, the recurrence
matrix, return ratio and contested states share one card with one
explanation (the Compute buttons and the command are in the card above).

**Recurrence matrix.** The mean distance between every two checkpoints'
policies on the probe set: **TV** (total variation of the joint policy, 0
same to 1 disjoint, symmetric; the default) or **KL**(row ‖ column), for all
phases or one. A **smooth gradient** away from the diagonal is drift: the
policy keeps moving in one direction. **Bands or a checkerboard** are
cycling: a checkpoint is closer to the one two back than to the one just
before. Checkpoints without a record are blank and marked *not computed*;
with more than 48 checkpoints every k-th is shown (the newest always).

**Return ratio.** KL(t, t−2) / KL(t, t−1) per checkpoint, at a fixed
stride (a point whose two predecessors are not at the same step distance
is left out). **Below 1** the policy moves back towards where it was two
checkpoints ago: cycling. **Around 1 or above** it keeps moving away: drift
(a steady drift gives about 4). The Runs card shows the latest value next
to the instability ratio.

**Contested states.** The 20 probe states on which the last 8 checkpoints
disagree most (the largest TV between any two of them), with the two
checkpoints, the phase and where the state was logged: what the
oscillation is about. **Freeze for the Gallery** saves them as a
[state set](#state-sets) of kind `contested`
(`<store>/computed/sets/<module>/<schema>/contested_<run>_<step>.json`),
each state rebuilt from the shard it was logged in (states whose shard was
already pruned are listed as unresolved).

**Crossplay.** When the run has a crossplay study
(`python -m bgrl.analysis.crossplay RUN`), its pairwise matrix and 3-cycle
audit appear here once the study is fitted (open it on Studies).

The lookback series (each checkpoint against the one 1 and 2 back) is not
on this tab yet.

## Curves

The Curves tab plots any logged key over training, for one to four runs.
Every number comes from what the run already logs: `logs/metrics.jsonl`
and the `eval/mini_c*` ledgers. Nothing is re-logged.

### The picker

The left column lists every key the selected runs log, grouped by
meaning. Type in the search box to filter by key name or help text; the
box stays at the top while the list scrolls. Each row shows:

- the key's **label** first (its help text's first sentence), then the
  key itself in small mono type; a key without help shows the key alone.
  A key wraps only between its parts (after `.` or `_`), never inside a
  word; a name longer than two lines is shortened in the middle (hover
  for the whole name),
- a small `split: family` chip per split-by dimension,
- a 60-pixel sparkline of the key's last 60 cycles (first selected run),
- an **"unusual now"** score: how many standard deviations the last value
  sits from the run's earlier values (the largest over the selected runs
  and split values; `99σ` means a jump off a flat history). It needs at
  least five earlier values.

The **Unusual now** group at the top lists the 12 keys with the largest
score, each naming the run (and split value) the score is about ("in
run_a (phase=auction)"). The other groups start collapsed unless they hold a ticked key.
Keys whose value never changed in the selected runs sit in a
**Constant (n)** fold at the end of their group (they are never
"unusual"). Hover a row for its help, scale id, source event (round or
epoch) and the runs that log it. Tick up to 8 keys; each gets its own
chart, titled with the key's description and the raw key underneath.

### Split-by, x axes, smoothing

| Control | Options |
| --- | --- |
| runs | the run bar's selection (up to 4 runs, each in its own colour) |
| x | `training step` (default), `games played` (cumulative), `cycle`, `wall time` (hours since the run's first log event), `active wall time` (the same, but a gap of more than 30 min between log events counts as one typical gap, so pauses and outages vanish), `schedule: <param>` (the scheduled value at each point) |
| split by | for keys with dimensions: `auto` (the key's first dimension), `none` (the mean over its dimensions) or a dimension. Up to 3 split values share a chart, each value with its own dash (the same in every run) in the run's colour; more values get one panel each ([Reading the charts](#reading-the-charts)). Rows that differ in other dimensions are averaged; the subtitle says so |
| split values | named "value · dimension" (`big_v2 · family`), or by the game's own label when its `GameHooks.dash` labels has a glob with `=` for it: `labels={"family=big_*": "big board"}`. Such a glob names split values only; it never labels a metric key. The same names appear in trace names, the "unusual now" line, facet titles and Cycling's game diagnostic rows |
| smoothing | "Smoothing (EMA weight; off = raw)": an exponential moving average weight (0.3 to 0.95), or off. When no ticked key can be smoothed the control is disabled and reads **off (n < 100)** (every series is shorter than 100 points) or **off (estimates)** |

Smoothing rules (applied by the server; the subtitle says what was done):

- **Off below 100 points.** A short series is shown raw.
- **Debiased.** The first points are not pulled towards zero.
- **Reset** at each new config segment, after a rollback, and at a fork
  point. An average never runs across those breaks.
- **Raw line kept faint** under the smoothed one.
- **Never on estimates.** Strength keys and anything with a confidence
  interval are shown as logged.

**Forks.** A forked run continues its parent's step and cycle clocks.
When the parent run is in scope, the parent's points up to the fork are
drawn first, faint in the parent's colour, and the fork's games and wall
times are offset by the parent's totals at the fork. When the parent is
not in scope, games and wall time count from the fork, and the subtitle
says so. When you select the parent as well, it is drawn once, as its own
line.

### Schedule ribbon

When a selected run's config has `param_schedules` or a
`weight_schedule`, a ribbon under the charts shows each scheduled value
per logged cycle on the same x axis. Each cycle uses the config that was
in force at that cycle (`config_history/`), so a schedule edited mid-run
shows the values the run really used. A parameter that was plain at that
time shows its plain value. The `epoch` clock is approximated as cycle ×
`learner.epochs_per_cycle`. Pick `schedule: <param>` as the x axis to
plot a key against the scheduled value instead (for example a curriculum
difficulty).

### Keys, splits and scales

- **Key groups.** Metric keys are grouped by meaning: Self-play, Learner,
  Value, Strength, Throughput, GPU, Game (your `summarize_round`
  diagnostics) and Seating. Each key has a one-line help text. Health keys
  also say what a good value looks like.
- **Split-by.** A per-family, per-phase, per-head, per-opponent,
  per-role or per-seating-entry metric is one key with a split-by option,
  not one key per id. `role` is the game role (`role_of`); `row_role` is
  learner vs other training rows (`metrics.trained_rows.by_role`,
  `derived.rows_by_role`; called `role` before). No key has a seat
  dimension. Your game's `summary_splits` and declared `fanout`
  dimensions become split-by options too, for example `num_players`. A split whose only value is `None` is flagged:
  its key names no spec key (for example a split on `players` when the
  specs call it `num_players`).
- **Scale ids.** Every series carries a scale id saying what its numbers
  measure. Two series share an axis only when their scale ids are equal.
  That is why, for example, Elo from two different refits, or an anchor
  score measured at 3 and at 4 players, are never drawn on one axis.

| Scale id | Meaning |
| --- | --- |
| `elo_mini:<run>:refit@c<k>` | mini-eval Elo from the refit after cycle k |
| `elo_mini:<run>:asof` | each checkpoint's Elo as of its own evaluation |
| `anchor_score:<anchor>:<n>p:<design>` | score vs one anchor at n players; design `learner_vs_bots` or `bot_vs_learners` |
| `anchor_score:<anchor>:<n>p:<design>@role=<role>` | the same for the newest checkpoint's seats of one game role (its own scale: a role's fair share is not 1.0) |
| `prob`, `unit`, `count`, `ms`, `seconds`, `mb` | generic quantities |
| `key:<key>` | a quantity comparable only with itself |

## Variants and comparability

Runs of one game package differ in many config keys. The dashboard reduces
that to **facets**: the things that differ among the runs listed, taken
from each run's config at its latest segment, grouped.

| Group | Facets |
| --- | --- |
| Module | the game module (`mygame.v2:GAME`) |
| Encoder | the encoder schema hash |
| Model | `model.*` (builder, width, blocks, ...) |
| Self-play specs | **self-play mix** (each family with its weight, and its generator when not classic: `3p 0.2 · 3p_aug (aug) 0.2 · 4p 0.175 …`), **table sizes** (`3` or `3, 4, 5`), other `selfplay.*` keys |
| Rules | each spec param other than `num_players` (`spec param layout`), and `game.*` keys |
| Learner | `learner.*`, `train.*` |
| Seating | keys naming seating |
| Evaluation | `eval.*` |

Left out: seed keys (they make seed groups instead), and noise such as
paths, devices, actor / worker / thread counts, `retention.*` and
`gpumon.*`. A value that changed after the run started training is marked
`*`. **Seed groups** are runs equal in every facet once seeds are ignored.
Most runs are single-seed; the dashboard then says once that differences
smaller than the run-to-run spread cannot be told from luck.

**Comparability** of two runs decides how the Compare view measures
strength:

| Class | When | Strength is compared by |
| --- | --- | --- |
| H2H | same module and encoder schema, same rules at a shared table size | checkpoints playing each other (a shared study) |
| ANCHOR | same rules, another module or encoder | scores against shared fixed bots |
| NONE | no table size in common, a rule differs at every shared table size, a `game.*` rule differs, or the game declares that the modules do not share rules | nothing: compare training dynamics only |

The table-size mix is never a rule. Strength is compared per table size,
so a 3-player run and a 3-to-5-player run of one module are H2H at 3
players. Without a rules declaration every spec param and `game.*` key is
a rule, and another module is ANCHOR. A game narrows this with
`GameHooks.dash.rules` ([Dashboard declarations](../topics/dashboard_declarations.md)):
`rule_keys` (globs over spec params and `game.*` keys) and
`shares_rules_with` (modules of the package that play the same game).

For example, two runs of one module that both play 3-player games are H2H
at 3 players, even when one of them also trains on 4 and 5 players; a run
of another module of the same package is ANCHOR against both.

## Studies

The Studies tab rates evaluation ledgers: the mini-evals in each run's
`eval/`, `<runs_root>/_eval/`, and tournament trees you list as **eval
roots**. Its first page lists them without reading any ledger: named pools
first, then **one table** of every study: study, root / run, games (the
unique games of its fit; "–" before one), modified, fit state, and a Kind
column that only appears when a typed study is listed. Rows are in
natural order (`run2` before `run10`): eval roots, the shared
`_eval`, then each run. Type in the filter to narrow it by study or root
(the text stays in the URL as `sf=`); a run's mini-evals are listed when
you tick *include runs' mini-evals*.

| State | Meaning |
| --- | --- |
| ● fit up to date | the shown fit read exactly the current ledgers with the current options |
| ▲ fitting… | a fit runs in the background, or waits for a free worker ("queued (1 ahead)"); the last fit stays shown |
| ▲ ledgers or options changed | the shown fit is older than the data; a refit starts when you open it |
| debounced | a run-local refit whose shown fit is less than 5 cycles behind and less than 1 hour old: "fit from c12; refits every 5 cycles". No refit starts by itself until then; Refit starts one now |
| ■ the fit failed | the error is shown; Refit tries again |
| ○ not fitted yet | opening the study starts its first fit |

Open a study or pool (`#v=studies&st=<id>`) to fit it. The fit runs in a
separate low-priority CPU process (`CUDA_VISIBLE_DEVICES=-1`, threads
capped), never inside the server, and the page updates when it is done.
A large pool takes a few minutes: a pool of about 63k games reads in
about 30 s and fits in about 95 s. Results are cached under
`<store>/computed/studies/<key>/` by a key over the ledgers' paths, sizes
and modification times, the pool and the options. A grown ledger or a
changed option is a new key, so an old fit is never shown as current.

**One fit at a time.** At most one fit worker runs per store; further fits
wait in a queue, in the order they were asked for, and start as soon as a
worker exits. A queued fit whose ledgers change again is replaced by the
newer one. The run-local refit (the default Pick scale) starts by
itself once its fit is 5 cycles behind or 1 hour old, not after every mini-eval; Refit on the
Studies page starts one at once. Both numbers can be changed in
`user/dash.json`:

```json
{"fits": {"max_fits": 1, "refit_every": 5}}
```

Old fits pile up under `computed/studies/` (every ledger change is a new
key); `bgrl-dash gc` prunes them (see [Checkpoint jobs](#checkpoint-jobs)).

### Pools and eval roots

Pools and eval roots live in `user/dash.json`. You can edit it while the
server runs: hand edits are picked up on the next write (see
[the store](#the-store)). For example:

```json
{"eval_roots": ["_tournaments/mygame"],
 "pools": {"mygame 3p": {"roots": ["_tournaments/mygame"], "include": ["mg_*"],
                         "exclude": ["mg_5p_*"], "anchor": "bot:greedy"}}}
```

A pool is the pool spec of `bgrl-eval ratings --pool` (roots relative to
the runs root, or `"file"` naming a pool file,
[Tournaments and ratings](../topics/tournaments_and_ratings.md)) plus fit
options:

| Option | Default | Meaning |
| --- | --- | --- |
| `anchor` | the most-played bot | the entrant at Elo 0 |
| `n_boot` | 200 | bootstrap resamples |
| `prior` | 0 | the rating prior ([Evaluation statistics](eval_statistics.md#ratings)) |
| `truncated_as` | `tie` | `tie` or `exclude` |
| `cluster_by` | `["study", "cell", "game_in_cell"]` | what the bootstrap resamples: one cluster per deal |

The seat rotations of one deal share its seed, so they are one independent
unit, not several games; resampling single games would make the intervals
and Pick's P(best) too optimistic. `cluster_by: []` resamples games, as
`bgrl-eval ratings` does. `["study", "cell"]` resamples whole cells; use
it only when cells share seeds. The Elo of a dashboard fit equals
`bgrl-eval ratings --pool` on the same pool and anchor; the intervals
differ by the clustering. Each game counts once; derived dirs
(concatenations of other ledgers) and typed studies (`crossplay_*`, `abr*`, `heldout_*`) stay out
of a pool. A typed study can still be opened on its own, and the page says
it is never pooled.

### A study's page

The **provenance** header comes first: studies used, unique games of rows
read, duplicates dropped, and the derived and typed dirs left out (the
full per-dir table is folded). Then, **per table size N** (chips when
there are several; sizes are never pooled, each N is its own scale):

| Card | What it shows |
| --- | --- |
| Health | games, truncated share, median length, ties, and each absolute seat's mean finished-ahead score with its CI. Normally this is the **rotation check**: with exchangeable seats every seat should read 0.5, and a seat off 0.5 beyond its CI is flagged. When the ledger slots carry game roles (`role_of`) and every seat plays one fixed role, the check reads **Faction balance**: each seat is labelled with its role, and a seat off 0.5 is the side's advantage (the game's or the policies'), reported in one line and never flagged. With roles the card also lists **by role**: the mean primary return per role and entrant, with CI and games |
| Transitivity audit | on request (Run audit): 3-cycles in the pairwise matrix against simulations from the fitted transitive model |
| Ratings | Plackett-Luce Elo on the study's scale, anchored at 0 on the anchor, with a 95% bootstrap CI (the method is in the (?) text). `>` / `<` mark an entrant that never lost / won (a bound). d(Elo) is the change from the same run's previous checkpoint in the study; d / SE is that change in standard errors, bold beyond 1.96 |
| Strength vs step | each run's checkpoints on the study scale (dots with CIs, never joined); bots as labelled dotted lines |
| Pairwise | the row entrant's mean finished-ahead score against the column entrant (1 ahead, 0.5 level, 0 behind). Cells marked × were never seated together and show the fit's prediction instead. At most the top 40 entrants by Elo |
| Context | for each pair, A's score against B split by who else sat at the table, with a chi-square test and a Benjamini-Hochberg q over all tested pairs (a pair is tested when two or more table mixes hold 10+ of its games). Many pairs that differ by table mean strength is not one number here |

## Pick checkpoint

Pick checkpoint (**Pick** in the nav) answers "which checkpoint of this
run should I keep?" (`#v=pick`, one run at a time: the focus run ◉ of the
run bar; click a greyed chip there to switch). Taking the top point estimate of many noisy checkpoints is
biased upward (the winner's curse), so the page shows how sure the ranking
is and generates the commands that would settle it.

**Scale.** The default is the run's **run-local refit**: every mini-eval
ledger of the run, deduplicated and fitted again per table size (the
logged refit on the Strength tab pools N). The run's own non-mini studies
and every named pool are offered as well. The fits are Studies fits:
they run in the background on the CPU, the page starts a missing or
stale one and updates when it is done ("open on Studies" shows the full
study page). A run's mini-evals fit in seconds to about a minute (34
mini-evals of a two-player card game: 11 s; 65 of a three-player board
game: 75 s). One table size at a time
(chips); sizes are never pooled.

**Caterpillar.** Above the table, every checkpoint of the run on the scale,
best first: a dot at its Elo with its 95% CI as a bar. The shaded block
holds #1 and every checkpoint whose CI reaches #1's lower bound (the
dotted line): the data cannot order them. Open dots are not archived.

**The ranked table**, best Elo first. It lists the tied block and the
next 5; **Show all N** lists every checkpoint (`pa=1` in the URL). A
column that is empty in every row (Gallery until the gallery is built) is
hidden, here and on every other table:

| Column | Meaning |
| --- | --- |
| Elo, 95% CI, Games | the checkpoint on the scale (`>` / `<`: never lost / never won, a bound); "few games" under 20 |
| P(best) | the share of the ratings bootstrap resamples in which this checkpoint has the run's highest Elo; it sums to 1 over the run (within the fit component of the run's top checkpoint) |
| Tied | its 95% CI reaches the lower end of #1's CI: the data cannot tell it from #1 |
| vs \<bot\> | finished-ahead score against that bot over the games they shared (games in brackets) |
| Archive | the weights hash when the archive dir exists; **pruned** / **not archived** rows cannot be picked or confirmed |
| Gallery | the checkpoint gallery (see [Gallery](#gallery)); hidden while empty |

**Header and confirmation.** One sentence says how many checkpoints are
tied for best and what a confirmation would take: "a confirmation
tournament of the top 6 at ~382 games/pair would separate ~50 Elo" (two-sided
test at 5% with power 0.8, `eval.stats.games_needed(50)`). The candidates are
the archived tied checkpoints (at most 6: the tournament cost grows with
the square of the entrants, since every pair must meet; the header says so
when more are tied), or #1 and the runner-up when #1 is clear. **Confirm the pick** lists the commands, with Copy all; the
dashboard never runs them:

- one `bgrl-eval match` per table composition of the candidates (every
  N-subset; fewer candidates than seats are filled with the scale's anchor
  bot), `--games` sized so each pair meets in about the stated number of
  games per eval spec of that size, each into its own study
  `<run>/eval/pick_<tag>_<N>p_<i>`;
- `bgrl-eval ratings --pool 'pick_<tag>_<N>p_*' --run <run>` to refit them
  as one ladder (they also appear on Studies);
- on a single-study scale whose `plan.json` is on disk, the held-out
  re-evaluation of #1 (`eval.stats.held_out`: the cells that seat it again
  with new seeds; it prints the shrinkage).

`--runs-root` is added only when the dashboard reads another runs root than
the CLI default. Paths are quoted for a POSIX shell (Git Bash).

**Rollback candidates**, best first:

1. the archived checkpoint at the peak of each anchor score whose
   drawdown flag is set (most severe first; the flag is the Runs
   page's "down from peak");
2. the peak of the rolling median Elo (window 5) before a significant
   downward trend on this scale (`eval.stats.trend`);
3. the last archived checkpoint before each active alarm episode began.

An alarm that began in a fork's parent (*inherited*) or at the first
cycle of a segment (run start, fork, resume, config change) gives no
candidate. That onset is a restart, not a change in the policy. A line
under the table lists these onsets. Before this rule, a fork whose
parent's chronic alarms "began" at the fork offered the fork point itself.

The page ranks and points at the commands; picking (and recording the
pick) happens outside the dashboard.

## Compare

Compare answers "did B beat A?" for 2-4 runs (`#v=compare&r=a,b`): pick
them in the run bar, or tick them in the Runs table and press Compare.
With fewer than 2 runs the bar says how many to add. An open pair
(`cp=`) closes when one of its runs leaves the selection. Top to bottom:

**What differs.** Every configuration key whose value differs between the
runs, grouped as in [Variants and comparability](#variants-and-comparability)
(`*` = changed during the run), then lineage (fresh start or fork, and
"shares history with X up to step S" when one compared run is another's
ancestor), the bgrl and game code versions with their source hashes (a
differing row is marked), and the run files' descriptions. Runs that
differ only in seeds form a **seed group** (replicates); without one, the
single-seed note says that a difference smaller than the run-to-run
spread cannot be told from luck.

**Verdict**, as one matrix: a row and a column per run, one cell per pair
(the upper triangle; each cell is the row run minus the column run). A cell
holds the comparability-class glyph, the headline difference with its 95%
CI and what it is; click it to open the pair's tables below the matrix
(click again to close; the link keeps it open, `cp=a|b`). The legend under
the title explains the glyphs; **bold means the 95% CI of the difference
excludes 0**, and nothing else is bold.

| Glyph | Class | Headline in the cell | The pair's tables |
| --- | --- | --- | --- |
| ⇄ | H2H (head to head) | latest-median d(Elo) from the first study holding both (else the shared-bot score below) | every study or pool whose last fit rated checkpoints of both runs, per table size: **best vs best** (each run's top-Elo checkpoint) and **latest median** (median Elo of each run's last 3 checkpoints in the study), as d(Elo) with a 95% CI (independent errors), and the study's **context test**; then the shared-bot scores as a second reading |
| ◇ | ANCHOR (through shared bots) | the fair-share score difference vs the bots, learner among bots first, at the matched step | the scores against the bots both runs were scored against, per table size and design, at the matched step (each run's point at the largest step at or before the shorter series' last). A greyed row has no common step: each run's nearest point |
| ∅ | NONE (not comparable) | "strength not comparable" | compare the dynamics in the table below |
| ≈ | replicates | none | two runs of one seed group are not compared: their spread is the noise |

The glyph names a class; it is never a warning.

Studies searched for H2H: the named pools, the runs' own non-mini studies,
the `_eval` studies and every study under an eval root (tournament trees),
using each one's last fit. A study with **no fit yet** that seats
checkpoints of both runs (read from its `plan.json`, without fitting) is
counted on the cell: "2 unfitted studies contain both" with a **Fit**
button. Fit starts the same background fits as the Studies page (one at a
time, the `fits.max_fits` cap); the page re-reads itself while they run and
the cell turns into a d(Elo) when they finish.

**Context test.** For a fitted study at 3 or more players, the cell shows the
smallest q of the chi-square context test over the pair's checkpoints:
does one run's score against the other depend on who the third player is?
q < 0.05 reads "the score between them depends on the third player": the
head-to-head number then averages over table mixes, so check the study's
Context table before trusting it.

**No study holds both:** the pair's tables give the `bgrl-eval match`
commands that make one, in EVERY table composition of the two runs' latest
checkpoints (at 3 players `A A B` and `A B B`; at 4 players three), with
the games split so that about the Pick confirmation size is played in all.
Each composition with a repeated run is named as a 2:1 (or 1:2) context: a
single `A B A` table would measure A as two cooperating copies. The studies
land in the first run's eval dir and then show up here, unfitted, with Fit.

Rules are compared as undeclared (every spec parameter counts as a rule)
until the game declares them.

**Matched budget.** Every Health metric (data, learner, value, policy,
system) per run at an equal training budget B, the shorter run's. Per run:

| Column | Meaning |
| --- | --- |
| @ B (median of 5, IQR) | the median of the last 5 cycles at or before B, with the IQR of those cycles (a spread, not a CI). A seed group shows the range of its seeds' medians instead |
| value at B | the single cycle at B (the last at or before it) |
| best so far | the highest 5-cycle rolling median up to B: the peak. For a metric where lower is better, read it as the worst point |
| Δ | the run's median minus the first run's |
| latest | the run's newest value (hover: its budget) |

The budget is training steps (default), self-play games or wall hours
(chips; games and hours count a run's own cycles). The table scrolls inside
its card with the header kept in view. A **fork whose B falls before its
fork step** has no cycles of its own there: its columns collapse into one
"latest" column headed "fork: steps before 130k are run_a's (the
parent's)". Notes:

- **rows per learner step differ**: at equal steps the runs have learned
  from different amounts of data (counters.rows per step increment, more
  than 10% apart), so compare at equal games too;
- with 10 or more metrics, an FDR note: these are descriptive differences,
  not tests, and about one in twenty would differ at 5% by chance.

**Health over steps.** The Health area charts of the runs on one step axis
(aligned small multiples), folded until you open them (for 4 runs they are
about 2,000 px tall; the link keeps them open, `hs=1`). Curves carry no
significance marks.

For example, two runs of one module rated in a shared pool get an H2H
cell such as "⇄ −102 [−112, −93]" (latest median, 3p) and, opened, "best
vs best −121 Elo [−132, −109]"; two runs of different modules get an
ANCHOR cell from their scores against the shared bots at the matched step.
For an ablation set (four runs at 10-20k steps) whose tournaments sit
unfitted under an eval root, the H2H cells say "5 unfitted studies contain
both: Fit"; one click fits them in the background.

## Game

The Game tab shows what the game itself tells the dashboard through
`GameHooks.dash` ([Dashboard declarations](../topics/dashboard_declarations.md)):
per game module of the selected runs, an **integration checklist** (board
render, game diagnostics, labels, rules, panels, passive moves, states,
metrics, figures: which ones the game has), then the game's **panels**, its
**metrics** tables and its **figures**. An invalid declaration is shown as
an error naming the field, and a declared function that fails shows its
error in its own card; neither breaks a page. A game with no declarations
still has every other view; its Game tab is the checklist.

Layout: with runs of two or more game modules the checklists become **one
table** (rows = check, columns = module, the runs under each module), with
a line saying whether the modules declare the same. Cards are titled by
the declaration's labels, never raw ids (`build_heat_map` reads "Build
heat map"; a panel's own `title` wins). A declared metric or figure
shows the selected runs' results **side by side in one row** (up to four
per row), each run named above its board; a figure without its own height
is at most 320 px tall. Summary panels (bar, heatmap, table, stat) pair up
two to a row; time-series panels keep the full width. A **table** panel is
wide: rows = series, columns = run, each cell the latest value with a
sparkline (hover for the step).

The game's metrics and figures functions run in the background (two at a
time per server), never while a page waits. Each card has one of these
states:

| State | The card shows |
| --- | --- |
| computing | "Computing… N s (stops after 20 s)"; the card checks again every second (also while the call waits for a free worker) |
| done | the table or figure, or the function's error |
| timed out | "timed out after 20 s" (the declaration's `timeout_s`); the call is left to finish in the background, its result discarded, and the function is not started again for that run until it ends |

A result is kept until the run completes another cycle; activity
in between does not run the function again.

Declarations also change other views: label kinds set key scales (a
per-seat share is drawn as share x N), a panel may be promoted below the
Health areas, passive moves add the retreat-to-inaction charts to Health's
Policy area, and declared rules decide comparability in Compare. Check them
with `bgrl-dash panels --check --game PKG`.

## Gallery

What each checkpoint does in fixed positions. It shows the focus run (◉)
of the run bar; a second selected run (greyed in the bar as context)
enables side by side and A − B, as run B.

**First visit.** A run without a state set shows **Sample 24 states from
the run's games**, which freezes the game's declared states and draws the
default [stratified set](#state-sets). Nothing is sampled until you click.
Results come from the [gallery job](#gallery-job): **Compute N missing
(~T CPU)** starts it in the background, and the page fills in by itself.
T is the mean time of the checkpoints already computed. **Compute every
4th checkpoint (n)** does the same for every 4th archived checkpoint only
(counted from the oldest; `--stride 4`).

**The grid.** Pick a set (declared, sampled, contested or your own). Each
state is a card with:

- its board at the shown checkpoint (the newest computed one), with the
  policy mass drawn on the board;
- a badge row: phase, the seat to move (with its role in asymmetric
  games, e.g. `P1 · Allies`), normalised entropy and the top move's share;
- *blunder* or *suspect top move* flags for labelled states;
- a mini policy-change strip: one bar per checkpoint, the total
  variation to the previous one.

Sort by **changed most recently** (the largest last change first), **most
unstable** (the largest mean change) or name. A labelled set adds the
labelled-states chart: blunder rate, suspect-top-move rate and the policy
mass on expected and suspect moves, per checkpoint.

**One state.** Click a card. You get:

- **Board.** The policy overlay of the shown checkpoint. In a
  hidden-information game, the **Board** chips switch between the
  omniscient view and the acting seat's own view (other hands face
  down). The policy is always the acting seat's, computed from its own
  information.
- **Checkpoints.** A dot per archived checkpoint. Hollow dots have no
  result yet; the slider snaps to computed ones, and **←** / **→** step
  between them. The strip under the dots jumps to a checkpoint on click.
- **Moves.** By probability, each with **one fixed colour across
  checkpoints**: the moves that were ever in a checkpoint's top 5, ranked
  by their peak probability; the first 5 get colours, the rest are grey
  "other". Long move lists fold to the top 12.
- **Values.** Per stream and per seat, as the acting seat sees them. A
  `slot 0 only` chip marks a stream whose head gives the acting seat's
  value only.
- **Charts.** Top moves, value per seat and entropy over training steps.

**Modes.**

| Mode | What it shows |
| --- | --- |
| single | one run |
| side by side | two runs, each with its own checkpoint dots; only for runs of the same game module and encoder schema (otherwise the positions or inputs differ, and the page says so) |
| A − B | the policy of A minus B, on the board (orange: more in A; blue: more in B) and per move, with their total variation. B is the second selected run, or the same run's previous computed checkpoint |

**Value head on a fixed set.** Per stream, the [value job](#value-job)'s
Brier (win probabilities) or MSE (real streams) on the fixed set over
steps (line). Where measured, it also shows the checkpoint's own games
(ring, never trained on) and the games just before them (dot, trained
on). The distance between ring and dot is the memorisation gap.

**What is generic, and what is not.** The page works for any game: boards
come from the game's `render`, or a text board without one; move names
from `describe_move`; roles from `role_of`; anchors from `move_ui`. Limits:

- In a simultaneous phase only `current_player` is analysed.
- Team outcomes are not supported (the job says so and computes nothing).
- A raster (PNG) board shows no overlay; the move table still has the
  policy.

## State sets

The Gallery shows what checkpoints do in fixed positions. Those positions
come in **state sets**: frozen lists of games replayed to a decision. Each
entry is `{name, spec, seed, moves, viewer, labels?, meta?}`, where `moves`
are the `[seat, move]` pairs before the decision and `viewer` is `null`
for the omniscient view. A set belongs to one game module and encoder
schema. It is never replayed under another, and only checkpoints with that
schema are offered for it. Results computed on a set are keyed by the
set's **content hash** (kind, module, schema and entries; not when it was
made), so a changed set is a new set.

| Kind | Where it comes from |
| --- | --- |
| `labelled` | the game's `GameHooks.dash` `states` function: named positions, optionally with labels. `expected`, `dominated` and `suspect` name moves; other keys, such as a `note`, are shown. |
| `stratified` | `bgrl-dash states sample`: logged decisions drawn from the run's shards |
| `contested` | **Freeze for the Gallery** on Cycling |
| `user` | JSON files you put in `<store>/user/states/` in the same format |

```
bgrl-dash states sample RUN --game PKG [--n 24 | --per K] [--strata phase,progress,num_players,family] [--seed 0]
bgrl-dash states freeze RUN --game PKG      # freeze the game's declared states
bgrl-dash states list   RUN --game PKG
bgrl-dash states verify RUN --game PKG [--set FILE] [--json]
```

**Sampling.** `sample` reads up to 64 games from each available shard of the
run, early and late (shards with another encoder schema are skipped). A
decision is classified by phase, progress (the early or late half of its
game), table size and family. `--n` (24 by default) is split evenly over
the phases, each phase's share evenly over progress, then table size, then
family. With fewer states than cells, every phase is still covered before
the finer strata are; an uneven remainder goes to groups chosen at random.
A phase with too few decisions gives the rest of its share to the others.
`--per K` takes K from every cell instead. The set is frozen under
`<store>/computed/sets/<module>/<schema>/stratified_<n|per>_s<seed>.json`
and kept: sampling again with the same size and seed returns the frozen set
(use another `--seed` for a new draw). Nothing is sampled behind your back.
Eval ledgers keep no move lists, so a run whose shards are all pruned has
nothing to sample from, and `sample` says so.

**Declared sets.** `freeze` normalises the game's declared states (dicts, or
`(spec, seed, moves)` tuples given generated names; plain moves get their
seats by replay) and stores them as `labelled_declared_<hash>.json`. A
changed declaration gives a new file; older results stay valid for the
old one.

**Verification.** `verify` replays every entry with the current engine.
An entry that no longer replays (an illegal move, a changed rule) or that
ends on a terminal position is marked **diverged** with the ply and reason;
a labelled move that is not legal any more is a warning. Neither is fatal:
the rest of the set stays usable. A hand-edited set file whose content no
longer matches its hash is read and flagged.

## Checkpoint jobs

Some views need numbers that no training stage logs: the policy of each
checkpoint on a fixed probe set (the Cycling recurrence matrix and return
ratio), value scores on a frozen set, gallery analyses. A **checkpoint job**
loads one checkpoint, runs forwards on fixed inputs and stores only
per-checkpoint results; every comparison between checkpoints is computed
from them when a view is drawn, so results never depend on the order jobs
ran in. The jobs:

| Job | What it stores per checkpoint | Used by |
| --- | --- | --- |
| `probe` | its policy on the probe set | the [Cycling](#probe-records-recurrence-return-ratio-contested-states) recurrence matrix, return ratio and contested states |
| `gallery` | an analysis of every state of every [state set](#state-sets) | the Gallery ([below](#gallery-and-value-jobs)) |
| `value` | value-head scores on a fixed value set, and the memorisation gap when it can be measured | value health ([below](#gallery-and-value-jobs)) |

```
bgrl-dash compute RUN --game PKG [--jobs probe,gallery,value] [--steps 120000,130000 | --missing]
                  [--stride K] [--force] [--threads 4] [--gpu]
```

- **CPU by default.** The CUDA guard runs first: `CUDA_VISIBLE_DEVICES=-1`,
  CUDA must then be unavailable, OMP / MKL / torch threads capped
  (`--threads`, default 4). The process lowers itself to below-normal
  priority. `--gpu` opts in (with a per-process memory cap and the CUDA
  cache emptied after every forward); do not use it while training runs.
- **What it computes.** Every archived checkpoint of the run (`--missing`,
  the default) or the listed `--steps`, for every job or the `--jobs`
  listed. `--stride K` keeps every K-th archived checkpoint, counted from
  the oldest (so a repeat reuses what exists); it cannot be combined with
  `--steps`. A result that already exists is skipped, so running it again is
  cheap; `--force` recomputes. A checkpoint whose job fails is reported and
  the rest go on (exit 1 at the end).
- **Identity.** A result is stored under the checkpoint's **weights hash**
  and the hash of the job's inputs (input set, game source hash from
  `code.json`, viewer): `<store>/computed/ckpt/<hash>/<job>_<inputs>.json`
  (+ `.npz`). A rollback that re-creates a step with new weights has a new
  hash, so the old result is never shown for it; a fork's first checkpoint
  shares its parent's result.
- **One at a time.** One job process per game package, enforced by
  `<runs_root>/_dash/<pkg>/jobs.lock` (pid, process creation time and
  command). A second `compute` exits 3 naming the holder; a lock left by a
  process that died -- or whose pid Windows has since given to another
  process -- is taken over.
- **Progress.** One line per checkpoint and job on stdout, and
  `<store>/derived/jobs_status/<run>.json` (done / skipped / failed, the
  current item, the last errors), which the page polls; one file per run,
  so a job on one run never hides another run's last result. A view's
  "compute missing" button reserves the lock and starts the same command
  in the background (`POST /api/compute`; output in
  `<store>/derived/jobs.log`); clicking it again while that runs says
  "already running".
- **During training.** With `--set dash.enabled=true`, `bgrl-run` computes
  the jobs for each new checkpoint itself, after the mini-eval (the
  [dash stage](../guide/05_first_run.md#the-dash-stage)).

```
bgrl-dash gc --game PKG [--dry-run]
```

removes computed checkpoint results whose weights hash no run of the
package holds any more (a deleted run, a rolled-back step). Results of
**pruned** checkpoints are kept: the dashboard's checkpoint index remembers
them and they cannot be recomputed. It also prunes the study fits under
`computed/studies/`: it keeps the fit each study, pool or run-local scale
shows, the newest fit of each (and of its transitivity audit), and every
queued or running fit; it removes the older finished fits and failed or
orphaned fit dirs more than a day old (a fresh failure stays readable on
the page). `--dry-run` lists what would go.

## Gallery and value jobs

### Gallery job

`gallery` analyses every state of every state set of the run's module and
schema (the frozen labelled, stratified and contested sets, and your
`user/states/` files). It freezes the game's declared states first. When a
run has no set at all it computes nothing and says so (`bgrl-dash states
sample RUN` draws one); it never samples behind your back. There is one
result per checkpoint and set (keyed by the set's content hash). For each
state it stores what `bgrl-serve`'s analyzer shows for the **acting seat**:

- the legal moves with their descriptions, probabilities, board anchors and
  heads. Each move carries a canonical key, so a move keeps its identity
  (and its colour in the Gallery) across checkpoints;
- the top 5 moves, the normalised entropy and the top move's share;
- values per stream in game units, per seat, and the game's
  `analyzer_extras`;
- the policy mass per board anchor, for the overlay.

**Per-seat values, or "slot 0 only".** A `seat_vector` value head gives
every seat's value as the acting seat's information set sees it. A scalar
head gives the acting seat's value only. The payload says which, **per
stream** (`value_seats: {stream: vector | slot0}`), because one model may
mix them (a `seat_vector` `win` stream beside a scalar `margin`).
For a `slot0` stream, any other seat's number is derived (`1 - v` for a
two-player win probability) or absent, and the Gallery shows a "slot 0
only" chip instead of a silent number.

**Labelled states.** An entry with `labels` is scored per checkpoint:

- the policy mass on its `expected`, `dominated` and `suspect` moves;
- a **blunder**: the top move is dominated, or `expected` moves are listed
  and the top move is none of them;
- **suspect top**: the top move is a suspect one.

The result's `labelled` block has the blunder rate, the suspect rate and
the mean masses over the scored states: a real metric per step, not a
picture. A game that labels only `suspect` moves (because no move is
provably dominated) gets a suspect rate and no blunder rate.

**Boards.** A board depends on the position and the viewer, not on the
checkpoint. It is rendered once into
`<store>/computed/boards/<set hash>/<state>__<viewer>.svg` (with its anchors
in a `.json` beside it). The default viewer is omniscient (`omni`); an
entry's `viewer` seat list gives that seat's view (`p1`). In a
hidden-information game the acting seat's own view is rendered too. A game
whose outcome is `teams` is skipped with a reason. A game without
`render` gets a text board. The policy overlay is drawn over the cached
board on request, and cached under `<store>/derived/overlays/`. An A-B
difference is drawn the same way, on a diverging scale.

### Value job

Shards are pruned (a long run may keep 4 of 46), so for most checkpoints
there is no "held-out shard" left. `value` therefore scores three things:

- **The fixed set.** 64 finished games sampled **once** from the run's
  available shards, every learner decision of them, at most 2048 rows.
  It is stored with its model inputs and outcomes as
  `<store>/computed/sets/<module>/<schema>/value_g64_s0.pkl.gz`, so it
  outlives the shards. Every checkpoint is scored on the same rows, so the
  numbers are comparable across steps. The set is labelled "fixed set":
  it is neither on-policy nor held out for any one checkpoint.
- **On-policy.** When the checkpoint's own shard still exists (the one it
  generated, so it never trained on it): 16 of its games.
- **In-window.** Then also the shard just before it, which the checkpoint
  trained on: 16 of its games.

Each set gets the metrics of
[`bgrl.analysis.value_health`](../topics/analysis_tools.md), on
resolved games only: AUC, Brier with its Murphy decomposition (win
probabilities) or MSE and correlation (real streams), the game-level AUC
with a bootstrap interval over games, committed calls, and progress
deciles. The **memorisation gap** per stream is the on-policy error minus
the in-window error (Brier or MSE), and the in-window AUC minus the
on-policy AUC. Above 0 means the value head does worse on data it has not
seen. It is one shard against one shard of 16 games each, so read it as a
noisy estimate, not a test. When it cannot be measured the result says why
(the checkpoint's shard is pruned, or no earlier shard is left). For a
three-player board game with ~500 MB shards, a checkpoint with its own
shard takes about 110 s on 4 CPU threads, and one without about 20 s.

## Notes, saved views and replay links

**Notes.** The Run page has a Notes card: free text about the run, one of
its recent checkpoints, or the run as a whole ("value loss up after the lr
change"). A note keeps the link of the page it was written on (**Open the
view**). **Edit** adds a new version and **Delete** adds a tombstone; the
file `<store>/user/notes.jsonl` is append-only and keeps every version.
Notes are a record of what you saw. The dashboard records no decisions,
tags or acknowledgements: it monitors runs, it does not manage them.

**Saved views.** **Save view** in the header names the current page (its
`#...` state: view, selected runs, x axis, metric and so on) and copies a
`#view=<name>` link. Opening that link, or a name in the Save view list,
restores the page. Views live in `user/dash.json` `saved_views` and
survive restarts (the server's port changes; the name does not). A saved
view cannot point at another saved view.

**Replay links.** The Run page's Replays card (and `bgrl-dash replays RUN
--game PKG`) lists the run's replayable games, each with a `bgrl-replay`
command to copy (CPU; frames into `replay_*/`):

| Entry | Source | Greyed when |
| --- | --- | --- |
| Crash | `crash_logs/crash_*.json` (each dump carries its own game log) | the dump cannot be read |
| Abandoned | the round summary's `abandoned` count beyond the dumps found | always: there is no dump to replay |
| Truncated | the round summary's `trunc_by_reason` | the round's shard was pruned |

A truncated game is replayed from its shard by record index, and finding
the indices means reading the whole shard (hundreds of MB for large
games). The dashboard never does that on its own: the card shows a scan
command, `bgrl-dash replays RUN --game PKG --round R`, which reads that one
shard on the CPU and caches the indices under `derived/runs/<run>/`. The
card then lists one command per game (the first 10 per round). Learner
NaN dumps in `crash_logs/` are not games and are not listed.

## Alarms

An alarm fires every cycle its condition holds. The dashboard shows one
**episode** per alarm per run instead of one red mark per cycle:

| State | Meaning |
| --- | --- |
| NEW | firing and not yet chronic |
| CHRONIC | fired in at least 8 of the run's last 10 cycles: a standing condition, shown but not red |
| CLEARED | absent for the last 3 cycles |
| ACKED | acknowledged in `user/dash.json` `acks` (`"<run>\|<alarm>": {"worst_ratio": r}`, edited by hand; the page has no ack button); the ack expires when the value passes 1.25 x the worst ratio acknowledged |

**Escalation.** An episode re-opens as NEW, marked escalated, when the
latest value is more than **3 robust standard deviations** above the
alarm's values before the last 3 cycles, and the same bar is passed in
another of the last 3 cycles (2 of 3). A single spike does not escalate.
The Run page counts the escalations over the run, so the rule can be
checked against what happened.

**Chronic grades.** A chronic episode whose worst or current value is more
than 3× its threshold is a **standing violation**. It reads "standing
violation, not noise" and keeps its Health area amber. Below 3× a chronic
episode stays muted. The status text counts them: "0 new · 2 chronic (1
standing)".

**Forks, resumes and onsets.** A fork's episodes start with its parent's
cycles up to the fork step, as the curves do. An alarm that was already
chronic in the parent is *inherited from <parent>*; it does not begin at
the fork's first cycle. An onset at the first cycle of a segment (run
start, fork, resume, rollback, config change) says *at segment start*. A
parent that is not in the scope (or not read yet) is not stitched in. The
fork's first cycle is then the segment start.

**HARD** alarms are abandoned games, a failed stage and GPU memory
spilling into shared memory (more than 200 MB above the baseline). They
turn the status light red. The spill rule uses the **run's own processes**
when gpumon logged their shared memory per pid. Otherwise it uses the
whole adapter, and the episode says "adapter-wide (other processes
count)": a browser or another job can trip it. **SOFT** alarms are the
learner and report thresholds. A NEW one is amber; chronic ones only say
"2 chronic". Each episode links the cycle report's "what to read" hint. A
probe-KL episode on a run with `kl_stop` off carries a `kl_stop off`
badge.

**Last activity** is the newest event, metrics-log write or stage-log
write. The **typical** cycle length is the median of the run's last 10
cycles.

## status

The Runs view as text, for a terminal, a heartbeat script or an agent. No
server is started: it reads the runs the same way the page does and
prints the same numbers.

```bash
bgrl-dash status --game mygame                    # every run
bgrl-dash status --game mygame my_run             # one run, in full
bgrl-dash status --game mygame --json             # the same, as JSON
```

| Option | Meaning |
| --- | --- |
| `--game`, `--runs-root` | as for `serve` |
| `RUN` | show only this run, with its full block |
| `--json` | print the payload as JSON instead of text |

Each of the 3 most recently active runs gets a block:

- the alarm light, cycle, step, games, and the last cycle against the typical cadence;
- checkpoints, the number of mini-evals and the newest checkpoint's Elo as
  estimated at its own eval;
- strength: the anchor scores per table size with their trends, the
  run-local Elo (rolling median of the latest refit) and the instability
  ratio;
- alarm episodes (new / chronic / acked, with one line each);
- the health grid, one line per cell, with any alarm status;
- GPU shared memory against its baseline, data-quality warnings, and what
  changed since you last marked the run seen.

Every other run gets one line: cycle, step, last update, headline
strength and alarm count.

`--json` prints one object: `status` (as `GET /api/status`), `cards` and
`table` (the Runs view payloads `runs/cards` and `runs/table`), `evals`
(checkpoints and newest mini-eval per run) and `health` (the `health/grid`
payload for the runs shown in full, or `null`). Like `serve`, `status`
writes only to the dashboard store (`<runs_root>/_dash/<package>/`, or
`$BGRL_DASH_STORE/<package>`).

## export

One self-contained HTML file of one view: a read-only snapshot to attach
to a note or send to someone. It opens from disk (`file://`) without a
server or a network connection.

```bash
bgrl-dash export --game mygame                               # the Runs view
bgrl-dash export --game mygame --view health --runs run_a,run_b --out snapshots/
```

| Option | Meaning |
| --- | --- |
| `--game`, `--runs-root` | as for `serve` |
| `--view` | `runs` (default), `health`, `strength`, `curves`, `cycling`, `run`, `pick`, `compare`, `game` or `studies` (the list plus every named pool that has a fit; an export never starts a fit). The Gallery cannot be exported: its boards are drawn by the live server |
| `--runs` | the runs to show (default: the 2 most recently active; at most 4 for the chart views) |
| `--out` | a file, or a directory for the default name `<package>_<date>_<view>.html` (default: the current directory) |

The file holds the theme, Plotly (from the installed `plotly` package),
the page code, and the answers the chosen view asks for with those runs.
Some cheap toggles are included as well: x = step or cycle on Health and
Strength, both Elo modes, and every Curves key at the default x axis and
smoothing. Expect about 5 MB, most of it Plotly; the Curves view of a long
run is larger. The size is printed before the file is written.

In the snapshot:

- a banner reads "Snapshot of mygame · <date> · <n> runs · read-only";
- Refresh, auto-refresh, Save view, pin, mark-seen and adding or editing
  notes are disabled, with a tooltip saying they need the live server;
- other views stay in the bar, greyed, and say how to export them; a chart
  or a run that is not in the file says "not in this snapshot";
- links work: the view and runs are in the URL hash (`#v=health&r=run_a`),
  so Copy link gives a link to the same file and view.

## Command reference

Every subcommand takes `--game` (a package, a module, or one
`module:GAME`; required) and `--runs-root` (default `$BGRL_RUNS`, else a
`runs/` folder beside the bgrl checkout), and writes only to [the store](#the-store).

| Command | What it does | Main options |
| --- | --- | --- |
| `bgrl-dash serve` | the live dashboard on 127.0.0.1 ([Launching](#launching)) | `--port N`, `--rebuild`, `--no-browser` |
| `bgrl-dash status [RUN]` | the Runs view as text ([status](#status)) | `--json` |
| `bgrl-dash export` | a read-only HTML snapshot of one view ([export](#export)) | `--view V`, `--runs a,b`, `--out FILE\|DIR` |
| `bgrl-dash compute RUN` | checkpoint jobs: probe, value, gallery ([Checkpoint jobs](#checkpoint-jobs)) | `--jobs a,b`, `--steps s,t` or `--missing`, `--stride K`, `--force`, `--threads N`, `--gpu`, `--gpu-memory-fraction F` |
| `bgrl-dash gc` | remove computed results no run holds any more | `--dry-run` |
| `bgrl-dash states sample\|freeze\|verify\|list RUN` | gallery state sets ([State sets](#state-sets)) | `--n N` or `--per K`, `--strata a,b`, `--seed S`, `--set FILE`, `--json` |
| `bgrl-dash panels --check` | check `GameHooks.dash` against the runs ([Dashboard declarations](../topics/dashboard_declarations.md)) | `--run RUN`, `--json` |
| `bgrl-dash replays RUN` | replay commands for crash dumps and truncated games ([Replay links](#notes-saved-views-and-replay-links)) | `--round R` (scan one shard), `--json` |

Exit codes: **0** ok; **1** a checkpoint job failed (`compute`) or the
declarations have problems (`panels --check`); **2** a config error (an
unknown run, a bad option, a missing `--game`); **3** another job process
holds the job lock (`compute`). A page's "compute missing" button reserves
the lock before it starts the job process, so a second click on the same
run says "already running" instead of starting a second process.
`compute` without `--steps` computes every checkpoint that has no result
(`--missing` is the default and may be omitted).

## The store

```
<runs_root>/_dash/<package>/          ($BGRL_DASH_STORE/<package> when set)
  jobs.lock                           the job process holding the lock (pid, process
                                      creation time, command, run)
  derived/                            rebuilt at will: `serve --rebuild` drops it
    runs/<run>/fold.jsonl             the collector's append-only journal: per-cycle
                                      fold records, checkpoint index, ledger offsets
    runs/<run>/head.json              its small head: version, log offset, journal length
    runs/<run>/strength.json          per-study anchor results read from the mini-evals
    runs/<run>/replays.json           truncated games found by `replays --round`
    jobs_status/<run>.json, jobs.log  each run's last job progress; the jobs' output
    overlays/                         Gallery overlays drawn on request
  computed/                           expensive: pruned only by `bgrl-dash gc`
    ckpt/<weights hash>/<job>_<inputs hash>.json (+ .npz)   checkpoint job results
    sets/<module>/<schema>/           probe set, value set, frozen state sets
    boards/<set hash>/                Gallery boards, rendered once per state and viewer
    studies/<fit key>/                background study fits (queued, running, failed, done)
    studies/targets/                  which fit each study, pool or run scale shows
  user/                               what you made: never dropped
    dash.json                         eval roots, pools, saved views, run colours,
                                      last seen, pinned runs, acks
    server.pid                        the running server (pid, start time, port)
    notes.jsonl                       notes (append-only)
    states/*.json                     state sets you add by hand
```

The per-cycle tables and figures are built in memory from the fold and are
not written. A store made before this change may still hold
`derived/runs/<run>/tables.json`; nothing reads it, and it can be deleted.
The collector writes in proportion to what changed: once per new cycle
(about one cycle's worth of log, typically tens of kB) and nothing while
a cycle runs. A restart reloads the journal and re-reads only the log
written since the last new cycle. An older store's `state.json` is
converted the first time the server reads that run.
Deleting `derived/` is always safe (the next read rebuilds it). Deleting
`computed/` loses results you would have to recompute, and results of
pruned checkpoints cannot be recomputed. `user/` is yours. You may edit
`dash.json` while the server runs: the server re-reads it before each of
its own writes (when its time or size changed), so hand edits are picked
up on the next write and never overwritten with older settings. Only
user actions write it (mark seen, pin, saved views, and a run-bar
selection, which records a new run's colour); opening a page never does.

`user/server.pid` names the running server (pid, process start time,
port) and is removed when it stops. Two servers on one store work, but
each may overwrite the other's settings: a server that finds another live
one logs a warning, and the page shows a banner "another bgrl-dash (port
N) uses this store: settings may be overwritten".

## CPU and GPU

The dashboard is built to run beside training on the same machine.

- **The server** reads files and draws figures; it never imports torch.
- **Fits** (Studies, Pick checkpoint) run in a separate process at below-normal
  priority with the GPU hidden (`CUDA_VISIBLE_DEVICES=-1`) and capped
  threads.
- **Checkpoint jobs** (`compute`, the dash stage, a page's "compute
  missing" button) hide the GPU and check that CUDA is unavailable before
  loading a model, cap OMP / MKL / torch threads (`--threads`, default 4)
  and run at below-normal priority. One job process runs per package.
- **`--gpu`** is opt-in, for an idle machine: the job caps its CUDA
  memory per process (`--gpu-memory-fraction`) so an overrun raises an
  out-of-memory error instead of spilling into shared system memory, and
  empties the CUDA cache after every forward. Do not use it while a
  training run is using the GPU.
- **`bgrl-dash replays --round R`** reads a whole shard on the CPU; for a
  large game that takes minutes.


## Game declarations (`GameHooks.dash`)


How to write a declaration, step by step:
[Dashboard declarations](../topics/dashboard_declarations.md). This
section lists every field. A declaration is plain data in
`GameHooks.dash`; the game never imports `bgrl.dash`.

| Field | Meaning |
| --- | --- |
| `panels` | extra charts: `{id, title, tab, kind, series: [key glob], x, split_by, scale, thresholds, help}` |
| `labels` | `{key glob: {label, unit, fmt, kind, help}}`; `kind` is `rate`, `per_seat_share`, `game_units` or `count`; `help` is the key's info-icon text (one or two sentences: what it measures, then how to read it) and replaces the dashboard's own text for the matching keys |
| `passive` | head / move globs that mean "do nothing" (pass, stop, discard) |
| `rules` | `{rule_keys: [game.* / spec keys that are rules], shares_rules_with: [modules]}`: which runs are comparable |
| `states` | `"module:fn"` giving labelled states for the gallery |
| `metrics`, `figures` | `{name: "module:fn"}` for extra tables or figures; an entry may instead be `{fn, title, help, columns}` (below) |
| `timeout_s` | seconds a `metrics` / `figures` call may take (default 20) |
| `fanout` | `{container glob: [dim names]}`: ids under a container of your metrics become dimensions of one key (below) |
| `allow` | `[key glob]`: subtrees the dashboard skips by default that your game wants read |
| `display_name` | the game's name in the page header (default: the GameModule's `name`, else the package name as written) |

Conformance check **T25** validates the declarations without importing the
referenced functions. What each field does in the dashboard:

**panels.** Each panel is drawn on the dashboard's **Game** tab (`tab:
"game"`, the default); one panel may say `tab: "health"` to appear below the
Health areas as well (a second one stays on the Game tab, with a note).

- `series`: globs over the metric keys the runs log, the names the Curves
  picker shows (`game_diag.price_*`, `per_phase.decisions_frac`).
- `kind`: `line` (default), `area`, `stacked` (areas stacked per run),
  `bar` (each series' latest value), `heatmap` (series x checkpoints, first
  run), `table` (latest / mean / min / max per series) or `stat` (the latest
  value, large).
- `split_by`: `none` (default), `family`, `phase`, `role` (the game role
  of a seat, from `role_of`), `row_role` (learner vs other training rows),
  `seating_entry`, `num_players` (the key's player-count split, else its
  families mapped to their table sizes), or a dimension your `fanout`
  declares. A key logged without that split draws nothing for it. `seat`
  is not an option: no framework key is logged per seat, and
  `split_by: "seat"` fails validation with "no framework key has a seat
  dimension; use role or a declared fanout".
- `x`: `step` (default), `cycle` or `time` (hours since the run's first
  round). `thresholds`: numbers or `{value, label}`, drawn as labelled
  lines. `help`: the text of the panel's (?) button.
- `scale`: optional. Without it every matched metric is drawn on its own
  y axis, and only the split values of one metric share one. A declared
  `scale` puts all of the panel's facets on one shared y on purpose; the
  range guard ([Reading the charts](#reading-the-charts)) still splits
  them when their magnitudes differ too much.

A glob that matches nothing makes the panel say so, with the closest keys
("did you mean game_diag.price_opening?").

**labels.** A label and unit show in hovers, tables and stat panels. `kind`
sets the key's scale: `rate` (0..1), `count`, `game_units` (one scale per
`unit`) or `per_seat_share`: a seat's share of wins, drawn as **share x N**
so 1.0 is a fair seat at any table size, with a fair-share line (Health's
Data area also plots each per-seat-share key's deviation from 1/N).
A glob that contains `=` names **split values** instead of keys:
`"family=big_*": "big board"` is how a family (or any other
split dimension) value reads in chart legends, facet titles and Cycling
rows; without one the page shows `big_v2 · family`.

**passive.** Globs over the action-mix moves, which are named
`phase/move` (`auction/pass`, `build/stop`); a glob may name the move alone
(`pass`) or with its phase (`build/stop`). When declared, Health's Policy
area adds the *retreat to inaction* charts: the passive share per phase,
decisions per game and margin per seating entry (against bots, a policy that
learns to do nothing shows fewer decisions and a smaller margin).

**rules.** Which config keys are rules of the game decides whether two runs
can be compared head to head (Compare, "What differs"). Without a
declaration every spec parameter and `game.*` key counts as a rule.
`rule_keys` narrows that to the listed globs (`params.div_rounding`,
`game.*`); `shares_rules_with` names the package's other modules whose
engine plays the same game (their runs compare through shared bots).

**fanout.** The dashboard turns the ids under its own containers
(`per_family.<family>`, `per_phase.<phase>`, `per_role.<role>`, ...) into
dimensions of one key. `fanout` does the same for containers of your
metrics: `{"game_diag.cards_by_role": ["role", "card"]}` turns
`game_diag.cards_by_role.side_a.scout.bought` into the key
`game_diag.cards_by_role.bought` with dims `{role: side_a, card: scout}`,
so the key set does not grow with every card and each dim is a split-by
option (Curves, `split_by`, `ctx.series(..., split=)`). The glob is matched
against the key's leading segments (as many as the glob has; the longest
match wins), after the framework's own fan-out (`game_diag.all.` is
already stripped). Dim names are `[a-z0-9_]`, at least one per container,
none repeated. A key that already has one of the dims, or is too short to
hold every id plus a leaf, is left alone.

**allow.** Globs over subtrees the dashboard denies by default (per-actor
perf, `shutdown.*`, `bot_budget`, ...). A glob matches a key or any key
under it: `["perf.bots_by_group"]` brings that subtree back.

**display_name.** The game's name in the page header, one line of 1-60
characters. Without it the header uses the GameModule's `name`, else the
package name as written (`mygame`; no title-casing).

**metrics, figures.** `"module:fn"` functions called with one argument, a
context `ctx` (DeclCtx v2, below). A metrics function returns a list of
dict rows (a table on the Game tab); a figures function returns a Plotly
figure dict or an SVG string (import `bgrl.render` inside the function, as
the render hook does).

An entry is either the function (`"module:fn"` or a callable) or a dict
that also says how to read it:

```python
"metrics": {"turns": {
    "fn": "mygame.dash:turns",                 # required
    "title": "Turns per game",                 # the card title (default: the name in words)
    "help": "Turns of the newest games per family; shorter means faster play.",
    "columns": {"turns": "Mean turns per game in that cycle."},
}},
```

`help` is the card's info-icon text (one or two sentences, like a label's
`help`); without it the card shows a generic text. `columns` gives the info
text of the table's own columns (metrics only); a column without an entry
has no icon. Both forms can be mixed in one declaration.

They run in the dashboard server, but off its request thread: two worker
threads per server run declared calls, and the Game tab's card says
"Computing…" and polls until the result is ready. A call that runs longer
than `timeout_s` (default 20 s) shows "timed out after 20 s" in its card.
Python cannot stop a thread, so the call keeps running in the background:
its late result is discarded (logged once), and the same function of the
same run is not started again until it ends. Keep a function well under
the time-out (read a bounded sample, as the example's newest shard). The
result is cached per run, name and **cycle count**: a new cycle runs the
function again, activity between cycles does not. An
exception is shown in its card and never breaks the page. After editing
the function, restart the server (Python's module cache keeps the old code).

### The context (DeclCtx v2)

`ctx.api_version == 2`. Everything it returns is plain
lists, dicts, strings, numbers or `Path`s, a fresh copy per call, taken from
the run as it was when the call started:

| Member | What it gives |
| --- | --- |
| `ctx.run`, `ctx.game` | the run id and its game ref (`pkg.mod:ATTR`) |
| `ctx.run_dir` | the run directory (`Path`; read only) |
| `ctx.config` | the run's flattened config, `{dotted key: value}` |
| `ctx.series(key, split=None)` | `[{step, cycle, value}]` of a key without dimensions (the points the dashboard draws); with `split` a logged dimension (`family`, `phase`, `role`, `row_role`, `entry`, `move`, `num_players`, or a dimension your `fanout` declares; `seating_entry` means `entry`): `[{step, cycle, value, <split>: level}]` over the rows logged with exactly that dimension, sorted by cycle then level |
| `ctx.keys(glob="*")` | the run's metric keys matching the glob, sorted |
| `ctx.spec_families` | `{family: {param: value}}` of the self-play specs (first spec of a family) |
| `ctx.shards(cycle=None)` | finished experience shard paths, oldest first; with `cycle`, that cycle's shard (`[]` once gc'd) |
| `ctx.params` | request parameters (`{}` today) |

```python
def turns_by_family(ctx):
    """A metrics function: the latest turns per game of each spec family."""
    rows = ctx.series("game_diag.turns", split="family")
    last = max((r["cycle"] for r in rows), default=None)
    fams = ctx.spec_families
    return [{"family": r["family"], "players": fams.get(r["family"], {}).get("num_players"),
             "turns": r["value"]} for r in rows if r["cycle"] == last]
```

**states.** `"module:fn"` returning the positions the Gallery should always
show: a list of dicts `{name, spec, seed, moves, viewer?, labels?}` or
`(spec, seed, moves)` tuples. `moves` are the moves before the position,
plain (seats are filled in by replay) or as `[seat, move]` pairs, in their
JSON form. `labels` may name moves under `expected`, `dominated` or
`suspect` (checked for legality) and carry other keys such as a `note`
(shown). `bgrl-dash states freeze RUN --game PKG` stores them as a labelled
[state set](#state-sets); `states verify` replays them with the
current engine. Import the engine inside the function, as for metrics.

Check the declarations against real runs:

```
bgrl-dash panels --check --game mygame [--run RUN] [--json]
```

It lists each panel with the series each glob matches, unmatched globs with
suggestions, labels and passive globs that match nothing, and declared
functions that do not import. Exit 0 when clean, 1 otherwise. The Game tab
also shows an integration checklist: which optional hooks and declarations
the game has.

**What you get with no declaration.** Everything below works from what
every run logs, for any game:

- Runs, the Run page and `bgrl-dash status`: last activity, alarm episodes,
  strength against the anchor bots per table size, GPU memory;
- Health: the six areas (strength, data, learner, value, policy, system)
  from the framework's own metrics;
- Curves: every logged key, grouped, with a default scale per key
  (`*_frac` and results as probabilities, counts, milliseconds; anything
  else on its own scale) and its fan-out ids (family, phase, head, role,
  ...) as split-by options;
- with `role_of`, the role axis on Strength, Health, Studies and the Runs
  card ([below](#declaring-roles));
- Cycling, Strength, Studies, Pick checkpoint and Compare (with every spec
  parameter and `game.*` key counted as a rule, and another module of the
  package compared through the bots);
- the Gallery on states sampled from the run's shards
  (`bgrl-dash states sample`), with the game's `render` board, or a text
  board when it has none.

A declaration adds names and units, the inaction charts, narrower rules,
named gallery states and your own panels.

**A worked declaration.** A game's declarations usually live in a small
module of their own, here `mygame/dash.py`, plain data plus the functions
it names. It is a sketch of a three-to-five-player auction and
building game:

```python
_DIAG = "game_diag."                  # the keys the game's diag_game hook logs

LABELS = {
    _DIAG + "seat0_win": {"label": "first seat wins", "fmt": ".2f",
                          "kind": "per_seat_share"},
    _DIAG + "price_paid": {"label": "price over face value", "unit": "coins",
                           "fmt": ".1f", "kind": "game_units"},
    _DIAG + "turns": {"label": "turns per game", "fmt": ".0f", "kind": "count",
                      "help": "Turns in a finished game. A steady rise can mean stalling."},
    _DIAG + "truncated": {"label": "truncated games", "fmt": ".3f", "kind": "rate"},
}

PANELS = [
    {"id": "prices", "title": "Price over face value, by table size",
     "series": [_DIAG + "price_*"], "split_by": "num_players",
     "thresholds": [{"value": 0, "label": "face value"}],
     "help": "Mean price paid minus the printed value. Above 0: bidding wars."},
    {"id": "first_seat", "title": "First seat's share of wins", "tab": "health",
     "series": [_DIAG + "seat0_win"], "split_by": "num_players",
     "help": "Wins of the seat that moves first, as share x N: 1 is a fair seat."},
    {"id": "diagnostics", "title": "Game diagnostics", "kind": "table",
     "series": [_DIAG + "*"],
     "help": "Latest, mean, min and max of every per-game diagnostic."},
]

DASH = {
    "labels": LABELS,
    "passive": ["pass", "build/stop"],          # passing, and ending a build early
    "rules": {"rule_keys": ["params.scoring", "game.*"],
              "shares_rules_with": ["mygame.game", "mygame.game2"]},
    "states": "mygame.dash:states",             # named gallery positions
    "panels": PANELS,
    "figures": {"build_heat": "mygame.dash:build_heat"},
}


def build_heat(ctx):
    """Where track is built, from the newest shard (DeclCtx v2)."""
    from mygame import render_heat                # heavy imports inside
    shards = ctx.shards()
    if not shards:
        raise ValueError(f"{ctx.run}: no experience shard left")
    return render_heat(shards[-1], max_games=300)   # an SVG string


def states():
    """Positions the Gallery always shows. Import the engine here, not at
    module scope, so importing the game stays light."""
    return [{"name": "opening_gift", "spec": {"num_players": 3}, "seed": 0,
             "moves": [["bid", 0, 10], ["pass"], ["pass"]],
             "labels": {"suspect": [["pass"]], "note": "passing gives the share away"}}]
```

and in the game module, `hooks=GameHooks(..., dash=dash.DASH)`. Two
choices in it are worth copying:

- **`rule_keys`** lists the spec parameters that change the rules
  (`params.scoring`). A layout or augmentation option that every run is
  evaluated without is not a rule, so runs trained with and without it
  still compare head to head.
- **`shares_rules_with`** names the package's modules that play the same
  game with another engine or decision split, so their runs compare
  through the shared bots instead of not at all.

Check it with `bgrl-dash panels --check --game mygame`, then
`bgrl-dash states freeze RUN --game mygame` to freeze the named states.


### Declaring roles


In an asymmetric game (two sides with different moves and goals, or a
faction fixed to a seat) declare `GameModule.role_of(spec, seat)`. That is
all the dashboard needs. It calls `role_of` on the run's specs and on each
mini-eval ledger row's spec, torch-free, to map seats to roles; a ledger
slot's logged `role` wins. "Role" in the dashboard always means this game
role; the learner / other split of training rows is `row_role`. With
`role_of` (see [Roles](#roles-asymmetric-games)):

- self-play's per-role results (`per_role.<role>.result_mean`, `.games`)
  are one key each with the dimension `role`, so every chart can split by
  role;
- **Strength** scores the newest checkpoint's seats of each role against
  each bot, per table size N, against the role's own fair share (a side
  with an advantage is not expected to reach 1.0), and the **Runs** card
  gets a per-role row;
- **Health** Data shows the self-play win share x N per role;
- **Studies** labels the seat check **Faction balance** when every seat
  plays one fixed role, and lists the results per role and entrant.

A game without `role_of` shows none of this. A worked asymmetric
declaration, with sides `side_a` and `side_b` and a diagnostic the game
logs per side and card type (`game_diag.cards_by_role.<side>.<card>.bought`):

```python
# mygame/game.py
def role_of(spec, seat):
    """Seat 0 always plays side_a, every other seat side_b."""
    return "side_a" if seat == 0 else "side_b"

# mygame/dash.py
_DIAG = "game_diag."

DASH = {
    "display_name": "My Game",
    "fanout": {_DIAG + "cards_by_role": ["role", "card"]},
    "labels": {_DIAG + "cards_by_role.bought": {"label": "cards bought", "fmt": ".1f",
                                                "kind": "count"}},
    "panels": [
        {"id": "cards_by_side", "title": "Cards bought per game, by side",
         "series": [_DIAG + "cards_by_role.bought"], "split_by": "role",
         "help": "A side that stops buying has found a cheaper plan, or given up."},
        {"id": "cards_by_type", "title": "Cards bought per game, by card",
         "series": [_DIAG + "cards_by_role.bought"], "split_by": "card", "kind": "bar"},
    ],
}
```

The first panel splits by the game role (the `role` dim the fanout
names, the same name the framework uses for `per_role`), the second by a
dimension only this game has (`card`). Do not use `split_by: "seat"`: no
framework key has a seat dimension, and validation says so. If a
per-seat diagnostic matters, log it under a container and declare a
`fanout` for it (by `role`, or by a dimension of your own).

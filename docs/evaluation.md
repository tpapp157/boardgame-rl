# Evaluation and analysis

[Docs index](README.md)

## Entrants

| Id | Meaning |
| --- | --- |
| `<run>/<step>`, `<run>/latest` | a checkpoint |
| `bot:random`, `bot:greedy1`, `bot:minimax_<k>` | free bots. `greedy1` needs the state's `heuristic_value`; `minimax_<k>` works only for two-seat perfect-information games |
| `bot:<name>` | a bot the game module declares |

## bgrl-eval

```bash
# one table composition, every seat rotation, N games per cell (default 10)
bgrl-eval match RUN/latest bot:greedy1 bot:random --games 20

# ladder + chords + anchors over a run's whole archive
bgrl-eval ladder RUN --anchors bot:random bot:greedy1

# refit and print ratings from a study's ledger
bgrl-eval ratings mini_c12 --run RUN

# refit from many study ledgers at once, each game counted once
bgrl-eval ratings --pool 'mygame_*' --exclude 'mygame_old_*' --eval-root ../runs/_tournaments/mygame

# approximate best response: train an exploiter run against a frozen checkpoint
bgrl-eval abr RUN/latest --cycles 5
```

In `match`, repeat an id to seat copies: `match A A B` seats two copies of
A and one of B. Common options:

| Option | Meaning |
| --- | --- |
| `--spec JSON` / `--families` | the specs to play (default: the game's `eval_specs`) |
| `--device cpu\|cuda` | inference device (default `cpu`) |
| `--sample [--temperature T]` | NN entrants sample instead of playing greedily |
| `--truncated-as tie\|exclude` | how games stopped by the turn cap are scored |
| `--anchor ID` | the entrant fixed at Elo 0 |
| `--json` | print one JSON object (result + summary + ratings) |

Results go to an append-only **ledger**:
`<runs_root>/<run>/eval/<study>/results.jsonl`, or
`<runs_root>/_eval/<study>/` when no entrant belongs to a run. Rerunning a
study resumes it. Ratings are fitted with Plackett-Luce / Bradley-Terry
and reported as Elo with bootstrap confidence intervals. Ledger rows
identify checkpoints by weights hash, so a renamed run still matches its
rows.

**Games with more than two seats.** Each finished game enters the fit as
one RANKING of its seats (by the primary stream, then `hooks.rank_key`),
with tied seats in one block -- a Plackett-Luce observation, not a set
of pairwise results. A table with several copies of one entrant (A A B)
counts each copy as a seat in that ranking and also gets its own
`composition=` split, so "two copies of A against one B" is never
silently merged with A vs B heads-up. Splits by `num_players` keep 3p and
4p strengths apart (kingmaking and seat effects differ). The framework
test F8 checks that the fit recovers known strengths on simulated 2-5
seat ledgers with multi-copy tables. The summary's per-seat table is the
rotation check: a large spread between absolute seats means a first-player
effect (or an encoding bug).

### Pooling ledgers

A joint fit over several studies, such as every 3p match study of a series
of tournaments, reads the study ledgers as a **pool** instead of a hand-made
concatenation:

```bash
bgrl-eval ratings --pool 'mygame_*' --exclude 'mygame_old_*' --eval-root ROOT --anchor bot:greedy
bgrl-eval ratings --pool pools/mygame_3p.json          # a pool file
```

| Option | Meaning |
| --- | --- |
| `--pool GLOB` | every study dir under the eval root whose name matches |
| `--pool FILE` | a JSON pool file: `{"roots": [...], "include": [globs], "exclude": [globs], "include_typed": [globs], "exclude_derived": true}`; relative roots are relative to the file |
| `--exclude GLOB` | leave out matching study dirs (repeatable; added to a pool file's own) |
| `--audit` | also run the intransitivity null (200 simulations per split; slow on big pools, off by default) |

What the pool does:

- **Each game counts once.** Rows are matched across files by game
  identity: game module, seed key, moves hash, the seats' entrants
  (by weights hash) in seat order, and spec. Rows without a moves hash
  match by (study, game index). The first copy, in path order, is kept.
- **Derived dirs are dropped whole.** A dir whose every game also appears
  in another pooled dir is a concatenation of other ledgers, and is
  reported as derived rather than read. Of two identical
  copies, one stays.
- **Typed studies stay out.** Dirs named `crossplay_*`, `abr*` or
  `heldout_*`, or whose `plan.json` has a `kind`, measure something
  other than ladder strength. They are listed as typed and pooled only
  when a pool file's `include_typed` names them.
- **Provenance comes first.** The output opens with a header giving the
  studies used, unique games of rows read, duplicates dropped, the
  derived and typed dirs, and any study whose rows were already pooled.
  With `--json` it is the `provenance` field.

Do not concatenate ledgers with `cat` into a new study dir. The copy
double-counts every game in any later pool that also reads the originals.
A pool detects such a copy as derived and leaves it out.

### Studies in the dashboard

`bgrl-dash serve` has a **Studies** tab that does the same fits in the
background ([Training dashboard](dashboard_reference.md#studies)). A named pool there
is the same pool spec, kept in the dashboard's `user/dash.json`:

```json
{"eval_roots": ["_tournaments/mygame"],
 "pools": {"mygame 3p": {"roots": ["_tournaments/mygame"], "include": ["mg_*"],
                         "exclude": ["mg_5p_*"], "anchor": "bot:greedy"}}}
```

Roots are relative to the runs root. `{"file": "pools/x.json"}` reuses a
pool file shared with `bgrl-eval ratings --pool`. Fit options sit next to
the spec: `anchor` (default: the most-played bot), `n_boot` (200),
`prior` (0), `truncated_as` (`tie`) and `cluster_by` (default
`["study", "cell", "game_in_cell"]`: one cluster per deal). The seat
rotations of one deal share its seed, so they are one independent unit,
not k games; resampling single games would make the CIs and Pick's
P(best) too optimistic. A row without `game_in_cell` is its own deal.
`cluster_by: []` resamples games, as `bgrl-eval ratings` does.
`cluster_by: ["study", "cell"]` resamples whole tournament cells instead.
Use it only when cells share seeds (common random numbers); with one
composition and its own seeds per cell it mostly measures the schedule,
and an entrant seen in a single cell gets a CI that is too narrow. The Elo
of a dashboard fit equals `bgrl-eval ratings --pool` on the same pool and
anchor; the CIs differ by the clustering.

The dashboard adds two readings per table size N:

- **Context.** For each pair A, B: A's score against B split by who else
  sat at the table, with a chi-square test of "the split does not matter"
  and a Benjamini-Hochberg q over every tested pair. It is the N-player
  analogue of the 3-cycle audit. Many pairs that differ by table mean the
  ladder is not one number: an Elo averages over the table mixes the
  schedule happened to play, and d(Elo) between checkpoints from different
  tournaments mixes strength with schedule.
- **Seat scores.** Each absolute seat's mean finished-ahead score with a
  CI; with rotated seating every seat should read 0.5.

For picking a checkpoint, each fit also gives every checkpoint its
**P(best)** within its run: the share of bootstrap resamples in which it
has the run's highest Elo (`ratings.fit(..., keep_draws=True)` returns the
draws behind the CIs; default off, results otherwise unchanged). The
dashboard's [Pick checkpoint](dashboard_reference.md#pick-checkpoint) view ranks a
run's checkpoints with it and generates the `bgrl-eval match` commands of
a confirmation tournament.

**Coop games** (`outcome="coop"`) have no ranking: every seat shares one
result. `bgrl-eval` reports the mean primary return per entrant with a
95% interval and skips the rating fit; `match A` (one entrant) is
allowed for a single-seat game.

**Roles.** When the game declares `role_of`, ledger slots carry the role
and the report adds a `by game role` table: each entrant's mean primary
return per role, with an interval. Read this, not the overall Elo, in a
one-vs-many game, where one side may win most games by design.

## Mini-eval

When `eval.enabled` is true, every training cycle ends with a mini-eval.
The newest checkpoint plays the previous checkpoint
(`eval.include_prev`), the `eval.anchors`, and the fixed agents of the
seating mixture (`eval.include_seating`), with `eval.games_per_cell`
games per cell. Ratings are refit over all `mini_c*` ledgers of the run,
so the whole run shares one Elo scale. Pass `--no-mini-eval` to `bgrl-run`
to skip it for one invocation.

Early in a run the newest checkpoint often wins every game against a weak
anchor. The maximum-likelihood rating is then infinite. The mini-eval fit
therefore uses a weak prior (`ratings.fit(..., prior=1.0)`), worth about
one virtual game per entrant against an average one. The rating stays
finite, and with hundreds of games the prior moves it by only a few Elo. An
entrant that never lost a point is marked `>` in the report line
(`Elo >+350`), and one that never won `<`: the true value lies beyond the
number. `bgrl-eval` ratings stay maximum-likelihood (`prior=0`).

Every per-anchor score of a 2-seat game carries a Wilson 95% interval,
`vs bot:greedy1 0.56 [0.39, 0.72] (32)`. With 32 games per cell that is
about +-0.16 at 0.5, so the mini-eval tracks a trend; it cannot rank two
nearby checkpoints. To pick the best checkpoint of a run, play a few
hundred seat-rotated games per candidate with `bgrl-eval match`.

For a coop game the mini-eval plays every entrant alone at its own tables
and prints mean primary returns with intervals instead of Elo:
`mini-eval: run/12000 mean score 71.3 [68.0, 74.6] (32); vs prev +2.1`.

**More than two seats: the rank score.** At a table of N > 2 the newest
checkpoint fills N-1 seats and the opponent one, in every rotation. A win
rate would not compare them, so the report prints a rank score:
`vs prev rank score 0.53 [0.47, 0.59] (48)`.

- *Score* (`stats.rank_score`). Each seat gets its finishing place, scaled
  to 1 = first and 0 = last. Tied seats share the mean of their places, and
  places follow the primary return, then the game's `rank_key`, as in the
  ratings. With D = the mean over A's seats minus the mean over B's, the
  game scores 1/2 + (N-1)/N x D. That is the share of (A seat, B seat)
  pairs in which A finished ahead, a tie counting half: 0.5 is even, and 1
  means every A seat beat every B seat, at any N. A truncated game counts
  as a tie.
- *Not an Elo.* The score is never converted to Elo, and it is not a win
  rate. In a game without a `rank_key`, where all losers tie, the newest
  checkpoint cannot reach 1, because only one of its seats can win.
- *Interval.* The rotations of one deal share a seed, so deals, not games,
  are the independent unit. The 95% interval uses a standard error clustered
  by deal and Student's t, clamped to [0, 1] (Wilson over the deals when
  they do not vary). Below 5 deals there is no interval and the report says
  `n too small`; raise `eval.games_per_cell`, which is the number of deals
  per opponent and eval spec.

**Several table sizes.** The first line of the report holds the Elo pooled
over every size; one line per size follows, with its own Elo fit and
scores:

```
mini-eval: run/12000 Elo +310 [+290, +331] (anchor bot:random; pooled over 3p, 4p)
  3p: Elo +350 [+318, +377]; vs prev rank score 0.53 [0.47, 0.59] (48); ...
  4p: Elo +281 [+255, +309]; vs prev rank score 0.46 [0.41, 0.51] (64); ...
```

Read the lines per size: a gain at one size can hide a loss at another in
the pooled number. Each size has its own Elo scale (anchor = 0), so compare
checkpoints within a line's size, not Elo across sizes.

**The `eval` event** in `metrics.jsonl` has these strength fields:

| Field | Content |
| --- | --- |
| `ratings` | `{id: {elo, lo, hi, games, bound}}`, pooled over table sizes |
| `ratings_by_n` | `{"3": {id: ...}, "4": ...}`, one fit per size; equal to `ratings` with one size |
| `vs`, `vs_prev` | the newest checkpoint's score this cycle against each opponent, and against the previous checkpoint |

A `vs` entry has `kind`, `score`, `score_lo`, `score_hi`, `n` (games),
`elo`, `lo`, `hi`, `bound` and `by_n` (the same keys per size). Check `kind`
before reading the score:

- `head_to_head`: the 2-seat win share, also given as Elo.
- `rank_score`: the score above. `elo`, `lo`, `hi` and `bound` are null;
  `n_groups` is the number of deals and `note` says when they are too few.

With 2-seat tables among the sizes, the entry itself is the 2-seat value;
otherwise it is the rank score over all games. Events from before this
change have no `kind`, `by_n` or `ratings_by_n`: their entries are 2-seat
win shares. Coop events have none of these either.

### Anchor scores, trends and instability

Elo from a refit moves whenever the pool or the anchoring moves. An
**anchor score** measures the newest checkpoint against one fixed bot
instead. It is a **fair-share score**: the entrant's mean per-seat share of
the primary result times the table size N (`stats.fair_share_score`). 1.0
is a fair share at any N; 1.5 at 3 players means half again more than
fair. Its 95% interval is a cluster bootstrap over (study, cell,
game-in-cell), since the seat rotations of one deal are not independent
games.

**Intervals at the boundary.** A percentile bootstrap over 64 games that
were all lost returns [0, 0], which reads as certainty; the true share
could still be about 3/64 (the rule of three). So when every game is lost
or won (or the bootstrap has no spread), `fair_share_score` reports the
Wilson interval of the per-game share over the number of independent
deals, scaled back to the fair-share unit (`method: "wilson"`). The
learner-among-bots CI (the round's normal approximation, scaled by N) gets
the same Wilson interval when it collapses, and every displayed bound is
clamped to [0, ceiling]. A **difference** of two scores (Compare, the
context gap) uses the Newcombe / MOVER interval built from each arm's own
interval (`stats.diff_interval`, `stats.newcombe_diff`); an arm with a
zero-width interval gives no verdict ("insufficient: one arm at the
boundary") instead of a normal interval resting on SE = 0. `bgrl-eval`'s
summary table does the same for a `prob` primary stream: `stats.mean_ci(...,
bounds=(0, 1))` clamps the normal interval to [0, 1] and uses Wilson for a
sample with no spread, so "0.000 [0.000, 0.000]" over 64 lost games now
prints about "[0.000, 0.057]".

The table design is part of the score: "how strong against bot X" depends
on who else sits at the table. The dashboard keeps two designs apart and
never draws them on one axis:

| Design | Table | Source |
| --- | --- | --- |
| `bot_vs_learners` | 1 bot among N-1 copies of the newest checkpoint | the mini-eval ledgers (`mini_c*`), per N |
| `learner_vs_bots` | 1 learner seat among bots | self-play rounds (`per_entry.vs_bots`); pooled over N when the run trains on several sizes |

A series pinned at its ceiling, such as learner copies that beat
`bot:random` every game, is marked **saturated**: there is nothing left to
measure against that bot.

**Trend verdicts.** `stats.trend` fits a Theil-Sen slope, the median of
pairwise slopes, which is robust to outliers. A moving-block bootstrap
gives its interval. The verdict is `up` or `down` only when that interval
excludes 0, otherwise `flat`; a run is never called improving on noise.

**Recent trend.** A slope over the whole run answers "is the end higher
than the start?", not "is it still improving?": a run that rose and then
collapsed keeps a positive whole-run slope. `stats.recent_trend` applies
`stats.trend` to the trailing window, the last 10 cycles or the last 25% of
the steps, whichever holds more points (`stats.recent_window`). The
dashboard's cards and tables show the recent trend; the whole-run trend is
kept as `trend_all` and shown beside it in the Strength tab.

**Drawdown.** `stats.drawdown(x, y, se, window=3)` asks whether a series is
down from its peak. The level is the trailing rolling median of 3 cycles
(one bad cycle cannot move it: at least 2 of the last 3 must be low), the
peak is the running maximum of that level, and the gap is now minus peak.
The gap's SE combines the two medians' SEs; each point's SE is its
measurement SE combined with tau, the series' own between-cycle SD (a
robust estimate from the median absolute first difference,
`stats.between_cycle_sd`). Policy oscillation is noise for the question
"has the level dropped?": against measurement SE alone, a run that swings
0.6 to 2.0 from cycle to cycle would always look 9 SE "down" from its
luckiest median. The series is **flagged** when the gap is more than 3 SE
below 0. On a flat series with pure measurement noise this happens in
under 1% of runs (unit test: 1,000 seeds). The result names the peak
checkpoint (the point holding the peak median), the peak and current
levels, the gap with its 95% CI and z.

**Instability ratio.** `stats.instability_ratio` is the cycle-to-cycle
movement of a series divided by its median within-cycle standard error.
The movement is the SD of the first differences divided by √2
(`method="diff"`), so a steady learning curve does not inflate it (the
plain SD of the series would count the trend as movement). Near 1,
the cycle-to-cycle movement is measurement noise. Well above 1, the policy
itself is moving from cycle to cycle, which is the signature of cycling;
one real run's anchor scores sat at about 4-6. `method="residual"` (around
the Theil-Sen line) and `method="raw"` (the plain SD) are kept for
comparison; the residual version removes a straight-line trend only.

## Analysis

The analysis tools run CPU-only by default. They hide CUDA and cap the
thread count, so they are safe to run beside a training job.

```bash
python -m bgrl.analysis.crossplay RUN --k 4 --games 4   # cross-play matrix of the last k checkpoints
python -m bgrl.analysis.replay SHARD GAME_IDX --out frames/ --gif
```

These library functions take a run's shards and checkpoints:

| Module | Purpose |
| --- | --- |
| `bgrl.analysis.action_mix` | action-mix drift across rounds |
| `bgrl.analysis.probe` | KL and entropy across checkpoints by (phase, head). `probe_policies` runs one checkpoint on the probe once and keeps a `PolicyRecord`; `policy_distance` then compares any two records (KL, total variation or Jensen-Shannon, by phase or head) without loading a model; `item_distances` gives the per-state terms. `build_probe(..., stratify='phase')` splits the draw evenly over phases so a rare phase is not left out. `PolicyRecord.to_arrays` / `from_arrays` store a record in any NPZ (the dashboard's probe job does) |
| `bgrl.analysis.value_health` | value-head health by game-progress decile |

`bgrl.analysis.discover` finds runs, checkpoints and shards.
`bgrl.analysis.rows` is the shared shard loader.

`bgrl.eval.stats` has power / games-needed estimates, SPRT and held-out
re-evaluation. `bgrl.eval.crossseed` builds cross-seed matrices.

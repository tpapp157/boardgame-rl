# Evaluation statistics: reference

[Map](../README.md) · Guide: [10. Evaluation](../guide/10_evaluation.md)

What each strength number of `bgrl-eval`, the mini-eval and the dashboard
measures, in a line or two, with the function that computes it. The
functions are in `bgrl/eval/ratings.py` and `bgrl/eval/stats.py`; their
docstrings and the papers they cite give the details.

## Ratings

| Number | What it is | Function |
| --- | --- | --- |
| Elo | a strength fitted to every game of a study (or a pool), on the usual Elo scale: 100 Elo is about a 64% expected score | `ratings.fit` |
| anchor | the entrant fixed at Elo 0; every other Elo is relative to it | `--anchor`, default the first id |
| interval `[lo, hi]` | a 95% bootstrap interval (`--n-boot` resamples, default 200) | `ratings.fit` |
| `>` / `<` (`bound`) | the entrant never lost (or never won) a point: its true Elo lies beyond the number | `ratings.fit` |

**The fit.** Each finished game is a ranking of its seats: by the primary
return, then by the game's `rank_key`, with tied seats in one block. The
rankings are fitted with Plackett-Luce, which for two seats is
Bradley-Terry. A table with several copies of one entrant counts each copy
as a seat. A game where every seat tied carries no information about
strength and is left out of the fit.

**Splits.** Results are fitted separately per player count and spec family,
and tables with several copies of one entrant also get a fit per
composition, so "two copies of A against B" is never merged with A against
B alone. Each split has its own Elo scale.

**The prior.** `bgrl-eval` fits by maximum likelihood. The mini-eval adds
a weak prior worth about one game per entrant against an average one, so
an entrant that won every game still gets a finite Elo. With hundreds of
games the prior moves an Elo by a few points.

**Connectivity.** Entrants that never met, directly or through others,
cannot share a scale; the fit anchors each connected group on its own.

## Scores

| Number | What it is | Function |
| --- | --- | --- |
| score | two seats: the share of games won, a draw counting half; 0.5 is even | `stats.head_to_head` |
| rank score | three or more seats: the share of (A seat, B seat) pairs in which A finished ahead, a tie counting half; 0.5 is even at any table size | `stats.rank_score` |
| fair-share score | an entrant's mean share of the primary result times the table size N; 1.0 is a fair share at any N | `stats.fair_share_score` |
| finished ahead | how often seat A placed above seat B at one table | `stats.finished_ahead` |
| mean score (co-op) | the mean primary return per entrant, with a 95% interval; co-op games get no rating fit | `bgrl-eval`, mini-eval |
| P(best) | the share of bootstrap resamples in which a checkpoint has its run's highest Elo | `ratings.fit(..., keep_draws=True)` |

**Rank score.** Each seat's place is scaled to 1 for first and 0 for last;
tied seats share the mean of their places. A truncated game counts as a
tie. The rank score is not a win rate and is never converted to Elo. In a
game without a `rank_key`, where all losers tie, a checkpoint that holds
several seats cannot reach 1, because only one of its seats can win.

**Fair-share score.** A role of an asymmetric game is compared with that
role's own fair share, since one side may be favored by design. Two table
designs are kept apart and never drawn on one axis:

| Design | Table | Source |
| --- | --- | --- |
| `bot_vs_learners` | one bot among N-1 copies of the newest checkpoint | the mini-eval ledgers, per N |
| `learner_vs_bots` | one learner seat among bots | self-play rounds against fixed bots |

A series pinned at its ceiling (copies that beat a bot in every game) is
marked **saturated**: that bot no longer measures anything.

## Intervals

| Interval | Used for | Function |
| --- | --- | --- |
| Wilson | a share of games (two-seat scores), and any share with no spread | `stats.wilson` |
| clustered by deal | rank scores and fair-share scores: the seat rotations of one deal share a seed, so deals, not games, are the independent unit | `stats.rank_score`, `stats.fair_share_score` |
| Newcombe (MOVER) | the difference of two scores | `stats.diff_interval`, `stats.newcombe_diff` |
| clamped mean | the mean of a `prob` stream, kept inside [0, 1] | `stats.mean_ci` |

- Below 5 deals a rank score has no interval; the report says
  `n too small`.
- When every game was won or lost, a bootstrap interval collapses to a
  point. bgrl then reports the Wilson interval over the deals, so 64 lost
  games read about `[0.000, 0.057]`, not certainty.
- A difference with one arm at the boundary gives no verdict
  ("insufficient: one arm at the boundary").
- The dashboard's study fits resample by deal (`cluster_by`, default
  `["study", "cell", "game_in_cell"]`); `bgrl-eval ratings` resamples
  games. The Elo values agree; the intervals differ.

## Over the course of a run

| Number | What it says | Function |
| --- | --- | --- |
| trend | `up` or `down` only when the 95% interval of the slope excludes 0, else `flat`. The slope is Theil-Sen (the median of pairwise slopes); the interval is a moving-block bootstrap | `stats.trend` |
| recent trend | the trend over the last 10 cycles or the last 25% of steps, whichever holds more points: "is it still improving?" | `stats.recent_trend` |
| down from peak | the rolling median of the last 3 cycles is more than 3 standard errors below the best rolling median so far. The error includes the run's own cycle-to-cycle swing, so oscillation alone does not trigger it; on a flat, noisy series it fires in under 1% of runs | `stats.drawdown` |
| instability ratio | cycle-to-cycle movement divided by the measurement error. Near 1, the movement is noise; well above 1, the policy itself changes from cycle to cycle, the signature of cycling | `stats.instability_ratio` |

## Planning games

| Function | Answers |
| --- | --- |
| `stats.games_needed(delta_elo, alpha=0.05, power=0.8)` | how many games detect a difference of `delta_elo` |
| `stats.power(n, delta_elo)` | the chance that `n` games detect it |
| `stats.sprt(results, elo0, elo1)` | a sequential test that stops as soon as the games decide between two hypotheses |
| `stats.held_out(...)` | replays a "best" checkpoint's cells with new seeds, so its rating is not inflated by having been picked |

For two seats, `games_needed(100)` is 98 games, `games_needed(50)` is 382,
and `games_needed(20)` is about 2,400.

## Dashboard readings

| Reading | What it shows |
| --- | --- |
| Context | per pair of entrants and table size: A's score against B split by who else sat at the table, with a chi-square test and a Benjamini-Hochberg q over all pairs. Many differing pairs mean that one Elo cannot describe the field |
| Seat scores | each absolute seat's mean finished-ahead score; with rotated seating every seat should read 0.5 |
| Intransitivity audit | rock-paper-scissors triples in the results, against simulations of transitive play (`--audit`) |

Where these appear: [Dashboard reference](dashboard.md#studies).

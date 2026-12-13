# Tournaments and ratings

[Map](../README.md) · Used in: [10. Evaluation](../guide/10_evaluation.md), [11. Dashboard](../guide/11_dashboard.md)

**Read this when** you want one rating scale over a whole run or several
runs, a measure of how exploitable a checkpoint is, or a check for cycling
or private conventions between seeds.
**Skip it when** a `bgrl-eval match` against bots answers your question.

## The problem

`bgrl-eval match` plays one table composition. That answers "is A better
than B?", but not:

- How did strength develop over a run's 50 checkpoints? Playing every pair
  is too expensive.
- Which of several tournaments' entrants is strongest? Concatenating
  their results by hand counts some games twice.
- Does the model only beat itself? Self-play can find a policy that wins
  against its own copies and loses to a simple counter-strategy.
- Do strategies go round in circles (A beats B, B beats C, C beats A)?

## How it works

Every tournament writes its games to an append-only **ledger** (a
**study**), and ratings are always refit from ledgers. So tournaments can
be added, resumed and pooled at any time:

| Tool | What it plays | Answers |
| --- | --- | --- |
| `bgrl-eval ladder RUN` | each checkpoint against its nearest predecessors, a few random older ones ("chords"), and the anchors | strength over the run on one scale, at a cost that grows linearly with the archive |
| `bgrl-eval ratings --pool` | nothing: it refits several studies together | one scale over several tournaments, each game counted once |
| `bgrl-eval abr TARGET` | trains a short exploiter run against a frozen checkpoint, then plays the two | how exploitable the checkpoint is (approximate best response) |
| `python -m bgrl.analysis.crossplay RUN` | the last k checkpoints in every composition | whether recent checkpoints beat each other in a cycle |
| `bgrl.eval.crossseed` | checkpoints of independent seeds, at matched steps | whether seats do better next to copies of their own seed (a private convention) |

## How to use it

**A ladder over a run.** The anchors tie the run's scale to fixed bots:

```bash
bgrl-eval ladder mg_v1 --anchors bot:random bot:high --games 10
```

`--spine-k` sets how many predecessors each checkpoint plays (the
nearest-strength contrasts), `--chords` how many random older ones, and
`--table-sizes` which player counts. Rerunning the command after more
training adds only the new games.

**A pool of studies.** Refit every study whose name matches, each game
once:

```bash
bgrl-eval ratings --pool 'mg_*' --exclude 'mg_old_*' --anchor bot:high
```

The glob matches study directories under the eval root:
`<runs_root>/_eval` by default, `<runs_root>/<run>/eval` with `--run RUN`,
or any directory given with `--eval-root`. A pool file holds the same as
JSON, for reuse by the command line and the dashboard:

```json
{"roots": ["../_eval", "../mg_v1/eval"], "include": ["mg_*", "ladder*"],
 "exclude": ["mg_old_*"], "include_typed": [], "exclude_derived": true}
```

Pass it as `--pool pools/mg.json`; relative roots are relative to the
file (here `<runs_root>/pools/`). The output opens with a **provenance** header: the studies used,
unique games against rows read, duplicates dropped, and the studies left
out (below).

**An exploiter.** Train a fresh model for 5 cycles against a frozen
checkpoint, then play them:

```bash
bgrl-eval abr mg_v1/latest --cycles 5
```

The exploiter run (`abr_<run>_<step>`) copies the target's settings, sits
the target in every other seat, and trains without a magnet, so it moves
towards a best response. The result is the exploiter's mean result
against the target per table size, beside the fair share. A large margin
means the target has a weakness that a dedicated opponent finds quickly.
`--warm` starts the exploiter from the target's weights; `--series
1000,2000` (or `all`) repeats the job over a run's checkpoints. With more
than two seats it is a proxy: the exploiter meets N-1 copies of the target.

**Cross-play.** Play the last 4 checkpoints against each other:

```bash
python -m bgrl.analysis.crossplay mg_v1 --k 4 --games 4
```

It prints the score matrix and flags rock-paper-scissors triples.

## Options

| Option | Default | Use it when | Effect |
| --- | --- | --- | --- |
| `--games N` | 10 | intervals are too wide | games per cell and rotation |
| `--anchors` (ladder) | `bot:random` | always; add a stronger bot once the model beats random | ties the scale to fixed bots |
| `--spine-k`, `--chords` (ladder) | 2, 1 | neighboring checkpoints are not separated | more contrasts per checkpoint |
| `--table-sizes` (ladder) | 2 | the game has more players | the player counts to play |
| `--exclude GLOB` (pool) | none | a study measured something else | leaves matching studies out |
| `--audit` (ratings) | off | you suspect cycling | tests for more rock-paper-scissors triples than transitive play would give; slow on big pools |
| `--truncated-as` | `tie` | truncated games should not count | `exclude` drops them |
| `--warm` (abr) | off | a fresh exploiter learns too slowly | starts from the target's weights |
| `--greedy` (abr) | off | you want the target's argmax play measured | by default both sides sample, so the target is measured as the mixed strategy it is |

**What a pool leaves out.**

- **Duplicates.** Games are matched across ledgers by their identity (game
  module, seed, moves, entrants by weights hash, spec). The first copy is
  kept.
- **Derived studies.** A study all of whose games appear elsewhere in the
  pool, such as a concatenation of other ledgers, is reported as derived
  and skipped.
- **Typed studies.** Studies named `crossplay_*`, `abr*` or `heldout_*`, or
  whose `plan.json` has a `kind`, measure something other than ladder
  strength. They join only when a pool file's `include_typed` names them.

## Check it

- The fit reports **connected components**: entrants that never met,
  directly or through others, are on separate scales. One component is the
  goal.
- The provenance header shows how many rows were dropped as duplicates.
- The dashboard's **Studies** view shows the same fits, with the context
  and seat-score checks ([Dashboard reference](../reference/dashboard.md#studies)).

## Pitfalls

- Do not concatenate ledgers into a new study with `cat`: the copy counts
  every game twice in any pool that also reads the originals. A pool
  detects it as derived, but only when the originals are in the pool too.
- Elo values from two different fits are different scales. Compare
  entrants within one fit, or pool the studies.
- A checkpoint picked as "best" from many has a rating inflated by the
  choice. Confirm it with new games: `stats.held_out` replays its cells
  with new seeds ([Evaluation statistics](../reference/eval_statistics.md#planning-games)).
- An exploiter that fails to win does not prove the target unexploitable:
  the budget was a few cycles.

## Reference

- [Evaluation statistics](../reference/eval_statistics.md): the fits,
  intervals and audits.
- [Command line reference](../reference/cli.md#bgrl-eval): every flag.
- [Run directory reference](../reference/run_directory.md#ledgers): the
  ledger format.
- Docstrings of `bgrl/eval/design.py`, `abr.py`, `crossseed.py` and
  `bgrl/analysis/crossplay.py`.

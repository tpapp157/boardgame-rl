# 4. Check and play

[Map](../README.md) · Previous: [3. Model](03_model.md) · Next: [5. First training run](05_first_run.md)

By the end of this chapter your game passes the conformance kit, you have
played it yourself, and the kit runs in your own tests.
Before this: [1. Game engine](01_game_engine.md),
[2. Encoder](02_encoder.md).

**At a glance**

- `bgrl-test --game mygame.game:GAME` runs the conformance kit: 26 checks
  of the engine, the encoder, the model and the play tools.
- Read the notes as well as the PASS lines: some warnings point at real
  problems.
- `bgrl-play --game mygame.game:GAME --vs bot:random` lets you play the game
  in the terminal.
- Put the kit in your own test suite with one parametrized test.

## Why

A bug in the rules or the encoder does not crash a training run. The run
goes on and learns the wrong game, or learns nothing, and you find out
hours later. The kit finds most such bugs in a minute: it plays hundreds of
random games and checks the contracts of chapters 1 to 3 at every step.
Playing a few games yourself finds the rest, such as a rule you
misread.

## The minimum: bgrl-test

```bash
bgrl-test --game mygame.game:GAME
```

The kit plays 200 games for each spec generator and each eval spec, using
the generators' defaults (empty `params`). It runs on the CPU, and takes
about 15 seconds for mygame. Each check prints one line:

```
PASS T1   fuzz: C-legal, C-settle, C-returns, caps, decisions/turn  [games=300 ... phases=1/1 ...]
PASS T2   replay determinism, C-rng, C-moves  [games=43 ...]
...
PASS T23  distinct legal cells get distinct logits on a fresh model (warning)  [...]
    note: WARNING: 1/32 decisions have distinct legal cells with identical logits ...
...
26/26 checks passed
```

- **PASS / FAIL** with the check's id and title, then its statistics in
  brackets.
- **note:** lines under a check: things it skipped, or warnings that do not
  fail it.
- A failed check prints its details below it: the spec, the seed and the
  moves that lead to the problem. Replay them to debug.

The command exits with 1 if any check fails, and 2 if the game cannot be
loaded. The checks, by group:

| Group | Checks |
| --- | --- |
| rules and results | T1 random play, T1b game config, T2 replay, T3 clones, T11 returns |
| encoder | T4 cells, T5 schema, T12 symmetries, T24 relative seats |
| hidden information | T6 resampling, T9 planners, T10 simultaneous moves, T15 views |
| model | T7 padding, T13 privileged tensors, T23 distinct cells |
| packaging | T8 imports, T25 dashboard declarations, T26 summary splits |
| play tools | T14, T16 to T20, T22 |

The [conformance checks reference](../reference/conformance_checks.md)
lists what each check does.

## Notes worth reading

A note does not fail the check, but some deserve a look:

- **T1 unreached phases.** A declared phase that random play never reached
  was not tested. See [Rare phases and dead ends](#rare-phases-and-dead-ends).
- **T23 identical logits.** Two distinct legal moves got the same score
  from a fresh model, so the model cannot tell them apart. Either the
  options are truly the same, or the encoder lost what makes them differ.
  mygame shows the harmless case: two empty piles with equal prizes are
  the same choice. A grid whose cells do not carry their row and column is
  the harmful case.
- **T6 streams.** In a game with chance, planners must not see the real
  future. T6 warns when play after `resample_hidden` still draws from the
  original random streams
  ([Randomness and replay](../topics/randomness_and_replay.md)).
- **T15 "alternatives=not exercised".** No two histories the player could
  not tell apart were found. That is normal when every move is public.
- **"not applicable" and "skipped".** The game does not use the feature,
  or has not declared what the check needs (T24 checks seat blocks only
  when the encoder declares `seat_tensors`).

## Play it yourself

```bash
bgrl-play --game mygame.game:GAME --vs bot:random
```

You play seat 0; `--vs` names the controllers of the other seats
(`bot:high`, `bot:greedy1`, or a trained checkpoint later). In the loop,
type `legal` to see the numbered moves, `move m3` or `move 4>1` to play
one, `state` to show the position, `undo` to take back a move, and `help`
for the rest. mygame refuses `undo` after a move that drew a card, since
you have seen the card: a state says so with `last_ply_blocks_undo`.

```
legal moves:
  main:
    [m0] Play 4 on pile 1 (4>1)
    [m1] Play 4 on pile 2 (4>2)
    ...
    [m9] Swap the hand (swap)
```

The move names come from the game's `describe_move` hook, which the play
tools require. mygame's other interactive hooks show the position as
tables and give each move a short name to type (`4>1`);
[chapter 12](12_rendering_and_ui.md) adds them one by one. Without
`move_visibility`, other seats' moves in a game with hidden information
are shown as "P1 acts in main".

Choose the variant with `--spec '{"num_players": 3}'` and the seed with
`--seed`. Play at least one full game of every variant you plan to train.

## Put the kit in your tests

One parametrized test runs every check as its own test case. This is
mygame's, from [tests/test_mygame.py](../examples/mygame/tests/test_mygame.py):

```python
import pytest
from bgrl.testing import conformance as C

@pytest.mark.parametrize("game,check", C.pytest_cases("mygame.game:GAME"))
def test_conformance(game, check):
    r = C.run_check(game, check, C.KitConfig(games=20))
    assert r.passed, r.details
```

`games=20` keeps it fast enough for every commit. Run the full kit with the
default 200 games before you start a long run. Add tests of your own for
rules the kit cannot know, such as "a full pile goes to the highest total".

## Common options

| Option | What it does | Use it when | Default |
| --- | --- | --- | --- |
| `--only T1,T4` | runs only the named checks | you are fixing one problem | all checks |
| `--games N` | games per spec generator and eval spec | a quick check (20), or a thorough one before a long run | 200 |
| `--seed S` | the kit's seed | a failure seems to depend on luck | 0 |
| `--run-config FILE` | tests the spec params that a run file uses | always, before training with that file | empty params |
| `--planning-bots skip` | leaves `greedy1` and `minimax` out of T1 and T9 | they are slow on games with hundreds of moves | `auto` |
| `--require-all-phases` | makes T1 fail on an unreached phase | your test suite must cover every phase | warn |
| `--json FILE` | also writes the results as JSON | a script reads them | off |
| `--max-seconds X` | soft time budget per check | a check takes too long | 300 |

**Test what the run plays.** By default the kit calls every generator with
empty `params`. A run usually passes others (a player count, a variant).
`--run-config runs/mg_v1.json` tests those, including the start and end
values of scheduled params:

```bash
bgrl-test --run-config docs/examples/mygame/runs/mg_v1.json
```

## Rare phases and dead ends

**Rare phases.** Random play may never reach a phase that needs an unusual
position, such as a tie-break round. T1 lists each such phase in a note.
To test it, give the game positions that reach it:
`GameHooks.fixture_states` returns `[(spec, seed, moves)]`. The kit replays
each from `new_state(spec, seed)`, and every position along the way joins
the checks.

**Dead ends.** A dead end is a decision with no legal move in a game that
has not ended. It usually means an earlier decision offered an option that
cannot be completed, such as "build" when nothing is affordable. T1 reports
the phase, the decision and the option that led there, and a position you
can paste into `fixture_states`. T1 also looks ahead from some positions to
find such options, within a time limit, so a pass is not a proof.
[Multi-part moves](../topics/multi_part_moves.md) shows how to offer only
options that can be completed.

## Reference

- [Conformance checks reference](../reference/conformance_checks.md): every
  check, `KitConfig`, and the JSON output.
- [Command line reference](../reference/cli.md): every flag of `bgrl-test`
  and `bgrl-play`.
- [13. Play and inspect](13_play_and_inspect.md): the full play tools,
  including the browser view.

## Next

[5. First training run](05_first_run.md): train mygame from a run file.

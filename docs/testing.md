# Testing

[Docs index](README.md)

## Test suite

```bash
python tools/precommit.py [--jobs N]              # ruff (if installed) + layering + fast suite, in parallel
pytest -m "not slow and not gpu"                  # fast CPU suite
pytest                                            # everything except gpu tests (includes slow)
pytest -m slow                                    # multi-process / longer tests
BGRL_TEST_GPU=1 pytest -m gpu                     # GPU tests (opt in)
```

Unless `BGRL_TEST_GPU=1` is set, `tests/conftest.py` does three things:

- hides CUDA (`CUDA_VISIBLE_DEVICES=-1`) before torch is imported;
- caps the OMP / MKL / torch thread pools at 4;
- asserts that CUDA is unavailable.

So the default suite never touches the GPU. Layout:
[tests/README.md](../tests/README.md).

### Browser checks (dashboard)

The dashboard's JavaScript has no unit tests (there is no node on this
machine). `tests/browser/` drives the real page instead: it starts the
dashboard server in-process on the fixture runs_root
(`tests/fixtures/dash/runs`, store in a tmp dir, fixed clock) and opens it
in headless Microsoft Edge through Playwright. Any console error, console
warning or page error fails the test.

```bash
pip install playwright                             # once; uses the installed Edge, no browser download
BGRL_TEST_BROWSER=1 pytest tests/browser           # opt in (marker `browser`)
```

Without `BGRL_TEST_BROWSER=1` these tests are skipped, so the default suite
and `tools/precommit.py` do not need a browser. They never read your runs root.
Run them after any change under `bgrl/dash/static/` or to a view payload.

## Conformance kit

```bash
bgrl-test --game mypkg.game:GAME [--only T1,T4] [--games 200] [--seed 0] [--json out.json]
          [--require-all-phases] [--planning-bots auto|skip]
bgrl-test --run-config runs/my_run.json [...]            # with the spec params of a run
```

The kit runs many games of each spec generator and eval spec. It checks
the following:

- engine contracts and returns, and the [game clock](adding_a_game.md#a-game-clock)
  if there is one;
- determinism and replay from `(spec, seed, moves)`;
- encoder and schema consistency;
- seat permutation;
- hidden-information leaks;
- import layering;
- the interactive hooks;
- the model the game trains (padding invariance T7, privileged isolation
  T13, distinct logits for distinct legal cells T23);
- the dashboard declarations in `GameHooks.dash`, when set (T25).
  This check is cheap and imports none of the referenced functions;
- the keys in `GameHooks.summary_splits`, when set (T26): each must occur in
  the specs of every spec generator. Otherwise the round summary has only a
  `None` split for it, and self-play logs a warning.

Every bundled game passes it. Run it on your own game before training.
In a game's test suite, one parametrised test runs every check, the
interactive group (T14-T22) included:

```python
import pytest
from bgrl.testing import conformance as C

@pytest.mark.parametrize("game,check", C.pytest_cases("mypkg.game:GAME"))
def test_conformance(game, check):
    r = C.run_check(game, check, C.KitConfig(games=20))
    assert r.passed, r.details
```

T14-T22 report "not applicable" for a game without `describe_move`.

### Check ids

Results, `--only` and error messages name the checks by id.

| Id | Checks |
| --- | --- |
| T1 | random play: legal moves, settling, returns, caps, decisions per turn, phase coverage, dead ends |
| T1b | `GameConfig` fields that `new_state` reads are declared as data |
| T2 | replay from `(spec, seed, moves)` is deterministic |
| T3 | a clone is exact and independent of the original |
| T4 | each legal move has its own policy cell; masks match the cells; decoding |
| T5 | schema, dtypes, static tensors, wire round trip, schema hash |
| T6 | `resample_hidden` keeps the player's encoding and legal moves |
| T7 | the model's output does not depend on padding |
| T8 | import layering: no torch at module scope in game code |
| T9 | planning bots give the same move after `resample_hidden` |
| T10 | simultaneous choices: pending choices hidden, their count shown |
| T11 | returns: constant sum (free-for-all) or shared (co-op), ties symmetric, seat swaps |
| T12 | symmetries: inverse cells, masks, equivariant states |
| T13 | privileged tensors appear only in the privileged view |
| T14 | the engine trace changes nothing |
| T15 | no hidden information in anything a player is shown |
| T16 | render anchors exist and stay inside the frame |
| T17 | save and load round trip, branches, corrupted saves |
| T18 | undo |
| T19 | sessions finish through the local client and the CLI |
| T20 | observing consumes no randomness; every move can be described |
| T22 | the web server rejects bad requests |
| T23 | distinct legal cells get distinct logits on a fresh model (warning) |
| T24 | relative seat tensors rotate with the encoded player |
| T25 | dashboard declarations (`GameHooks.dash`) are valid |
| T26 | `summary_splits` keys occur in the specs of every generator |

T21, the external agent protocol, is tested by `bgrl-agent-check`, not by
the kit.

### Testing the specs of a run

By default, the kit calls every spec generator with empty params. A run
often passes others (a player count, a layout, a rule cost). `--run-config`
takes them from `selfplay.specs` of a [run file](running.md#run-files) or of
a run's `config.json` (the latter also needs `--game`):

- every entry's `params` are tested. With `param_schedules`, the kit tests
  the schedules' start values and their end values, together with the
  constant params;
- a generator that the run does not use still gets empty params;
- the number of games stays the same: the draws cycle through the params of
  a generator. T1 warns when `--games` is smaller than that number;
- only the generator params are used. The kit keeps the game's default
  config and prints a note when the run sets `game.*` values.

In a test suite, pass `KitConfig(generator_params={"base": [{"hand_size": 8},
{"hand_size": 10}]})`. An unknown generator name raises a `ConfigError`.

### Slow planning bots

T1 also plays the framework's planning bots, when the game supports
them: `greedy1` (the state has `heuristic_value`) and `minimax_2`.
T9 compares their moves. With hundreds of legal moves per decision this can
take most of the time. `--planning-bots skip` (`KitConfig(planning_bots="skip")`)
leaves them out of both checks, and the results say so. The game's own bots
still run. Use it while developing, but run the full kit before you train
against a planning bot or evaluate with one.

### Dead ends

A dead end is a decision with no legal move in an unfinished game. The cause is
usually an earlier decision that offered an option the seat cannot complete.
T1 reports each phase in which this happens:

- how many games ran into it, or that it was found by looking ahead;
- the decision that offered the bad option, and the option;
- the position before it, ready to paste into `GameHooks.fixture_states`, and
  the moves that lead from there to the dead end.

T1 looks for a short example, but not for the shortest possible one. With
`--json`, the full move lists are in the `dead_ends` entry of T1's `stats`.

Random games seldom start a rare action, so T1 also looks ahead: from a few
decisions of every game it plays each option and then random moves to the end of
the turn. This is limited to 10,000 moves and 10 seconds, so a pass is no proof.

Keep the position as a fixture after you have fixed the game: T1 also searches
the rest of the turn after every fixture position for dead ends (up to 1000
moves). `bgrl.core.completable` removes such options for you. [How to offer only options that can be
completed](designing_an_encoder.md#options-that-can-be-completed).

### Notes in the results

Read the notes as well as the PASS lines:

- **T1** lists declared phases that random play never reached
  (`unreached_phases`). `--require-all-phases` makes that a failure.
  Supply positions with `GameHooks.fixture_states` (see
  [Adding a game](adding_a_game.md#fixture-states)).
- **T6** warns when a game with chance keeps its random streams in
  `resample_hidden`, so that planners see the real future
  ([the fix](adding_a_game.md#re-drawing-future-chance)). It sees only
  streams held in `bgrl.core.rng.RngStreams`; `stream_playouts=0` means
  that nothing was checked.
- **T15** says `alternatives=not exercised` when no indistinguishable
  history existed. That is normal when every move is public, and it skips
  the search for moves that `move_visibility` shows to the principal.
- **T8** also rejects a game module that imports `bgrl.dash`. The
  dashboard sits above every layer and nothing imports it.
- **T23** warns when a freshly initialised model gives two distinct legal
  cells of one head the same logit. The model then cannot tell them apart,
  for example a grid whose cells do not carry their row and column
  identity. Identical copies of a piece tie legitimately.

The model checks build the game's own model at a small width: its
`defaults["model.builder"]` (the reference trunk by default) and its other
`model.*` defaults.

## Algorithm bench

The bench compares learner compositions on games with exact
exploitability: Kuhn poker (2p, 3p) and Leduc hold'em. It measures
NashConv curves.

```bash
bgrl-bench list                                              # games and compositions
bgrl-bench run --game kuhn2 --composition default --seeds 3   # one composition, NashConv curve
bgrl-bench grid --games kuhn2,kuhn3,leduc --compositions all --seeds 5 --minutes 20 --out DIR
bgrl-bench table DIR                                         # IQM + bootstrap CI
bgrl-bench gate                                              # regression gate vs the stored baseline
bgrl-bench perf --game mypkg.game:GAME --decisions 2000      # per-game CPU perf breakdown
bgrl-bench throughput ...                                    # self-play throughput sweep / gate
```

Results go to `<runs_root>/bench_results/<date>/` by default. The bench
runs on CPU.

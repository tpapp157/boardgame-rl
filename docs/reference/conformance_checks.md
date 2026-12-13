# Conformance checks: reference

[Map](../README.md) · Guide: [4. Check and play](../guide/04_check_and_play.md)

Every check of the conformance kit, its configuration and its output. How
to run the kit and read its notes is in
[chapter 4](../guide/04_check_and_play.md). The source of truth is
`bgrl/testing/conformance.py`.

## Checks

| Id | Checks | Notes and warnings |
| --- | --- | --- |
| T1 | random play: legal moves, settling (no state offers exactly one move), returns, turn and decision caps, decisions per turn, phase coverage, dead ends; the game clock, if any, never decreases | unreached phases (a failure with `--require-all-phases`); dead ends with a position to paste into `fixture_states`; fails when more than half of the games end at a cap |
| T1b | `GameConfig` fields that `new_state` reads are declared as data | |
| T2 | replay from `(spec, seed, moves)` is deterministic under different global seeds; no global randomness in the game's source | |
| T3 | a clone is exact and independent of the original (game clock included) | |
| T4 | each legal move has its own cell; masks match the cells; decoding | |
| T5 | schema, dtypes, static tensors, the wire round trip, the schema hash | |
| T6 | `resample_hidden` keeps the player's encoding, the public position and the legal moves; play continues to a valid end | warns when play after resampling still draws from the original random streams |
| T7 | the model's output does not depend on padding | |
| T8 | import layering: no torch, scipy or sklearn at module level; nothing from bgrl above `bgrl.core`; no `bgrl.dash` | |
| T9 | planning bots choose the same move after `resample_hidden` | |
| T10 | simultaneous phases: pending choices hidden, the number of seats that have chosen shown | not applicable without `simultaneous_phases` |
| T11 | returns: constant sum (`ffa`) or shared (`coop`); equal raw outcomes get equal results unless `rank_key` separates them; seat swaps within a role | seat swaps skipped without `permute_seats` |
| T12 | symmetries: inverse cells, masks, equivariant states | not applicable without symmetries |
| T13 | privileged tensors appear only in the privileged view and never reach the policy | |
| T14 | the engine trace changes nothing | |
| T15 | no hidden information in anything a player is shown | `alternatives=not exercised` when no indistinguishable history was found |
| T16 | render anchors exist and stay inside the frame; constant render size | not applicable without `render` |
| T17 | save and load round trip, branches, corrupted saves | needs `state_digest` when a move can leave the legal moves unchanged |
| T18 | undo rules | |
| T19 | sessions finish through the local client and the command line | |
| T20 | observing consumes no randomness; every move can be described; text in every phase | |
| T22 | the web server rejects bad requests | |
| T23 | distinct legal cells get distinct logits on a fresh model | a warning only; fine for truly identical options |
| T24 | declared `seat_tensors` rotate with the encoded player | skipped without `seat_tensors` |
| T25 | `GameHooks.dash` is valid plain data | not applicable without `dash` |
| T26 | every `summary_splits` key occurs in the specs of every generator | not applicable without `summary_splits` |

T14 to T22 report "not applicable" for a game without `describe_move`.
T21, the external agent protocol, is tested by `bgrl-agent-check`, not by
the kit.

The model checks (T7, T13, T23) build the game's own model at a small
width: `defaults["model.builder"]` (the reference trunk by default) with
the game's other `model.*` defaults.

## Which specs are tested

- Every spec generator, called with empty `params`, and every eval spec;
  `--games` games of each.
- With `--run-config FILE` (`KitConfig.generator_params`): the `params` of
  each `selfplay.specs` entry; for `param_schedules`, their start and end
  values. Draws cycle through the params, so the number of games stays
  the same; T1 warns when `--games` is smaller than the number of params.
  Generators the run does not use get empty params. The game's default
  config is used; a note says so when the run sets `game.*`.
- Positions from `GameHooks.fixture_states`, and every position on the way
  to them (T1, T4, T6, T9, T10, T12).

## KitConfig

`bgrl.testing.conformance.KitConfig`

| Field | Default | Meaning |
| --- | --- | --- |
| `games` | 200 | games per spec generator and eval spec (T1); other checks use a capped share |
| `seed` | 0 | the kit's seed |
| `max_seconds` | 300 | soft time budget per check |
| `decision_bound` | None | decisions per turn; None = `GameModule.max_decisions_per_turn` |
| `cap_share_max` | 0.5 | T1 fails if more games than this share end at a cap |
| `require_all_phases` | False | T1 fails on an unreached phase |
| `generator_params` | `{}` | `{generator: [params, ...]}`; an unknown name is a `ConfigError` |
| `planning_bots` | `"auto"` | `"skip"` leaves `greedy1` and `minimax` out of T1 and T9 |

## Python API

| Function | Meaning |
| --- | --- |
| `run_conformance(gm, kit_cfg=None, only=None) -> [CheckResult]` | every check, or the subset `only` |
| `run_check(gm, name, kit_cfg=None) -> CheckResult` | one check; a crash inside it is a failed result |
| `pytest_cases(game_path, only=None) -> [(game_path, name)]` | parameters for `@pytest.mark.parametrize` |
| `check_names()` | the check ids, in order |

`gm` is a `GameModule` or a `"module:attr"` path. A `CheckResult` has
`name`, `passed`, `details` (text) and `stats` (a dict).

## Command line

```
bgrl-test --game GAME [--only T1,T4] [--games N] [--seed S] [--max-seconds X]
          [--require-all-phases] [--planning-bots auto|skip] [--json FILE]
bgrl-test --run-config FILE [...]
```

It runs on the CPU (the GPU is hidden). Output: one line per check (PASS or
FAIL, id, title, statistics), notes under it, failure details under a failed
check, then `N/M checks passed`. Exit status: 0 all passed, 1 any failure,
2 a usage or load error. `--json` writes the results, with each check's
`stats` (T1's `dead_ends` entry holds the full move lists).

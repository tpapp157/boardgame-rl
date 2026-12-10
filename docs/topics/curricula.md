# Curricula

[Map](../README.md) · Guide: [8. Self-play setup](../guide/08_selfplay.md)

**Read this when** the full game is too hard to learn from scratch, and an
easier version (a smaller board, fewer rules, a gentler opponent) could
come first.
**Skip it when** the model learns the full game directly.

## The problem

A model that starts on the full game may never find the moves that lead to
a win, and so never learn anything. Starting on an easier version and
moving to the full game over the run gives it something to learn from at
every stage.

## How it works

A curriculum is a set of [schedules](../guide/07_managing_runs.md#schedules):
values that change with a run clock. Three things can follow one:

| What | Setting | Example |
| --- | --- | --- |
| how often a variant is played | `weight_schedule` of a spec entry | move from the small map to the large one |
| a generator parameter | `param_schedules` of a spec entry | ramp a rule's cost from 0 to its full value |
| how often an opponent is met | `weight_schedule` of a seating entry | add stronger opponents later |

Each game draws its spec at the current clock, so the mix changes
smoothly. Settings inside a spec entry are `data` settings, but the
schedule itself is fixed when you set it, so following it does not start
new data segments.

## How to use it

Schedules give numbers. To move from one named option to another, schedule
a probability and draw the option in the spec generator:

```python
def base_spec(rng, params, cfg):
    return {"map": "large" if rng.random() < params.get("p_large", 1.0) else "small"}
```

```json
{"family": "base", "gen": "base",
 "param_schedules": {"p_large": {"clock": "cycle", "at": [0, 20], "value": [0.0, 1.0]}}}
```

The second block is one entry of `selfplay.specs`. At cycle 0 every game
uses the small map; at cycle 10, half; from cycle 20 on, all use the large
one.

Keep the default in `params.get`: the conformance kit calls generators
with empty `params`, and the default should be the full game.

## Options

| Key | Where | Meaning |
| --- | --- | --- |
| `clock` | schedule | `step`, `epoch` or `cycle` |
| `at`, `value` | schedule | points and values; straight lines between them, the end values outside |
| `weight_schedule` | spec or seating entry | replaces `weight` |
| `param_schedules` | spec entry | `{param: schedule}`, merged into `params` (a key may not be in both) |

## Check it

- The family sub-rows of the cycle report show the share of each spec
  family per round.
- `bgrl-test --run-config <run file>` runs the kit on the generators with
  the run's parameters.
- Evaluate on the full game from the start ([chapter 10](../guide/10_evaluation.md)),
  so you can see when the curriculum stops helping.

## Pitfalls

- A curriculum that moves too fast drops the model into the hard game
  before it has learned the easy one; one that moves too slowly trains on
  the easy game for longer than needed. Compare with a run without it.
- Judge the end of a curriculum by results on the full game, not on the
  mixture the run is playing at that moment.

## Reference

- [Config reference](../reference/config.md#self-play): `selfplay.specs`,
  `selfplay.seating`.

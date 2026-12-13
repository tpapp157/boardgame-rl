# Long games

[Map](../README.md) · Guide: [9. The learner](../guide/09_learner.md)

**Read this when** games run for hundreds of decisions, turns consist of
many small decisions, or the result arrives only at the end.
**Skip it when** games are short; the defaults handle them.

## The problem

The learner judges a move by how the game ended. Over hundreds of
decisions, one result at the end is a weak and noisy signal for any single
move, so learning is slow. Three tools help:

- **lambda** below 1: trust the value head's estimate partway through the
  game instead of only the final result.
- **A time unit** that matches the game, so that lambda fades over turns,
  not over every small decision.
- **Reward shaping**: a running score that gives credit before the end.

## How it works

With `learner.lam` (lambda) below 1, a move's target mixes the real result
with the value head's estimates of the states that followed. The
estimates are less noisy than the result, but only as good as the value
head; lambda sets the mix. By default the mix fades per decision;
`learner.time_unit` changes what counts as one step:

| `learner.time_unit` | Time between two of a seat's decisions | Use it when |
| --- | --- | --- |
| `decision` (default) | always 1 | turns have one or a few decisions |
| `turn` | 0 within one turn (`state.turn`), otherwise 1 | turns have many decisions, or their number varies a lot |
| `game` | the change in the game's own clock | turns differ in length, or you want some fading within a turn |

Reward shaping adds a **potential**, a number per seat such as the current
score, and credits each move with the change it caused. Value targets stay
the real results, so the value head keeps its meaning.

## How to use it

**Lambda.** Start with `learner.lam` of 0.9 to 0.95 for each stream once
the value head has learned something, for example after a few cycles:

```json
"learner.lam": {"win": 0.95, "margin": 0.95}
```

**Turns.** If a turn has many decisions, set `learner.time_unit` to `turn`.
Choose lambda again when you switch: it now applies per turn, so the same
number looks further ahead.

**A game clock.** For `time_unit` `game`, give every state a number
`game_time`:

```python
@property
def game_time(self):
    k = self.actions_this_turn
    return self.turn + k / (k + 4)      # some fading within a turn, never a full step
```

- Any unit works: days on a calendar, rounds, fractions of a turn.
- It must never decrease, and the terminal state needs it too.
- It may depend only on what has happened so far. Do not split a turn into
  `1 / n` steps for its `n` decisions: `n` is known only after the turn.
- Base it on public facts, not on hidden cards.

**Reward shaping.** Give a potential in GAME units, one value per seat per
stream, and turn it on with `learner.k_shape`:

```python
def potential(state):                      # {stream: (N,)} in GAME units
    return {"margin": state.net_worth() - state.net_worth().mean()}

hooks = GameHooks(shaping_potential=potential)
```

Anneal `learner.k_shape` to 0 with a schedule, so the model ends up
trained on the real result alone:

```bash
--set 'learner.k_shape={"clock": "step", "at": [0, 200000], "value": [1, 0]}'
```

## Options

| Setting | Meaning | Default |
| --- | --- | --- |
| `learner.lam` | lambda per stream | 1.0 |
| `learner.time_unit` | what lambda and gamma count in | `decision` |
| `learner.gamma` | discounting; below 1, values become discounted results | 1.0 |
| `learner.k_shape` | shaping strength: a number, a schedule, or `{stream: ...}` | 0 (off) |
| `selfplay.play.turn_cap` | cut games off after this many turns | the game's `turn_cap` |
| `selfplay.play.bootstrap` | what cut-off games learn from: the value head, nothing, or a blend with the game's heuristic | `value` |

## Check it

- `bgrl-test` checks a clock: it never decreases, the terminal state has
  one, and a clone keeps it (T1, T3).
- The train stage reports `shaping.share` per stream: the share of the
  advantage that came from shaping. It should fall as `k_shape` anneals.
- The `trunc` column of the cycle report is the share of games cut off by
  `turn_cap`. More than a few percent means the cap is too low.

## Pitfalls

- Lambda has no effect while it is 1 (the default), and neither does the
  time unit.
- `learner.gamma` below 1 changes what the value means: a discounted
  result, not a win probability. Seat-vector value heads always learn the
  undiscounted result, and `bgrl-run` warns about them.
- A potential that is expensive slows self-play: it runs at every logged
  decision.
- Games played before you added a clock cannot be trained with
  `time_unit=game`.
- Whether `turn` learns faster than `decision` depends on the game: compare
  both, with more than one lambda.

## Reference

- [Game module reference](../reference/game_module.md): `game_time`,
  `shaping_potential`.
- [Config reference](../reference/config.md#learner).

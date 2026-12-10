# Aux heads

[Map](../README.md) · Guide: [3. Model](../guide/03_model.md)

**Read this when** the model should also learn to predict something the
policy and value do not ask for directly, such as who will own each
territory at the end, or how many turns remain.
**Skip it when** the model learns well without it. An aux head is an
experiment, not a default.

## The problem

The policy and value learn from one result per game. An extra prediction
target (an **auxiliary** or aux target) gives the shared network more to
learn from in every game, which can speed up learning of the features the
policy needs. Aux heads exist only in training: they are dropped from the
model used for play.

## How it works

An aux head is a small network on one part of the trunk's output: the
global token, an entity set (one prediction per entity), or a grid. It is
trained on the target of the same name, with its own loss and weight. Its
gradient flows into the shared trunk.

Targets come from three places:

| Target name | Source |
| --- | --- |
| `own_next_action`, `opp_next_action` | the seat's (or the next opponent's) next move |
| `steps_to_end` | decisions until the game ends |
| `returns:<stream>` | the stream's final result |
| any other name | your game's `GameHooks.aux_targets` |

## How to use it

Add the head to `model.aux`, and, for a game-specific target, the function
that computes it to `GameHooks.aux_targets`:

```python
from bgrl.core import AuxHook        # bgrl.core: a game may import nothing above it (T8)

def flag_owner(record, final_state):          # called once per record
    T = len(record["steps"]["player"])
    ...                                       # (T, 9) classes and a (T, 9) mask
    return targets, masks

hooks = GameHooks(aux_targets={
    "flag_owner": AuxHook(flag_owner, kind="outcome", form="record"),
    "my_scalar": lambda record, t: (value, 1.0),   # per-step form
})
# run file: "model.aux": [{"name": "flag_owner", "source": "flags", "out_dim": 3, "loss": "ce"}]
```

- **Per-step form** (a plain function): called once per step with
  `(record, t)`; returns `(target, mask)` for that step.
- **Record form** (`AuxHook(..., form="record")`): called once per game
  with the final state; returns targets and masks for every step. Use it
  for results known only at the end, such as final ownership.
- Mark outcome-like targets `kind="outcome"`: they are trained only on the
  value rows, like the value itself.
- The mask's shape decides the target's shape: `(T,)` for one value per
  row, `(T, N)` for one per entity of the head's source set.

## Options

One `model.aux` entry:

| Key | Meaning | Default |
| --- | --- | --- |
| `name` | the target's name | required |
| `source` | `global`, an entity set, a grid, or `privileged` | `global` |
| `out_dim` | outputs; classes for `ce` | 1 |
| `loss` | `mse`, `huber`, `bce` or `ce` | `mse` |
| `weight` | its share of the loss | 1.0 |
| `layers` | layers of the head | 3 |

`model.aux` is structural: decide on aux heads when you start a run.

## Check it

- `bgrl-run` refuses an aux head whose name has no target, before any
  self-play starts.
- The epoch's loss parts include each aux loss; it should fall over the
  first cycles.
- Compare a run with and without the head: an aux head is useful only if
  the policy learns faster or plays better.

## Pitfalls

- A large `weight` lets the aux target dominate the trunk; start at 0.1 to
  1.
- A target that leaks hidden information to the policy's features is
  allowed (the head only exists in training), but its features still shape
  the trunk.

## Reference

- [Game module reference](../reference/game_module.md#gamehooks): `aux_targets`
  and `AuxHook`.
- [Config reference](../reference/config.md#model): `model.aux`.

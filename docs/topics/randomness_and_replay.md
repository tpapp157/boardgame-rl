# Randomness and replay

[Map](../README.md) · Used in: [1. Game engine](../guide/01_game_engine.md), [4. Check and play](../guide/04_check_and_play.md)

**Read this when** your game rolls dice, shuffles or draws cards, or has
random events. **Skip it when** the game is fully deterministic from its
spec.

## The problem

bgrl stores a game as its spec, its seed and its list of moves. Records,
crash dumps, saved games and replays in the dashboard all rebuild the game
from these three. If one random draw comes from anywhere but the seed, the
rebuilt game drifts from the real one, and the drift shows up far from its
cause: a replay that ends differently, a crash that cannot be reproduced.

Chance also matters for planners. A clone rolls the same dice as the
original, so a bot that searches a clone sees the future.

## How it works

Every game gets one integer seed. Derive every random value in the engine
from it, and from nothing else.

`bgrl.core.rng.RngStreams` is a small base class that makes this easy. It
gives the state one independent generator per purpose:

```python
class State(RngStreams):
    def __init__(self, spec, seed):
        super().__init__(seed)
        ...
        roll = self.rng_for("dice").integers(1, 7)
```

Separate streams keep the draws apart: an extra dice roll does not change
the next card drawn. This also helps evaluation, where two games with the
same seed then see the same cards even when the players act differently.

`clone()` must copy the streams, so that a clone continues exactly like
the original. With `RngStreams`, call `self._copy_streams_into(c)` in
`clone()`, as mygame does.

## How to use it

1. Derive the state from `RngStreams`, and pass `seed` to it.
2. Draw only from `self.rng_for("<purpose>")`. Use one purpose per kind of
   draw: `"deck"`, `"dice"`, `"events"`.
3. Never use `random`, `np.random.<function>` or the clock. The kit scans
   the game's source for global randomness (T2).
4. Set `has_chance=True` on the `GameModule`.
5. Draw late when you can: pick a card when it is revealed, not at setup.

### Chance and planners

A planner calls `resample_hidden(player, rng)` and searches the result. In
a game with chance, that clone must also get **new** random streams, or the
planner knows every future roll. `reseed` does it in one line:

```python
def resample_hidden(self, player, rng):
    c = self.clone()
    ...                  # redraw what `player` cannot see, from rng
    c.reseed(rng)        # future chance: every stream, used so far or not
    return c
```

Write `resample_hidden` even when no seat holds a secret: then it is only
the clone and the `reseed`, and `hidden_info` stays `False`.

`c.reseed(rng, ("dice",))` replaces only the named streams. Use that form
when the state still reads its seed for something public, such as a board
layout generated from it, and name every stream that play can draw from.

A deck that was shuffled at setup is state, not a stream: shuffle its unseen
part yourself.

### State digests

`state_digest()` returns a dict of public facts after each move (the turn,
the scores, what is on the table). Saved games store it per move, so a
damaged or edited save is caught at the first move that differs. Give one
whenever a move can leave the legal moves unchanged; without it, T17 fails
for such games. mygame's digest lists the turn, the piles, the prizes, the
scores, the hand sizes and the discards.

### Exact chance nodes

Most games resolve chance inside `apply`. For exact tree walks (small
benchmarks, `bot:minimax_k` in a 2-player open game with chance), a state
can instead stop at a chance node: `current_player` is `-1`
(`CHANCE_PLAYER`), `phase` is `"_chance"`, and the state offers
`chance_outcomes() -> [(outcome, probability)]` and
`apply_chance(outcome)`. Self-play never uses this mode. The bundled Kuhn
poker shows it with the spec `{"explicit_chance": True}`.

## Options

| Option | Default | Use it when | Effect |
| --- | --- | --- | --- |
| `GameModule.has_chance` | `False` | the game draws random values during play | planners and checks treat play as random |
| `RngStreams.reseed(rng, purposes=None)` | every stream | in `resample_hidden` | the clone's future draws come from `rng` |
| `state_digest()` | absent | a move can leave the legal moves unchanged | saved games are checked move by move |
| `chance_outcomes()` / `apply_chance(o)` | absent | you need exact expectations over chance | enables exact tree walks |

## Check it

- **T2**: replaying `(spec, seed, moves)` gives the same game, twice, under
  different global seeds; and the source uses no global randomness.
- **T3**: a clone is exact and independent of the original.
- **T6** (a warning): play after `resample_hidden` still draws from a
  stream of the original game. `stream_playouts=0` in its statistics means
  nothing was checked (the streams are not held in `RngStreams`).
- **T17**: saved games load, branch, and reject a corrupted move list.

## Pitfalls

- **Iterating a set** to choose among options. Its order can differ between
  processes. Sort first, as mygame does in `_draw_card`.
- **Drawing in `legal_moves()`.** It is called many times per decision.
  Draw in `apply` only.
- **A shared module-level generator.** Its state is not part of the game,
  so replays differ. Keep every generator on the state.
- **Forgetting `reseed`.** Planners then play suspiciously well against
  chance. T6 warns.

## Reference

- [Game module reference](../reference/game_module.md): the state members
  named here.
- The docstring of `bgrl/core/rng.py`.
- [Hidden information](hidden_information.md): redrawing secrets.

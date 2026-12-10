# Symmetries

[Map](../README.md) · Used in: [2. Encoder](../guide/02_encoder.md), [8. Self-play](../guide/08_selfplay.md)

**Read this when** the game looks the same after a transformation: a board
that can be mirrored or rotated, colors or suits that can be swapped.
**Skip it when** no such transformation exists, as in mygame.

## The problem

A network does not know that a position and its mirror image are the same
problem. It has to learn each orientation from its own games. Telling it
about the symmetry lets every game teach all orientations at once, and
keeps the network from preferring one side of the board for no reason.

## How it works

`encoder.symmetries(spec)` returns a list of `Symmetry` objects. Each one
transforms an encoding and maps policy cells to their image and back.

With `selfplay.play.symmetry` on (a data setting, default off), self-play
encodes each decision under a randomly chosen symmetry: the network sees
the transformed position, and its chosen cell is mapped back to the real
move. The stored rows carry the symmetry's index, so training learns from
positions in every orientation.

## How to use it

```python
from bgrl.core.policy import Symmetry

def symmetries(self, spec):
    return [Symmetry(enc_fn=lambda enc: enc,          # the identity
                     cell_fn=lambda c: c, inv_cell_fn=lambda c: c),
            Symmetry(enc_fn=mirror_enc,               # left-right mirror
                     cell_fn=mirror_cell, inv_cell_fn=mirror_cell,
                     state_fn=mirror_state)]          # optional, for T12
```

- `enc_fn(enc) -> enc`: a **new** dict of transformed tensors. Never change
  the input.
- `cell_fn(cell) -> cell` and `inv_cell_fn(cell) -> cell`: a `(head, flat)`
  cell to its image, and back.
- `state_fn(state) -> state`: optional, used only by the kit to check that
  the symmetry is exact.

A pure relabeling of features is a valid symmetry. For example, swap the
color channels when the encoder treats colors as a set: `enc_fn` swaps the
channels, and the cell maps are the identity when the cells do not depend
on color.

For hex boards, `HexBoard.automorphisms()` lists the transforms that map
the board onto itself, and `permute_array` / `flat_map` help write
`enc_fn` and `cell_fn` ([Boards and maps](boards_and_maps.md#hex-boards)).
Whether a symmetry of the board is a symmetry of the game (terrain,
directional rules) is your call, and T12 checks it.

Then turn it on in the run file:

```json
{"game": "mygame.game:GAME", "run": "mg_v2",
 "set": {"selfplay.play.symmetry": true}}
```

## Options

| Option | Default | Use it when | Effect |
| --- | --- | --- | --- |
| `encoder.symmetries(spec)` | none | the game has exact symmetries | declares them; checked by T12 |
| `selfplay.play.symmetry` | `false` (data) | you declared symmetries | self-play encodes each decision under a random symmetry |

A list holds **at most 128** symmetries, because records store the index
in one byte. When the full group is larger (color permutations times board
reflections), declare a fixed subset. Its variety matters more than its
size.

## Check it

- **T12**: each symmetry's cell maps are inverses of each other, legal
  masks map onto legal masks, and with `state_fn` the transformed state
  encodes to the transformed encoding.

```bash
bgrl-test --game mygame.game:GAME --only T12
```

## Pitfalls

- **A symmetry that is almost exact.** A rule that depends on direction
  (pawns move forward, wind blows east) breaks a mirror. T12 catches it
  only with `state_fn`; give one.
- **Changing the input dict in `enc_fn`.** The original encoding is still
  used; return a new dict.
- **Seat-dependent symmetries.** If a transform swaps the sides of the
  board, it may also swap whose side is whose; encode ownership relative
  to the player and check with T12.

## Reference

- [Encoder schema reference](../reference/encoder_schema.md#symmetry):
  `Symmetry`.
- The docstrings of `bgrl/core/policy.py` and `bgrl/core/hexgrid.py`.

# Boards and maps

[Map](../README.md) · Used in: [2. Encoder](../guide/02_encoder.md), [3. Model](../guide/03_model.md)

**Read this when** your game has a board: a square grid, a hex board, an
irregular board, several boards, or a map of regions joined by borders or
roads. **Skip it when** the game has no spatial layout, as with mygame's
piles.

## The problem

Where a piece stands, and what is next to it, usually decides a board
game. A network sees nothing of this unless the encoding gives it the
layout in a form it can use. A board flattened into one vector loses the
neighborhoods; a hex board stored as a square array gets the wrong
neighbors; a map of regions has no grid at all.

## How it works

bgrl offers two shapes for space:

- **A grid** (`grid:<name>`): one token per cell, processed with small
  convolutions that read each cell's neighbors. Best for boards whose cells
  form a lattice: square or hex.
- **An entity set with relations** (`entities:<set>` plus a square
  `relation:<set>-><set>` tensor): one token per region, and a learned
  attention bias per kind of link. Best for maps of regions.

Moves name a cell with a **grid head**, a region with a **pointer head**,
or an item and a target with a **pair head**.

## How to use it

### Square boards

```python
TensorSpec("board_x", ("row", "col", F), role="grid:board")
HeadSpec("place", "grid", ("row", "col"), source="board")
```

The grid's H and W may be named axes, so boards of different sizes share a
batch: batching pads at the bottom and right, and the model masks the
padding. `model.kernel` (default 3) sets the convolution size.

### Boards that are not full rectangles

When the board does not fill its array (an irregular board, a board whose
shape changes per game), add a `cellmask:<grid>` bool tensor of the grid's
`(H, W)`. Cells marked `False` are not tokens at all. The mask is per
position, so different boards in one batch are fine.

**A varying number of boards** (one per player, or boards won during play)
also fits one grid: place them side by side in one array and mark the real
cells in the `cellmask`. Leave `(k - 1) // 2` masked cells between boards
for kernel size k, so that no convolution crosses from one to the next.
Give every cell features that name its board and the board's owner. One
grid head then covers all boards.

### Hex boards

Hex boards use `bgrl.core.hexgrid` and one convention: the board is stored
in an **axial array**, where every cell's six neighbors are `(0, ±1)`,
`(±1, 0)`, `(+1, -1)` and `(-1, +1)`. `HexBoard` converts from the usual
offset layouts (`odd-r`, `even-r`, `odd-q`, `even-q`, `doubled-r`,
`doubled-q`):

```python
from bgrl.core.hexgrid import HexBoard
BOARD = HexBoard(printed_hexes, layout="odd-r")      # cell id = list order
TensorSpec("hex_x", ("hr", "hq", F), role="grid:board")
TensorSpec("on_board", ("hr", "hq"), "bool", role="cellmask:board")
HeadSpec("move_to", "grid", ("hr", "hq"), source="board")
# encode: BOARD.to_array(per_hex_rows), BOARD.on_board_mask()
# move_to_cell: flat = BOARD.flat_index()[hex_id]
```

Then set `model.grid_geometry = {"board": "hex"}`, usually in
`GameModule.defaults`. The convolutions then cover the hex disk of radius
`(k - 1) // 2` (k = 3: a hex and its six neighbors). Without it, a 3 x 3
square convolution also reaches two hexes at distance 2.

`HexBoard` also gives neighbors, adjacency, distances, the 12 lattice
transforms, and the transforms that map the board onto itself, for
[symmetries](symmetries.md).

### Maps of regions

Make each region one row of an entity set, and put the links in a square
relation tensor of bit codes:

```python
TensorSpec("node_x", ("node", 6), role="entities:nodes")
TensorSpec("links", ("node", "node"), "uint8", role="relation:nodes->nodes")
TensorSpec("unit_x", ("unit", 5), role="entities:units")
TensorSpec("unit_at", ("unit", 1), "int16", role="index_into:node")   # -1 = off the map
HeadSpec("move_to", "pointer", ("node",), source="nodes")

ROAD, SEA, TWO_STEPS = 1, 2, 4                         # one bit each, at most 8 bits

def link_codes(n, roads, seas):
    links = np.zeros((n, n), np.uint8)
    for edges, bit in ((roads, ROAD), (seas, SEA)):
        for a, b in edges:
            links[a, b] |= bit
            links[b, a] |= bit                         # leave out for a one-way link
    near = (links > 0).astype(int)
    links[(near @ near > 0) & (near == 0) & ~np.eye(n, dtype=bool)] |= TWO_STEPS
    return links
```

- **Links guide attention, they do not limit it.** Every region can read
  every other region in each block; the codes add a learned bias per pair.
- **Longer reach.** Following direct links takes one block per step. If
  moves or threats reach further than the model has blocks, compute
  distances yourself and add them as bits (`TWO_STEPS` above) or features.
- **Units on regions.** `index_into` lets each unit read its region. For
  the reverse, put counts per owner in the region's features, or use a
  `relation:units->nodes` tensor, which works both ways.
- **Moves.** A pointer head picks a region. A pair head with source
  `"units,nodes"` picks a unit and its destination in one decision.

### Item onto a target: pair head or grid?

When a move names an item from one set and a target from another, use a
**pair head** (as mygame does for card x pile):

```python
TensorSpec("card_x", ("hand", 12), role="entities:card")
TensorSpec("flag_x", ("flag", 20), role="entities:flags")
TensorSpec("fit", ("hand", "flag", 4), role="pair:card->flags")   # optional
HeadSpec("place", "pair", ("hand", "flag"), source="card,flags")
```

The head scores every pair from both tokens, and the pair features enter
the head only, so they cost nothing in the trunk. A **grid over the
product** (`grid:pairs` on `("hand", "flag")`) is the alternative when the
pair cells need many layers of processing, for example to compare pairs
with each other. It costs `a * b` tokens in every block, and needs two
precautions:

- **Row and column identity.** Copy the row item's and the column item's
  features into each cell, or equal cells get identical scores (T23 warns).
- **Kernels.** Convolving across an unordered axis (a hand) is
  meaningless. Set `model.grid_kernel = {"pairs": [1, 3]}`: kernel 1 on the
  hand axis, 3 along the ordered one.

## Options

| Option | Default | Use it when | Effect |
| --- | --- | --- | --- |
| `model.kernel` | 3 | pieces reach further than one cell per block | a larger neighborhood per convolution |
| `model.grid_kernel` | `{}` | one grid needs another kernel, or an axis is unordered | per-grid `k` or `[kh, kw]` |
| `model.grid_geometry` | square | the grid is a hex board | hex convolutions; one odd kernel size |
| `cellmask:<grid>` | none | the board does not fill its array | missing cells are not tokens |
| `grid_index:<grid>` | none | an item covers several cells (a placement, a route) | the item reads those cells |
| `index_into:<axis>` | none | an item belongs to a row of another set, or a cell to an item | the item or cell reads that row |

## Check it

- **T7**: a position gives the same outputs alone and in a padded batch,
  which also checks the cell masks.
- **T23**: distinct legal cells get distinct scores.
- **T12**: if you declare board symmetries, they are exact.

## Pitfalls

- **Hex boards in offset coordinates.** Neighbors then depend on the row's
  parity, and convolutions mix the wrong cells. Use `HexBoard`'s axial
  array.
- **Regions out of play.** There is no mask for single rows of an entity
  set. Leave out a region that is out for the whole game and renumber; for
  regions that open and close, keep the row, add an "in play" feature and
  clear its links.
- **Very large sets.** Attention cost grows with the square of the set
  size; sets over `model.self_attn_max` (256) are refused.

## Reference

- [Encoder schema reference](../reference/encoder_schema.md): roles and
  shape rules.
- The docstrings of `bgrl/core/hexgrid.py` and `bgrl/nn/trunk.py`.

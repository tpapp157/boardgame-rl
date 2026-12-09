# Designing an encoder

[Docs index](README.md) · [Adding a game](adding_a_game.md)

An encoder turns a state into named tensors (`TensorSchema`). It also maps
each legal move to one cell of one policy head (`ActionSchema`). The
reference trunk (`bgrl/nn/trunk.py`) reads the schema's **roles** and
builds a network for it, so a well-designed schema needs no model code.
This page explains the vocabulary. The module docstrings of
`bgrl/core/schema.py` and `bgrl/nn/trunk.py` are the full reference.

## The encoder object

| Member | Contract |
| --- | --- |
| `schema` | `TensorSchema(axes=(AxisSpec(...), ...), tensors=(TensorSpec(...), ...))` |
| `actions` | `ActionSchema(heads=(HeadSpec(...), ...), max_seats=...)` |
| `encoder_version` | a string; bump it whenever a feature changes meaning (it is part of `schema_hash`) |
| `encode(state, player, view)` | `{tensor name: ndarray}` for `view` `"infoset"` (or `"privileged"`, which adds the privileged tensors) |
| `move_to_cell(state, player, move)` | `(head index, flat index)`; distinct legal moves must get distinct cells |
| `legal_cells(state, player)` | optional fast path: `(heads, flats)` arrays for all of `state.legal_moves()`, in that order |
| `symmetries(spec)` | optional, see [Symmetries](#symmetries) |

## Axes: ragged sizes by name

A dimension whose size changes between states (hand size, units on the
board) is a **named axis**: declare `AxisSpec("hand")` and write `"hand"`
in the tensor shape. Batching pads every named axis to the batch maximum
and adds a `<axis>_mask`. Every tensor that uses the axis must agree on
its size. Zero-length axes are fine. Int dims are fixed sizes.

A dimension that a head or a grid must **span** has to be a named axis,
even if its size never changes. An int inside a head shape means extra
output channels, not a grid dimension.

## Tensor roles

| Role | Shape | What the trunk does with it |
| --- | --- | --- |
| `global` | ints only | concatenated into the one global token |
| `entities:<set>` | `(axis, F...)` | one token per row; tensors of the same set share the axis and are concatenated on features; self-attention between tokens |
| `grid:<name>` | `(H, W, F...)`, H / W named or int | one token per cell, processed with `GridBlock` convolutions (`model.kernel`, or per grid `model.grid_kernel`; hex lattice with `model.grid_geometry`, see [hex boards](#boards-that-are-not-full-rectangles-and-hex-boards)) |
| `relation:<A>-><A>` | `(axis_A, axis_A)` bool / int bit codes | a learned attention bias inside set A (e.g. adjacency) |
| `relation:<A>-><B>` | `(axis_A, axis_B)` | A attends to B and B to A, biased by the codes |
| `index_into:<axis_Y>` | `(axis_X, k)` int | each row of set X gathers k rows of the set on axis Y (e.g. "this slot belongs to that flag"); `-1` = none |
| `index_into:<axis_Y>` | `(H, W, k)` int on a grid's dims | every cell of that grid gathers k rows of set Y (a cell reads the scoring feature or unit it belongs to); `-1` = none |
| `grid_index:<grid>` | `(axis_X, k, 2)` int | each row of set X gathers the k cells `(row, col)` of the grid (a candidate placement reads the cells it covers; a route reads its hexes); `-1` = none, off-board cells read nothing |
| `pair:<A>-><B>` | `(axis_A, axis_B, F...)` | per-pair features read only by `pair` heads on sets A, B |
| `cellmask:<grid>` | exactly the grid's `(H, W)`, bool | per-item cell existence: False cells (off-board hexes, the gaps of an irregular board) are not tokens at all -- no conv input, no bridge key, no pooling |
| `privileged` | anything | only in the privileged view; meant for a critic, never the policy. Runs do not use it yet |
| `None` | anything | carried and stored, ignored by the trunk |

Every stream also exchanges information with the global token and with the
other streams through the bridge (cross-attention) in every block.

**Privileged tensors (not implemented in runs).** You can declare them, the
conformance kit checks that they never reach the policy, and the reference
trunk has a critic branch that reads them. Self-play does not log them and
training does not use them yet, so they have no effect on a run.

## Heads

All heads share one masked softmax: a move from any head competes with
every other legal move.

| Kind | Shape | Source | Typical use |
| --- | --- | --- | --- |
| `fixed` | ints | `global` | pass, draw, a choice from a fixed menu |
| `pointer` | `(axis[, ints])` | an entity set on that axis | play one card from the hand |
| `grid` | the grid's axes `[, ints]` | a grid stream | place on a board square |
| `pair` | `(axis_A, axis_B[, ints])` | `"A,B"`: two entity sets | play card a **onto** location b |
| `seat` | `()` | `global` | choose an opponent |

### Choosing between `pair` and `grid` for "item x target"

When a move names an item from one set and a target from another (card x
flag, unit x hex), use a **pair head**:

```python
TensorSpec("card_x", ("hand", 12), role="entities:card")
TensorSpec("flag_x", ("flag", 20), role="entities:flags")
TensorSpec("fit", ("hand", "flag", 4), role="pair:card->flags")   # optional
HeadSpec("place", "pair", ("hand", "flag"), source="card,flags")
```

The head scores every `(a, b)` from both tokens, and the `a * b` term makes
the score bilinear. Pair features enter the head only, so they cost
nothing in the trunk blocks.

Start with the pair head. It is enough when the value of a pair follows
from its two items and a few facts about the pair; compute those facts in
the encoder. `model.head_layers` (default 2) makes the head deeper.

A **grid stream** over the product (`grid:pairs` on `("hand", "flag")`)
is the alternative when the pair cells themselves need many layers of
processing, for example to compare the pairs with each other. It costs
`a * b` tokens in every block. Two pitfalls:

- **Row and column identity.** A grid cell only knows its own features. If
  two cells have equal pair features, they get identical tokens and
  identical logits, even though they refer to different cards or flags.
  Copy the row entity's and the column entity's features into each cell.
  The conformance check T23 warns when this happens.
- **Kernels.** A k x k convolution mixes neighbouring rows. That is
  meaningless for an unordered axis such as a hand. Set
  `model.grid_kernel = {"pairs": [1, 3]}`: kernel 1 on the hand axis, 3
  along the ordered flag axis.

## Seats and player counts

Encoders see seats **relative to the encoded player**: slot 0 is the
player being encoded, slot j the seat j places after it. This is not
just style. The `seat_vector` value family, `seat` heads and the
privileged critic all assume it, and an encoder that writes per-seat
blocks in absolute seat order trains silently wrong value targets.

- Use `bgrl.core.seats`: `seat_map(player, n)` (slot j -> absolute seat),
  `to_relative` / `to_absolute`, `rotate_to_relative(arr, player)` for a
  per-seat array, and `offset_features(player, n, max_seats)`, a
  `(max_seats, 2)` block of [slot is live, slot / (max_seats - 1)].
- Give per-seat blocks the full `max_seats` slots and leave slots
  `>= num_players` zero, so one schema serves every player count.
- Per-seat references inside other features (the owner of a company, the
  president, who holds a card) are relative slots too.
- In an asymmetric game (`GameModule.role_of`), encode each slot's role:
  it changes with the viewer. Data that belongs to a fixed ROLE (each
  faction's own board) may stay in role order, so that every row keeps its
  meaning. Add a "mine" and a "to act" flag to each row.
- Declare `seat_tensors = {tensor name: axis}` on the encoder for tensors
  whose `axis` (an int dim of size `max_seats`) holds PUBLIC per-seat
  blocks in relative order. Conformance **T24** then checks that slot j of
  seat p's encoding equals slot 0 of seat (p + j) % n's encoding.
- A declared tensor holds only facts that are the same for every viewer.
  Put these in separate tensors that you do not declare: private content
  (your own hand), relations to the viewer ("is my ally", "is my target"),
  and blocks in role order.

```python
seat_tensors = {"seat_x": 0}                           # only seat_x is declared

def seat_blocks(state, player):
    n = state.num_players
    seat_x = np.zeros((MAX_SEATS, 2), np.float32)      # the same for every viewer
    ally_x = np.zeros((MAX_SEATS, 1), np.float32)      # relative to the viewer
    role_x = np.zeros((MAX_SEATS, 3), np.float32)      # row = role, not slot
    for j, s in enumerate(seat_map(player, n)):
        to_act = s == state.current_player
        seat_x[j] = state.score[s], to_act
        ally_x[j] = state.team[s] == state.team[player]
        role_x[state.role[s]] = state.supply[s], s == player, to_act
    return {"seat_x": seat_x, "ally_x": ally_x, "role_x": role_x}
```

## Boards that are not full rectangles, and hex boards

A grid's H and W may be named axes, so boards of different sizes share a
batch: collate pads at the bottom and right and the trunk masks the
padding. When the board does not fill its own array (an irregular map,
a hex board, a board whose shape changes per game), add a
`cellmask:<grid>` bool tensor. It is per item, so mirrored or different
maps in one batch are fine, and an item alone gives the same outputs as
inside the batch (T7).

**A varying number of boards** (one per player, or boards won during play)
also fits one grid: place them side by side in one array and mark the real
cells in the `cellmask`. Leave `(k - 1) // 2` masked cells between boards
for kernel size k, so that no convolution crosses from one to the next.
Give every cell features that name its board and the board's owner. One
grid head then covers all boards.

**Hex boards** use `bgrl.core.hexgrid` and one convention: the board is
stored in an **axial array**, where every cell's six neighbours are
`(0, ±1)`, `(±1, 0)`, `(+1, -1)`, `(-1, +1)`. Pointy-top and flat-top
boards both fit; `HexBoard` converts from the usual offset layouts
(`odd-r`, `even-r`, `odd-q`, `even-q`, `doubled-r`, `doubled-q`).

```python
from bgrl.core.hexgrid import HexBoard
BOARD = HexBoard(printed_hexes, layout="odd-r")      # cell id = list order
TensorSpec("hex_x", ("hr", "hq", F), role="grid:board")
TensorSpec("on_board", ("hr", "hq"), "bool", role="cellmask:board")
HeadSpec("move_to", "grid", ("hr", "hq"), source="board")
# encode: BOARD.to_array(per_hex_rows), BOARD.on_board_mask()
# move_to_cell: flat = BOARD.flat_index()[hex_id]
```

Then set `model.grid_geometry = {"board": "hex"}` (in
`GameModule.defaults`). The grid's convolutions become `HexConv2d`: a
kernel size k covers the hex disk of radius (k - 1) // 2 (k = 3: the hex
and its six neighbours). The kernel size is **one odd int**;
`[kh, kw]` is refused because a rectangle has no hex meaning. Without
`grid_geometry` a 3 x 3 conv also reaches two hexes at distance 2.

`HexBoard` also gives neighbours, adjacency (for a `relation:` tensor
if you encode hexes as entities instead), distances, the 12 lattice
transforms as new boards with the same cell ids (`transformed`, for
layout augmentation), and the transforms that map the board onto itself
(`automorphisms`, with `permute_array` / `flat_map` to write a
`Symmetry`). Whether a geometric symmetry is a symmetry of the GAME
(terrain, directional features) is your call, and T12 checks it.

## Graph maps

When the map is a set of regions joined by borders, roads or sea lanes,
make each region (a node) one row of an **entity set** and put the edges in
a square `relation:` tensor:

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
            links[b, a] |= bit                         # leave out for a one-way edge
    near = (links > 0).astype(int)
    links[(near @ near > 0) & (near == 0) & ~np.eye(n, dtype=bool)] |= TWO_STEPS
    return links
```

- **Edges guide attention, they do not limit it.** Every node can read
  every other node in each block; the code adds a learned bias per pair.
- **Longer reach.** Following direct edges takes one block per step. If
  moves or threats go further than the trunk has blocks, compute distances
  yourself and add them as bits (`TWO_STEPS` above) or as node features.
- **Nodes out of play.** There is no mask for single rows of an entity set.
  If a node is out for the whole game, leave its row out and renumber the
  links, the indices and the head cells. If nodes open or close during the
  game, keep every row, add an "in play" feature and clear the node's links.
- **Units on nodes.** `index_into` lets each unit read its node, not the
  reverse. Put what a node holds (unit counts per owner) in `node_x`, or use
  a `relation:units->nodes` tensor, which works in both directions.
- **Moves.** A pointer head picks a node. A pair head with source
  `"units,nodes"` picks a unit and its destination in one decision.

## Multi-part moves

The policy is one joint distribution per decision. It is not factored or
autoregressive. A move with several parts has two shapes:

- **One cell** for the combination, if the product is small: a pair head,
  or a pointer or fixed head with extra int dims.
- **Engine sub-phases**: choose the first part, then let the engine enter
  a follow-up phase in which the same seat chooses the next part. Each part
  is a decision with its own encode and inference round trip. A part with
  only one legal option is skipped by `settle()`. This suits rare
  follow-ups. It is costly when the game's MAIN action is multi-part.

**Choosing several items** (discard up to 3 cards, split 4 units over 3
regions) has the same two shapes:

| | Pick until done | One cell per combination |
| --- | --- | --- |
| Head | a pointer over the items, plus a "done" cell | `fixed`, over a constant list |
| Cells | n items + 1 | C(n, k) sets of k items; C(k + n - 1, n - 1) splits of k units over n places |
| Decisions | one per item, plus "done" | 1 |
| Use it when | the items vary, or the list would be long | the list is short and each entry always means the same |

```python
def legal_moves(self):                 # pick until done: 1 to 3 cards of the hand
    start = self.picked[-1] + 1 if self.picked else 0
    more = list(range(start, len(self.hand))) if len(self.picked) < 3 else []
    return more + (["done"] if self.picked else [])

SPLITS = [(a, b, 4 - a - b) for a in range(5) for b in range(5 - a)]   # 15 cells
```

Allow picks in increasing order only, as above. Otherwise the same 3 cards
can be chosen in 6 orders. Encode which items are already picked.

**Abilities usable at any time.** Do not offer them in every state. Choose
the moments where they matter. At each one, add the ability as extra cells
to a decision the seat already has, or open a short phase with a "pass"
move. When the ability cannot be used, "pass" is the only legal move and
`settle()` removes the decision.

### Options that can be completed

When a move is split into decisions, offer an option only if the rest of the
move is possible: do not offer "build" when no site is affordable. Otherwise
the seat reaches a decision with no legal move, and the game fails. The same
holds at every step of the chain. There are two ways to find out:

| | Exact test | Try it (`completable`) |
| --- | --- | --- |
| How | a rule such as `any(cost(s) <= self.money for s in self.sites)` | play the option on a clone and look for any way to finish |
| Cost | usually small | one clone and at least one `apply()` per option, at every such decision |
| Risk | the rule must match the real rules, also after a change | slow when a move has many parts |
| Use it when | you can state the condition | the parts interact, and the search is short |

`completable` does the second one for you. Put it on `legal_moves()` and write
only the plain rules of each decision:

```python
from bgrl.core import completable

class State:
    @completable(only=lambda m: m in ("build", "town", "road"),    # default: every move
                 can_finish=lambda s: False if s.money < 1 else None,
                 done=lambda s: s.phase == "main")
    def legal_moves(self):
        if self.phase == "main":
            return ["pass", "build"]
        if self.phase == "kind":
            return ["town", "road"]
        return [s for s in self.sites if self.cost(self.kind, s) <= self.money]
```

Here "build" disappears when neither a town nor a road has an affordable site,
and "town" when only a road has one. Each option is played on a `clone()` with
the engine's own `apply()` and rules, up to the first way to finish.

- `only(move)`: the options to check. Others cost nothing.
- `can_finish(state)`: an exact test as a shortcut, asked after each step of the
  chain. `True` or `False` ends the search there, `None` continues it.
- `done(state)`: this action is finished. The search always stops when the turn
  or the player changes, at a chance node and at the end of the game. Give
  `done` when a turn has several actions.
- `key(state)`: a hashable value for the position, needed when moves can lead
  back to an earlier one ("undo"). It also saves time when several orders of
  moves lead to the same position.
- A search of more than `max_steps` moves for one option (2000) is an error;
  `on_limit="keep"` keeps the option instead.

**Cost.** `legal_moves()` is called several times per decision, and each call
searches again. Choose few moves with `only`, give `can_finish` where you can,
and keep the result until the next `apply()` if it is still slow.

**Hidden information.** The list of legal moves must not reveal it. When the
chain draws from `bgrl.core.rng.RngStreams`, the search stops and keeps the
option. With other random sources, or when a rule in the chain reads hidden
cards, stop before that step with `done`.

The [conformance kit](testing.md#dead-ends) finds options that cannot be
completed, in any game, and names the decision that offered them.

## Derived data shared by engine and encoder

The encoder must not cache anything on the state. Two patterns are fine:

1. **Engine-owned derived fields.** The engine computes the data (for
   example a solver result) in `apply()` and stores it as ordinary state;
   the encoder only reads it. It is copied by `clone()` and kept consistent
   by construction.
2. **A per-process memo** in the encoder module, keyed by the solver's
   arguments (an LRU cache), when the engine has no use for the result.

## Symmetries

`encoder.symmetries(spec)` returns a list of `Symmetry(enc_fn, cell_fn,
inv_cell_fn[, state_fn])`. A symmetry's id is its index in that list, and
records store it as int8, so a list holds **at most 128** entries. When
the exact group is larger, for example card-colour permutations x board
reversal, declare a fixed subset. Its variety matters more than its size.

A pure relabelling of features is a valid symmetry. For example, permuting
colour channels when the encoder treats colours as a set: `enc_fn`
permutes the channels, and `cell_fn` / `inv_cell_fn` are the identity when
the cells do not depend on colour. Conformance T12 checks every symmetry.

## Checklist

- [ ] Every legal move has a distinct cell (T4).
- [ ] An item alone gives the same outputs as inside a padded batch (T7).
- [ ] Distinct legal cells are distinguishable by the model (T23 warning).
- [ ] Nothing the player cannot know is in a non-privileged tensor (T6, T13).
- [ ] Encode time per decision is within budget: measure through
      `bgrl.core.policy.observe`, the path self-play uses.

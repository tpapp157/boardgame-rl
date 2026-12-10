# 2. Encoder

[Map](../README.md) · Previous: [1. Game engine](01_game_engine.md) · Next: [3. Model](03_model.md)

By the end of this chapter your game has an encoder: it turns a position
into tensors and gives every legal move its own output of the network.
Before this: [1. Game engine](01_game_engine.md).

**At a glance**

- `encode(state, player)` returns named arrays that describe the position as
  that player sees it. Never encode what the player cannot know.
- A **schema** declares those arrays once: their shapes, and a **role** that
  tells the network how to read each one.
- A dimension whose size changes between positions (cards in a hand) is a
  **named axis**. Batching pads it for you.
- Every legal move maps to one **cell** of one policy **head**:
  `move_to_cell(state, player, move) -> (head, flat index)`.
- Per-seat data is written **relative to the player**: slot 0 is the player
  being encoded, slot 1 the next seat, and so on.

## Why

A network reads fixed-meaning numbers and writes a fixed set of outputs.
A game position is neither: hands grow and shrink, boards differ, and the
legal moves change every turn. The encoder bridges the two. It decides
what the network sees and how a move is named, so it shapes what the
network can learn.

You never write the network itself. bgrl's reference model reads your
schema and builds a network that fits it ([chapter 3](03_model.md)).

## How it works

```mermaid
flowchart LR
    S[state] -- "encode(state, player)" --> T["named tensors"]
    T --> M["model: one token per row,<br/>cell or global vector"]
    M --> H["policy heads: one score per cell"]
    H -- "mask: legal cells only" --> P["softmax over legal moves"]
    P -- "cell back to move" --> A["apply(move)"]
```

1. The encoder writes the position as tensors. A tensor's **role** says
   what it is: one global vector, a set of items such as cards (one row
   each), a board grid, relations between items, and a few more.
2. The model turns each row, cell and the global vector into a token, and
   lets the tokens exchange information over several blocks.
3. Each **policy head** scores a group of cells from the tokens. A pointer
   head, for example, gives one score per item of a set.
4. `move_to_cell` names the cell of each legal move. All other cells are
   masked, and one softmax over every head picks a move.

**Interfaces.** The encoder reads states. Self-play and evaluation call it
for every decision; training reads the stored tensors. The schema fixes
the shape of the network, so changing it means a new network.

## The minimum: one global tensor, one set, two heads

mygame's minimal encoder,
[encoder_basic.py](../examples/mygame/mygame/encoder_basic.py), describes
the hand as a set of rows and everything else as one global vector. A move
is either "swap" or "play card c on pile p":

```python
class BasicEncoder:
    schema = TensorSchema(
        tensors=(TensorSpec("hand_x", ("hand", 2), role="entities:hand"),
                 TensorSpec("global", (G_SIZE,), role="global")),
        axes=(AxisSpec("hand"),))
    actions = ActionSchema(heads=(
        HeadSpec("swap", "fixed", (1,), source="global"),
        HeadSpec("play", "pointer", ("hand", MAX_PILES), source="hand")))
    encoder_version = "mygame-basic-1"
```

- `hand_x` has one row per distinct card value in the hand, with two
  features: the value and the number of copies. Its role
  `entities:hand` makes each row a token of the set named `hand`.
- `global` holds the piles, the scores, the hand sizes and the deck size.
- The `swap` head has one cell. The `play` head is a **pointer** head: for
  each row of the hand it has `MAX_PILES` cells, one per pile.

The encoder needs five members:

| Member | What it is |
| --- | --- |
| `schema` | the `TensorSchema`: the tensors and named axes |
| `actions` | the `ActionSchema`: the policy heads |
| `encoder_version` | a string; change it whenever a feature changes meaning |
| `encode(state, player, view="infoset")` | `{tensor name: array}` for the position as `player` sees it |
| `move_to_cell(state, player, move)` | `(head index, flat index)` of a legal move |

### Named axes

A dimension whose size changes between positions is a **named axis**.
Declare it with `AxisSpec("hand")` and write `"hand"` in the tensor's
shape. When positions are batched, bgrl pads every named axis to the
largest size in the batch and adds a mask, so the model ignores the
padding. An axis may have length 0. Plain ints are fixed sizes.

Every tensor that uses one axis must agree on its size in a given position.
An axis that a head points into must be a named axis, even if its size
never changes: an int in a head's shape means extra output channels per
item, not a dimension to point at.

### Mapping moves to cells

`move_to_cell` returns the head's index in `actions.heads` and a flat index
into that head's shape, counted in row-major order with each named axis at
its size in this position. mygame's pointer head has the shape
`("hand", MAX_PILES)`, so "play the card in row r on pile p" is
`r * MAX_PILES + p`:

```python
def move_to_cell(self, state, player, move):
    move = tuple(move)
    if move == SWAP:
        return (0, 0)                         # head 0 "swap", its only cell
    values, _ = hand_rows(state, player)      # the hand's rows, in order
    _, card, pile = move
    return (1, values.index(card) * MAX_PILES + pile)
```

Two distinct legal moves must never share a cell. The rows of a set must
come out in the same order in `encode` and `move_to_cell`; mygame sorts the
card values in one helper that both call.

### Seats relative to the player

Encode every per-seat block **relative to the player being encoded**: slot
0 is that player, slot 1 the seat after it, and so on. A network then
learns "my score" and "the next player's score", which mean the same in
every seat, instead of "seat 2's score". Parts of the training, such as
the per-seat value heads, assume this order; an encoder that writes
absolute seat order trains silently wrong.

`bgrl.core.seats` does the bookkeeping. `seat_map(player, n)` lists the
absolute seat of each slot:

```python
out = np.zeros((MAX_PLAYERS, 4), dtype=np.float32)
for slot, seat in enumerate(seat_map(player, state.num_players)):
    out[slot, 0] = state.scores[seat] / 30.0
    out[slot, 1] = sum(state.hands[seat].values()) / MAX_HAND
out[:, 2:] = offset_features(player, state.num_players, MAX_PLAYERS)
```

Give per-seat blocks all `max_seats` slots and leave the unused ones at
zero, so that one schema serves every player count. `offset_features` adds
two columns per slot: whether the slot is in the game, and its position.

### Scale your features

Keep features roughly between -1 and 1: divide counts and values by a
typical maximum (mygame divides card values by 10 and totals by 30). Use
0/1 for flags. Large raw numbers slow training down.

## Check it

```bash
bgrl-test --game mygame.game:GAME_BASIC --games 20
```

The encoder checks among the results:

- **T4**: every legal move gets its own cell, and the mask matches the cells.
- **T5**: the tensors match the schema in shape and type.
- **T6** and **T15**: nothing the player cannot see reaches the encoding or
  the views.
- **T7**: a position gives the same model output alone and inside a padded
  batch.
- **T23** (a warning): the model can tell distinct legal cells apart.
- **T24**: relative per-seat blocks rotate with the player, if you declare
  them (below).

[Chapter 4](04_check_and_play.md) explains how to read the results.

## Common options

### Tensor roles

| Role | Use it for |
| --- | --- |
| `global` | facts about the whole position; fixed sizes only |
| `entities:<set>` | a varying number of similar items: cards, units, piles |
| `grid:<name>` | a board of cells, square or hex |
| `relation:<A>-><B>` | links between items: adjacency, "attacks", "is on" |
| `index_into:<axis>` | each item points at rows of another set ("this unit is in that region") |
| `grid_index:<grid>` | each item points at cells of a grid (the cells a piece covers) |
| `pair:<A>-><B>` | features of an (item, target) pair, read only by a pair head |
| `cellmask:<grid>` | which cells of a grid exist (irregular and hex boards) |
| `None` | stored with the record but not read by the model |

The [encoder schema reference](../reference/encoder_schema.md) gives every
role's shape rules.

### Head kinds

| Kind | Cells | Typical move |
| --- | --- | --- |
| `fixed` | a fixed menu | pass, swap, a bid from a short list |
| `pointer` | one per item of a set (times extra channels) | play a card, pick a unit |
| `grid` | one per board cell (times extra channels) | place on a square |
| `pair` | one per (item, target) | play card a **onto** pile b |
| `seat` | one per seat | choose an opponent |

All heads share one softmax, so a move from any head competes with every
other legal move.

### Pair heads: an item onto a target

mygame's recommended encoder,
[encoder.py](../examples/mygame/mygame/encoder.py), makes the piles a set
of their own and names a play with a **pair head** over (card, pile):

```python
TensorSpec("hand_x", ("hand", 2), role="entities:hand")
TensorSpec("pile_x", ("pile", PILE_F), role="entities:piles")
HeadSpec("play", "pair", ("hand", "pile"), source="hand,piles")
# move_to_cell: (1, row * len(state.piles) + pile)
```

Each pile's row holds its prize, its fill, whether the player leads it,
and every seat's total on it in relative order. The head scores each
(card, pile) from both tokens together, so the network can learn that a 7
is worth more on a pile where it takes the lead. With the pointer head, the
pile could only be one of a card's fixed output channels.

Use a pair head whenever a move names an item and a target from two sets.
Facts about a specific pair (does this card fit this slot?) can go in a
`pair:<A>-><B>` tensor; they reach the head only, so they cost little.

### Other options

| Option | What it does | Use it when | Default |
| --- | --- | --- | --- |
| `legal_cells(state, player)` | returns the head and flat index of every legal move at once | `move_to_cell` per move is slow (hundreds of moves) | absent: one call per move |
| `seat_tensors` | `{tensor: axis}` of tensors that hold public per-seat blocks in relative order | you have such blocks; T24 then checks the rotation | `{}` |
| `symmetries(spec)` | transformations that leave the game unchanged | the board or the colors are symmetric | none |
| a version bump | change `encoder_version` | a feature changes meaning | - |

**Encoding cost.** `encode` runs for every decision of every game, so its
speed sets the speed of self-play. Keep it in numpy and avoid Python loops
over large sets. [Performance](../topics/performance.md) shows how to
measure it.

**Derived data.** If the encoder needs something expensive (a shortest
path, a solver result), either let the engine compute it in `apply()` and
store it on the state, or cache it in the encoder module, keyed by its
inputs. Never store a cache on the state from the encoder.

## Checklist

- [ ] Every legal move has its own cell (T4).
- [ ] Nothing the player cannot know is in the encoding (T6).
- [ ] Per-seat blocks are in relative order and padded to `max_seats`.
- [ ] Features are scaled to about [-1, 1].
- [ ] Rows come out in the same order in `encode` and `move_to_cell`.
- [ ] `encoder_version` changed after any change of meaning.

## Going further

- If the game has a board that is not a full rectangle, a hex board,
  several boards, or a map of regions:
  [Boards and maps](../topics/boards_and_maps.md).
- If the board or the colors are symmetric and you want the network to
  learn from every orientation: [Symmetries](../topics/symmetries.md).
- If a move is made of several choices, or picks several items:
  [Multi-part moves](../topics/multi_part_moves.md).
- If the game is asymmetric, or you want T24 to check your seat blocks:
  [Players, seats and roles](../topics/players_seats_roles.md).
- The `privileged` role declares tensors for a critic that sees hidden
  information. Runs do not use it yet.

## Reference

- [Encoder schema reference](../reference/encoder_schema.md): every class,
  role and head kind, with shape rules.
- The docstrings of `bgrl/core/schema.py` and `bgrl/core/seats.py`.

## Next

[3. Model](03_model.md): the network bgrl builds from your schema, and how
to choose its size.

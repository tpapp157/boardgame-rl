# Encoder schema: reference

[Map](../README.md) · Guide: [2. Encoder](../guide/02_encoder.md)

The encoder's members, the schema classes, every tensor role and head
kind, the seat helpers and the hex-board API. The explanations are in
[chapter 2](../guide/02_encoder.md) and the topics linked below. The source
of truth is `bgrl/core/schema.py`.

## Encoder members

| Member | Required | Meaning |
| --- | --- | --- |
| `schema` | yes | a `TensorSchema` |
| `actions` | yes | an `ActionSchema` |
| `encoder_version` | yes | a non-empty str; part of the schema hash. Change it when a feature changes meaning |
| `encode(state, player, view="infoset")` | yes | `{tensor name: array}`. `view="privileged"` adds the privileged tensors |
| `move_to_cell(state, player, move)` | yes | `(head index, flat index)`; distinct legal moves get distinct cells |
| `legal_cells(state, player)` | no | `(heads, flats)` arrays for all of `state.legal_moves()`, in that order; a fast path |
| `symmetries(spec)` | no | a list of `Symmetry`, at most 128 ([symmetries](../topics/symmetries.md)) |
| `seat_tensors` | no | `{tensor name: axis}`: public per-seat blocks in relative order; checked by T24 |

The encoder must not store anything on the state. Derived data lives on the
state (computed by the engine in `apply`) or in a cache in the encoder
module.

## AxisSpec

`AxisSpec(name)`: a named axis. Write its name in a tensor's or head's
shape. Batching pads it to the batch's largest size and adds the mask
`<name>_mask`. Length 0 is allowed. Every tensor that uses an axis must
agree on its size in a position. Derived axes (`"a+b"`) are not allowed:
give a concatenated set its own axis.

## TensorSpec

`TensorSpec(name, shape, dtype="float32", store_dtype=None, static=False, role=None, store=None)`

| Field | Meaning |
| --- | --- |
| `name` | the key in `encode`'s result |
| `shape` | a tuple of ints (fixed sizes) and axis names |
| `dtype` | the numpy dtype in memory |
| `store_dtype` | the dtype on disk; None = `dtype` (use `float16` to halve storage) |
| `static` | the same for the whole game and every seat; stored once |
| `role` | how the model reads it (below); None = stored but not read |
| `store` | `"dedup"`: stored only when it changes |

## TensorSchema

`TensorSchema(tensors, axes=())`: tensor names unique, every axis used is
declared. Methods: `tensor(name)`, `axis_names`, `ragged_axes(tensor)`,
`is_ragged(tensor)`, `tensors_for(view)`.

## Tensor roles

| Role | Shape | What the model does with it |
| --- | --- | --- |
| `global` | ints only | concatenated into the one global token |
| `entities:<set>` | `(axis, F...)` | one token per row; tensors of one set share the axis and are concatenated on features; attention within the set |
| `grid:<name>` | `(H, W, F...)`, H / W named or int | one token per cell; convolutions (`model.kernel`, `model.grid_kernel`, `model.grid_geometry`) |
| `relation:<A>-><A>` | `(axis_A, axis_A)`, bool or int bit codes (at most 8 bits) | a learned attention bias inside set A |
| `relation:<A>-><B>` | `(axis_A, axis_B)` | A attends to B and B to A, biased by the codes |
| `index_into:<axis_Y>` | `(axis_X, k)` int | each row of set X gathers k rows of the set on axis Y; -1 = none |
| `index_into:<axis_Y>` | `(H, W, k)` int on a grid's dims | each cell of that grid gathers k rows of set Y; -1 = none |
| `grid_index:<grid>` | `(axis_X, k, 2)` int | each row of set X gathers k cells `(row, col)` of the grid; -1 = none |
| `pair:<A>-><B>` | `(axis_A, axis_B, F...)` | per-pair features, read only by pair heads on sets A, B |
| `cellmask:<grid>` | the grid's `(H, W)`, bool | which cells exist; `False` cells are not tokens |
| `privileged` | any; not `static` | only in the privileged view, for a critic; runs do not use it yet; T13 keeps it out of the policy |
| `None` | any | stored, not read by the model |

Every stream also exchanges information with the global token and the other
streams through the bridge in every block. Explained in
[chapter 3](../guide/03_model.md#how-it-works) and
[Boards and maps](../topics/boards_and_maps.md).

## HeadSpec

`HeadSpec(name, kind, shape=(), source="")`

| Kind | Shape rule | Source | Cells |
| --- | --- | --- | --- |
| `fixed` | ints only, non-empty | `"global"` | the product of the ints |
| `pointer` | exactly one axis, first; then ints | an entity set on that axis | rows x channels |
| `grid` | the grid's axes, then ints | a grid | cells x channels |
| `pair` | `(axis_A, axis_B[, ints])` | `"A,B"`: the two set names | pairs x channels; scored bilinearly from both tokens plus `pair:` features |
| `seat` | `()` | `"global"` | `max_seats - 1`: the other seats in relative order (cell c = slot c + 1) |

The flat index of a cell counts row-major over the head's shape, with each
named axis at its size in the current position.

## ActionSchema

`ActionSchema(heads, max_seats=0)`: at least one head, at most 127, names
unique. A `seat` head needs `max_seats >= 2`, equal to
`GameModule.max_seats`. Methods: `index(name)`, `head_shape(i, sizes)`,
`head_size(i, sizes)`, `validate_against(schema)`.

All heads share one softmax over the legal cells of a decision.

## Symmetry

`bgrl.core.policy.Symmetry(enc_fn, cell_fn, inv_cell_fn, state_fn=None)`

| Field | Signature |
| --- | --- |
| `enc_fn` | `(enc: dict) -> dict`: a new dict; never change the input |
| `cell_fn` | `((head, flat)) -> (head, flat)` |
| `inv_cell_fn` | the inverse of `cell_fn` |
| `state_fn` | `(state) -> state`, optional; used only by T12 |

A plain 3- or 4-tuple in this order is accepted. A symmetry's id is its
index in `symmetries(spec)`.

## Seat helpers

`bgrl.core.seats`; slot 0 is the encoded player.

| Function | Returns |
| --- | --- |
| `seat_map(player, n)` | `[absolute seat of slot 0, 1, ...]` |
| `to_relative(seat, player, n)` | the slot of a seat |
| `to_absolute(slot, player, n)` | the seat of a slot |
| `rotate_to_relative(arr, player, axis=0)` | a per-seat array in slot order |
| `rotate_to_absolute(arr, player, axis=0)` | the reverse |
| `offset_features(player, n, max_seats)` | `(max_seats, 2)` float32: [slot is live, slot / (max_seats - 1)] |
| `seat_head_mask(n, max_seats)` | the live cells of a seat head |
| `seat_cell_to_absolute(cell, player, n)` / `absolute_to_seat_cell(seat, player, n)` | seat-head cell to seat and back |

## Hex boards

`bgrl.core.hexgrid`. Cells are stored in an axial array; neighbors are
`(0, ±1)`, `(±1, 0)`, `(+1, -1)`, `(-1, +1)`.

| Name | Meaning |
| --- | --- |
| `HexBoard(cells, layout="axial")` | a board from printed cells; layouts `axial`, `odd-r`, `even-r`, `odd-q`, `even-q`, `doubled-r`, `doubled-q`; cell id = list order |
| `.flat_index()` | the flat array index of each cell id (for grid heads) |
| `.on_board_mask()` | the `cellmask` array |
| `.to_array(values, fill=0)` / `.from_array(arr)` | per-cell rows to the axial array and back |
| `.id_of(cell)`, `.index(cell)`, `.id_at(i, j)` | conversions between ids, cells and array positions |
| `.neighbors(id)`, `.adjacency()`, `.distance(a, b)` | geometry |
| `.transformed(rot, flip)` | the board under one of the 12 lattice transforms |
| `.automorphisms()` | `[(rot, flip, perm)]`: the transforms that map the board onto itself |
| `.permute_array(arr, perm)`, `.flat_map(perm)` | helpers to write a `Symmetry` |
| `to_axial`, `from_axial`, `to_cube`, `from_cube`, `distance`, `neighbors`, `disk`, `transform` | functions on single cells |

## Batching and hashing

- Batching pads each named axis to the batch maximum and adds
  `<axis>_mask`. A position gives the same outputs alone and inside a
  batch (T7).
- The schema hash covers the schema, the actions and `encoder_version`. A
  checkpoint, a shard and a run all carry it, so data and models written
  for another encoder are recognized as such.

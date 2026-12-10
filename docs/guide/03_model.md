# 3. Model

[Map](../README.md) · Previous: [2. Encoder](02_encoder.md) · Next: [4. Check and play](04_check_and_play.md)

By the end of this chapter you know which network your game trains and how
to choose its size. For most games there is no code to write.
Before this: [2. Encoder](02_encoder.md).

**At a glance**

- bgrl builds the network from your schema: the **reference trunk**. You do
  not write model code.
- Its size is set by `model.dim` (width, default 128) and `model.blocks`
  (depth, default 3).
- Each reward stream gets a value head; each policy head of your encoder
  gets an output layer.
- Every `model.*` setting is **structural**: it fixes the network's shape,
  so a run cannot change it later. To try another size, start a new run.

## Why

Writing a network for every game is slow and error prone, and most board
games need the same building blocks: items that compare themselves with
other items, boards read with small convolutions, and a summary of the
whole position. The reference trunk combines these blocks in whatever mix
your schema declares. It lets you spend your time on the rules and the
encoder, which matter more.

## How it works

```mermaid
flowchart LR
    G["global tensors"] --> GT["global token"]
    E["entities:<set>"] --> ET["one token per row"]
    R["grid:<name>"] --> RT["one token per cell"]
    GT & ET & RT --> B["blocks x model.blocks:<br/>attention within each set,<br/>convolutions on grids,<br/>a bridge between all of them"]
    B --> P["policy heads"]
    B --> V["value heads, one per stream"]
```

- **Tokens.** Each row of an entity set, each grid cell and the global
  vector become a token of width `model.dim`.
- **Blocks.** In each block, the tokens of a set attend to each other
  (relations add a learned bias to that attention), grids pass through
  small convolutions, and a **bridge** lets the global token and all the
  streams read each other. A block adds to its inputs, so information
  accumulates over blocks.
- **Heads.** Policy heads read the tokens named by their `source`. Value
  heads read the global token.

The network gives the same output for a position whether it is evaluated
alone or in a padded batch; the kit checks this (T7).

**Interfaces.** The model reads the encoder's tensors and produces a score
for every cell and a value for every stream. The learner trains it; the
inference server runs it during self-play. Checkpoints store it.

## The minimum: nothing, then choose a size

With no settings, a run trains the reference trunk at `model.dim = 128`
and `model.blocks = 3`. To choose another size, set it in a run file
([chapter 5](05_first_run.md)):

```json
{"game": "mygame.game:GAME", "run": "mg_v1",
 "set": {"model.dim": 64, "model.blocks": 2}}
```

or once for every run of the game, in `GameModule.defaults`:

```python
GAME = GameModule(..., defaults={"model.dim": 64, "model.blocks": 2})
```

### Sizes and their cost

The parameter counts below are for mygame's encoder; a larger schema adds
more in the input layers and heads.

| Size | `dim` | `blocks` | Parameters (mygame) | Use it for |
| --- | --- | --- | --- | --- |
| tiny | 32 | 1 | 0.08 M | the quickstart and smoke tests only |
| small | 64 | 2 | 0.6 M | first CPU runs; checking the pipeline |
| default | 128 | 3 | 3.6 M | a first real run on a GPU |
| large | 256 | 4 | 19 M | games with long-range plans, once a smaller run has stopped improving |

Time per decision grows with width, depth and the number of tokens. A
larger network also needs more games before it pays off. Start at the
default, and grow it only when the dashboard shows that learning has
stalled while the data is still fresh. The width must be divisible by
`model.heads` (default 4).

### Value heads per stream

Each stream gets one value head, which predicts the stream's result from
the current position. The default suits most games:

| Family | Predicts | Use it when |
| --- | --- | --- |
| `sigmoid_scalar` | a probability for the acting seat | default for `prob` streams such as `win` |
| `real_scalar` | a number for the acting seat | default for `real` streams such as `margin` |
| `hlgauss` | a distribution over a range of values | a `real` stream whose result is often far from its average |
| `seat_vector` | one value for every seat, in relative order | you want a prediction for every seat, not only the acting one (three or more players) |

Choose one per stream with `model.value_family`, for example
`{"margin": "hlgauss"}`.

## Check it

The kit builds your game's model at a small width and checks it:

- **T7**: the output does not depend on padding.
- **T13**: hidden (privileged) tensors never reach the policy.
- **T23** (a warning): distinct legal cells get distinct scores on a fresh
  model. If two cells always tie, the model cannot tell them apart; see
  [chapter 4](04_check_and_play.md#notes-worth-reading).

```bash
bgrl-test --game mygame.game:GAME --only T7,T13,T23
```

## Common options

All of these are structural: set them when a run starts.

| Setting | What it does | Use it when | Default |
| --- | --- | --- | --- |
| `model.head_layers` | layers in each policy and value head | the choice depends on subtle combinations of two tokens (pair heads) | 2 |
| `model.kernel` | the convolution size on grids | boards where a piece's reach is larger than one cell | 3 |
| `model.grid_kernel` | the kernel per grid, `{grid: k or [kh, kw]}` | a grid with an unordered axis (use 1 on that axis) | `{}` |
| `model.grid_geometry` | `{grid: "hex"}` for hex boards | your grid is a hex board ([Boards and maps](../topics/boards_and_maps.md)) | square |
| `model.self_attention` | attention within entity sets | turn it off only for very large sets (over `model.self_attn_max`, 256 tokens) | on |
| `model.value_family` | the value head per stream (above) | see the table above | by stream kind |

Changing a structural setting during a run is refused, and so is a fork
that changes one ([chapter 7](07_managing_runs.md)): the weights must load
exactly. To try another size, start a new run.

## Going further

- If the network needs to predict more than the result (who will own a
  region, how many turns are left), add aux heads:
  [Aux heads](../topics/aux_heads.md).
- If your game needs a layer the trunk does not have, plug in your own
  network: [Custom models](../topics/custom_models.md).
- If you want to see what happens inside the trunk during training:
  [Learner diagnostics](../topics/learner_diagnostics.md).

## Reference

- [Config reference](../reference/config.md): every `model.*` setting.
- The docstrings of `bgrl/nn/trunk.py` and `bgrl/nn/heads.py` describe
  each block and head in detail.

## Next

[4. Check and play](04_check_and_play.md): prove the game correct and play
it yourself before training.

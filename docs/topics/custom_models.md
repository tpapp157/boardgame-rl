# Custom models

[Map](../README.md) · Guide: [3. Model](../guide/03_model.md)

**Read this when** the reference network cannot express something your
game needs, and changing the encoder or the `model.*` settings does not
help.
**Skip it when** you have not yet trained with the reference network. Most
games do not need their own model.

## The problem

The reference network reads any encoder's schema. A game with an unusual
structure may still want its own layers: a special board operator, a
pretrained part, a different value head.

## How it works

The model a run trains is built by the function named in `model.builder`
(`"module:function"`). It is called as `fn(schema, actions, streams, cfg)`
and returns a torch module. Training, checkpoints, `bgrl-play`, the
evaluation tools and the conformance kit's model checks all call the same
builder, so they all see the same network.

The module's `forward(batch)` takes the collated encoder tensors and
returns a dict:

| Key | Shape | Required |
| --- | --- | --- |
| `logits` | `{head: (B, *head shape)}`, raw scores | yes |
| `value_logits` | `{stream: (B,)}`, raw | yes |
| `aux`, `embeddings`, `token_streams`, `trunk_stats` | see `bgrl/nn/model.py` | no |

The framework applies legal-move masking, the softmax over all heads and
the value transform; the model returns raw scores only.

## How to use it

Put the builder in your game's defaults, so every run of the game uses it:

```python
GAME = GameModule(
    ...,
    defaults={"model.builder": "mygame.model:build"},
)
```

Start by wrapping or copying `build_reference_model` from
`bgrl/nn/trunk.py`, then change one part.

## Check it

`bgrl-test` builds your model for its model checks: the output must not
depend on padding (T7), privileged tensors must never reach the policy
(T13), and distinct legal moves should get distinct scores on a fresh model
(T23, a warning). See [Conformance checks](../reference/conformance_checks.md).

## Pitfalls

- `model.builder` is structural: a run keeps the model it started with.
- What the model does not return is not reported: without
  `token_streams`, the [learner diagnostics](learner_diagnostics.md) are
  empty.

## Reference

- The module docstring of `bgrl/nn/model.py`: the full model contract.
- [Config reference](../reference/config.md#model): `model.builder`.

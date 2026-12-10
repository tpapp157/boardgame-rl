# Custom models

[Map](../README.md)

> **Stub.** This page is written in a later session of the documentation rewrite.

## Draft material

Moved unchanged from the old pages; a later session rewrites it into this page's template.

### Your own model

The model a run trains is `ModelConfig.builder` (`"module:function"`,
called as `fn(schema, actions, streams, cfg)`); the default is the
reference trunk. To use your own network, put its builder in the game's
`defaults["model.builder"] = "mygame.model:build"`. Training, checkpoints
and the conformance kit's model checks (T7, T13, T23) then all build the
same model.

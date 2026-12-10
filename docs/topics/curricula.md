# Curricula

[Map](../README.md)

> **Stub.** This page is written in a later session of the documentation rewrite.

## Draft material

Moved unchanged from the old pages; a later session rewrites it into this page's template.

### Curricula over named options

Schedules are numbers. To move from one
map or rule set to another, schedule a probability and draw the option in
the spec generator:

```python
def base_spec(rng, params, cfg):
    return {"map": "large" if rng.random() < params.get("p_large", 1.0) else "small"}
```

```json
{"family": "base", "gen": "base",
 "param_schedules": {"p_large": {"clock": "cycle", "at": [0, 20], "value": [0.0, 1.0]}}}
```

The second block is one entry of `selfplay.specs`
([schedules](../running.md#schedules-and-curricula)). Keep the default in
`params.get`: the conformance kit calls generators with empty `params`.

# Aux heads

[Map](../README.md)

> **Stub.** This page is written in a later session of the documentation rewrite.

## Draft material

Moved unchanged from the old pages; a later session rewrites it into this page's template.

### Aux targets

An aux head in `model.aux` is trained on the target of the same name. The
name can be a key of `GameHooks.aux_targets`, one of the generic targets
`own_next_action`, `opp_next_action` and `steps_to_end`, or
`returns:<stream>`. `bgrl-run` refuses an aux head whose name has no
target before any self-play starts.

```python
from bgrl.core import AuxHook        # bgrl.core: a game may import nothing above it (T8)

def flag_owner(record, final_state):          # called once per record
    T = len(record["steps"]["player"])
    ...                                       # (T, 9) classes and a (T, 9) mask
    return targets, masks

hooks = GameHooks(aux_targets={
    "flag_owner": AuxHook(flag_owner, kind="outcome", form="record"),
    "my_scalar": lambda record, t: (value, 1.0),   # per-step form
})
# run file: "model.aux": [{"name": "flag_owner", "source": "flags", "out_dim": 3, "loss": "ce"}]
```

A per-step hook (a plain callable) is called once per step with
`(record, t)`. The record form (`AuxHook(..., form="record")`) is called
once per record, with the record already replayed to its last state; use it
for outcome-like targets such as final ownership. Mark outcome-like targets
`kind="outcome"`: they are kept on value rows only, like the value label.
Mask shapes decide the reduction. A per-row target has a `(T,)` mask. A
per-token target on an entity-set source (one class per flag) has a
`(T, N)` mask.

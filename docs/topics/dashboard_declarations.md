# Dashboard declarations

[Map](../README.md)

> **Stub.** This page is written in a later session of the documentation rewrite.

## Draft material

Moved unchanged from the old pages; a later session rewrites it into this page's template.

### Dashboard declarations (optional)

The training dashboard (`bgrl-dash`) works for any game without extra code:
runs, health, strength, curves, cycling, checkpoint picking and the gallery
all read what every run logs. `GameHooks.dash` lets your game add names and
units for its metrics, the moves that mean "do nothing", which config keys
are rules, named gallery positions and panels of its own. It is plain data;
the game never imports `bgrl.dash`:

```python
hooks = GameHooks(
    ...,
    dash={
        "labels": {"game_diag.seat0_win": {"label": "first seat wins",
                                           "kind": "per_seat_share"}},
        "passive": ["pass"],
        "panels": [{"id": "prices", "series": ["game_diag.price_*"],
                    "split_by": "family"}],
    },
)
```

Check it against your runs with `bgrl-dash panels --check --game mygame`.
Every field, a worked example and the role axis for asymmetric games
(`role_of`) are in the
[dashboard reference](../dashboard_reference.md#game-declarations-gamehooksdash).

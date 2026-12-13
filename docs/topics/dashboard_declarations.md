# Dashboard declarations

[Map](../README.md) · Used in: [6. Reading a run](../guide/06_reading_a_run.md), [11. Dashboard](../guide/11_dashboard.md)

**Read this when** your game logs its own metrics (`diag_game`) and you
want them named and charted in the dashboard, or when the dashboard should
know which moves mean "do nothing" or which settings are rules.
**Skip it when** the dashboard's views of every run are enough: they work
for any game without a declaration.

## The problem

The dashboard knows the framework's metrics. Your game's metrics arrive
as bare keys (`game_diag.price_paid`) with no unit and no idea whether a
higher value is good. It also cannot know that `pass` is a retreat to
inaction, or that two runs with different `scoring` parameters play
different games and must not be compared head to head.

## How it works

`GameHooks.dash` is a dict of plain data. The dashboard reads it when it
loads the game module; the game never imports `bgrl.dash`. Functions are
named as `"module:fn"` strings and imported only when the dashboard calls
them, so loading the game stays light.

| Field | What it adds |
| --- | --- |
| `labels` | names, units, formats and scales for metric keys, and the text of their (?) icons |
| `panels` | your own charts on the Game tab (one may also appear under Health) |
| `passive` | the moves that mean "do nothing"; Health then charts the retreat to inaction |
| `rules` | which settings change the rules, so Compare knows which runs play the same game |
| `states` | named positions the Gallery always shows |
| `metrics`, `figures` | functions that return a table or a figure for a run |
| `fanout`, `allow` | turn ids inside your keys into split dimensions; read keys the dashboard skips by default |
| `display_name` | the game's name in the page header |

## How to use it

A first declaration names one metric and draws it per spec family:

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

- A **label**'s `kind` sets its scale: `rate` (0 to 1), `count`,
  `game_units` (one scale per `unit`), or `per_seat_share` (a seat's share
  of wins, drawn as share x N so that 1.0 is fair at any table size).
- A **panel**'s `series` are globs over the logged keys, as the Curves
  picker shows them; `split_by` draws one small panel per family, phase,
  role, player count or seating entry.
- **passive** globs match moves as `phase/move` (`build/stop`) or the move
  alone (`pass`).

Larger declarations live in a module of their own, `mygame/dash.py`,
passed as `GameHooks(..., dash=dash.DASH)`. A function named under
`metrics` or `figures` receives a context `ctx` and returns a list of
rows (a table) or a figure:

```python
def turns_by_family(ctx):
    """A metrics function: the latest turns per game of each spec family."""
    rows = ctx.series("game_diag.turns", split="family")
    last = max((r["cycle"] for r in rows), default=None)
    return [{"family": r["family"], "turns": r["value"]}
            for r in rows if r["cycle"] == last]


DASH = {"metrics": {"turns": {"fn": "mygame.dash:turns_by_family",
                              "title": "Turns per game",
                              "help": "Turns of the newest games; shorter means faster play."}}}
```

`ctx` gives the run's config, its metric series, its spec families and its
shard paths, as plain data; the [dashboard reference](../reference/dashboard.md#the-context-declctx-v2)
lists every member. Read a bounded sample (the newest shard, a few hundred
games): a call that takes longer than `timeout_s` (20 s) is shown as timed
out.

**Rules.** Without a declaration, every spec parameter and `game.*`
setting counts as a rule, so runs that differ in any of them are compared
only through the bots. Narrow it to the settings that change the game:

```python
"rules": {"rule_keys": ["params.scoring", "game.*"],
          "shares_rules_with": ["mygame.game_v2"]}
```

`shares_rules_with` names other modules of the package that play the same
game with another engine or encoder; their runs are then compared through
shared bots instead of not at all.

**Roles.** An asymmetric game needs no declaration for roles: with
`GameModule.role_of`, the dashboard splits strength and self-play results
by role ([Players, seats and roles](players_seats_roles.md#asymmetric-sides)).
To split your own metrics by role or by another id, log them under a
container and declare a `fanout`:

```python
"fanout": {"game_diag.cards_by_role": ["role", "card"]}
```

`game_diag.cards_by_role.side_a.scout.bought` then becomes one key,
`game_diag.cards_by_role.bought`, with the dimensions `role` and `card`,
each a `split_by` option.

## Options

| Field | Use it when | Default without it |
| --- | --- | --- |
| `labels` | a metric needs a name, unit or reading hint | the key, on a scale guessed from its name |
| `panels` | you look at the same game metrics every time | metrics only in Curves |
| `passive` | the game has pass, stop or discard moves | no inaction charts |
| `rules` | some spec parameters do not change the rules | every spec parameter is a rule |
| `states` | positions you want to watch every checkpoint play | Gallery samples positions from shards |
| `metrics`, `figures` | a number needs more than one logged key | none |
| `fanout` | a metric is logged per role, card or other id | each id is its own key |
| `display_name` | the module name is not a good title | the GameModule's `name` |

## Check it

```bash
bgrl-dash panels --check --game mygame
```

It lists each panel with the keys its globs match in the logged runs,
globs that match nothing (with the closest keys), and functions that do
not import; exit code 0 when clean. Conformance check T25 validates the
declaration's shape without importing the functions. The Game tab shows
which optional hooks and declarations the game has.

## Pitfalls

- The dashboard server loads a declaration once. Restart
  `bgrl-dash serve` after editing the declaration or a function it names.
- `split_by: "seat"` is refused: no framework key has a seat dimension.
  Log per-seat values under a container with a `fanout` (by role, or a
  dimension of your own).
- Import heavy modules (the engine, `bgrl.render`) inside a function, not
  at the top of `dash.py`: the game module imports the declaration.
- A metrics function runs on every new cycle of every open run. Keep it
  well under the time-out.

## Reference

- [Dashboard reference](../reference/dashboard.md#game-declarations-gamehooksdash):
  every field, the context `ctx`, the gallery state format, and a worked
  example with roles.
- [Game module reference](../reference/game_module.md#conformance-and-dashboard).

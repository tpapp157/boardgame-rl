# bgrl.core

The game contract and the numpy-only machinery that games, actors and every
other subpackage share. `core` imports no torch, scipy or sklearn, so game
modules and actor processes stay light. The layering check enforces this.
This page maps the code for [contributors](../../docs/contributing/README.md);
to use it, read [1. Game engine](../../docs/guide/01_game_engine.md).

## Key modules

| Module | Contents |
| --- | --- |
| `game.py` | `GameModule`, `StreamSpec`, `GameHooks`, `GameState` protocol, `load_game("module:attr")`, helpers `settle`, `check_returns`, `planning_state`, `tie_split` |
| `completion.py` | `completable`: a decorator for `legal_moves()` that drops options which cannot be completed |
| `schema.py` | `TensorSchema` (named, possibly ragged tensors an encoder emits) and `ActionSchema` (policy heads and their cells) |
| `policy.py` | cells, legal masks, observation assembly, the one behavior distribution (`infoset_policy`), `decode` |
| `batching.py` | generic ragged batching (`collate`): pads every named axis to the batch maximum |
| `hexgrid.py` | hex boards: the axial-array convention shared with `HexConv2d`, offset layouts, distance / neighbors, `tap_mask`, lattice transforms, `HexBoard` |
| `ranking.py` | final placing of the seats: the primary return, ties broken by `hooks.rank_key` |
| `seats.py` | relative-seat canonicalization (encoders see seats from the acting player's point of view) |
| `agents.py` | `Agent` protocol, inference requests, `make_agent`, free bots `random`, `greedy1`, `minimax_<k>` |
| `play.py` | the play loop: a generator that yields inference requests, plus the `Multiplexer` used by actors |
| `records.py` | game records, shard reader/writer (`shard_<round>.bgrl.gz`), the canonical move JSON codec, replay |
| `gamelog.py` | the base `GameLog`, `record_to_gamelog`, crash dumps (`bgrl.crash/1`) |
| `config.py` | config machinery: `@config_section`, `knob(cls=free/data/structural)`, `Schedule`, `apply_overrides` (the `--set` parser), `PlayConfig` |
| `mixture.py` | spec mixture (`SpecEntry`) and seating mixture (`SeatingEntry`, `OtherSource`) |
| `resolve.py` | checkpoint and entrant ids (`<run>/<step>`, `<run>/latest`, `bot:`, `external:`), `runs_root()` |
| `wire_ipc.py` | actor <-> server <-> supervisor message shapes and kill primitives |
| `rng.py` | seed derivation and per-purpose random streams (no global `np.random`) |
| `io.py` | `atomic_write` / `atomic_write_json` with retries on Windows sharing violations |
| `metrics.py` | `metrics.jsonl` events, text logging, perf counters |
| `errors.py` | the error taxonomy: `EngineError`, `AgentError`, `InfraError`, `SchemaError`, `ConfigError`, `Killed` |
| `dashdecl.py` | `GameHooks.dash`, a game's dashboard declarations: `DashDecl` (panels, labels, passive, rules, states, metrics, figures), `PanelDecl`, `LabelDecl`, `RulesDecl`, `validate(value)` (field-path `ConfigError`s; never imports the referenced functions) |

## Public imports

`bgrl.core` re-exports the names a game needs, for example:

```python
from bgrl.core import GameModule, GameHooks, AuxHook, StreamSpec, EmptyGameConfig, completable
from bgrl.core.schema import TensorSchema, ActionSchema
from bgrl.core.game import settle, tie_split
```

See [Game engine](../../docs/guide/01_game_engine.md) for how a game
uses these pieces.

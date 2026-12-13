# Contributing to bgrl

[Map](../README.md)

This section is for working on bgrl itself. To use bgrl, start at the
[map](../README.md).

- [Testing bgrl](testing.md): the test suite, precommit, generated files.
- [Algorithm bench](algorithm_bench.md): measuring learner changes on
  games with exact equilibria.

## Setup

```bash
git clone https://github.com/tpapp157/boardgame-rl
cd boardgame-rl
pip install -e .[nn,dev,play,dash] -c constraints.txt
python -I tools/precommit.py
```

An editable install picks up your edits without reinstalling. A run that
is training at the time imports bgrl again at its next stage and logs a
`code_drift` warning when the code changed under it
([7. Managing runs](../guide/07_managing_runs.md)). Develop in a separate
clone or worktree while a run matters.

## Package map

```
bgrl/
  core/      no torch. Game contract, schemas, policy and masks, play loop,
             agents and free bots, records and shards, GameLog, config
             machinery, mixtures, random streams, atomic IO, metrics
  learn/     numpy only. V-trace / GAE / MC targets, row sampling, batches
  nn/        torch. Model builders, reference trunk, heads, loss, learner,
             reference policies, inference server, LocalInference,
             checkpoints
  runtime/   run driver, stages (selfplay, train), supervisor, actors,
             run config, config changes and forks, seating, cycle report
  eval/      tournaments, ledgers, designs, ratings, statistics, mini-eval
  analysis/  diagnostics over runs and shards
  render/    SVG / PNG rendering engine
  play/      interactive sessions, CLI, HTTP server and web client,
             external agents, replays, fixtures
  testing/   conformance kit, layering check, algorithm bench
  dash/      the training dashboard
  games/     bundled toy games: goofspiel, kuhn, leduc
```

Each package has a README with its modules:
[core](../../bgrl/core/README.md) ·
[nn + learn](../../bgrl/nn/README.md) ·
[runtime](../../bgrl/runtime/README.md) ·
[eval + analysis](../../bgrl/eval/README.md) ·
[play + render](../../bgrl/play/README.md) ·
[testing](../../bgrl/testing/README.md) ·
[dash](../../bgrl/dash/README.md) ·
[tools](../../tools/README.md) ·
[tests](../../tests/README.md)

## Layering

Imports follow `core <- learn <- nn <- runtime <- eval <- analysis`:

- `render` depends on `core` only.
- `play` depends on `core` and `render`, and imports `nn.local` lazily.
- `core`, `learn`, `render` and game modules import no torch at module
  scope, so actor processes stay light.
- `dash` sits above `analysis` and may import any layer. Nothing imports
  it: games describe themselves to it through `GameHooks.dash`, which is
  plain data. It imports no torch at module scope; its checkpoint jobs
  import `nn` lazily.

`bgrl/testing/layering.py` checks these rules, and the tests run it.

## Design principles

- **Names, not registries.** Games, model builders, server entry points
  and agents are named by `"module:attribute"` strings. Seams are plain
  functions and protocols, selected by configuration.
- **One configuration object.** Every setting is a typed, documented knob
  with a change class (`free`, `data`, `structural`) that decides what may
  change when a run is resumed. A new setting is a new knob, with its
  documentation in the code; the [configuration reference](../reference/config.md)
  is generated from it.
- **One run, one directory.** Checkpoints and shards describe themselves.
  Every write is atomic and retried, which keeps run data safe in synced
  folders.
- **Determinism in the engine.** Every random draw comes from an
  explicitly seeded stream for its purpose. Library and game code never
  use the global `np.random` or `random`.
- **Game-agnostic framework.** Nothing under `bgrl/` (outside
  `bgrl/games/`) names a game or depends on one. A game describes itself
  through `GameModule` and `GameHooks`; when the framework needs to know
  more, add a hook rather than a special case.
- **Each viewer gets only its own view.** Encoders, interactive views,
  external agents and analyses are built from one seat's information. The
  conformance kit checks this; a new path that shows game data needs the
  same check.
- **No compatibility layers.** When a format or a default changes, the old
  one is replaced, not kept beside it.

## Where code goes

| You are adding | It goes in | Also |
| --- | --- | --- |
| something a game declares | `core/game.py` (`GameModule` or `GameHooks`) | [Game module reference](../reference/game_module.md), a conformance check if it can be wrong |
| a setting | a `knob(...)` field in its section class (`SelfPlayConfig`, `LearnerConfig`, ...; `RunConfig` in `runtime/config.py` lists them), with a one-line `doc` | regenerate `config.md` |
| a learner change | `learn/` (targets, sampling, numpy) or `nn/` (losses, models) | the [algorithm bench](algorithm_bench.md) gate |
| a run stage or a process | `runtime/` | |
| an evaluation or a statistic | `eval/` | [Evaluation statistics](../reference/eval_statistics.md) |
| a diagnostic over runs or shards | `analysis/` | a dashboard job if it should be watched |
| a dashboard view | `dash/` (Python payload, JavaScript under `dash/static/`) | the browser checks |
| a play feature | `play/` (session first, then the CLI, HTTP and web client) | `bgrl/play/schemas/` if a view type changes |
| a console script | `bgrl/_cli.py` and `pyproject.toml` | regenerate `cli.md` |

A user-facing feature also needs its documentation: the
[map](../README.md) says which page covers what.

## Code style

- Python 3.12+, type hints on public functions, ruff clean.
- Comments and docstrings are short and stand alone: they explain the
  code as it is, without history, dates, task ids or references to
  planning notes. Links to pages under `docs/` are fine.
- Module docstrings describe the module's design; package READMEs map the
  modules. Keep both current when you move code.
- American spelling in comments, docstrings, messages and docs.
- Examples use generic names (`mygame`, `side_a`, `mg_v1`), never a real
  game.
- Error messages say what was wrong and what to do; user-visible strings
  that point to the docs use a page path and anchor.

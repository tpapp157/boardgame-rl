# Contributing to bgrl

[Map](../README.md)

This section is for working on bgrl itself. To use bgrl, start at the
[map](../README.md).

> **Stub.** The rest of this page is written in a later session of the
> documentation rewrite.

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

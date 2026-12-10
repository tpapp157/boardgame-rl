# Installation

[Map](../README.md) · Next: [Quickstart](quickstart.md)

bgrl needs Python 3.12 or newer. Its distribution name is `boardgame-rl`
(use it in your game package's dependencies); the import name and the
commands are `bgrl`. From the repository root:

```bash
pip install -e .[nn,dev] -c constraints.txt              # framework, torch, pytest
pip install -e .[nn,dev,play,dash] -c constraints.txt    # + rendering and the dashboard
```

## Extras

| Extra | Adds | Install it when you want |
| --- | --- | --- |
| `core` | nothing beyond the base install (numpy, packaging) | a game package: games only need `boardgame-rl[core]`, which has no torch |
| `nn` | torch, safetensors | to train, evaluate or play against a model |
| `play` | PyMuPDF, fonttools, pillow | PNG frames and GIFs of games ([Rendering](../guide/12_rendering_and_ui.md)) |
| `dash` | plotly | the training dashboard, `bgrl-dash` ([Dashboard](../guide/11_dashboard.md)) |
| `dev` | pytest, pytest-xdist | to run tests |

`constraints.txt` pins the environment bgrl is tested on, including a CUDA
12.8+ build of torch. On another CUDA version, or on a machine without a
GPU, install torch for your platform first
([pytorch.org](https://pytorch.org/get-started/locally/)) and remove the
torch line from the constraints.

Your own game is a separate package, installed the same way from its own
folder: `pip install -e path/to/mygame`.

## Check the install

```bash
bgrl-test --game bgrl.games.goofspiel:GAME --games 20
```

This runs the conformance kit on a bundled game and should end with every
check passed. Then continue with the [Quickstart](quickstart.md).

## CPU or GPU

Training uses the GPU by default. To run on the CPU, hide the GPU and set
the devices (the [Quickstart](quickstart.md) run file does the second part):

```bash
export CUDA_VISIBLE_DEVICES=-1                 # bash
$env:CUDA_VISIBLE_DEVICES = "-1"               # PowerShell
```

> [!WARNING]
> Use `-1`, not an empty value. On Windows, setting a variable to an empty
> string deletes it, and the GPU stays visible.

Running bgrl next to other GPU work: see [Performance](../topics/performance.md).

## After updating bgrl

If you update an editable install to a new version, run
`pip install -e . --no-deps` in the repository root. Your code is already
current, but pip still records the old version number and may refuse a
game package that asks for the new one.

## Commands

Installing adds these commands. Every one takes `--help`; all flags are in
the [command reference](../reference/cli.md).

`bgrl-run` (train) · `bgrl-config` (settings) · `bgrl-eval` (evaluate) ·
`bgrl-test` (check a game) · `bgrl-play` and `bgrl-serve` (play) ·
`bgrl-replay` (render games) · `bgrl-dash` (dashboard) ·
`bgrl-agent-check` (external agents) · `bgrl-fixture` (game fixtures) ·
`bgrl-bench` (benchmarks)

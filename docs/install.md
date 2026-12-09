# Installation

[Docs index](README.md)

bgrl needs Python 3.12 or newer. Its distribution name is `boardgame-rl`
(use it in a game package's dependencies); the import name and the
commands are `bgrl`. From the repository root:

```bash
pip install -e .[nn,dev] -c constraints.txt         # framework + torch + pytest
pip install -e .[nn,dev,play] -c constraints.txt    # + rendering (PNG / GIF)
pip install -e .[nn,dev,dash] -c constraints.txt    # + the training dashboard (bgrl-dash)
```

## Extras

| Extra | Adds | Needed for |
| --- | --- | --- |
| `core` | nothing beyond the base install (numpy, packaging) | game modules and actors (torch-free) |
| `nn` | `torch>=2.12`, `safetensors` | training, inference, NN agents |
| `play` | `PyMuPDF`, `fonttools`, `pillow` | PNG rasterising, outline text, frame / GIF writer |
| `dash` | `plotly==7.x` (plotly.js 4) | `bgrl-dash`: the page loads plotly.js from this package |
| `dev` | `pytest`, `pytest-xdist` | tests (xdist: in parallel) |

`constraints.txt` pins the environment bgrl is tested on: numpy 2.0.2 and
a CUDA 12.8+ build of torch 2.12. On another CUDA version, or a machine
without a GPU, install torch for your platform first
([pytorch.org](https://pytorch.org/get-started/locally/)) and drop the
torch line from the constraints. A game package is installed the same way
from its own folder, for example `pip install -e path/to/mygame`. A game
package only needs `boardgame-rl[core]`.

**After a version bump of an editable install**, run
`pip install -e . --no-deps` in the repository root. The code is already
up to date, but pip still records the old version, so it can refuse a game
package that asks for the new one. bgrl's own check of a game's
[`requires_bgrl`](adding_a_game.md#supported-bgrl-versions) reads
`bgrl.__version__` and is not affected.

## Console scripts

| Command | Purpose | Guide |
| --- | --- | --- |
| `bgrl-run` | run driver: self-play -> train -> mini-eval cycles | [Running training](running.md) |
| `bgrl-config` | `explain` config knobs; `diff` a run's config history | [Running training](running.md#configuration) |
| `bgrl-eval` | `match`, `ladder`, `abr`, `ratings` | [Evaluation](evaluation.md) |
| `bgrl-test` | conformance kit on one game | [Testing](testing.md) |
| `bgrl-bench` | algorithm bench, regression gate, perf and throughput | [Testing](testing.md) |
| `bgrl-play` | play in the terminal (locally or against a `bgrl-serve` URL) | [Interactive play](interactive.md) |
| `bgrl-serve` | HTTP server and browser client for one game | [Interactive play](interactive.md) |
| `bgrl-replay` | GameLog / shard record / crash dump -> PNG frames or GIF | [Interactive play](interactive.md#replays) |
| `bgrl-agent-check` | protocol v1 conformance of an external agent program | [Interactive play](interactive.md#external-agents) |
| `bgrl-fixture` | record / verify canonical GameLog fixtures | [Testing](testing.md) |
| `bgrl-dash` | training dashboard: `serve`, `status`, `export`, `compute`, `gc`, `states`, `panels`, `replays` | [Training dashboard](dashboard_reference.md#command-reference) |

## GPU notes

The defaults `train.device` and `selfplay.server.device` are `cuda`. To run
on CPU, hide the GPU with `CUDA_VISIBLE_DEVICES=-1` and set both devices to
`cpu`. Use `-1`, not an empty string: on Windows, setting a variable to the
empty string deletes it, and the GPU stays visible.

The inference server and learner cap their CUDA memory per process
(`selfplay.server.memory_fraction`, `train.memory_fraction`), so an overrun
raises an OOM instead of spilling into shared system memory. The server
empties the CUDA cache on every pass. The run driver samples dedicated and
shared GPU memory between stages (`gpumon.*`).

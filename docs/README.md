# bgrl documentation

| Page | Read it when you want to |
| --- | --- |
| [Installation](install.md) | install bgrl, choose extras, see the console scripts |
| [Getting started](getting_started.md) | run the tests, a CPU smoke run, a first evaluation and a first game |
| [Concepts and architecture](concepts.md) | understand the self-play -> train -> evaluate cycle, the learner, and the package layout |
| [Running training](running.md) | launch runs from run files, pause / resume / fork, configure with `--set`, read the run directory |
| [Evaluation and analysis](evaluation.md) | run tournaments, read ratings, use the analysis tools |
| [Training dashboard](dashboard.md) | watch runs in the browser, pick a checkpoint, compare runs (every page and command: [reference](dashboard_reference.md)) |
| [Interactive play](interactive.md) | play in the terminal or browser, connect external agents, render replays |
| [Adding a game](adding_a_game.md) | write a `GameModule` for your own game |
| [New game workflow](new_game_agent_flow/README.md) | take a real game from its rulebook to a trained agent with coding agents |
| [Designing an encoder](designing_an_encoder.md) | choose tensor roles and policy heads so the reference trunk fits your game |
| [Testing](testing.md) | run the test suite, the conformance kit and the algorithm bench |

Per-package reference:
[core](../bgrl/core/README.md) ·
[nn + learn](../bgrl/nn/README.md) ·
[runtime](../bgrl/runtime/README.md) ·
[eval + analysis](../bgrl/eval/README.md) ·
[play + render](../bgrl/play/README.md) ·
[testing](../bgrl/testing/README.md) ·
[dash](../bgrl/dash/README.md) ·
[tools](../tools/README.md) ·
[tests](../tests/README.md)

Module docstrings are the detailed reference. Every console script takes
`--help`, and `bgrl-config explain` documents every config knob.

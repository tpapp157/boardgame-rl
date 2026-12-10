# bgrl documentation

bgrl trains neural networks to play board games by self-play. You write the
rules and describe what a player sees; bgrl builds the network, trains it,
measures it and lets you play against it. This page is the map.

## Start here

1. [Installation](start/install.md): install bgrl and check that it works.
2. [Quickstart](start/quickstart.md): play, train and evaluate a small game
   in about ten minutes.
3. [Concepts](start/concepts.md): the moving parts and the vocabulary.

## From rules to a trained agent

Read the chapters in order the first time. Each starts with what most games
need and ends with pointers for special cases.

**A. Build your game**

1. [Game engine](guide/01_game_engine.md): how do I write my rules so bgrl can play them?
2. [Encoder](guide/02_encoder.md): how does the network see a position and name a move?
3. [Model](guide/03_model.md): what network do I get, and do I need to write one?
4. [Check and play](guide/04_check_and_play.md): is my game correct before I train?

**B. Train**

5. [First training run](guide/05_first_run.md): how do I start, size and stop a run?
6. [Reading a run](guide/06_reading_a_run.md): is it working? What do the report and alarms say?
7. [Managing runs](guide/07_managing_runs.md): how do I resume, change settings, fork or roll back?
8. [Self-play setup](guide/08_selfplay.md): which variants and opponents does it train against?
9. [The learner](guide/09_learner.md): what does training optimize, and what do I tune?

**C. Assess**

10. [Evaluation](guide/10_evaluation.md): how strong is it, and which checkpoint is best?
11. [Dashboard](guide/11_dashboard.md): how do I watch and compare runs?

**D. See and play**

12. [Rendering and UI](guide/12_rendering_and_ui.md): how do I draw my game and make moves clickable?
13. [Play and inspect](guide/13_play_and_inspect.md): how do I play my agent, replay games and look inside its decisions?

The shortest path to a trained model of your own game: Quickstart,
Concepts, then chapters 1 to 5.

## What to read, by depth

Each chapter covers the essentials and the common options. Special cases
have their own topic pages; every detail is in the reference.

| Chapter | Essentials | Common options | When your game needs it | Reference |
| --- | --- | --- | --- | --- |
| [1 Game engine](guide/01_game_engine.md) | state, moves, results | reward streams, variants, bots | [hidden information](topics/hidden_information.md), [randomness](topics/randomness_and_replay.md), [players and roles](topics/players_seats_roles.md), [tricky rules](topics/rules_modeling.md) | [game module](reference/game_module.md) |
| [2 Encoder](guide/02_encoder.md) | tensors, heads, relative seats | tensor roles, head kinds | [boards and maps](topics/boards_and_maps.md), [symmetries](topics/symmetries.md), [multi-part moves](topics/multi_part_moves.md) | [encoder schema](reference/encoder_schema.md) |
| [3 Model](guide/03_model.md) | the reference network, its size | value heads, kernels | [custom models](topics/custom_models.md), [aux heads](topics/aux_heads.md) | [config](reference/config.md) |
| [4 Check and play](guide/04_check_and_play.md) | `bgrl-test`, `bgrl-play` | reading the notes | rare phases, dead ends | [conformance checks](reference/conformance_checks.md) |
| [5 First run](guide/05_first_run.md) | `bgrl-run`, run files | sizing, GPU memory | [performance](topics/performance.md) | [command line](reference/cli.md), [run directory](reference/run_directory.md) |
| [6 Reading a run](guide/06_reading_a_run.md) | cycle report, alarms | round summary, crashes | [learner diagnostics](topics/learner_diagnostics.md) | [metrics and events](reference/metrics_and_events.md) |
| [7 Managing runs](guide/07_managing_runs.md) | resume, change settings | fork, roll back, schedules | [curricula](topics/curricula.md) | [config](reference/config.md) |
| [8 Self-play](guide/08_selfplay.md) | self-play on one variant | variant mixes, opponent pools | [curricula](topics/curricula.md) | [config](reference/config.md) |
| [9 Learner](guide/09_learner.md) | what it optimizes, three settings | targets, stability | [long games](topics/long_games.md), [rare decisions](topics/row_sampling.md) | [learning algorithm](reference/learning_algorithm.md) |
| [10 Evaluation](guide/10_evaluation.md) | `bgrl-eval match` | more players, co-op, roles | [tournaments and ratings](topics/tournaments_and_ratings.md), [analysis tools](topics/analysis_tools.md) | [evaluation statistics](reference/eval_statistics.md) |
| [11 Dashboard](guide/11_dashboard.md) | `bgrl-dash serve` | health, picking, comparing | [game declarations](topics/dashboard_declarations.md) | [dashboard](reference/dashboard.md) |
| [12 Rendering and UI](guide/12_rendering_and_ui.md) | the text view, move names | board drawing, clickable moves | hover queries, macros | [game module](reference/game_module.md) |
| [13 Play and inspect](guide/13_play_and_inspect.md) | play in a terminal or browser | replays, the analyzer | [external agents](topics/external_agents.md) | [interactive API](reference/interactive_api.md) |

## Does your game have...?

| Your game has, or you want | Read |
| --- | --- |
| hidden cards or hidden units | [Hidden information](topics/hidden_information.md) |
| dice, shuffles or random events | [Randomness and replay](topics/randomness_and_replay.md) |
| more than two players, or a varying number | [Encoder](guide/02_encoder.md), [Players, seats and roles](topics/players_seats_roles.md), [Self-play setup](guide/08_selfplay.md) |
| asymmetric sides or factions | [Players, seats and roles](topics/players_seats_roles.md) |
| a cooperative or solo mode | [Players, seats and roles](topics/players_seats_roles.md) |
| tie-break rules | [Players, seats and roles](topics/players_seats_roles.md) |
| simultaneous moves | [Modeling tricky rules](topics/rules_modeling.md) |
| reactions or choices out of turn | [Modeling tricky rules](topics/rules_modeling.md) |
| a neutral or automated party | [Modeling tricky rules](topics/rules_modeling.md) |
| moves with several parts, or choosing several items | [Multi-part moves](topics/multi_part_moves.md) |
| a card played onto a target | [Encoder](guide/02_encoder.md) |
| a square grid board | [Encoder](guide/02_encoder.md), [Boards and maps](topics/boards_and_maps.md) |
| a hex board, an irregular board or several boards | [Boards and maps](topics/boards_and_maps.md) |
| a map of regions and connections | [Boards and maps](topics/boards_and_maps.md) |
| a varying number of pieces or cards | [Encoder](guide/02_encoder.md) |
| board or color symmetry | [Symmetries](topics/symmetries.md) |
| long games with a final reward only | [Long games](topics/long_games.md) |
| many small decisions per turn | [Long games](topics/long_games.md) |
| rare but decisive decisions | [Row sampling and rare decisions](topics/row_sampling.md) |
| rule variants, maps or scenarios | [Game engine](guide/01_game_engine.md), [Self-play setup](guide/08_selfplay.md), [Curricula](topics/curricula.md) |
| extra things for the network to predict | [Aux heads](topics/aux_heads.md) |
| your own network | [Custom models](topics/custom_models.md) |
| a slow engine or encoder | [Performance](topics/performance.md) |
| your own metrics in the dashboard | [Reading a run](guide/06_reading_a_run.md), [Dashboard declarations](topics/dashboard_declarations.md) |
| to play against a program or an LLM | [External agents](topics/external_agents.md) |
| a drawn, clickable board | [Rendering and UI](guide/12_rendering_and_ui.md) |

## Topics

Read a topic when your game or your run needs it.

- [Hidden information](topics/hidden_information.md): keep secrets out of encodings and views; planners.
- [Randomness and replay](topics/randomness_and_replay.md): seeded streams, exact replays, chance for planners.
- [Players, seats and roles](topics/players_seats_roles.md): many players, relative seats, roles, co-op and solo, tie-breaks.
- [Modeling tricky rules](topics/rules_modeling.md): simultaneous moves, out-of-turn decisions, neutral parties, caps.
- [Multi-part moves](topics/multi_part_moves.md): moves built from several choices; only offering options that can be completed.
- [Boards and maps](topics/boards_and_maps.md): grids, hex boards, irregular boards, graph maps.
- [Symmetries](topics/symmetries.md): declaring symmetries for data augmentation.
- [Long games](topics/long_games.md): reward shaping, credit over long turns, game clocks.
- [Row sampling and rare decisions](topics/row_sampling.md): rows per game, rare decisions.
- [Curricula](topics/curricula.md): changing variants and settings over a run.
- [Aux heads](topics/aux_heads.md): extra prediction targets.
- [Custom models](topics/custom_models.md): your own network.
- [Learner diagnostics](topics/learner_diagnostics.md): what happens inside the network during training.
- [Tournaments and ratings](topics/tournaments_and_ratings.md): ladders, pooled ratings, exploiters, cross-play.
- [Dashboard declarations](topics/dashboard_declarations.md): your game's names, metrics and panels in the dashboard.
- [External agents](topics/external_agents.md): programs and LLMs as players; the Python API.
- [Performance](topics/performance.md): speed, sizing and GPU memory.
- [Analysis tools](topics/analysis_tools.md): libraries for looking at runs and game records.

## Reference

- [Command line](reference/cli.md): every command and flag.
- [Configuration](reference/config.md): every setting.
- [Game module](reference/game_module.md): `GameModule`, the state protocol, every hook.
- [Encoder schema](reference/encoder_schema.md): tensors, roles, heads, seats, hex grids.
- [Learning algorithm](reference/learning_algorithm.md): the loss and its parts.
- [Conformance checks](reference/conformance_checks.md): every check of `bgrl-test`.
- [Run directory](reference/run_directory.md): the files of a run and their formats.
- [Metrics and events](reference/metrics_and_events.md): everything a run logs.
- [Evaluation statistics](reference/eval_statistics.md): ratings, scores and intervals.
- [Dashboard](reference/dashboard.md): every view and command of `bgrl-dash`.
- [Interactive API](reference/interactive_api.md): sessions, HTTP API, agent protocol.

## Something is wrong

[Troubleshooting](topics/troubleshooting.md) lists symptoms, their likely
causes and the fix.

## Pages being rewritten

The documentation is being reorganized into the chapters above. Until a
chapter is written, its content is in these pages:
[Adding a game](adding_a_game.md) ·
[Designing an encoder](designing_an_encoder.md) ·
[Running training](running.md) ·
[Evaluation and analysis](evaluation.md) ·
[Training dashboard](dashboard.md) ([reference](dashboard_reference.md)) ·
[Interactive play](interactive.md) ·
[Testing](testing.md)

## Other

- [New game workflow with coding agents](new_game_agent_flow/README.md):
  take a game from its rulebook to a trained agent with coding agents.
- [Contributing](contributing/README.md): working on bgrl itself.
- [mygame](examples/mygame/README.md): the tutorial game the chapters use as
  their running example, complete with tests and a run file.
- [Examples](examples/): the quickstart run file and an LLM agent sketch.

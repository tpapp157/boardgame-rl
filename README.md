# boardgame-rl (bgrl)

![python](https://img.shields.io/badge/python-3.12%2B-blue)
![pytorch](https://img.shields.io/badge/pytorch-2.12%2B-orange)
![status](https://img.shields.io/badge/status-pre--1.0-lightgrey)

A general framework to train neural networks to play board games via
reinforcement learning. Designed to go from raw rules to a training model as
quickly as possible.

The package installs as `boardgame-rl`; the Python import and the commands
are `bgrl` (`import bgrl`, `bgrl-run`, ...).

- **Games:** minimal code to get started, just a game engine and a state
  encoder.
  - Multiple players, hidden information, chance, multi-step turns,
    simultaneous turns and variable-sized component sets.
- **Models:** a configurable architecture built from modular pieces to
  accommodate nearly any game.
  - Ordered and unordered sets, square grids, hex grids and graphs.
  - Or code your own completely custom architecture.
- **Self-play:** parallelized, with configurable mixtures of opponents, player
  counts, rule and board variants, and augmentations.
- **Training:** a NeuRD baseline for robust, regularized learning, with several
  variants and configurable parameters.
  - Multiple reward streams and auxiliary heads.
  - Modular runs: pause, resume, fork, rewind, change settings mid-run and
    schedule parameter curricula.
- **Evaluation:** built-in mixed tournaments, value calibration and policy
  cycling checks.
- **Dashboard:** monitor health and performance during a run and compare runs.
- **Interactive play:** any combination of humans, scripted bots, models and
  LLMs.
  - Terminal client, local web client and API.
  - Hidden information is enforced for every player.
- **Replays:** render games to assess a model step by step and inspect its
  policy and value.
- **Quality tools:** a conformance kit and other checks that your game engine
  works as expected.
- **Fully extensible:** every module offers hooks for your own code and metrics.

## Quick start

```bash
pip install -e .[nn,dev] -c constraints.txt

# play a bundled game (Goofspiel, Kuhn poker or Leduc hold'em) against a bot
bgrl-play --game bgrl.games.goofspiel:GAME --vs bot:random

# train a tiny model on the CPU (about a minute)
export CUDA_VISIBLE_DEVICES=-1
bgrl-run --run-file docs/examples/quickstart_cpu.json --cycles 2 --runs-root ./scratch_runs

# rate it against a bot
bgrl-eval match quickstart/latest bot:random --runs-root ./scratch_runs \
  --spec '{"num_players": 2, "n_cards": 4}'
```

The [Quickstart](docs/start/quickstart.md) explains each step.

## Documentation

- [Quickstart](docs/start/quickstart.md): play, train and evaluate a small game in ten minutes.
- [The documentation map](docs/README.md): the path from rules to a trained agent, by depth.
- [New game workflow with coding agents](docs/workflows/agent_workflow/README.md).

## Status

bgrl is pre-1.0 and under active development, so its interfaces may still
change. The project follows semantic versioning.

## References

**Learning**

- Hennes, D., et al. (2020). [Neural Replicator Dynamics: Multiagent Learning via Hedging Policy Gradients](https://arxiv.org/abs/1906.00190). AAMAS 2020.
- Sokota, S., et al. (2023). [A Unified Approach to Reinforcement Learning, Quantal Response Equilibria, and Two-Player Zero-Sum Games](https://arxiv.org/abs/2206.05825). ICLR 2023.
- Perolat, J., et al. (2022). [Mastering the game of Stratego with model-free multiagent reinforcement learning](https://doi.org/10.1126/science.add4679). Science.

**Value targets**

- Espeholt, L., et al. (2018). [IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures](https://arxiv.org/abs/1802.01561). ICML 2018.
- Schulman, J., et al. (2016). [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438). ICLR 2016.
- Imani, E., and White, M. (2018). [Improving Regression Performance with Distributional Losses](https://arxiv.org/abs/1806.04613). ICML 2018.
- Farebrother, J., et al. (2024). [Stop Regressing: Training Value Functions via Classification for Scalable Deep RL](https://arxiv.org/abs/2403.03950). ICML 2024.

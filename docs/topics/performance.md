# Performance

[Map](../README.md) · Guide: [8. Self-play setup](../guide/08_selfplay.md)

**Read this when** a cycle takes too long, and you want to know whether
the engine, the encoder, the network or the setup is the bottleneck.
**Skip it when** cycles are fast enough for your experiments.

## The problem

Most of a cycle is self-play, and self-play time splits into three parts:
the game engine (`legal_moves`, `apply`), the encoder (`encode`, move
cells), and the network. The fix depends on which one dominates, so
measure before tuning.

## How it works

Self-play runs many games at once in actor processes. Each actor sends the
states that need a decision to one inference server, which evaluates them
in batches. More games in flight make larger batches, which use a GPU
better; but each actor process also needs CPU time for the engine and the
encoder.

## How to use it

**1. Profile one game on the CPU.** `bgrl-bench perf` plays games with a
fresh model in one process and times every part:

```
bgrl-bench perf --game mygame.game:GAME --decisions 2000
perf mygame: 2010 decisions in 108 games, wall 5338.4 ms (377 dec/s), accounted 99.5%
counter                    calls   total ms   mean us    p99 us  % wall
perf:observe                2010     254.95     126.8     262.1     4.8
  encode                    2010      55.48      27.6      65.5     1.0
  cells                     2010     155.10      77.2     131.1     2.9
perf:infer                  2010    4813.73    2394.9    4194.3    90.2
  forward:perf              2010    4597.65    2287.4    4194.3    86.1
perf:apply                  2010      34.55      17.2      32.8     0.6
```

Here the network (`forward`, one state at a time on the CPU) takes 86% of
the time: the game is cheap, and batching on a GPU is what speeds it up.
If `encode`, `cells` or `apply` dominate instead, optimize your game code
first; more actors will only spread the same cost.

**2. Read the round summary.** Each round's summary
(`experience/shard_<round>.summary.json`) has, per phase, the mean
encode, cell-mapping and `apply` time in ms (`per_phase`). It shows which
phase of your game is slow in real self-play.

**3. Sweep the setup.** `bgrl-bench throughput sweep` runs one real
self-play round per variant of an existing run's settings, each in a fresh
process on a scratch copy (the run itself is never written):

```bash
bgrl-bench throughput sweep --run mg_v1 --seconds 120 \
    --vary selfplay.actors=4,6,8 --vary selfplay.k=64,128
```

It reports decisions per second, games per minute, how full the server's
batches are, and the GPU memory used, sorted by decisions per second.
Do not run a GPU sweep while a training run uses the GPU.

## Options

| Setting | What it does | Default |
| --- | --- | --- |
| `selfplay.actors` | actor processes | physical cores minus 2 |
| `selfplay.k` / `selfplay.target_inflight` | games per actor / in total | 512 games in total |
| `selfplay.server.max_batch` | largest batch the server evaluates | 512 |
| `selfplay.server.flush_ms` | longest wait for a batch to fill | 3 ms |
| `selfplay.server.device` | `cuda` or `cpu` | `cuda` |
| `model.dim`, `model.blocks` | network size: the main cost of a forward pass | 128, 3 |

## Check it

- `server_fill` in a sweep near 1: batches are full; more games in flight
  will not help.
- `actor_wait_share` high: actors mostly wait for the server, so the
  network is the bottleneck. Fewer, fuller batches or a smaller model help.
- `shMB` in the cycle report growing: GPU memory is spilling into system
  RAM, which slows everything down. Keep the memory fractions set, so an
  overrun fails instead of spilling, and use a smaller model or batch.

## Pitfalls

- More actors than physical cores slow everything down.
- Timing on a machine that is also training measures both jobs.

## Reference

- [Command line reference](../reference/cli.md#bgrl-bench): `bgrl-bench
  perf` and `bgrl-bench throughput`.
- [Config reference](../reference/config.md#self-play).

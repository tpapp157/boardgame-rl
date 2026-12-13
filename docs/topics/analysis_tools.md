# Analysis tools

[Map](../README.md) · Used in: [10. Evaluation](../guide/10_evaluation.md), [11. Dashboard](../guide/11_dashboard.md)

**Read this when** you want to answer a question about a run that the
cycle report and the dashboard do not answer, in a script or a notebook.
**Skip it when** the dashboard already shows what you need: it is built
on these tools.

## The problem

Questions like "did the model stop using some move?", "is the value head
calibrated late in the game?" or "how far apart are these two
checkpoints?" need the run's shards and checkpoints, read the same way the
learner reads them. Loading shards by hand gets the details wrong (config
segments, roles, truncated games), and running models beside a training
job can take its GPU memory.

## How it works

`bgrl.analysis` is a library over run directories:

| Module | Gives |
| --- | --- |
| `discover` | runs, checkpoints and shards with their provenance; `read_events` reads `metrics.jsonl` |
| `rows` | the one shard loader: a table of logged decisions, by role, respecting config segments |
| `action_mix` | how often each move kind was chosen, per round, and how much the mix drifts |
| `value_health` | how well the value head predicts results, by how far the game has progressed |
| `probe` | the policies of several checkpoints on one fixed set of positions, and the distances between them (KL, total variation, Jensen-Shannon) by phase or head |
| `crossplay`, `replay` | the command-line tools below |

Every entry point that runs a model calls a **CPU guard** first: it hides
the GPU (`CUDA_VISIBLE_DEVICES=-1`), checks that CUDA is then unavailable,
and caps the thread pools at 4, so analysis never slows a training job
down or takes its GPU memory. Pass `--gpu` to a command, or a GPU guard to
a function, to opt in; it then caps the process's GPU memory.

## How to use it

From the command line:

```bash
python -m bgrl.analysis.crossplay mg_v1 --k 4 --games 4    # the last 4 checkpoints against each other
python -m bgrl.analysis.replay RUN_DIR/experience/shard_000003.bgrl.gz 7 --out frames/ --gif
```

From Python, each module has a function that takes a run id and returns a
result dict, and a `report_*` function that prints it:

```python
from bgrl.analysis.action_mix import action_mix_drift, report_action_mix
from bgrl.analysis.value_health import report_value, value_health

print(report_action_mix(action_mix_drift("mg_v1")))
print(report_value(value_health("mg_v1")))       # the newest checkpoint on the newest shard
```

Runs are found under the runs root (`$BGRL_RUNS`, or pass `runs_root_=`).

**Comparing checkpoints on fixed positions.** Build a probe set once, then
compute each checkpoint's policy on it and compare any two without
loading a model again:

```python
from bgrl.analysis import infer, probe as P
from bgrl.core.game import load_game

gm = load_game("mygame.game:GAME")
ps = P.build_probe("mg_v1", stratify="phase")      # even over phases: rare ones are kept
local = infer.make_local(gm)                       # CPU, threads capped


def forward(ckpt, items):
    return infer.forward(local, ckpt, items)


a = P.probe_policies(ps, "mg_v1/100", forward=forward)
b = P.probe_policies(ps, "mg_v1/400", forward=forward)
print(P.policy_distance(a, b, ps, metric="js", by="head"))
```

`probe_kl("mg_v1")` does this over a sample of the archive and reports
entropy and KL by phase and head. The dashboard's probe job stores the
same records.

## Options

| Option | Default | Use it when | Effect |
| --- | --- | --- | --- |
| `source` (`action_mix_drift`) | `"events"` | the round summaries lack the action mix | `"rows"` counts from the shards instead |
| `ckpt` (`value_health`) | the values logged in self-play | you want another checkpoint's values | scores the rows with that checkpoint |
| `heuristic` (`value_health`) | off | the game has `heuristic_value` | adds the heuristic as a baseline |
| `stratify` (`build_probe`) | none | some phases are rare | draws the probe evenly over phases |
| `metric`, `by` (`policy_distance`) | `"kl"`, none | you want a symmetric or bounded distance, or a split | `"tv"`, `"js"`; `"phase"`, `"head"` |
| `cross_segment` | off | you want shards of earlier config segments | reads across segments whose settings differ |
| `--gpu` | off | the CPU is too slow and no run uses the GPU | runs models on the GPU, with a memory cap |

## Check it

- Each result carries a header naming the shards, rows and role it read.
- `discover_runs()` lists the runs it can see; an empty list means the
  runs root is wrong.

## Pitfalls

- A run's shards older than `retention.keep_shards` are deleted. Analyses
  over the whole run use the round summaries in `metrics.jsonl` where they
  can (`action_mix_drift` does by default).
- Shards from before a `data` setting changed belong to another config
  segment; the loader refuses to mix them unless you pass
  `cross_segment=True`.

## Reference

- Docstrings of `bgrl/analysis/*.py`.
- [Run directory reference](../reference/run_directory.md): shards and
  their format.
- [Learner diagnostics](learner_diagnostics.md): the measurements training
  takes itself.

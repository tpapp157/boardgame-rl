# bgrl.nn (and bgrl.learn)

The learner, models, inference and checkpoints (`bgrl.nn`, torch), and the
learning math they consume (`bgrl.learn`, numpy only, testable without
torch). This page maps the code for [contributors](../../docs/contributing/README.md);
to use it, read [9. Learner](../../docs/guide/09_learner.md).

The framework holds no custom layers. Model builders use standard
`torch.nn` modules only. A game that needs its own layers ports them to
`nn.Module`s inside its own package and points `model.builder` at its
builder, normally through the game's `defaults["model.builder"]`.
Training and the conformance model checks then build the same model.

## bgrl.learn (numpy)

| Module | Contents |
| --- | --- |
| `vtrace.py` | V-trace, GAE and Monte-Carlo targets over one seat's decision subsequence |
| `targets.py` | per-stream value targets and advantages for one game record, potential shaping, privileged-baseline gate, epoch-level advantage modes |
| `sampling.py` | draw plan, value rows, shortfall ladder, `TrajectoryPool` |
| `rows.py` | rows -> padded numpy batch |
| `aux_targets.py` | aux target builders; `targets_for` resolves aux head names to targets (game hooks incl. record-form `AuxHook`, generic, `returns:<s>`) |

Targets are computed once per epoch from the logged values and the
snapshot policy. Rows sampled at a temperature other than 1 are
ratio-corrected by default (`learner.tempered`).

## bgrl.nn (torch)

| Module | Contents |
| --- | --- |
| `loss.py` | `compute_loss`: the pure loss. Operators `neurd` / `ppo_mmd` / `pg`, reference-KL terms, value losses per stream (`sigmoid_scalar`, `real_scalar`, `hlgauss`, `seat_vector`), aux, entropy floor, proximal term |
| `refs.py` | reference policies for the KL terms: `ema` (the magnet), `rnad_discrete`, `mix`, `frozen`, `teacher`. Weights are copied by parameter name. |
| `learner.py` | the `Learner`: one optimizer step at a time (Adam / AdamW), trust-region checks |
| `epoch.py` | `run_epoch`: the one epoch algorithm, shared by the train stage and the bench; off-policy games are re-scored by the snapshot in batches spanning games (`snapshot_forward_many`, `learner.forward_batch` rows) |
| `metrics.py` | trust-region and epoch metrics |
| `learner_config.py`, `model_config.py`, `server_config.py` | the torch-free config sections `learner.*`, `model.*`, `selfplay.server.*` |
| `trunk.py` | the reference trunk (`build_reference_model`): entity attention, grids (per-grid kernels, hex geometry via `HexConv2d`, `cellmask:` per-cell masks), relations, index_into, pooling, pair-feature tensors; see [Model](../../docs/guide/03_model.md) and the [encoder schema reference](../../docs/reference/encoder_schema.md) |
| `builders.py`, `heads.py`, `model.py`, `wrap.py` | MLP builders, policy heads (fixed / pointer / grid / seat / pair) and value/aux heads, `BGRLModel` contract checks, the `PolicyValue` wrapper |
| `forward.py` | the one collate -> forward -> slice path shared by the server and `LocalInference` |
| `server.py` | the inference server process: one duplex pipe per actor, batching with a flush deadline, resident-model cache, `empty_cache` every pass |
| `local.py` | `LocalInference`: in-process substitute for the server (interactive sessions, bench, analysis) |
| `checkpoint.py` | `archive/<step>/` with `model.safetensors`, `refs/`, `learner_state.pt`, `meta.json`, `manifest.json`; `latest.json` pointer |
| `gpu.py` | GPU process hygiene (memory-fraction cap, TF32 off, cache clearing) and shared-memory sampling |
| `testing.py` | model-level conformance hooks used by the conformance kit (padding, privileged isolation, distinct cells), built from the game's own `model.*` defaults |

## Config

Learner and model knobs live under `learner.*` and `model.*`. All `model.*`
knobs are structural: they cannot change on resume, so fork the run
instead. List them with:

```bash
bgrl-config explain learner
bgrl-config explain model
```

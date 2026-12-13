# Metrics and events: reference

[Map](../README.md) · Guide: [6. Reading a run](../guide/06_reading_a_run.md)

`logs/metrics.jsonl` holds one JSON object per line. Every line has `kind`,
`stage`, `step`, `ts` (a timestamp) and `pid`. The cycle report and the
dashboard are built from this file.

## Kinds

| `kind` | Written by | Contents |
| --- | --- | --- |
| `round` | self-play, once per round | the round summary ([run directory](run_directory.md#round-summary)) |
| `epoch` | training, once per epoch | loss parts (`parts_median`), the probe KL, ratio quantiles, the row plan (`plan`), alarms, and `metrics` (below) |
| `step` | training | per-step values |
| `event` | any stage; `name` says which | below |

## The `metrics` field of an epoch

| Key | Contents |
| --- | --- |
| `entropy` | policy entropy per phase |
| `ref_kl`, `refs` | KL to each reference policy, and the references' state |
| `probe_kl_end` | the epoch-end probe KL (the `kl` column) |
| `trained_rows` | rows trained, by role |
| `zero_weight_streams` | streams that do not move the policy |
| `neurd` | operator statistics |
| `tokens`, `trunk`, `policy_width` | [learner diagnostics](../topics/learner_diagnostics.md) |
| `balance` | with `learner.balance` on: one entry per kind of decision |

## Events

| `name` | When |
| --- | --- |
| `fresh`, `resume`, `fork`, `rollback` | a run starts, resumes, is forked or rolled back |
| `config_change` | settings changed; the diff |
| `segment_start` | a `data` change started a new config segment |
| `code_change`, `code_drift` | the game or bgrl code changed between invocations, or during one |
| `paused` | the driver found `PAUSE` |
| `stage_fail` | a stage exited with an error: stage, exit code, reason |
| `eval` | the mini-eval's ratings and scores (`ratings`, `ratings_by_n`, `vs`, `vs_prev`) |
| `alarm` | an alarm held this cycle: alarm, value, threshold |
| `cycle_time` | time spent in the mini-eval and dash stages |
| `gpu` | dedicated and shared GPU memory samples (Windows) |
| `budget` | a round stopped on a time or game budget |
| `bot_budget` | a bot was slower than its time budget |

## The `eval` event

The mini-eval writes one `eval` event per cycle:

| Field | Contents |
| --- | --- |
| `ratings` | `{id: {elo, lo, hi, games, bound}}`, pooled over table sizes |
| `ratings_by_n` | `{"3": {id: ...}, "4": ...}`: one fit per table size; equal to `ratings` with one size |
| `vs`, `vs_prev` | the newest checkpoint's score this cycle against each opponent, and against the previous checkpoint |

A `vs` entry has `kind`, `score`, `score_lo`, `score_hi`, `n` (games),
`elo`, `lo`, `hi`, `bound` and `by_n` (the same keys per table size).
Read `kind` first:

- `head_to_head`: the two-seat share of games won, also given as Elo.
- `rank_score`: the rank score
  ([Evaluation statistics](eval_statistics.md#scores)); `elo`, `lo`, `hi`
  and `bound` are null, `n_groups` is the number of deals, and `note` says
  when they are too few.

With two-seat tables among the sizes, the entry is the two-seat value;
otherwise it is the rank score over all games. Co-op games log mean
results per entrant instead. `bgrl-eval abr` and the cross-seed matrix
write `eval` events with a `job` field (`abr`, `cross_seed`) into the
exploiter's or the study's own `metrics.jsonl`.

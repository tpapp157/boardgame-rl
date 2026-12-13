# Run directory: reference

[Map](../README.md) · Guide: [5. First training run](../guide/05_first_run.md)

## Layout

```
<runs_root>/<run_id>/
  config.json                  the current settings
  run_file.json                copy of the last --run-file (if any)
  config_history/NNNN.json     what each config change replaced
  state.json                   game, schema hash, cycle, next round, config segment, parent (forks)
  code.json                    game and bgrl code fingerprints of this invocation
  segments.json                config segments
  clocks.json                  step / epoch / cycle that schedules see this cycle
  latest.json, latest.prev.json   pointer to the newest checkpoint (and the previous one)
  archive/<step:08d>/          checkpoint: model.safetensors, refs/<name>.safetensors,
                               learner_state.pt, meta.json, manifest.json
  experience/
    shard_<round:06d>.bgrl.gz          self-play records (.partial while being written)
    shard_<round:06d>.summary.json     round summary
  logs/
    metrics.jsonl              all metrics and events
    <stage>_<cycle:04d>.log    stage output (selfplay, train, mini_eval, dash)
  crash_logs/<round>_<game>_<kind>.json   crash dumps, each with a replayable game log
  pool_manifest.jsonl          checkpoint-pool members drawn per round
  eval/<study>/                results.jsonl (ledger) and plan.json; mini-evals are mini_c<cycle>
  PAUSE                        created by you: stop before the next cycle
  _archived_<stamp>/           earlier contents moved aside by --fresh
  _rollback/to_<step>_<stamp>/ what --rollback-to moved aside
```

The runs root is `--runs-root`, else `$BGRL_RUNS`, else `runs/` beside the
bgrl checkout.

## Beside the runs

| Folder | Contents |
| --- | --- |
| `<runs_root>/_dash/<package>/` | the dashboard's store: derived tables, computed checkpoint results and fits, your dashboard settings. `derived/` can be deleted at any time; `bgrl-dash gc` prunes `computed/` |
| `<runs_root>/_eval/` | evaluation studies that belong to no single run |
| `<runs_root>/_bench/` | `bgrl-bench throughput` scratch runs and results |

`bgrl-run` never reads them, and the dashboard never writes into a run
directory.

## Checkpoints

A checkpoint id is `<run>/<step>` or `<run>/latest`. Each checkpoint
records the bgrl version, the model builder and its settings, the game's
schema hash, and a `weights_hash`; a fork's checkpoints also record their
parent. An id stays valid after a run directory is moved or renamed.

## Round summary

`shard_<round>.summary.json` (and the `round` event in `metrics.jsonl`)
holds the round's games, rows, results per family and seating entry, the
action mix and the policy's entropy per phase, and:

| Key | Contents |
| --- | --- |
| `per_phase` | per phase: share of decisions, mean legal moves, and mean `encode_ms`, `cells_ms`, `apply_ms` per call |
| `per_role` | games with `role_of`: the learner's mean primary result per role, with an interval |
| `trunc_by_reason` | truncated games by cause |
| `stop_reason` | why the round ended (quota, wall clock, budget) |

`retention.keep_shards` limits the shards kept; summaries are kept
forever.

## Ledgers

A study is a directory `eval/<study>/` (or `<runs_root>/_eval/<study>/`)
holding:

| File | Contents |
| --- | --- |
| `plan.json` | the design: entrants, anchors, cells (composition, spec, family, seat rotations, games per cell), and a `kind` for typed studies |
| `results.jsonl` | the ledger: one JSON object per finished game, appended, never rewritten |

A ledger row:

| Key | Contents |
| --- | --- |
| `study`, `cell`, `rotation`, `game_in_cell`, `game_idx` | where the game sits in the plan; the rotations of one deal share `game_in_cell` and the seed |
| `game`, `encoder_version`, `framework_version` | what played it |
| `spec`, `spec_family`, `num_players` | the variant |
| `slots` | per seat: `entrant`, `seat`, `weights_hash` (null for bots), and `role` with `role_of` |
| `returns`, `raw_outcome`, `rank_key` | the results per seat |
| `finished`, `truncation_reason`, `turns`, `decisions` | how it ended |
| `seed`, `seed_key`, `moves_hash` | the game's identity, with `game` and `slots`: two rows with equal identity are the same game |
| `duplicate_of` | set when the row repeats a game already in the ledger; fits skip it |
| `composition`, `opening_plies`, `created`, `v` | the cell's composition, random opening plies, time, format version |

A rerun of a study plays only the games its ledger lacks. Fits match
checkpoints by `weights_hash`, so a renamed run still matches its rows.

## Writes

Every write is atomic: a temporary file, then a rename, retried on
Windows sharing violations. Readers never see partial JSON.

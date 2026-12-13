# bgrl.eval (and bgrl.analysis)

Tournaments, the evaluation ledger and ratings (`bgrl.eval`), and
diagnostics over runs and shards (`bgrl.analysis`). This page maps the code for [contributors](../../docs/contributing/README.md);
to use it, read [10. Evaluation](../../docs/guide/10_evaluation.md).

## Entry points

| Command | What it does |
| --- | --- |
| `bgrl-eval match A B [C ...]` | one table composition, every seat rotation, `--games` per cell |
| `bgrl-eval ladder RUN` | ladder + chords + anchors over a run's archive |
| `bgrl-eval abr TARGET --cycles N` | approximate best response: train an exploiter run against a frozen checkpoint, then a ledgered exploiter-vs-target study |
| `bgrl-eval ratings STUDY [--run RUN]` | refit and print ratings from a ledger |
| `bgrl-eval ratings --pool FILE\|GLOB [--exclude GLOB] [--audit]` | refit from several study ledgers, each game once, with a provenance header |
| `python -m bgrl.eval.mini --run-dir D --cycle C` | the per-cycle mini-eval stage (`bgrl-run` starts it) |
| `python -m bgrl.analysis.crossplay RUN [--k 4] [--games 4]` | cross-play matrix of the last k checkpoints, with an intransitivity flag |
| `python -m bgrl.analysis.replay SHARD GAME_IDX [--out DIR] [--gif]` | render a self-play record (forwards to `bgrl-replay --shard`) |

Ledgers: `<runs_root>/<run>/eval/<study>/results.jsonl` (plus `plan.json`).
A rerun of a study resumes from its ledger. Ledger identity is the
canonical id plus the weights hash, so a renamed run still matches its
rows.

## bgrl.eval modules

| Module | Contents |
| --- | --- |
| `tournament.py` | tournament engine: tables, rotations, the eval server and actors |
| `design.py` | designs: ladder + chords + anchors, N-player tables, multiset compositions, balanced rotations |
| `ledger.py` | the append-only `results.jsonl` ledger; pooling across studies: `game_identity(row)`, `PoolSpec` (roots, include / exclude / include_typed globs, exclude_derived; `PoolSpec.load(file)`), `read_pool(spec) -> (rows, provenance)`, `study_kind(dir)`, `format_provenance` |
| `ratings.py` | Plackett-Luce / Bradley-Terry fits (optional Gamma prior for separated entrants, `bound` flags), Elo with bootstrap CIs, connectivity, transitive-null audit |
| `stats.py` | power / games needed, SPRT, held-out re-evaluation of a "best" checkpoint; `fair_share_score(rows, entrant, n=)` (share x N, cluster-bootstrap CI), `finished_ahead`, `theil_sen_trend`, `block_bootstrap_ci`, `trend` (up / down only when the CI excludes 0), `instability_ratio` |
| `mini.py` | the per-cycle mini-eval: newest vs previous, `eval.anchors` and the seating mixture's fixed agents; ratings refit over every `mini_c*` ledger |
| `abr.py` | approximate best response job |
| `crossseed.py` | cross-seed matrix |

## bgrl.analysis modules

Analysis runs CPU-only by default (`cpu.py`: hides CUDA with
`CUDA_VISIBLE_DEVICES=-1` and caps threads). It may import any other
subpackage, and nothing imports it.

| Module | Contents |
| --- | --- |
| `discover.py` | runs, checkpoints and shards with provenance |
| `rows.py` | the one shard loader of the analysis tools |
| `infer.py` | model scoring of logged states |
| `action_mix.py` | action-mix drift across rounds (no model needed) |
| `probe.py` | KL and entropy across the archive by (phase, head) (`probe_kl`); its parts: `build_probe(..., out_path=)` (store the probe outside the run dir), `probe_policies(probe, ckpt, forward=)` -> `PolicyRecord` (one forward pass per checkpoint: legal-cell priors per head, per-item entropy and values; `save` / `load` as NPZ), `policy_distance(a, b, metric='kl'\|'tv'\|'js', by='phase'\|'head'\|None)` (pure numpy, no model) |
| `value_health.py` | value health by progress decile |
| `crossplay.py`, `replay.py` | see entry points above |

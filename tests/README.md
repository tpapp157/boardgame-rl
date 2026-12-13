# tests

The bgrl test suite (pytest). See also [Testing bgrl](../docs/contributing/testing.md).

```bash
python tools/precommit.py                         # layering + fast CPU suite, in parallel
pytest -m "not slow and not gpu"                  # fast CPU suite, one process (-n 8: eight)
pytest                                            # + slow (gpu-marked tests are skipped)
BGRL_TEST_GPU=1 pytest -m gpu                     # GPU tests, only when the GPU is free
BGRL_TEST_BROWSER=1 pytest tests/browser          # dashboard page in headless Edge (playwright)
```

`conftest.py` sets `CUDA_VISIBLE_DEVICES=-1` before torch is imported,
caps OMP/MKL/torch threads at 4 (2 per worker with `-n`), and asserts that CUDA is unavailable,
unless `BGRL_TEST_GPU=1`. Markers (from `pyproject.toml`): `slow`
(multi-process or longer than about 10 s), `gpu`, and `browser`
(skipped unless `BGRL_TEST_BROWSER=1`).

## Layout

| Folder | Contents |
| --- | --- |
| `unit/<subpackage>/` | fast, CPU, no processes; one folder per bgrl subpackage (`core`, `learn`, `nn`, `runtime`, `eval`, `analysis`, `play`, `render`, `games`, `bench`, `testing`) |
| `framework/test_F*.py` | framework-level checks F1-F13: targets (F1), overfit (F3), resume (F6) and fork (F6b), segment refusal (F7), ratings (F8), drivers (F9), the end-to-end Goofspiel pipeline (F10), sampling (F11), spec mixture (F12), seating (F13) |
| `conformance/` | the conformance kit on every bundled toy game, and the kit's own tests |
| `integration/` | multi-process tests (marked `slow`): run driver, self-play round, supervisor, server process, tournaments, mini-eval, ABR, cross-play, HTTP and external agents, replay, bench smoke |
| `fixtures/` | shared fixture modules (import as `fixtures.<name>`), frozen data (`policy_parity.npz`), gamelogs, web-contract snapshots |
| `golden/text/` | golden text renderings (check or regenerate with `tools/update_golden.py`) |
| `golden/svg/` | golden boards with policy / saliency heat, one per heat style (same tool) |
| `support/` | deterministic model and stub server helpers |
| `browser/` | the dashboard page in headless Edge on `fixtures/dash/runs` (marker `browser`): every view loads without console errors, view updates keep scroll / picker state and do not re-fetch unchanged charts, no zero-height chart during an update |

Frozen fixtures are produced once by the generators in [tools](../tools/README.md)
and only read by tests.

### Dashboard fixtures (`fixtures/dash/`)

| Path | Contents |
| --- | --- |
| `metrics/<run>_trim.jsonl` | three real `metrics.jsonl` logs from development games, cut to a few cycles; between them they hold a rollback, a stage_fail, a fork, config and code changes, a pause, a fresh start and a segment start |
| `metrics/<run>_trim_table_s<N>.txt` | cycle-table goldens captured before `CycleFold` replaced `report.collect` (since_cycle N) |
| `runs/` | a small runs_root: the three runs above with their small files, checkpoint `meta.json` files for the kept cycles (model config dropped), the trimmed log and the first rows of their `mini_c*` ledgers. Also a synthetic ABR run attached to the forked run, a synthetic `run_file.json`, and `_` / `.` dirs that must be ignored |
| `ledgers/<run>/` | ledger pooling: the first 25 rows of six real match studies, their concatenation (detected as derived) and a typed crossplay study |

These are recorded fixtures: no tool regenerates them. The table goldens are
only rewritten deliberately: they pin the cycle report's output.

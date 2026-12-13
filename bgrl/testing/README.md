# bgrl.testing

Reusable test machinery that games and the framework share: the game
conformance kit, the import-layering check and the algorithm bench. This page maps the code for [contributors](../../docs/contributing/README.md);
to use it, read [4. Check and play](../../docs/guide/04_check_and_play.md).

## Entry points

| Command | What it does |
| --- | --- |
| `bgrl-test --game mod:GAME [--only T1,T4] [--games N] [--seed S] [--json FILE] [--require-all-phases] [--planning-bots skip] [--run-config FILE]` | run the conformance kit on one game (`cli.py`, `conformance.py`, `interactive.py`) |
| `python -m bgrl.testing.layering` | check that each subpackage imports only what its layer allows |
| `bgrl-bench run --game kuhn2 --composition default --seeds 3` | one learner composition on one bench game -> NashConv curve |
| `bgrl-bench grid` / `table` / `gate` / `list` | sweep, aggregate (IQM + bootstrap CI), regression gate vs `bench/bench_baseline.json`, list games and compositions |
| `bgrl-bench perf --game mod:GAME --decisions N` | per-game self-play perf breakdown |
| `bgrl-bench throughput` | self-play throughput sweep / gate (`bgrl.runtime.throughput`) |

Bench results default to `<runs_root>/bench_results/<date>/`. The bench
runs on CPU (`--threads`, default 4).

## Modules

| Module | Contents |
| --- | --- |
| `deadends.py` | finds the option behind a decision without legal moves (T1) |
| `conformance.py` | the game conformance kit (`run_conformance(gm, KitConfig(...))`): engine contracts, returns, determinism and replay, encoder/schema, seat permutation, hidden-information checks, phase coverage (with `GameHooks.fixture_states`), model checks on the game's own model (T7, T13, T23), dashboard declarations (T25), `summary_splits` keys (T26) |
| `interactive.py` | interactive-play checks (group `interactive`), registered into the kit on import |
| `layering.py` | the import-layering check (each package imported in a fresh interpreter); `bgrl.dash` is the top layer: no package or game may import it, and it is torch-free at module scope |
| `bench/` | `treewalk.py` (exact game trees), `nashconv.py`, `compositions.py`, `run.py`, `gate.py`, `perf.py`, `cli.py` |

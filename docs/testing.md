# Testing

[Docs index](README.md)

## Test suite

```bash
python tools/precommit.py [--jobs N]              # ruff (if installed) + layering + fast suite, in parallel
pytest -m "not slow and not gpu"                  # fast CPU suite
pytest                                            # everything except gpu tests (includes slow)
pytest -m slow                                    # multi-process / longer tests
BGRL_TEST_GPU=1 pytest -m gpu                     # GPU tests (opt in)
```

Unless `BGRL_TEST_GPU=1` is set, `tests/conftest.py` does three things:

- hides CUDA (`CUDA_VISIBLE_DEVICES=-1`) before torch is imported;
- caps the OMP / MKL / torch thread pools at 4;
- asserts that CUDA is unavailable.

So the default suite never touches the GPU. Layout:
[tests/README.md](../tests/README.md).

### Browser checks (dashboard)

The dashboard's JavaScript has no unit tests (there is no node on this
machine). `tests/browser/` drives the real page instead: it starts the
dashboard server in-process on the fixture runs_root
(`tests/fixtures/dash/runs`, store in a tmp dir, fixed clock) and opens it
in headless Microsoft Edge through Playwright. Any console error, console
warning or page error fails the test.

```bash
pip install playwright                             # once; uses the installed Edge, no browser download
BGRL_TEST_BROWSER=1 pytest tests/browser           # opt in (marker `browser`)
```

Without `BGRL_TEST_BROWSER=1` these tests are skipped, so the default suite
and `tools/precommit.py` do not need a browser. They never read your runs root.
Run them after any change under `bgrl/dash/static/` or to a view payload.

## Conformance kit

The game conformance kit is described in [Check and play](guide/04_check_and_play.md) and the [conformance checks reference](reference/conformance_checks.md).

## Algorithm bench

The bench compares learner compositions on games with exact
exploitability: Kuhn poker (2p, 3p) and Leduc hold'em. It measures
NashConv curves.

```bash
bgrl-bench list                                              # games and compositions
bgrl-bench run --game kuhn2 --composition default --seeds 3   # one composition, NashConv curve
bgrl-bench grid --games kuhn2,kuhn3,leduc --compositions all --seeds 5 --minutes 20 --out DIR
bgrl-bench table DIR                                         # IQM + bootstrap CI
bgrl-bench gate                                              # regression gate vs the stored baseline
bgrl-bench perf --game mypkg.game:GAME --decisions 2000      # per-game CPU perf breakdown
bgrl-bench throughput ...                                    # self-play throughput sweep / gate
```

Results go to `<runs_root>/bench_results/<date>/` by default. The bench
runs on CPU.

# Testing bgrl

[Map](../README.md) · [Contributing](README.md)

How to run bgrl's own tests. To check a game you wrote, use the
conformance kit instead ([4. Check and play](../guide/04_check_and_play.md)).

## Before a commit

```bash
python -I tools/precommit.py [--jobs N]
```

It runs ruff (if installed), the layering check and the fast CPU suite,
in N processes when pytest-xdist is installed (default: half the logical
CPUs, at most 8). Use `--jobs 2` while a training run needs the CPU.
CI runs the same script.

## The suite

```bash
pytest -m "not slow and not gpu"         # the fast CPU suite
pytest                                   # with the slow tests (gpu tests are skipped)
pytest -m slow                           # multi-process and longer tests only
BGRL_TEST_GPU=1 pytest -m gpu            # GPU tests (opt in)
BGRL_TEST_BROWSER=1 pytest tests/browser # the dashboard page in a headless browser (opt in)
```

| Marker | Meaning | Runs by default |
| --- | --- | --- |
| `slow` | multi-process, or longer than about 10 s | yes, except in `precommit.py` |
| `gpu` | needs CUDA | no: set `BGRL_TEST_GPU=1` |
| `browser` | drives the dashboard in headless Microsoft Edge | no: set `BGRL_TEST_BROWSER=1` |

Unless `BGRL_TEST_GPU=1` is set, `tests/conftest.py` hides CUDA
(`CUDA_VISIBLE_DEVICES=-1`) before torch is imported, caps the OMP, MKL
and torch thread pools (4, or 2 per worker with `-n`), and asserts that
CUDA is unavailable. The default suite is therefore safe to run while a
training job uses the GPU.

[tests/README.md](../../tests/README.md) describes the folders and the
fixtures.

## Browser checks

The dashboard's JavaScript is tested through the real page.
`tests/browser/` starts the dashboard server in the test process on a
fixture runs root (`tests/fixtures/dash/runs`, with its store in a
temporary folder and a fixed clock) and opens it in headless Edge through
Playwright. Any console error, console warning or page error fails a test.

```bash
pip install playwright                   # once; uses the installed Edge
BGRL_TEST_BROWSER=1 pytest tests/browser
```

Run them after any change under `bgrl/dash/static/` or to a view's data.
They never read your own runs root.

## Generated files

Some committed files are generated; a test fails when one is stale.
Regenerate it and review the diff:

| File | Regenerate with |
| --- | --- |
| `docs/reference/config.md` | `python -I tools/make_config_reference.py` |
| `docs/reference/cli.md` | `python -I tools/make_cli_reference.py` |
| `bgrl/play/schemas/*.json` | `python -I tools/make_play_schemas.py` |
| `tests/golden/text/`, `tests/golden/svg/` | `python -I tools/update_golden.py --update` |
| `bgrl/testing/bench/bench_baseline.json` | `bgrl-bench gate --write-baseline` ([Algorithm bench](algorithm_bench.md)) |

`make_config_reference.py` and `make_cli_reference.py` take `--check`;
`update_golden.py` without `--update` checks. Change a setting's
documentation or a command's `--help` in the code, then regenerate: the
reference pages are never edited by hand.

## Documentation checks

```bash
python -I tools/check_doc_links.py
```

checks every relative link and `#anchor` in the project's Markdown; the
default suite runs it. `tests/unit/test_doc_examples.py` checks the code
blocks of the guide and topic pages: each block is run, validated against
the real API, or matched line by line against the mygame tutorial game
(`docs/examples/mygame`). A new code block in one of those pages needs an
entry there.

## Reference

- [tests/README.md](../../tests/README.md): the test folders and fixtures.
- [tools/README.md](../../tools/README.md): every developer script.

# tools

Developer scripts that are not part of the installed package. Run them
from the project root with `python -I tools/<script>.py`. Back to the
[main README](../README.md).

| Script | Purpose |
| --- | --- |
| `precommit.py` | local stand-in for CI: ruff (if installed) + layering check + fast CPU tests (`-m "not slow and not gpu"`) |
| `update_golden.py` | check (exit 1 on a difference) or regenerate the golden text files and SVGs under `tests/golden` |
| `make_play_schemas.py` | regenerate `bgrl/play/schemas/*.json` (a test asserts they are current) |
| `make_config_reference.py` | regenerate `docs/reference/config.md` from the settings' metadata; `--check` exits 1 if it is stale (a test runs it) |
| `make_cli_reference.py` | regenerate `docs/reference/cli.md` from every command's `--help`; `--check` as above |
| `make_web_contract.py` | write the web-client contract fixtures under `tests/fixtures/web_contract` |
| `contract_lint.py` | lint the web client's property accesses against the snapshot schemas |
| `web_smoke.py`, `web_smoke_hotseat.py` | headless Edge smoke tests of the browser client against a running `bgrl-serve` URL (not run by pytest) |
| `make_font_metrics.py` | rebuild `bgrl/render/fonts/metrics.json` from the bundled DejaVu fonts |
| `make_policy_fixture.py` | write `tests/fixtures/policy_parity.npz` (infoset-policy parity) |
| `make_dash_fixtures.py` | write the synthetic dashboard fixture `tests/fixtures/dash/asym_runs/` (`--asym`): two runs of the asymmetric fixture game `tests/fixtures/dash/asym_game.py` and a fixed-role tournament study. Deterministic; the other dashboard fixtures are recorded data |
| `dash_smoke.py` | headless Edge smoke of a running `bgrl-dash serve` URL or a `bgrl-dash export` file (`file:///...html`): visits views, draws given `/api/figure/...` URLs, screenshots, exits 1 on console errors (not run by pytest) |
| `make_help_inventory.py` | print (or `--out FILE`) a review list of every dashboard help text, from `bgrl/dash/helptext.py`, and the views' icon choices |
| `check_doc_links.py` | dead-link check for every relative link and `#anchor` in the project's markdown (GitHub heading slugs); exit 1 on a broken one. `tests/unit/test_doc_links.py` runs it in the default suite |
| `alarm_evidence.py` | tables from real run logs (read-only) for choosing the learner alarm thresholds: distributions per run, share of epochs that fire, relation to strength |
| `probe_checkpoints.py` | token distinctness and policy width (`metrics.tokens`, `metrics.policy_width`) of a run's existing checkpoints, from its experience shards (read-only, CPU): for runs trained before the learner logged them |
| `bench_collate.py` | CPU micro-benchmark of `core.batching.collate` |

The fixture generators are kept so that frozen fixtures can be rebuilt. The
tests themselves only read the stored fixtures. Run-file launchers for real
games live in each game's own package (see [5. First training run](../docs/guide/05_first_run.md)).

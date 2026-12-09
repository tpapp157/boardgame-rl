"""Dashboard unit tests: the fixture runs' game modules are seen without a
GameHooks.dash declaration unless a test sets one
(tests/fixtures/dash/undeclared.py says why)."""

import os
from pathlib import Path

import pytest

from fixtures.dash.undeclared import pin_undeclared
from support.fixture_copy import copy_fixture

FIXTURE_RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
# Older than every event recorded in the fixture runs.
OLD_MTIME = 1_600_000_000.0


@pytest.fixture(scope="session")
def pinned_runs(tmp_path_factory):
    """A copy of the fixture runs_root whose file times are all OLD_MTIME.
    A run's last activity is the newest of its event times and its log file
    times; a fresh checkout gives the files today's date, so tests that
    order runs by activity read this copy and see only the recorded events."""
    root = tmp_path_factory.mktemp("pinned") / "runs"
    copy_fixture(FIXTURE_RUNS, root)
    for d, _dirs, files in os.walk(root):
        for f in files:
            os.utime(os.path.join(d, f), (OLD_MTIME, OLD_MTIME))
    return root


@pytest.fixture(autouse=True)
def _fixture_games_undeclared():
    from bgrl.dash import decl as D
    D.clear()
    pin_undeclared()
    yield
    D.clear()

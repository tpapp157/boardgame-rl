"""Play tests never write into the real runs directory: it is a tmp dir here."""

import pytest


@pytest.fixture(autouse=True)
def _tmp_runs_root(tmp_path, monkeypatch):
    monkeypatch.setenv("BGRL_RUNS", str(tmp_path / "runs"))

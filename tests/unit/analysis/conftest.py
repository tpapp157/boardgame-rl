"""Session fixture: the toy run of fixtures/analysis_toy.py in a tmp dir."""

import pytest

from fixtures.analysis_toy import build_toy_run


@pytest.fixture(scope="session")
def toy_run(tmp_path_factory):
    return build_toy_run(tmp_path_factory.mktemp("runs"))

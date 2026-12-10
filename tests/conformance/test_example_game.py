"""The tutorial game in docs/examples/mygame passes the conformance kit and
its own tests, so the documentation's running example keeps working."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from bgrl.testing import conformance as C

PKG = Path(__file__).resolve().parents[2] / "docs" / "examples" / "mygame"


@pytest.fixture
def example_on_path(monkeypatch):
    monkeypatch.syspath_prepend(str(PKG))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(PKG)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    for mod in [m for m in sys.modules if m == "mygame" or m.startswith("mygame.")]:
        monkeypatch.delitem(sys.modules, mod)


@pytest.mark.parametrize("module", ["GAME", "GAME_BASIC"])
def test_example_passes_the_kit(example_on_path, module):
    results = C.run_conformance(f"mygame.game:{module}", C.KitConfig(games=20))
    failed = [(r.name, r.details) for r in results if not r.passed]
    assert not failed


def test_example_own_tests(example_on_path):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "-k", "not conformance", str(PKG / "tests")],
                       capture_output=True, text=True, cwd=PKG, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]

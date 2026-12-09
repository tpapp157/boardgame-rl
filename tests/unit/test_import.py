import importlib
import os

import pytest

import bgrl

SUBPACKAGES = ["core", "learn", "nn", "runtime", "eval", "analysis",
               "render", "play", "testing", "games"]


def test_version_string():
    parts = bgrl.__version__.split(".")
    assert len(parts) == 3 and all(p.isdigit() for p in parts)
    assert bgrl.framework_version == bgrl.__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name):
    importlib.import_module(f"bgrl.{name}")


def test_cpu_guard_active():
    if os.environ.get("BGRL_TEST_GPU") == "1":
        pytest.skip("GPU opt-in run")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    torch = pytest.importorskip("torch")
    assert not torch.cuda.is_available()


def test_console_scripts_exist():
    from bgrl import _cli
    for name in ("run", "test", "bench", "config", "eval_", "play", "serve", "replay",
                 "agent_check", "fixture", "dash"):
        assert callable(getattr(_cli, name))

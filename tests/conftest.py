"""Test session guard: tests run CPU-only unless the GPU is opted in.

By default every test runs CPU-only: CUDA is hidden with
CUDA_VISIBLE_DEVICES=-1 (never "": on Windows an empty value deletes the
variable and the GPU stays visible) BEFORE anything imports torch, and
thread pools are capped because self-play may be using the CPU. Set
BGRL_TEST_GPU=1 to opt in to `gpu`-marked tests.
"""

import os
import sys

# shared fixtures modules (tests/fixtures/*.py) import as `fixtures.<name>`
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GPU_OPT_IN = os.environ.get("BGRL_TEST_GPU") == "1"

if not GPU_OPT_IN:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# 4 threads, or 2 in each worker of a parallel run (pytest -n)
THREADS = 2 if os.environ.get("PYTEST_XDIST_WORKER") else 4
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = str(min(THREADS, int(os.environ.get(_var) or THREADS)))

import pytest  # noqa: E402


def pytest_configure(config):
    try:
        import torch
    except ImportError:          # core-only environment
        return
    torch.set_num_threads(THREADS)
    if not GPU_OPT_IN:
        assert not torch.cuda.is_available(), (
            "CPU guard failed: CUDA is visible during a default test run")


def pytest_collection_modifyitems(config, items):
    if GPU_OPT_IN:
        return
    skip_gpu = pytest.mark.skip(reason="GPU test; set BGRL_TEST_GPU=1")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)

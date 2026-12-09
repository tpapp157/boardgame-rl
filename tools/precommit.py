"""Local stand-in for CI.

  python tools/precommit.py [--jobs N]   lint (ruff, if installed) + layering
                                         + the fast CPU test suite
The tests run in N processes when pytest-xdist is installed (default: half the
logical CPUs, at most 8). Use --jobs 2 while a training run needs the CPU;
--jobs 1 runs them in one process, in file order.
Exit status is non-zero if any step fails. Tests run CPU-only (the test
conftest hides CUDA), so this is safe while a training job uses the GPU.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _step(name: str, cmd: list[str]) -> bool:
    print(f"== {name}: {' '.join(cmd)}", flush=True)
    ok = subprocess.run(cmd, cwd=ROOT).returncode == 0
    print(f"== {name}: {'OK' if ok else 'FAILED'}", flush=True)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="lint + layering + the fast CPU test suite")
    ap.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    jobs = ap.parse_args().jobs
    parallel = []
    if jobs > 1 and importlib.util.find_spec("xdist") is not None:
        parallel = ["-n", str(jobs), "--dist", "worksteal"]
    elif jobs > 1:
        print("== tests run in one process; `pip install pytest-xdist` makes them ~4x faster")
    results = []
    if importlib.util.find_spec("ruff") is not None:
        results.append(_step("lint", [sys.executable, "-m", "ruff", "check",
                                      "bgrl", "tests", "tools"]))
    else:
        print("== lint: skipped (ruff not installed)")
    results.append(_step("layering", [sys.executable, "-m",
                                      "bgrl.testing.layering"]))
    results.append(_step("tests", [sys.executable, "-m", "pytest", "-q", *parallel,
                                   "-m", "not slow and not gpu"]))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())

"""docs/reference/config.md is generated from the knob metadata; it must be
current (rerun `python -I tools/make_config_reference.py`)."""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_config_reference_is_current():
    proc = subprocess.run(
        [sys.executable, "-I", os.path.join(ROOT, "tools", "make_config_reference.py"), "--check"],
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, ("run `python -I tools/make_config_reference.py`: "
                                  + proc.stdout + proc.stderr)


def test_cli_reference_is_current():
    proc = subprocess.run(
        [sys.executable, "-I", os.path.join(ROOT, "tools", "make_cli_reference.py"), "--check"],
        capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, ("run `python -I tools/make_cli_reference.py`: "
                                  + proc.stdout + proc.stderr)

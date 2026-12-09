"""Stage subprocess with a line-buffered tee.

The child runs with PYTHONUNBUFFERED=1 and `-u`, and the pipe is read line
by line with buffering=1, so the log file and the console see every line as
it is written (a block-buffered child shows nothing until it exits, and a
crash loses the tail).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence, TextIO

from bgrl.core.io import ensure_dir

log = logging.getLogger("bgrl.run")


def run_stage(module: str, args: Sequence[str], log_path: str | os.PathLike, *,
              env: Mapping[str, str] | None = None, echo: TextIO | None = None,
              python: str | None = None) -> int:
    """Run `python -u -m module *args`, tee stdout+stderr to `log_path`
    (appended) and to `echo` (default sys.stdout); return the exit code.
    On KeyboardInterrupt the child gets 30 s to exit, then it is killed."""
    echo = sys.stdout if echo is None else echo
    cmd = [python or sys.executable, "-u", "-m", module, *[str(a) for a in args]]
    full_env = {**os.environ, "PYTHONUNBUFFERED": "1", **dict(env or {})}
    ensure_dir(Path(log_path).parent)
    with open(log_path, "a", encoding="utf-8", buffering=1) as f:
        f.write(f"$ {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1,
                                env=full_env)
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                f.write(line)
                echo.write(line)
                echo.flush()
            return proc.wait()
        except KeyboardInterrupt:
            log.warning("interrupted: waiting for %s to exit", module)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise


__all__ = ["run_stage"]

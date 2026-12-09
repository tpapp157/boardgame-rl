"""GPU memory counters for the run driver.

Windows silently moves GPU allocations into SHARED GPU memory (system RAM)
when dedicated VRAM runs short; nvidia-smi does not show it, and it slows a
run down instead of raising an OOM. The performance counters do show it:

  Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage','\\GPU Adapter Memory(*)\\Shared Usage'
  Get-Counter '\\GPU Process Memory(*)\\Shared Usage'      # per process (pid_<N>_...)

Baseline shared usage is ~150-200 MB; growth beyond that while a job runs
means it is spilling. This module only READS counters through PowerShell;
it never touches CUDA and is torch-free (the driver never imports torch).

GpuMonitor is a daemon thread that samples every `interval_s` while stages
run, tracking the processes of this run (the driver and all its
descendants: stage processes, server, actors). `take()` returns what was
seen since the previous take (last + max values, shared MB per pid), which
the driver logs as event 'gpu' after each stage. No-op off Windows. A
failing command disables the sampler with ONE warning; it never fails a
stage. nn.gpu.shared_memory_sample is the single-pid sampler GPU processes
use at round / epoch boundaries (it imports torch, so it cannot be reused
here; the parser below also handles many pids).
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
from typing import Any, Callable, Iterable

log = logging.getLogger("bgrl.gpumon")

_MB = 1024.0 * 1024.0
_ADAPTER = re.compile(r"gpu adapter memory\((?P<inst>[^)]*)\)\\(?P<kind>dedicated|shared) usage",
                      re.IGNORECASE)
_PROCESS = re.compile(r"gpu process memory\((?P<inst>pid_(?P<pid>\d+)[^)]*)\)\\"
                      r"(?P<kind>dedicated|shared) usage", re.IGNORECASE)
# default Get-Counter rendering: "\\host\path :" then the value on the next
# line(s); the sampler's own rendering is "path|value" per line
_LISTED = re.compile(r"(\\\\[^\r\n]*?)\s*:\s*[\r\n]+\s*(-?[0-9][0-9.,eE+-]*)")
_PIPED = re.compile(r"^\s*(\\\\[^|\r\n]+)\|\s*(-?[0-9][0-9.,eE+-]*)\s*$", re.MULTILINE)

COMMAND = ("(Get-Counter -ErrorAction SilentlyContinue "
           "'\\GPU Adapter Memory(*)\\Dedicated Usage',"
           "'\\GPU Adapter Memory(*)\\Shared Usage',"
           "'\\GPU Process Memory(*)\\Dedicated Usage',"
           "'\\GPU Process Memory(*)\\Shared Usage').CounterSamples | "
           "ForEach-Object { $_.Path + '|' + $_.CookedValue }")


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def parse_counters(text: str, pids: Iterable[int] | None = None) -> dict[str, Any] | None:
    """Get-Counter output (default list rendering or 'path|value' lines) ->
      {'dedicated_mb', 'shared_mb'}           summed over adapters
      {'shared_by_pid': {pid: MB}, 'dedicated_by_pid': {pid: MB}}
                                              summed over a pid's instances;
                                              only `pids` when given
    None when no GPU counter is in the text. Pure (no PowerShell)."""
    want = None if pids is None else {int(p) for p in pids}
    pairs = _PIPED.findall(text) or _LISTED.findall(text)
    ded = sh = 0.0
    seen = False
    by_pid: dict[str, dict[int, float]] = {"shared": {}, "dedicated": {}}
    for path, raw in pairs:
        try:
            value = _num(raw) / _MB
        except ValueError:
            continue
        m = _PROCESS.search(path)
        if m:
            seen = True
            pid = int(m.group("pid"))
            if want is None or pid in want:
                d = by_pid[m.group("kind").lower()]
                d[pid] = d.get(pid, 0.0) + value
            continue
        m = _ADAPTER.search(path)
        if m:
            seen = True
            if m.group("kind").lower() == "shared":
                sh += value
            else:
                ded += value
    if not seen:
        return None
    return {"dedicated_mb": ded, "shared_mb": sh, "shared_by_pid": by_pid["shared"],
            "dedicated_by_pid": by_pid["dedicated"]}


def run_powershell(command: str, timeout: float) -> str:
    """stdout of `powershell -NoProfile -NonInteractive -Command command`;
    raises OSError / subprocess.TimeoutExpired (the monitor catches them)."""
    p = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                       capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0 and not p.stdout.strip():
        raise OSError(f"powershell exited {p.returncode}: {p.stderr.strip()[:200]}")
    return p.stdout


def run_pids() -> list[int]:
    """This process and all its descendants (psutil; just this pid without it)."""
    me = os.getpid()
    try:
        import psutil
        return [me] + [c.pid for c in psutil.Process(me).children(recursive=True)]
    except Exception:                 # psutil missing or a process vanished mid-walk
        return [me]


class GpuMonitor:
    """Daemon sampler (see the module docstring). `runner(command, timeout)`
    returns the counter text and `pids()` the processes to attribute; both
    are injectable for tests. `enabled=False` or a non-Windows platform make
    every method a no-op."""

    def __init__(self, interval_s: float = 30.0, *, timeout_s: float = 20.0,
                 enabled: bool = True, runner: Callable[[str, float], str] | None = None,
                 pids: Callable[[], Iterable[int]] | None = None,
                 platform: str | None = None):
        self.interval_s = float(interval_s)
        self.timeout_s = float(timeout_s)
        self.runner = runner or run_powershell
        self.pids = pids or run_pids
        self.active = bool(enabled) and (platform or sys.platform) == "win32"
        self.failed: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._reset()

    def _reset(self) -> None:
        self._n = 0
        self._last: dict[str, Any] | None = None
        self._max = {"dedicated_mb": 0.0, "shared_mb": 0.0}
        self._pid_max: dict[int, float] = {}

    # ---- sampling -----------------------------------------------------------
    def sample_once(self) -> dict[str, Any] | None:
        """One sample (recorded); None when inactive or after a failure. A
        failure disables the monitor and warns once."""
        if not self.active or self.failed is not None:
            return None
        try:
            s = parse_counters(self.runner(COMMAND, self.timeout_s), list(self.pids()))
            if s is None:
                raise ValueError("no GPU counters in the Get-Counter output")
        except Exception as exc:          # monitoring must never fail a stage
            self.failed = f"{type(exc).__name__}: {exc}"
            log.warning("GPU counter sampling disabled: %s", self.failed)
            return None
        with self._lock:
            self._n += 1
            self._last = s
            for k in ("dedicated_mb", "shared_mb"):
                self._max[k] = max(self._max[k], s[k])
            for pid, mb in s["shared_by_pid"].items():
                self._pid_max[pid] = max(self._pid_max.get(pid, 0.0), mb)
        return s

    def _loop(self) -> None:
        while not self._stop.is_set() and self.failed is None:
            self.sample_once()
            self._stop.wait(self.interval_s)

    def start(self) -> GpuMonitor:
        if self.active and self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="bgrl-gpumon", daemon=True)
            self._thread.start()
        return self

    def stop(self, timeout: float = 0.5) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def take(self) -> dict[str, Any] | None:
        """{samples, dedicated_mb, shared_mb (last), dedicated_max_mb,
        shared_max_mb, shared_by_pid (max per pid, MB)} since the previous
        take, or None when nothing was sampled."""
        with self._lock:
            if not self._n or self._last is None:
                return None
            out = {"samples": self._n, "dedicated_mb": self._last["dedicated_mb"],
                   "shared_mb": self._last["shared_mb"],
                   "dedicated_max_mb": self._max["dedicated_mb"],
                   "shared_max_mb": self._max["shared_mb"],
                   "shared_by_pid": {str(p): v for p, v in sorted(self._pid_max.items())}}
            self._reset()
        return out


__all__ = ["GpuMonitor", "parse_counters", "run_powershell", "run_pids", "COMMAND"]

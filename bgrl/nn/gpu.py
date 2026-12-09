"""GPU process hygiene and shared-memory sampling.

Several processes share the GPU (training, servers, other jobs). Every GPU
process caps its memory with set_per_process_memory_fraction (so an
overrun OOMs instead of silently spilling to system RAM), turns TF32 off,
and clears the CUDA cache after forwards (outside timed regions). Windows
spills into SHARED GPU memory without an error and nvidia-smi does not show
it, so shared usage is sampled from the Windows performance counters.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass

import torch

from bgrl.core.errors import ConfigError, InfraError
from bgrl.core.metrics import PerfCounters

_log = logging.getLogger(__name__)

def _as_device(device: str | torch.device) -> torch.device:
    return device if isinstance(device, torch.device) else torch.device(device)


def setup_process(device: str | torch.device, *, memory_fraction: float | None = None,
                  threads: int | None = None, cpu_only: bool = True) -> torch.device:
    """Configure this process for `device` and return it.

    cpu: with cpu_only, CUDA must have been hidden with
    CUDA_VISIBLE_DEVICES=-1 (never "": on Windows that deletes the variable)
    before torch initialised CUDA, and CUDA must be unavailable.
    cuda: memory_fraction is required; TF32 is turned off explicitly.
    threads caps torch's intra-op pool in both cases.
    """
    dev = _as_device(device)
    if threads is not None:
        if threads < 1:
            raise ConfigError(f"threads must be >= 1, got {threads}")
        torch.set_num_threads(int(threads))
    if dev.type == "cpu":
        if cpu_only:
            if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
                raise InfraError("cpu_only process: CUDA_VISIBLE_DEVICES must be '-1' "
                                 "(set before importing torch)",
                                 context={"CUDA_VISIBLE_DEVICES":
                                          os.environ.get("CUDA_VISIBLE_DEVICES")})
            if torch.cuda.is_available():
                raise InfraError("cpu_only process but CUDA is visible")
        return dev
    if dev.type != "cuda":
        raise ConfigError(f"unsupported device {str(dev)!r}")
    if memory_fraction is None:
        raise ConfigError("a cuda process needs memory_fraction (its share of the GPU memory)")
    if not 0.0 < memory_fraction <= 1.0:
        raise ConfigError(f"memory_fraction must be in (0, 1], got {memory_fraction}")
    if not torch.cuda.is_available():
        raise InfraError(f"device {str(dev)!r} requested but CUDA is not available")
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    dev = torch.device("cuda", index)
    torch.cuda.set_per_process_memory_fraction(float(memory_fraction), index)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.empty_cache()
    return dev


def clear_cache(device: str | torch.device, counters: PerfCounters | None = None) -> None:
    """torch.cuda.empty_cache() (no gc.collect), timed as 'empty_cache' in
    `counters`; a no-op on cpu. Call it OUTSIDE forward timers."""
    if _as_device(device).type != "cuda":
        return
    if counters is None:
        torch.cuda.empty_cache()
        return
    with counters.timer("empty_cache"):
        torch.cuda.empty_cache()


CACHE_MODES = ("every_pass", "threshold")


@dataclass(frozen=True)
class CachePolicy:
    """When a server pass clears the cache.

    'every_pass' (default) always clears: PyTorch caches blocks per batch
    shape and would fill the GPU memory. 'threshold' clears when
    reserved / total > frac; use it only if the 'empty_cache' perf counter
    shows that clearing every pass takes a real share of the server's time.
    """
    mode: str = "every_pass"
    frac: float = 0.5

    def __post_init__(self) -> None:
        if self.mode not in CACHE_MODES:
            raise ConfigError(f"cache policy {self.mode!r} not in {CACHE_MODES}")
        if not 0.0 < self.frac < 1.0:
            raise ConfigError(f"cache threshold must be in (0, 1), got {self.frac}")

    def check(self, device: str | torch.device) -> bool:
        dev = _as_device(device)
        if dev.type != "cuda":
            return False
        if self.mode == "every_pass":
            return True
        total = torch.cuda.get_device_properties(dev).total_memory
        return torch.cuda.memory_reserved(dev) / max(total, 1) > self.frac


# --------------------------------------------------------------------------
# shared GPU memory (Windows performance counters)

_MB = 1024.0 * 1024.0
_ADAPTER = re.compile(r"gpu adapter memory\((?P<inst>[^)]*)\)\\(?P<kind>dedicated|shared) usage",
                      re.IGNORECASE)
_PROCESS = re.compile(r"gpu process memory\((?P<inst>pid_(?P<pid>\d+)[^)]*)\)\\"
                      r"(?P<kind>dedicated|shared) usage", re.IGNORECASE)
# Default Get-Counter rendering: "\\host\path :" then the value on the next
# line; the sampler's own rendering is "path|value" per line.
_LISTED = re.compile(r"(\\\\[^\r\n]*?)\s*:\s*[\r\n]+\s*(-?[0-9][0-9.,eE+-]*)")
_PIPED = re.compile(r"^\s*(\\\\[^|\r\n]+)\|\s*(-?[0-9][0-9.,eE+-]*)\s*$", re.MULTILINE)


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def parse_counter_output(text: str, pid: int | None = None) -> dict | None:
    """Parse Get-Counter output (default list rendering or 'path|value'
    lines) into MB values:
      {'dedicated_mb', 'shared_mb'}         summed over adapters
      {'adapters': {instance: {'dedicated_mb', 'shared_mb'}}}
      {'process_dedicated_mb', 'process_shared_mb'}  summed over the
                                            instances of `pid` (if given)
    Returns None when no GPU counter is found. Pure: no PowerShell needed."""
    pairs = _PIPED.findall(text) or _LISTED.findall(text)
    adapters: dict[str, dict[str, float]] = {}
    proc = {"dedicated": 0.0, "shared": 0.0}
    proc_seen = False
    for path, raw in pairs:
        value = _num(raw) / _MB
        m = _PROCESS.search(path)
        if m:
            if pid is None or int(m.group("pid")) == pid:
                proc[m.group("kind").lower()] += value
                proc_seen = True
            continue
        m = _ADAPTER.search(path)
        if m:
            slot = adapters.setdefault(m.group("inst"),
                                       {"dedicated_mb": 0.0, "shared_mb": 0.0})
            slot[m.group("kind").lower() + "_mb"] += value
    if not adapters and not proc_seen:
        return None
    out: dict = {
        "dedicated_mb": sum(a["dedicated_mb"] for a in adapters.values()),
        "shared_mb": sum(a["shared_mb"] for a in adapters.values()),
        "adapters": adapters,
    }
    if proc_seen:
        out["process_dedicated_mb"] = proc["dedicated"]
        out["process_shared_mb"] = proc["shared"]
    return out


def counter_command(pid: int) -> str:
    """The PowerShell command shared_memory_sample runs ('path|value' lines)."""
    paths = [r"'\GPU Adapter Memory(*)\Dedicated Usage'",
             r"'\GPU Adapter Memory(*)\Shared Usage'",
             rf"'\GPU Process Memory(pid_{pid}_*)\Dedicated Usage'",
             rf"'\GPU Process Memory(pid_{pid}_*)\Shared Usage'"]
    return ("(Get-Counter -ErrorAction SilentlyContinue " + ",".join(paths) +
            ").CounterSamples | ForEach-Object { $_.Path + '|' + $_.CookedValue }")


def shared_memory_sample(pid: int | None = None, timeout: float = 30.0) -> dict | None:
    """Sample dedicated / shared GPU memory (MB) via PowerShell Get-Counter.

    Windows only (None elsewhere or on failure). Seconds-scale cost: call at
    round / epoch boundaries, never per pass. Does not touch CUDA."""
    if sys.platform != "win32":
        return None
    pid = os.getpid() if pid is None else int(pid)
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", counter_command(pid)],
            capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        _log.warning("shared_memory_sample failed: %s", e)
        return None
    sample = parse_counter_output(proc.stdout, pid=pid)
    if sample is None:
        _log.warning("shared_memory_sample: no GPU counters (rc=%s)", proc.returncode)
    return sample

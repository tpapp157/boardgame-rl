"""CPU guard for analysis entry points.

Analysis runs CPU-only by default because the GPU (and its memory) belongs
to training jobs: CUDA is hidden with
CUDA_VISIBLE_DEVICES=-1 (NEVER "": on Windows an empty value deletes the
variable and the GPU stays visible), CUDA must then be unavailable, and the
OMP / MKL / torch thread pools are capped because self-play is CPU-bound.

--gpu opts in: a per-process memory-fraction cap (an overrun OOMs instead of
spilling into shared GPU memory) and a cache policy that empties the CUDA
cache after every forward. Every entry point calls cpu_guard() (or
guard_from_args()) before it does any work.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Any

from bgrl.core.errors import ConfigError, InfraError

DEFAULT_THREADS = 4
DEFAULT_GPU_FRACTION = 0.25
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")


@dataclass(frozen=True)
class Guard:
    """What cpu_guard() set up. cache_policy is the nn.gpu.CachePolicy to
    pass to LocalInference (None on CPU)."""
    device: str
    threads: int
    memory_fraction: float | None = None
    cache_policy: Any = None

    def local_inference(self, **kw: Any) -> Any:
        """A LocalInference on this guard's device (with the GPU cache rule)."""
        from bgrl.nn.local import LocalInference
        if self.cache_policy is not None:
            kw.setdefault("cache_policy", self.cache_policy)
        return LocalInference(self.device, **kw)


def _cap_threads(threads: int) -> None:
    for var in THREAD_VARS:
        cur = os.environ.get(var)
        if cur is None or not cur.isdigit() or int(cur) > threads or int(cur) < 1:
            os.environ[var] = str(threads)


def cpu_guard(*, gpu: bool = False, threads: int = DEFAULT_THREADS,
              memory_fraction: float = DEFAULT_GPU_FRACTION) -> Guard:
    """Configure this process for analysis and return the Guard.

    gpu=False (default): CUDA_VISIBLE_DEVICES=-1, assert CUDA unavailable
    (InfraError if torch already initialised CUDA), threads capped.
    gpu=True: needs a visible GPU; caps memory with memory_fraction and
    empties the cache after every forward (CachePolicy 'every_pass')."""
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ConfigError(f"threads must be an int >= 1, got {threads!r}")
    _cap_threads(threads)
    if not gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"       # never "" (see module docstring)
    try:
        import torch
    except ImportError:                                 # core-only environment
        if gpu:
            raise ConfigError("--gpu needs torch") from None
        return Guard("cpu", threads)
    from bgrl.nn.gpu import CachePolicy, setup_process
    if not gpu:
        if torch.cuda.is_available():
            raise InfraError("analysis cpu_guard: CUDA is still visible (torch initialised "
                             "CUDA before CUDA_VISIBLE_DEVICES=-1 was set); start the "
                             "process with CUDA_VISIBLE_DEVICES=-1 or pass --gpu")
        setup_process("cpu", threads=threads, cpu_only=True)
        return Guard("cpu", threads)
    if not torch.cuda.is_available():
        raise ConfigError("--gpu given but CUDA is not available "
                          f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
    if not 0.0 < memory_fraction <= 1.0:
        raise ConfigError(f"memory_fraction must be in (0, 1], got {memory_fraction!r}")
    setup_process("cuda", memory_fraction=memory_fraction, threads=threads, cpu_only=False)
    return Guard("cuda", threads, memory_fraction, CachePolicy(mode="every_pass"))


def add_guard_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """--gpu / --gpu-memory-fraction / --threads for an analysis CLI."""
    parser.add_argument("--gpu", action="store_true",
                        help="opt in to the GPU (default CPU-only; do not use while "
                             "training runs)")
    parser.add_argument("--gpu-memory-fraction", type=float, default=DEFAULT_GPU_FRACTION,
                        help="per-process CUDA memory cap with --gpu")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS,
                        help="CPU thread cap (OMP / MKL / torch)")
    return parser


def guard_from_args(args: argparse.Namespace) -> Guard:
    return cpu_guard(gpu=bool(getattr(args, "gpu", False)),
                     threads=int(getattr(args, "threads", DEFAULT_THREADS)),
                     memory_fraction=float(getattr(args, "gpu_memory_fraction",
                                                   DEFAULT_GPU_FRACTION)))


__all__ = ["Guard", "cpu_guard", "add_guard_args", "guard_from_args", "DEFAULT_THREADS",
           "DEFAULT_GPU_FRACTION"]

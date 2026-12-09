"""ServerConfig (RunConfig.selfplay.server and eval.server).

TORCH-FREE so the run driver and supervisor can embed and pickle
it without importing torch; bgrl.nn.server re-exports it. All fields FREE.
"""

from __future__ import annotations

from bgrl.core.config import config_section, knob
from bgrl.core.errors import ConfigError


@config_section
class ServerConfig:
    """The inference server process (nn/server.py)."""
    device: str = knob("cuda", doc="'cuda' or 'cpu' (CPU-only mode / eval while training)")
    memory_fraction: float = knob(
        0.25, doc="torch per-process memory fraction on cuda: an overrun OOMs "
                  "instead of spilling into shared GPU memory")
    max_batch: int = knob(512, unit="requests", doc="flush a model at this many waiting requests")
    flush_ms: float = knob(
        3.0, unit="ms", doc="flush a model whose oldest request waited this long")
    max_resident_models: int = knob(
        8, unit="models", doc="LRU residency; the learner id is pinned")
    cache_policy: str = knob(
        "every_pass", choices=("every_pass", "threshold"),
        doc="torch.cuda.empty_cache every pass, or only above a memory threshold")
    gc_every: int = knob(50, unit="passes", doc="gc.collect cadence in the server loop")
    stats_every_s: float = knob(30.0, unit="s", doc="perf stats to ctrl_conn every N s (0: off)")
    threads: int = knob(4, doc="torch intra-op threads (cpu device)")
    bake: bool = knob(True, doc="serve the model's optional bake() copy")
    drain_s: float = knob(
        2.0, unit="s", doc="on kill, keep reading actor connections until EOF or "
                           "this long, so actors blocked in send() can exit")

    def __post_init__(self) -> None:
        if self.device.split(":")[0] not in ("cuda", "cpu"):
            raise ConfigError(f"ServerConfig.device {self.device!r}: 'cuda' | 'cpu'")
        if not 0.0 < self.memory_fraction <= 1.0:
            raise ConfigError("ServerConfig.memory_fraction must be in (0, 1]")
        for name in ("max_batch", "max_resident_models", "gc_every", "threads"):
            if getattr(self, name) < 1:
                raise ConfigError(f"ServerConfig.{name} must be >= 1")
        if self.flush_ms < 0 or self.stats_every_s < 0 or self.drain_s < 0:
            raise ConfigError("ServerConfig.flush_ms / stats_every_s / drain_s must be >= 0")


__all__ = ["ServerConfig"]

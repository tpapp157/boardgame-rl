"""NN agents in interactive sessions.

AgentBackend is the server-side 'agent:<checkpoint id>' factory a
SessionManager / bgrl-serve gets (agent_factory=backend,
forward=backend.forward):
  * ids are resolved under runs_root (core.resolve) and must belong to the
    served game (checkpoint schema_hash == the encoder's); listing() is
    what GET /meta offers -- HTTP clients can only pick from it: the
    pinned checkpoints (bgrl-serve --agents), then the newest per_run of
    every run (--per-run);
  * every model a slot names is loaded once and PINNED (two seats on one
    checkpoint share it; a 5-player table with 4 checkpoints never reloads); more pinned models than max_models only logs a warning;
  * same-model seats batch through Session._serve (grouped by model id);
  * per-slot temperature: SessionSettings.temperatures, 0 = greedy;
  * device 'cpu' (default; threads capped, 4) or 'cuda' explicitly (memory
    fraction cap; the Forwarder empties the cache after forwards) -- never
    'auto', training usually holds the GPU.
torch is imported lazily: text play against bots never loads it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bgrl.core.agents import NNAgent
from bgrl.core.errors import BgrlError, ConfigError
from bgrl.core.resolve import Resolved, list_checkpoints, resolve, runs_root
from bgrl.core.schema import schema_hash
from bgrl.play.types import PlayError

log = logging.getLogger(__name__)

PER_RUN = 5                 # newest checkpoints listed per run (default)
CUDA_MEMORY_FRACTION = 0.25
ANALYSIS_LRU = 2            # Analyzer-only models kept loaded


def game_schema_hash(gm: Any) -> str:
    enc = gm.encoder
    return schema_hash(enc.schema, enc.actions, enc.encoder_version)


def _entry(c: Resolved, note: str = "") -> dict[str, str]:
    """One listing row of a checkpoint."""
    cyc = (c.meta.get("clocks") or {}).get("cycle")
    notes = ", ".join(x for x in (f"cycle {cyc}" if cyc is not None else "", note) if x)
    return {"id": f"agent:{c.canonical_id}",
            "title": f"{c.run_id} step {c.step}" + (f" ({notes})" if notes else "")}


class AgentBackend:
    def __init__(self, gm: Any, runs_root_: str | Path | None = None, *, device: str = "cpu",
                 threads: int = 4, max_models: int = 8, local: Any = None,
                 per_run: int = PER_RUN, pinned: Sequence[str] = ()):
        if device not in ("cpu", "cuda"):
            raise ConfigError(f"agent device must be 'cpu' or 'cuda', got {device!r}")
        if int(per_run) < 0:
            raise ConfigError(f"per_run must be >= 0, got {per_run}")
        self.gm = gm
        self.root = runs_root_
        self.per_run = int(per_run)
        self.device = device
        self.threads = int(threads)
        self.max_models = int(max_models)
        self.hash = game_schema_hash(gm)
        self._local = local
        self._lock = threading.Lock()
        self.loads = 0
        self._analysis: list[str] = []          # Analyzer models, least recent first
        self._pinned = self._pin_entries(pinned)

    # ---- inference --------------------------------------------------------
    @property
    def local(self) -> Any:
        if self._local is None:
            import torch

            from bgrl.nn.local import LocalInference
            if self.device == "cpu":
                torch.set_num_threads(self.threads)
            elif torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(CUDA_MEMORY_FRACTION)
            self._local = LocalInference(self.device, max_models=self.max_models, gm=self.gm)
        return self._local

    def forward(self, model_id: str, requests: list) -> list:
        with self._lock:
            return self.local.forward(model_id, requests)

    # ---- ids ----------------------------------------------------------------
    def _pin_entries(self, names: Sequence[str]) -> list[dict[str, str]]:
        """Listing entries of the pinned ids, in the given order, without
        repeats. An id that names no checkpoint of this game: ConfigError."""
        out: dict[str, dict[str, str]] = {}
        for name in names:
            bare = name[len("agent:"):] if name.startswith("agent:") else name
            try:
                r = self._checkpoint(bare)
            except PlayError as e:
                raise ConfigError(f"pinned agent: {e.message}", context={"id": name}) from None
            out.setdefault(r.canonical_id, _entry(r, "pinned"))
        return list(out.values())

    def listing(self) -> list[dict[str, str]]:
        """[{id: 'agent:<run>/<step>', title}] for this game's checkpoints:
        the pinned ones, then the newest per_run per run, runs sorted by
        name (a pinned one is not repeated)."""
        root = runs_root(self.root)
        out = [dict(e) for e in self._pinned]
        pinned = {e["id"] for e in out}
        if not root.is_dir():
            return out
        for d in sorted(p for p in root.iterdir() if (p / "archive").is_dir()):
            try:
                cks = list_checkpoints(d.name, root)
            except BgrlError:
                continue
            cks = [c for c in cks if c.meta.get("schema_hash") == self.hash]
            for c in reversed(cks[max(0, len(cks) - self.per_run):]):
                if f"agent:{c.canonical_id}" not in pinned:
                    out.append(_entry(c))
        return out

    def _checkpoint(self, name: str) -> Resolved:
        try:
            r = resolve(name, self.root)
        except BgrlError as e:
            raise PlayError("bad_request", f"agent:{name}: {e}", {"field": "slots"}) from None
        if r.kind != "run" or r.path is None:
            raise PlayError("bad_request", f"agent:{name} is not a checkpoint",
                            {"field": "slots"})
        if r.meta.get("schema_hash") != self.hash:
            raise PlayError("bad_request", f"agent:{name} was trained on another encoder "
                            f"(schema_hash mismatch)", {"field": "slots"})
        return r

    def _resolve(self, name: str) -> tuple[str, Path]:
        r = self._checkpoint(name)
        return r.canonical_id, r.path

    def analysis_model(self, name: str) -> str:
        """Forward id for an Analyzer model: loaded UNPINNED; at most
        ANALYSIS_LRU such models stay loaded. A model a slot pinned is
        reused and never evicted from here."""
        mid, path = self._resolve(name)
        with self._lock:
            loc = self.local
            if mid not in loc.loaded:
                loc.add_model(mid, str(path), pinned=False)
                self.loads += 1
            if mid in self._analysis:
                self._analysis.remove(mid)
            self._analysis.append(mid)
            while len(self._analysis) > ANALYSIS_LRU:
                old = self._analysis.pop(0)
                pins = getattr(loc, "_lru", {})          # LocalInference: id -> pinned
                if old in loc.loaded and not pins.get(old, True):   # unpinned: ours to drop
                    loc.remove_model(old)
            return mid

    def __call__(self, name: str, temperature: float | None = None) -> NNAgent:
        """The Agent for slot controller 'agent:<name>' (loads + pins once)."""
        mid, path = self._resolve(name)
        with self._lock:
            loc = self.local
            if mid not in loc.loaded:
                loc.add_model(mid, str(path), pinned=True)
                self.loads += 1
                n = sum(1 for m in loc.loaded)
                if n > self.max_models:
                    log.warning("AgentBackend: %d pinned models > max_models %d (memory)",
                                n, self.max_models)
            else:
                loc.pin(mid)
        t = None if temperature is None else float(temperature)
        if t is not None and t < 0:
            raise PlayError("bad_request", f"temperature must be >= 0, got {t}",
                            {"field": "temperatures"})
        return NNAgent(self.gm, mid, temperature=t if t else 1.0, greedy=t == 0.0,
                       agent_id=f"agent:{mid}")


__all__ = ["AgentBackend", "game_schema_hash", "PER_RUN"]

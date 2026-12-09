"""metrics.jsonl events, text logging and perf counters.

One writer per run: the stage parent. Child processes call log() in BUFFER
mode; the runtime drains their buffers over its connections and the parent
ingest()s them. Human summaries and the cycle report are built from the
event stream later.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from bgrl.core.io import ensure_dir, with_retry

KINDS = ("step", "epoch", "round", "eval", "event")


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.generic):
        return _jsonable(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None if math.isnan(x) else ("inf" if x > 0 else "-inf")
    return x


class MetricsWriter:
    """Appends one JSON line per event; flushed per line so a crash loses
    at most the event being written."""

    def __init__(self, path: str | os.PathLike, stage: str = ""):
        self.path = Path(path)
        self.stage = stage
        ensure_dir(self.path.parent)

    def write(self, kind: str, step: int | None, fields: dict[str, Any],
              *, ts: float | None = None, pid: int | None = None,
              stage: str | None = None) -> None:
        rec = {"kind": kind, "step": step,
               "ts": time.time() if ts is None else ts,
               "pid": os.getpid() if pid is None else pid,
               "stage": self.stage if stage is None else stage}
        rec.update(_jsonable(fields))
        line = json.dumps(rec, sort_keys=True, allow_nan=False) + "\n"

        def _append() -> None:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
        with_retry(_append, what=f"append {self.path}")


_writer: MetricsWriter | None = None
_buffer: list[dict[str, Any]] = []
_stage = ""
_worker: str | None = None


def configure(path: str | os.PathLike | None = None, stage: str = "",
              worker: str | int | None = None) -> None:
    """path=None -> BUFFER mode (children); else this process writes."""
    global _writer, _stage, _worker
    _stage, _worker = stage, None if worker is None else str(worker)
    _writer = None if path is None else MetricsWriter(path, stage)


def log(kind: str, step: int | None = None, **fields: Any) -> None:
    if kind not in KINDS:
        raise ValueError(f"metrics kind {kind!r} not in {KINDS}")
    if _worker is not None:
        fields.setdefault("worker", _worker)
    if _writer is not None:
        _writer.write(kind, step, fields)
    else:
        _buffer.append({"kind": kind, "step": step, "ts": time.time(),
                        "pid": os.getpid(), "stage": _stage,
                        **_jsonable(fields)})


def drain() -> list[dict[str, Any]]:
    """Children: take (and clear) the buffered events."""
    out = list(_buffer)
    _buffer.clear()
    return out


def ingest(events: list[dict[str, Any]]) -> None:
    """Parent: write events drained from a child, keeping their ts/pid."""
    if _writer is None:
        raise RuntimeError("ingest() needs a configured writer (parent only)")
    for ev in events:
        ev = dict(ev)
        kind, step = ev.pop("kind"), ev.pop("step", None)
        _writer.write(kind, step, ev, ts=ev.pop("ts", None),
                      pid=ev.pop("pid", None), stage=ev.pop("stage", None))


def setup_logging(stage: str, worker: str | int | None = None,
                  level: int = logging.INFO) -> None:
    tag = f"{stage}/{os.getpid()}" + (f"/{worker}" if worker is not None else "")
    fmt = f"%(asctime)s [{tag}] %(levelname)s %(message)s"
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(fmt))
    root.addHandler(handler)
    root.setLevel(level)


_NBINS = 64


class PerfCounters:
    """perf_counter_ns accumulators with a log2-ns histogram per name.
    Timers wrap work only; GPU empty_cache calls get their own name and are
    never inside a forward timer."""

    def __init__(self) -> None:
        self._d: dict[str, dict[str, Any]] = {}

    def _slot(self, name: str) -> dict[str, Any]:
        s = self._d.get(name)
        if s is None:
            s = self._d[name] = {"calls": 0, "total_ns": 0, "max_ns": 0,
                                 "hist": [0] * _NBINS}
        return s

    def add(self, name: str, ns: int) -> None:
        s = self._slot(name)
        ns = max(int(ns), 0)
        s["calls"] += 1
        s["total_ns"] += ns
        s["max_ns"] = max(s["max_ns"], ns)
        s["hist"][min(ns.bit_length(), _NBINS - 1)] += 1

    def count(self, name: str, n: int = 1) -> None:
        s = self._slot(name)
        s["calls"] += n

    @contextmanager
    def timer(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter_ns()
        try:
            yield
        finally:
            self.add(name, time.perf_counter_ns() - t0)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return {k: {**v, "hist": list(v["hist"])} for k, v in self._d.items()}

    def merge(self, snap: dict[str, dict[str, Any]]) -> None:
        for name, o in snap.items():
            s = self._slot(name)
            s["calls"] += o["calls"]
            s["total_ns"] += o["total_ns"]
            s["max_ns"] = max(s["max_ns"], o["max_ns"])
            s["hist"] = [a + b for a, b in zip(s["hist"], o["hist"])]

    def reset(self) -> None:
        self._d.clear()

    def percentile(self, name: str, q: float) -> int:
        """Upper edge (ns) of the log2 bin holding the q-th percentile."""
        s = self._d.get(name)
        if not s or not sum(s["hist"]):
            return 0
        target = q / 100.0 * sum(s["hist"])
        acc = 0
        for b, c in enumerate(s["hist"]):
            acc += c
            if acc >= target and c:
                return (1 << b) - 1 if b else 0
        return s["max_ns"]


PERF = PerfCounters()

__all__ = ["KINDS", "MetricsWriter", "configure", "log", "drain", "ingest",
           "setup_logging", "PerfCounters", "PERF"]

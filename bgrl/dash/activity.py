"""When was a run last active, and how long do its cycles take?

Two facts read from the run's files, with no judgement on top: the dashboard
does not guess whether a run is running, stalled or finished.

  age_s      seconds since the last activity = the newest of: the last
             event's ts, the metrics log's mtime, the newest stage log's
             mtime (None: no activity yet)
  cadence_s  the typical cycle length: the median of the last 10 cycle
             durations, from round-event times (None with fewer than 2)
Torch-free.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def cadence(fold: Any, window: int = 10) -> float | None:
    """Median seconds between consecutive cycles' round events (last
    `window` gaps); None with fewer than 2 rounds."""
    ts = [s["round"].get("ts") for _c, s in sorted(fold.state().items())
          if s.get("round") and isinstance(s["round"].get("ts"), (int, float))]
    gaps = np.diff(ts)[-window:]
    gaps = gaps[gaps > 0]
    return float(np.median(gaps)) if gaps.size else None


def _last_ts(fold: Any) -> float | None:
    ts = [e.get("ts") for e in fold.timeline if isinstance(e.get("ts"), (int, float))]
    for _c, s in fold.state().items():
        for ev in [s.get("round"), *(s.get("epochs") or []), s.get("eval"),
                   *(s.get("gpu") or []), *(s.get("alarms") or [])]:
            if ev and isinstance(ev.get("ts"), (int, float)):
                ts.append(ev["ts"])
    return max(ts) if ts else None


def activity(fold: Any, *, now: float, metrics_mtime: float | None = None,
             logs_mtime: float | None = None) -> dict[str, float | None]:
    """{'age_s', 'cadence_s'} (module docstring)."""
    acts = [x for x in (_last_ts(fold), metrics_mtime, logs_mtime) if x is not None]
    return {"age_s": max(0.0, now - max(acts)) if acts else None, "cadence_s": cadence(fold)}


__all__ = ["activity", "cadence"]

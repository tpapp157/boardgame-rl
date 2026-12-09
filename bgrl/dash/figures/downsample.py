"""Largest-Triangle-Three-Buckets downsampling (Steinarsson 2013): keeps the
visual shape of a long series (peaks and troughs) at a fixed point budget.
numpy only."""

from __future__ import annotations

from typing import Sequence

import numpy as np

THRESHOLD = 2000             # series longer than this are downsampled


def lttb(x: Sequence[float], y: Sequence[float], n_out: int = THRESHOLD) -> np.ndarray:
    """Indices (sorted, first and last included) of at most n_out points.
    Non-finite y values are skipped. Returns every index when the series
    is already short enough."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    ok = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    n = len(ok)
    if n_out >= n or n_out < 3:
        return ok
    xs, ys = x[ok], y[ok]
    out = np.empty(n_out, np.int64)
    out[0], out[-1] = 0, n - 1
    edges = np.linspace(1, n - 1, n_out - 1)          # n_out - 2 buckets over 1..n-2
    a = 0
    for i in range(n_out - 2):
        lo, hi = int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1]))
        nlo = hi
        nhi = max(nlo + 1, int(edges[i + 2]) if i + 2 < len(edges) else n)
        nhi = min(nhi, n)
        cx, cy = xs[nlo:nhi].mean(), ys[nlo:nhi].mean()
        bx, by = xs[lo:hi], ys[lo:hi]
        area = np.abs((xs[a] - cx) * (by - ys[a]) - (xs[a] - bx) * (cy - ys[a]))
        a = lo + int(np.argmax(area))
        out[i + 1] = a
    return ok[out]


__all__ = ["lttb", "THRESHOLD"]

"""Balanced row sampling: draw rare kinds of decision more often.

A stratum is a kind of decision: (phase, chosen head), with by_seat also the
seat. sampling.plan_draws first makes its usual uniform draw. With balance on,
a second pass replaces rows of that draw, inside each cap pool (a game, or a
seat of a game):

  * the rows picked as value rows stay, so the value sample is the uniform one;
  * the other policy rows are drawn again, rare strata more often;
  * every step gets the weight uniform count / balanced count (both expected),
    so a weighted sum over the new rows has the expectation of a plain sum over
    the uniform draw.

The number of rows per pool does not change, so caps, the shortfall ladder and
the self-play quota do not either. Numpy only.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from bgrl.core.errors import ConfigError

MODES = ("off", "log", "temperature", "inverse")
VALUE_ROWS = ("uniform", "balanced")


@dataclass(frozen=True)
class BalanceSpec:
    mode: str = "off"
    n0: float = 1.0                   # log: rows per seat-game
    tau: float = 0.5                  # temperature: 0 = natural mix, 1 = inverse
    by_seat: bool = False
    min_rows: int = 8
    weight_cap: float | None = None
    value_rows: str = "uniform"

    def __post_init__(self):
        if self.mode not in MODES:
            raise ConfigError(f"balance.mode {self.mode!r} not in {MODES}")
        if self.value_rows not in VALUE_ROWS:
            raise ConfigError(f"balance.value_rows {self.value_rows!r} not in {VALUE_ROWS}")
        if not (math.isfinite(self.n0) and self.n0 > 0):
            raise ConfigError(f"balance.n0 must be > 0, got {self.n0!r}")
        if not 0 <= self.tau <= 1:
            raise ConfigError(f"balance.tau must be in [0, 1], got {self.tau!r}")
        if self.min_rows < 0:
            raise ConfigError(f"balance.min_rows must be >= 0, got {self.min_rows!r}")
        if self.weight_cap is not None and not self.weight_cap >= 1:
            raise ConfigError(f"balance.weight_cap must be >= 1 or None, got {self.weight_cap!r}")

    @classmethod
    def of(cls, x: Any) -> "BalanceSpec":
        """From a spec, a mapping (missing keys: defaults) or None (off)."""
        if isinstance(x, cls):
            return x
        d = dict(x or {})
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ConfigError(f"balance: unknown keys {sorted(unknown)}")
        return cls(**d)

    def describe(self) -> str:
        knob = {"log": f", n0 {self.n0:g}", "temperature": f", tau {self.tau:g}"}
        return self.mode + knob.get(self.mode, "")


def stratum_keys(steps: Mapping[str, np.ndarray], by_seat: bool) -> np.ndarray:
    """One int64 per step that encodes its stratum (see split_key)."""
    def col(name):
        return np.asarray(steps[name]).astype(np.int64)
    seat = col("player") + 1 if by_seat else 0
    return (col("phase") << 32) | (col("cell_head") << 16) | seat


def split_key(key: int) -> tuple[int, int, int | None]:
    """(phase, head, seat); seat None without by_seat."""
    key = int(key)
    seat = (key & 0xFFFF) - 1
    return key >> 32, (key >> 16) & 0xFFFF, None if seat < 0 else seat


def boosts(spec: BalanceSpec, rows: np.ndarray, seat_games: int) -> np.ndarray:
    """Target share / natural share per stratum, from its rows in the window.

    The target share is proportional to log(1 + f / n0), f^(1 - tau) or 1, with
    f = rows per seat-game, so it does not depend on the size of the window.
    A stratum with fewer than min_rows rows gets the lowest boost of the
    others: it never takes more than its natural share."""
    n = np.asarray(rows, np.float64)
    f = n / max(1, seat_games)
    if spec.mode == "log":
        target = np.log1p(f / spec.n0)
    elif spec.mode == "temperature":
        target = f ** (1.0 - spec.tau)
    elif spec.mode == "inverse":
        target = np.ones_like(f)
    else:
        target = f
    b = target / n
    small = n < spec.min_rows
    b[small] = b[~small].min() if (~small).any() else 1.0
    return b * n.sum() / (b * n).sum()


def _systematic(rng: np.random.Generator, pool: np.ndarray, q: np.ndarray, size: int
                ) -> np.ndarray:
    """`size` draws from pool with expected counts q (sum = size). Each item
    comes floor(q) or ceil(q) times, so nothing repeats more than it must."""
    order = rng.permutation(np.flatnonzero(q > 0))
    c = np.cumsum(q[order])
    at = np.searchsorted(c * (size / c[-1]), rng.random() + np.arange(size), side="right")
    return pool[order[np.minimum(at, order.size - 1)]]


def redraw(rng: np.random.Generator, pool: np.ndarray, drawn: np.ndarray, fixed: np.ndarray,
           klass: np.ndarray, boost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Balanced redraw inside one pool.

    pool    candidate steps. drawn: the uniform draw from them (may repeat).
    fixed   bool per drawn row: keep it (value rows).
    klass, boost  per pool step. The uniform draw must treat the steps of one
                  class alike; its counts per class are taken as given.
    Returns the new drawn rows (fixed ones in place) and a weight per pool step."""
    _, c = np.unique(klass, return_inverse=True)
    at = c[np.searchsorted(pool, drawn)]
    n = np.bincount(c)
    natural = (np.bincount(at, minlength=n.size) / n)[c]         # expected uniform count
    kept = (np.bincount(at[fixed], minlength=n.size) / n)[c]     # of those, the fixed rows
    size = int((~fixed).sum())
    want = natural * boost
    want *= drawn.size / want.sum()
    q = np.maximum(want - kept, 0.0)
    out = drawn.copy()
    if size:
        q *= size / q.sum()
        out[~fixed] = _systematic(rng, pool, q, size)
    else:
        q[:] = 0.0
    count = kept + q
    return out, np.divide(natural, count, out=np.zeros_like(count), where=count > 0)


__all__ = ["BalanceSpec", "stratum_keys", "split_key", "boosts", "redraw", "MODES", "VALUE_ROWS"]

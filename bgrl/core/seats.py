"""Cyclic relative-seat canonicalisation.

Encoders see seats RELATIVE to the acting player: slot 0 is the player to
act, slot j the j-th seat after it. This module is the one place the
rotation is applied and undone.
"""

from __future__ import annotations

import numpy as np


def to_relative(seat: int, player: int, n: int) -> int:
    return (seat - player) % n


def to_absolute(slot: int, player: int, n: int) -> int:
    return (player + slot) % n


def seat_map(player: int, n: int) -> list[int]:
    """slot j -> absolute seat."""
    return [to_absolute(j, player, n) for j in range(n)]


def rotate_to_relative(arr_abs: np.ndarray, player: int, axis: int = 0) -> np.ndarray:
    """Reorder a per-seat array (length n on `axis`) so index j holds the
    seat at relative slot j."""
    return np.roll(np.asarray(arr_abs), -player, axis=axis)


def rotate_to_absolute(arr_rel: np.ndarray, player: int, axis: int = 0) -> np.ndarray:
    return np.roll(np.asarray(arr_rel), player, axis=axis)


def offset_features(player: int, n: int, max_seats: int) -> np.ndarray:
    """(max_seats, 2) float32: per relative slot [is_live, slot / (max_seats-1)].
    Independent of `player` by construction (the encoding is relative);
    the argument is kept for call-site symmetry."""
    del player
    if not 1 <= n <= max_seats:
        raise ValueError(f"n={n} outside 1..{max_seats}")
    j = np.arange(max_seats)
    return np.stack([(j < n).astype(np.float32),
                     (j / max(max_seats - 1, 1)).astype(np.float32)], axis=1)


def seat_head_mask(n: int, max_seats: int) -> np.ndarray:
    """bool (max_seats - 1,): seat-head cell c targets relative slot c + 1,
    which is live iff c + 1 < n."""
    return np.arange(1, max_seats) < n


def seat_cell_to_absolute(cell_flat: int, player: int, n: int) -> int:
    if not 0 <= cell_flat < n - 1:
        raise ValueError(f"seat cell {cell_flat} not live for n={n}")
    return to_absolute(cell_flat + 1, player, n)


def absolute_to_seat_cell(seat: int, player: int, n: int) -> int:
    slot = to_relative(seat, player, n)
    if slot == 0:
        raise ValueError("a seat head cannot target the acting player")
    return slot - 1


__all__ = ["to_relative", "to_absolute", "seat_map", "rotate_to_relative",
           "rotate_to_absolute", "offset_features", "seat_head_mask",
           "seat_cell_to_absolute", "absolute_to_seat_cell"]

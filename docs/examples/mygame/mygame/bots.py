"""Scripted players for mygame. A bot is a function (state, rng) -> move."""

from __future__ import annotations

from typing import Any

import numpy as np

from mygame.engine import State


def high_bot(state: State, rng: np.random.Generator) -> Any:
    """Play the highest card onto the open pile with the largest prize."""
    del rng
    plays = [m for m in state.legal_moves() if m[0] == "play"]
    if not plays:
        return state.legal_moves()[0]
    return max(plays, key=lambda m: (m[1], state.prizes[m[2]], -m[2]))

"""A Goofspiel variant that shuffles its prize deck with the GLOBAL numpy
generator (breaks C-rng; conformance T2 must catch it). Kept in its own file
because T2 scans the game's whole source file."""

from __future__ import annotations

import numpy as np

from fixtures.conformance_fakes import _module
from bgrl.games import goofspiel as G


def new_state_globalrand(spec, seed, cfg=None):
    s = G.GoofspielState(spec, seed)
    s.prizes = [int(x) + 1 for x in np.random.permutation(s.n_cards)]   # BUG: global rng
    return s


GLOBALRAND = _module("fake_globalrand", new_state_globalrand)

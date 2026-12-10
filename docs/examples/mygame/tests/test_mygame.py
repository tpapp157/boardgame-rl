"""mygame's own tests: the conformance kit, plus a few rules checks."""

import pytest

from bgrl.testing import conformance as C
from mygame.engine import new_state


@pytest.mark.parametrize("game,check", C.pytest_cases("mygame.game:GAME"))
def test_conformance(game, check):
    r = C.run_check(game, check, C.KitConfig(games=20))
    assert r.passed, r.details


def test_a_full_pile_is_decided():
    s = new_state({"num_players": 2, "piles": 1, "pile_size": 2}, seed=0)
    prize = s.prizes[0]
    a = max(s.hands[0])
    s.apply(("play", a, 0))
    b = min(s.hands[1])
    s.apply(("play", b, 0))
    assert s.piles[0] == []
    if a > b:
        assert s.scores[0] == prize
    elif a < b:
        assert s.scores[1] == prize


def test_hidden_hands_are_redrawn():
    import numpy as np
    s = new_state({"num_players": 3}, seed=1)
    seen = {tuple(sorted(new.hands[1].elements()))
            for new in (s.resample_hidden(0, np.random.default_rng(i)) for i in range(20))}
    assert len(seen) > 1
    assert all(s.resample_hidden(0, np.random.default_rng(i)).hands[0] == s.hands[0]
               for i in range(5))

"""Run colours: assigned on first selection from the slots free in that
selection, remembered as a preference, unique within any selection; unselected runs are grey."""

import itertools

from bgrl.dash import colours, theme
from bgrl.dash.figures import base

RUNS = [f"run{i}" for i in range(7)]


def test_colours_unique_within_selection():
    prefs: dict[str, int] = {}
    # walk many selections in sequence, recording preferences like the server
    for sel in itertools.permutations(RUNS, 4):
        slots, new = colours.assign(list(sel), prefs)
        assert sorted(slots.values()) == [0, 1, 2, 3], sel        # unique, all 4 used
        assert list(slots) == list(sel)
        prefs.update(new)
    # 7 runs, 4 slots: preferences collide, selections never do
    assert len(prefs) == 7 and len(set(prefs.values())) <= 4


def test_colour_preference_kept_when_free():
    slots, new = colours.assign(["a"], {})
    assert slots == {"a": 0} and new == {"a": 0}
    prefs = {"a": 2, "b": 2}
    slots, new = colours.assign(["b", "c"], prefs)
    assert slots["b"] == 2 and slots["c"] == 0 and new == {"c": 0}
    # a and b both prefer 2: the first in the selection wins, the other moves
    # for this selection only -- its preference is not overwritten
    slots, new = colours.assign(["a", "b"], prefs)
    assert slots == {"a": 2, "b": 0} and new == {}
    slots, _ = colours.assign(["b"], prefs)
    assert slots == {"b": 2}                                     # back when free again
    # at most 4 selected; duplicates and blanks ignored
    slots, _ = colours.assign(["a", "a", "", "b", "c", "d", "e"], {})
    assert list(slots) == ["a", "b", "c", "d"]
    # a bad stored value is ignored, not trusted
    assert colours.assign(["a"], {"a": 9})[0] == {"a": 0}
    assert colours.assign(["a"], {"a": True})[0] == {"a": 0}


def test_styles_follow_the_selection_not_the_drawn_runs():
    t = theme.tokens()
    sel = ["x", "y", "z"]
    prefs = {"z": 0}
    # a figure drawing only 'y' (Cycling's focus run) colours it as in the selection
    st = base.run_styles(["y"], sel, slots=prefs)
    assert st["y"].colour == t["runs"][colours.assign(sel, prefs)[0]["y"]]
    # runs outside the selection are grey context lines
    st = base.run_styles(["y", "w"], sel, slots=prefs)
    assert st["w"].colour == t["context"] and not st["w"].highlighted

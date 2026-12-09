"""Run colours.

A run's colour is assigned when it is first SELECTED (1-4 highlighted runs)
from the slots free in the current selection, remembered as a PREFERENCE
(dash.json run_colours: run -> slot), and unique within any selection.
Unselected runs are grey everywhere.

assign(selection, prefs) walks the selection in order: a run whose
preferred slot is still free in this selection takes it; the others take
the lowest free slot. A run without a preference records the slot it got
(new_prefs); an existing preference is never overwritten, so a run gets
its colour back whenever that slot is free again. Pure and deterministic:
the run bar, the Runs view and every figure of one selection agree.
Torch-free.
"""

from __future__ import annotations

from typing import Mapping, Sequence

MAX_SELECTED = 4                 # highlighted runs at once


def assign(selection: Sequence[str], prefs: Mapping[str, int] | None,
           n_slots: int = 4) -> tuple[dict[str, int], dict[str, int]]:
    """(slot per selected run, preferences to record). Runs past
    MAX_SELECTED (and duplicates) are not selected and get no slot."""
    sel = list(dict.fromkeys(r for r in selection if r))[:min(MAX_SELECTED, n_slots)]
    prefs = dict(prefs or {})
    used: set[int] = set()
    out: dict[str, int] = {}
    for r in sel:                                    # preferences first, in order
        p = prefs.get(r)
        if isinstance(p, int) and not isinstance(p, bool) and 0 <= p < n_slots \
                and p not in used:
            out[r] = p
            used.add(p)
    for r in sel:
        if r not in out:
            free = next(i for i in range(n_slots) if i not in used)
            out[r] = free
            used.add(free)
    new = {r: s for r, s in out.items() if not isinstance(prefs.get(r), int)}
    return {r: out[r] for r in sel}, new


__all__ = ["assign", "MAX_SELECTED"]

"""The text fallback and its golden files."""

import pytest

from bgrl.play.textview import render_board, render_text
from bgrl.play.types import Awaiting, LegalMoveView, Over, Snapshot
from fixtures import golden_text

CASES = golden_text.cases()


@pytest.mark.parametrize("case", sorted(CASES))
def test_text_golden(case):
    p = golden_text.path(case)
    assert p.exists(), f"missing golden file {p}; run python -I tools/update_golden.py --update"
    assert CASES[case] == p.read_text(encoding="utf-8"), \
        f"text for {case} changed; review and run python -I tools/update_golden.py --update"


def test_golden_hides_pending_bid():
    assert "P0 acts in bid" in CASES["pending_bid_seat1"]
    assert "P0: Bid" not in CASES["pending_bid_seat1"]
    assert "P0: Bid 3" in CASES["pending_bid_seat0"]
    curtain = CASES["curtain_hotseat"]
    assert "CURTAIN" in curtain and "hand" not in curtain and "legal moves" not in curtain
    assert "events" not in CASES["start_spectator"] and "private" not in CASES["start_spectator"]


def _snap(view, legal=(), **kw):
    base = dict(version=1, history_epoch=0, ply=2, head_ply=2, play_mode="normal",
                spoiled=False, curtain=False, game="toy", spec_summary="default",
                seed_fingerprint=None, turn=1, turn_unit="turn", phase="main", prompt="go",
                acting_seat=0, awaiting=Awaiting("external", (0,)), slots=(),
                playback=__import__("bgrl.play.types", fromlist=["Playback"]).Playback(),
                device="cpu", view=view, legal=tuple(legal), since_my_turn=(), undo_depth=0,
                over=None, text_format_version=1)
    base.update(kw)
    return Snapshot(**base)


def test_view_conventions_rendered():
    view = {"players": [{"seat": 0, "label": "A", "score": 3}, {"seat": 1, "label": "B"}],
            "columns": ["label", "seat"],
            "public": {"deck": 10, "piles": {"red": [1, 2], "blue": []}},
            "_grid": {"rows": 2, "cols": 3, "cells": [["x", ".", "o"], [".", "x", "."]],
                      "row_labels": ["1", "2"], "col_labels": ["a", "b", "c"]},
            "_table": {"columns": ["c", "n"], "rows": [["red", 2], ["blue", 0]]},
            "_cards": ["R3", "B5"], "extra": {"note": "hi"}}
    lines = render_board(view)
    text = "\n".join(lines)
    assert lines[1].split() == ["label", "seat", "score"]
    assert "piles.red" in text and "[1, 2]" in text
    assert "  a b c" in text and "1 x . o" in text
    assert "cards: R3, B5" in text and "extra.note  hi" in text
    legal = [LegalMoveView("m0", 1, "n1", "Play one", "main", hints={"blocks_undo": True}),
             LegalMoveView("m1", 2, "Draw", "Draw", "draw")]
    t = render_text(_snap(view, legal, play_mode="diagnostic", viewing_past=True,
                          over=Over({"win": (1.0, 0.0)}, reason="resign:1")), branched=True)
    assert "flags: PAST DIAGNOSTIC BRANCHED" in t
    assert "[m0] n1  Play one  (cannot be undone)" in t and "[m1] Draw" in t
    assert "game over (resign:1): win [1, 0]" in t
    assert t.endswith("\n")

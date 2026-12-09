"""Overlay primitives on anchor geometry."""

import xml.etree.ElementTree as ET

import pytest

from bgrl.render import svg as S
from bgrl.render.output import Anchor
from bgrl.render.overlay import Overlay, draw_legend, draw_overlay, style_color

A = {"a": Anchor.from_bbox(10, 10, 40, 60), "b": Anchor.from_bbox(100, 10, 40, 60),
     "h": Anchor.from_bbox(0, 0, 30, 30, hit_path="M0,0 L30,0 L15,30 Z")}


def test_unknown_style_rejected():
    for bad in ({"highlight": {"a": "pink"}}, {"arrows": [("a", "b", "seat:x")]}):
        with pytest.raises(ValueError):
            Overlay(**bad)
    with pytest.raises(ValueError):
        Overlay(scale="rainbow")
    with pytest.raises(ValueError):
        Overlay(heat={"a": float("nan")})
    assert style_color("seat:1") == "#d55e00"


def test_missing_anchor_skipped_and_counted():
    s = S.Svg(200, 100)
    ov = Overlay(highlight={"a": "good", "zz": "bad"}, arrows=[("a", "nope", "accent")],
                 badges={"b": "3"}, heat={"h": 0.7, "gone": 0.1})
    with s.layer("overlay"):
        st = draw_overlay(s, A, ov)
    assert st.drawn == 3 and st.skipped == 3
    assert sorted(st.missing) == ["gone", "nope", "zz"]
    root = ET.fromstring(s.tostring())
    assert {el.tag.split("}")[1] for el in root.iter()} <= S.ELEMENTS


def test_every_style_draws_and_roundtrips():
    s = S.Svg(200, 100)
    styles = ["good", "bad", "neutral", "accent", "hatch", "selected", "legal", "seat:3"]
    for st in styles:
        ov = Overlay(highlight={"a": st}, arrows=[("a", "b", st)])
        assert draw_overlay(s, A, ov).drawn == 2
        assert Overlay.from_json(ov.to_json()) == ov
    assert draw_overlay(s, A, Overlay(heat={"a": 1.0}), skip=("heat",)).drawn == 0
    draw_legend(s, 0, 80, "diverging", "value")
    ET.fromstring(s.tostring())


def test_merged_top_wins():
    a = Overlay(highlight={"a": "legal"}, heat={"a": 0.1})
    b = Overlay(highlight={"a": "selected"}, scale="diverging", heat={"b": 0.9})
    m = a.merged(b)
    assert m.highlight == {"a": "selected"} and m.scale == "diverging"
    assert m.heat == {"a": 0.1, "b": 0.9}


def test_faint_heat_is_not_drawn_unless_flat():
    ov = Overlay(heat={"a": 0.004, "b": 0.5, "zz": 0.004})
    st = draw_overlay(S.Svg(200, 100), A, ov)
    assert (st.drawn, st.faint, st.skipped) == (1, 1, 1)
    st = draw_overlay(S.Svg(200, 100), A, ov, heat_style="flat")
    assert (st.drawn, st.faint, st.skipped) == (2, 0, 1)

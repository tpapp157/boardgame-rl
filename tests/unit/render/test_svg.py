"""Svg builder, bundled font metrics, anchors, canonical form."""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

from bgrl.render import svg as S
from bgrl.render.output import Anchor, RenderOutput, ViewSpec

NS = "{http://www.w3.org/2000/svg}"


def test_text_width_matches_fonttools():
    ttlib = pytest.importorskip("fontTools.ttLib")
    for bold in (False, True):
        f = ttlib.TTFont(S.font_path(bold))
        cmap, hmtx, upm = f.getBestCmap(), f["hmtx"], f["head"].unitsPerEm
        for s in ("Card Game", "Play 7 of Blue — wager ×2", "WWWiii 0123 ★♠", "é ß ø"):
            ref = sum(hmtx[cmap[ord(c)]][0] for c in s) * 14.0 / upm
            assert S.text_width(s, 14, bold) == pytest.approx(ref, rel=0.005)


def _built():
    s = S.Svg(200, 100)
    with s.layer("static"):
        s.rect(0, 0, 200, 100, fill="#ffffff")
        with s.group(10, 20):
            s.anchor("card:a")
            s.rect(5, 5, 30, 40, fill=(200, 10, 10), stroke="#000000")
            with s.group(50, 0):
                s.anchor("card:b", hit_path=[(0, 0), (10, 0), (10, 10)])
                s.circle(10, 10, 5, fill="#00ff00")
        s.add_anchor("zone", (100, 60, 20, 20))
        s.text("Hi & <you>", 100, 10, px=12, anchor="ct")
    with s.layer("dynamic"):
        s.dashed([(0, 90), (200, 90)], "#333333")
        s.path("M0,0 L5,5 Z", fill="#000000")
    return s


def test_anchor_geometry_with_groups():
    a = _built().get_anchors()
    assert a["card:a"].bbox == (15, 25, 30, 40)
    assert a["card:a"].center == (30, 45)
    assert a["card:b"].bbox == (65, 25, 10, 10)
    assert a["card:b"].hit_path == "M60,20 L70,20 L70,30 Z"
    assert a["zone"].bbox == (100, 60, 20, 20)
    out = _built().tostring()
    assert out.count('data-anchor="card:a"') == 1 and 'data-anchor="zone"' not in out


def test_canonical_stable():
    a, b = _built().tostring(), _built().tostring()
    assert S.canonical(a) == S.canonical(b)
    assert S.canonical("<g>\n  <!-- x --> <rect/>\n</g>") == "<g><rect/></g>"


def test_subset_only():
    root = ET.fromstring(_built().tostring())
    tags = {el.tag.replace(NS, "") for el in root.iter()}
    assert tags <= S.ELEMENTS, tags
    layers = [g.get("id") for g in root if g.tag == NS + "g"]
    assert layers == ["bgrl-static", "bgrl-dynamic"]
    assert root.find(f".//{NS}text").text == "Hi & <you>"
    assert all(el.get("stroke-dasharray") is None for el in root.iter())


def test_anchor_errors():
    s = S.Svg(10, 10)
    s.anchor("x")
    with pytest.raises(ValueError, match="no element"):
        s.anchor("y")
    s.rect(0, 0, 1, 1)
    with pytest.raises(ValueError, match="duplicate"):
        s.anchor("x")
    with pytest.raises(ValueError):
        s.text("a", 0, 0, anchor="zz")
    with pytest.raises(ValueError):
        with s.layer("bogus"):
            pass
    with pytest.raises(ValueError):
        S.hex_color("red")
    with s.group(3, 3):
        s.anchor("p", path="M0,0 Z")
        with pytest.raises(ValueError, match="translated"):
            s.rect(0, 0, 1, 1)


def test_text_anchoring_and_truncation():
    s = S.Svg(100, 30)
    w = s.text("A very long label indeed", 0, 0, px=10, max_w=50)
    assert w <= 50
    assert ".." in s.parts[-1]
    s.anchor("t")
    s.text("abc", 50, 10, px=10, anchor="rb")
    b = s.get_anchors()["t"].bbox
    assert b[0] + b[2] == pytest.approx(50, abs=0.01)
    assert b[1] + b[3] == pytest.approx(10, abs=0.01)


def test_output_types_roundtrip():
    a = Anchor.from_bbox(1, 2, 3, 4, hit_path="M0,0 Z", z=2)
    assert Anchor.from_json(a.to_json()) == a
    r = RenderOutput("png", b"\x89PNG..", 10, 20, {"a": a}, ("legal",))
    assert RenderOutput.from_json(r.to_json()) == r
    v = ViewSpec(viewer={"kind": "seat", "seats": [1]}, box=(300, 200))
    assert ViewSpec.from_json(v.to_json()) == v and v.seats == (1,)
    assert v.key() == ViewSpec.from_json(v.to_json()).key()
    with pytest.raises(ValueError):
        ViewSpec(chrome="nope")
    with pytest.raises(ValueError):
        RenderOutput("svg", b"x", 1, 1)


def test_render_imports_no_play_or_torch():
    code = ("import sys, bgrl.render, bgrl.render.svg, bgrl.render.output; "
            "bad=[m for m in ('torch','bgrl.play','fitz','scipy') if m in sys.modules]; "
            "print(bad)")
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}, check=True)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr

"""Rasterize, glyph-outline text, render cache."""

import io

import numpy as np
import pytest

from bgrl.render.cache import RenderCache
from bgrl.render.svg import Svg, text_width

fitz = pytest.importorskip("fitz")
Image = pytest.importorskip("PIL.Image")
pytest.importorskip("fontTools")

from bgrl.render.raster import png_size, rasterize, text_to_paths  # noqa: E402


def _svg(s="A card game on the table", bold=False, w=700, h=60):
    v = Svg(w, h)
    v.rect(0, 0, w, h, fill="#ffffff")
    v.anchor("label")
    v.text(s, 10, 10, px=32, bold=bold)
    return v.tostring()


@pytest.mark.parametrize("scale", [1.0, 1.5, 2.0])
def test_png_size_is_svg_size_times_scale(scale):
    png = rasterize(_svg(w=301, h=77), scale)
    assert png_size(png) == (round(301 * scale), round(77 * scale))


def _ink_width(png):
    a = np.asarray(Image.open(io.BytesIO(png)).convert("L"))
    cols = np.flatnonzero((a < 128).any(axis=0))
    return cols[-1] - cols[0] + 1


@pytest.mark.parametrize("bold", [False, True])
@pytest.mark.parametrize("s", ["A card game on the table", "Play 7 of Blue", "0123456789"])
def test_raster_text_width_matches_metrics(s, bold):
    w = _ink_width(rasterize(_svg(s, bold)))
    assert w == pytest.approx(text_width(s, 32, bold), rel=0.03)


@pytest.mark.parametrize("px", [10, 13, 17])
def test_small_text_scale_is_exact(px):
    """The glyph matrix needs more than 2 decimals: with 2, 13 px text draws
    at 0.01 (1.6x too big) and 10 px text at 0 (invisible)."""
    s = "Card Game 0123"
    v = Svg(300, 40)
    v.rect(0, 0, 300, 40, fill="#ffffff")
    v.text(s, 5, 10, px=px)
    w = _ink_width(rasterize(v.tostring(), 4.0)) / 4.0
    assert w == pytest.approx(text_width(s, px), rel=0.04)


def test_outline_keeps_anchor_and_fill():
    out = text_to_paths(_svg())
    assert "<text" not in out and 'data-anchor="label"' in out and "<path" in out
    assert text_to_paths('<text x="0" y="0" font-size="10" fill="#000000">a &amp; b</text>'
                         ).count("<path") == 3                 # a, &, b (space empty)


def test_cache_hits_and_eviction():
    c = RenderCache(size=2)
    calls = []

    def mk(k):
        return lambda: calls.append(k) or k

    assert c.get(("s", 1), mk(1)) == 1
    assert c.get(("s", 1), mk(1)) == 1
    c.get(("s", 2), mk(2))
    c.get(("s", 3), mk(3))                      # evicts ("s", 1)
    c.get(("s", 1), mk(1))
    assert calls == [1, 2, 3, 1]
    assert c.stats() == {"hits": 1, "misses": 4, "size": 2}
    assert c.drop(lambda k: k[0] == "s") == 2 and len(c) == 0

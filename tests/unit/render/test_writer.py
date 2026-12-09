"""PaletteWriter (palette-stable indexed PNG / GIF)."""

import io

import numpy as np
import pytest

from bgrl.render import theme as T
from bgrl.render.frame import compose
from bgrl.render.panels import EventLine, EventsVM, HeaderVM, ValueSeries, ValueVM, policy_vm
from bgrl.render.svg import Svg
from bgrl.render.writer import PaletteWriter, exact_fraction, theme_colors, to_rgb

Image = pytest.importorskip("PIL.Image")
pytest.importorskip("fitz")

GAME_PALETTE = ("#f3d34a", "#4f8fdc", "#58b26a", "#e0614e", "#9b6fd0")   # e.g. card suits


def _swatch_frame():
    """Every reserved colour as a solid block, plus antialiased text and a
    gradient (pixel volume the quantizer would otherwise favour)."""
    cols = theme_colors() + list(GAME_PALETTE)
    w, h = 40 * len(cols), 200
    s = Svg(w, h)
    for i, c in enumerate(cols):
        s.rect(40 * i, 0, 40, 40, fill=c)
    for i in range(64):
        s.rect(i * w / 64, 60, w / 64 + 1, 60, fill=T.mix("#202060", "#f0e0a0", i / 63))
    s.text("antialiased text 0123456789", 10, 140, px=22, fill=T.INK)
    from bgrl.render.raster import rasterize
    return rasterize(s.tostring()), cols


def _read(path):
    return np.asarray(Image.open(path).convert("RGB"))


def test_semantic_colours_round_trip_exactly(tmp_path):
    png, cols = _swatch_frame()
    w = PaletteWriter(semantic=GAME_PALETTE)
    p = w.write(png, tmp_path / "f.png")
    got = _read(p)
    assert Image.open(p).mode == "P"
    for i, c in enumerate(cols):
        block = got[5:35, 40 * i + 5:40 * i + 35].reshape(-1, 3)
        assert {tuple(x) for x in block} == {T.hex_rgb(c)}, c


def test_palette_is_fixed_across_frames(tmp_path):
    png, cols = _swatch_frame()
    w = PaletteWriter(semantic=GAME_PALETTE)
    w.write(png, tmp_path / "a.png")
    pal = w.palette.copy()
    # a second frame with different content keeps the palette and colours
    s = Svg(200, 60)
    s.rect(0, 0, 200, 60, fill=T.BAD)
    s.rect(100, 0, 100, 60, fill=GAME_PALETTE[1])
    from bgrl.render.raster import rasterize
    p = w.write(rasterize(s.tostring()), tmp_path / "b.png")
    assert np.array_equal(pal, w.palette)
    got = _read(p)
    assert tuple(got[30, 50]) == T.hex_rgb(T.BAD) and tuple(got[30, 150]) == T.hex_rgb(
        GAME_PALETTE[1])


def test_test_frame_mostly_exact(tmp_path):
    """>= 90% of pixels exact on a real composed frame."""
    vals = [0.5, 0.6, 0.4, 0.7]
    fr = compose(HeaderVM("goofspiel", 2, "bid", 4, ("PAST",), "replay", 12, 0), None,
                 [policy_vm([(f"bid {i}", 1 / (i + 2), i == 1) for i in range(6)], seat=0),
                  ValueVM((ValueSeries("win P0", tuple(vals), 0, vals[-1]),), 3, 12, chance=0.5),
                  EventsVM((EventLine("P1 bid", (("P1", 1),)),))])
    png = fr.png()
    w = PaletteWriter()
    p = w.write(png, tmp_path / "f.png")
    assert exact_fraction(png, Image.open(p)) >= 0.90
    assert p.stat().st_size < len(png)


def test_sequence_and_gif(tmp_path):
    from bgrl.render.raster import rasterize
    frames = []
    for c in (T.GOOD, T.BAD, GAME_PALETTE[0]):       # identical frames would be merged
        s = Svg(120, 40)
        s.rect(0, 0, 120, 40, fill=c)
        frames.append(rasterize(s.tostring()))
    w = PaletteWriter(semantic=GAME_PALETTE)
    paths = w.write_sequence(frames[:2], tmp_path / "seq")
    assert [p.name for p in paths] == ["frame_0000.png", "frame_0001.png"]
    g = w.write_gif(frames, tmp_path / "a.gif", duration_ms=100)
    im = Image.open(g)
    assert im.n_frames == 3
    for i, c in enumerate((T.GOOD, T.BAD, GAME_PALETTE[0])):
        im.seek(i)
        assert tuple(np.asarray(im.convert("RGB"))[20, 60]) == T.hex_rgb(c)


def test_inputs_and_validation():
    a = np.zeros((4, 5, 4), dtype=np.uint8)
    assert to_rgb(a).shape == (4, 5, 3)
    with pytest.raises(ValueError):
        to_rgb(np.zeros((4, 5)))
    with pytest.raises(ValueError):
        PaletteWriter(colors=1)
    buf = io.BytesIO()
    Image.new("RGB", (3, 3), (1, 2, 3)).save(buf, format="PNG")
    assert exact_fraction(buf.getvalue(), np.full((3, 3, 3), (1, 2, 3), np.uint8)) == 1.0
    assert len(PaletteWriter(colors=8).semantic) == 8

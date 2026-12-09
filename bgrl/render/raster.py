"""SVG -> PNG with PyMuPDF (imported lazily).

MuPDF does not load the bundled DejaVu face for SVG <text>, so its widths
drift from metrics.json. text_mode='outline' (the default) therefore
converts every <text> to glyph outlines (fontTools pens, the same TTF the
metrics come from) before rasterizing, so raster text matches
the browser and the measured layout.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from bgrl.render.svg import _face, esc, fnum, font_path

TEXT_MODES = ("outline", "native")
_TEXT = re.compile(r"<text ([^>]*)>(.*?)</text>", re.S)
_ATTR = re.compile(r'([a-zA-Z_:-]+)="([^"]*)"')


def _fitz() -> Any:
    try:
        import fitz  # PyMuPDF
    except ImportError as e:                                    # pragma: no cover
        raise ImportError("rasterize needs PyMuPDF (pip install bgrl[play])") from e
    return fitz


@lru_cache(maxsize=2)
def _glyphs(bold: bool) -> tuple[Any, dict[int, str], Any]:
    from fontTools.ttLib import TTFont
    f = TTFont(font_path(bold))
    return f.getGlyphSet(), f.getBestCmap(), f["hmtx"]


@lru_cache(maxsize=4096)
def _glyph_path(bold: bool, name: str) -> str:
    from fontTools.pens.svgPathPen import SVGPathPen
    gs, _, _ = _glyphs(bold)
    pen = SVGPathPen(gs)
    gs[name].draw(pen)
    return pen.getCommands()


def _unesc(s: str) -> str:
    return (s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
            .replace("&amp;", "&"))


def text_to_paths(svg: str) -> str:
    """Replace each <text> by a <g> of glyph <path>s at the same baseline,
    advances from the font (no kerning, as text_width)."""
    def repl(m: re.Match) -> str:
        attrs = dict(_ATTR.findall(m.group(1)))
        s = _unesc(m.group(2))
        bold = attrs.get("font-weight") == "bold"
        px = float(attrs.get("font-size", "13"))
        x, y = float(attrs.get("x", "0")), float(attrs.get("y", "0"))
        upm = _face(bold)[0]
        gs, cmap, hmtx = _glyphs(bold)
        k = px / upm
        # NOT fnum: its 2 decimals turn 13 px / 2048 upm into 0.01 (glyphs
        # 1.6x too big) and 10 px into 0 (invisible)
        ks = f"{k:.7f}".rstrip("0")
        keep = [f'fill="{attrs.get("fill", "#000000")}"']
        for a in ("opacity", "data-anchor"):
            if a in attrs:
                keep.append(f'{a}="{attrs[a]}"')
        parts = [f"<g {' '.join(keep)}>"]
        pen_x = 0.0
        for ch in s:
            name = cmap.get(ord(ch), ".notdef")
            d = _glyph_path(bold, name)
            if d:
                parts.append(f'<path transform="matrix({ks},0,0,-{ks},'
                             f'{fnum(x + pen_x * k)},{fnum(y)})" d="{esc(d)}"/>')
            pen_x += hmtx[name][0]
        parts.append("</g>")
        return "".join(parts)
    return _TEXT.sub(repl, svg)


def rasterize(svg: str, scale: float = 1.0, text_mode: str = "outline") -> bytes:
    """PNG bytes of `svg` at `scale` (devicePixelRatio); size = svg size x
    scale (rounded)."""
    if text_mode not in TEXT_MODES:
        raise ValueError(f"text_mode must be one of {TEXT_MODES}")
    fitz = _fitz()
    src = text_to_paths(svg) if text_mode == "outline" else svg
    doc = fitz.open(stream=src.encode("utf-8"), filetype="svg")
    try:
        page = doc[0]
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()


def png_size(png: bytes) -> tuple[int, int]:
    """(w, h) from a PNG header."""
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")


__all__ = ["rasterize", "text_to_paths", "png_size", "TEXT_MODES"]

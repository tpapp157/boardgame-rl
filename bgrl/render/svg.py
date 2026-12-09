"""SVG builder with anchors.

Only a strict subset that MuPDF and browsers draw alike is emitted (rect,
line, polygon, polyline, circle, path, text, translate groups, opacity;
dashes as explicit segments). Text metrics come from the BUNDLED DejaVu Sans
(fonts/metrics.json, tools/make_font_metrics.py), so measure, browser
(@font-face) and raster agree. Anchors record clickable geometry in frame
coordinates.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from bgrl.render.output import Anchor

FONT = "DejaVu Sans"
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
LAYERS = ("static", "dynamic", "overlay")
# the strict subset (test_subset_only)
ELEMENTS = frozenset({"svg", "g", "rect", "line", "polygon", "polyline", "circle", "path",
                      "text"})

Color = str | Sequence[int] | Sequence[float]
Points = Sequence[tuple[float, float]]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _metrics() -> dict:
    with open(os.path.join(FONT_DIR, "metrics.json"), encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=2)
def _face(bold: bool) -> tuple[float, dict[int, int], int, float]:
    f = _metrics()["faces"]["bold" if bold else "regular"]
    widths = {int(k): int(v) for k, v in f["widths"].items()}
    return float(f["upm"]), widths, int(f["missing"]), f["cap_height"] / f["upm"]


def text_width(s: Any, px: float, bold: bool = False) -> float:
    """Advance width of `s` at font size `px` (no kerning; the client sets
    font-kerning: none). Uncovered codepoints use the .notdef advance."""
    upm, widths, missing, _ = _face(bool(bold))
    return sum(widths.get(ord(c), missing) for c in str(s)) * float(px) / upm


def cap_height(px: float, bold: bool = False) -> float:
    return _face(bool(bold))[3] * float(px)


def font_path(bold: bool = False) -> str:
    return os.path.join(FONT_DIR, _metrics()["faces"]["bold" if bold else "regular"]["file"])


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------
def esc(s: Any) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def fnum(v: float) -> str:
    """Compact number: ints bare, else 2 decimals stripped."""
    v = float(v)
    if v == int(v):
        return str(int(v))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def hex_color(c: Color) -> str:
    if isinstance(c, str):
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", c):
            raise ValueError(f"colour must be '#rrggbb' or an RGB triple, got {c!r}")
        return c.lower()
    r, g, b = (int(round(float(x))) for x in tuple(c)[:3])
    for x in (r, g, b):
        if not 0 <= x <= 255:
            raise ValueError(f"RGB component out of range: {c!r}")
    return f"#{r:02x}{g:02x}{b:02x}"


def on_color(c: Color) -> str:
    """Black or white text for a background (relative luminance)."""
    h = hex_color(c)
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#1a1a1a" if lum > 0.5 else "#ffffff"


def _paint(fill: Color | None = None, stroke: Color | None = None, sw: float = 1.0,
           opacity: float | None = None, fill_opacity: float | None = None,
           stroke_opacity: float | None = None, cap: str | None = None,
           join: str | None = None) -> str:
    a = [f'fill="{hex_color(fill)}"' if fill is not None else 'fill="none"']
    if stroke is not None:
        a.append(f'stroke="{hex_color(stroke)}" stroke-width="{fnum(sw)}"')
        if cap:
            a.append(f'stroke-linecap="{cap}"')
        if join:
            a.append(f'stroke-linejoin="{join}"')
    if opacity is not None:
        a.append(f'opacity="{float(opacity):.3f}"')
    if fill_opacity is not None:
        a.append(f'fill-opacity="{float(fill_opacity):.3f}"')
    if stroke_opacity is not None:
        a.append(f'stroke-opacity="{float(stroke_opacity):.3f}"')
    return " ".join(a)


def points_path(pts: Points, close: bool = True) -> str:
    """SVG path data for a polygon / polyline."""
    if not pts:
        raise ValueError("points_path needs at least one point")
    d = "M" + " L".join(f"{fnum(x)},{fnum(y)}" for x, y in pts)
    return d + (" Z" if close else "")


def rect_path(x: float, y: float, w: float, h: float) -> str:
    return points_path([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])


_COMMENT = re.compile(r"<!--.*?-->", re.S)
_BETWEEN = re.compile(r">\s+<")


def canonical(svg: str) -> str:
    """Comparable form (conformance test T15): comments and inter-tag
    whitespace removed.
    Elements are emitted in call order, so equal calls give equal strings."""
    return _BETWEEN.sub("><", _COMMENT.sub("", svg)).strip()


_OPEN = re.compile(r"^\s*<svg\b[^>]*>", re.S)
_CLOSE = re.compile(r"</svg>\s*$", re.S)
_SIZE = re.compile(r'<svg\b[^>]*?\bwidth="(\d+)"[^>]*?\bheight="(\d+)"', re.S)


def svg_body(svg: str) -> str:
    """The content of an <svg> document (between the outer tags)."""
    if not _OPEN.search(svg) or not _CLOSE.search(svg):
        raise ValueError("not an <svg> document")
    return _CLOSE.sub("", _OPEN.sub("", svg, count=1)).strip("\n")


def svg_size(svg: str) -> tuple[int, int]:
    m = _SIZE.search(svg)
    if not m:
        raise ValueError("<svg> without integer width / height")
    return int(m.group(1)), int(m.group(2))


def compose(w: int, h: int, *bodies: str) -> str:
    """One <svg> document from several bodies drawn in order (static,
    dynamic, overlay)."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1" '
            f'width="{int(w)}" height="{int(h)}" viewBox="0 0 {int(w)} {int(h)}">\n'
            + "\n".join(b for b in bodies if b) + "\n</svg>\n")


# ---------------------------------------------------------------------------
# builder
# ---------------------------------------------------------------------------
class Svg:
    """Accumulates SVG elements. Coordinates are frame pixels inside the
    current translate groups; anchors are recorded in FRAME coordinates.

        svg.anchor("hand:me:0")            # tags the next element
        svg.rect(x, y, w, h, fill=...)     # bbox taken from this element
    """

    def __init__(self, w: float, h: float):
        self.w, self.h = int(w), int(h)
        self.parts: list[str] = []
        self._dx = 0.0
        self._dy = 0.0
        self._stack: list[tuple[float, float]] = []
        self._layers: list[str] = []
        self._anchors: dict[str, Anchor] = {}
        self._pending: dict[str, Any] | None = None

    # ---- anchors ------------------------------------------------------------
    def anchor(self, id: str, bbox: tuple[float, float, float, float] | None = None,
               path: str | Points | None = None, hit_path: str | Points | None = None,
               z: int = 0) -> None:
        """Declare anchor `id` for the NEXT element (data-anchor="id").
        bbox / path / hit_path are in local coordinates (translated here);
        a missing bbox is taken from the next element. Path data given as a
        string is used only at translation (0, 0); pass points otherwise."""
        if not isinstance(id, str) or not id or '"' in id:
            raise ValueError(f"anchor id must be a non-empty str without quotes: {id!r}")
        if id in self._anchors or (self._pending and self._pending["id"] == id):
            raise ValueError(f"duplicate anchor id {id!r}")
        if self._pending is not None:
            raise ValueError(f"anchor {self._pending['id']!r} was declared but no element "
                             f"followed it")
        self._pending = {"id": id, "bbox": bbox, "path": path, "hit_path": hit_path, "z": z}

    def add_anchor(self, id: str, bbox: tuple[float, float, float, float], *,
                   path: str | Points | None = None, hit_path: str | Points | None = None,
                   z: int = 0) -> None:
        """Record an anchor that tags no element (e.g. an empty zone)."""
        self.anchor(id, bbox=bbox, path=path, hit_path=hit_path, z=z)
        self._finish_anchor(None)

    def _xlate_path(self, p: str | Points | None) -> str | None:
        if p is None:
            return None
        if isinstance(p, str):
            if self._dx or self._dy:
                raise ValueError("string path data cannot be translated; pass points")
            return p
        return points_path([(x + self._dx, y + self._dy) for x, y in p])

    def _finish_anchor(self, bbox: tuple[float, float, float, float] | None) -> str:
        p = self._pending
        if p is None:
            return ""
        self._pending = None
        b = p["bbox"] if p["bbox"] is not None else bbox
        if b is None:
            raise ValueError(f"anchor {p['id']!r}: no bbox and the element has none")
        x, y, w, h = (float(v) for v in b)
        self._anchors[p["id"]] = Anchor.from_bbox(
            x + self._dx, y + self._dy, w, h, path=self._xlate_path(p["path"]),
            hit_path=self._xlate_path(p["hit_path"]), z=int(p["z"]))
        return f' data-anchor="{esc(p["id"])}"'

    def get_anchors(self) -> dict[str, Anchor]:
        if self._pending is not None:
            raise ValueError(f"anchor {self._pending['id']!r} has no element")
        return dict(self._anchors)

    # ---- shapes -------------------------------------------------------------
    def _emit(self, s: str) -> None:
        self.parts.append(s)

    def rect(self, x: float, y: float, w: float, h: float, fill: Color | None = None,
             stroke: Color | None = None, sw: float = 1.0, rx: float = 0, **kw: Any) -> None:
        a = self._finish_anchor((x, y, w, h))
        r = f' rx="{fnum(rx)}"' if rx else ""
        self._emit(f'<rect x="{fnum(x)}" y="{fnum(y)}" width="{fnum(max(0, w))}" '
                   f'height="{fnum(max(0, h))}"{r} {_paint(fill, stroke, sw, **kw)}{a}/>')

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: Color,
             sw: float = 1.0, **kw: Any) -> None:
        a = self._finish_anchor((min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)))
        self._emit(f'<line x1="{fnum(x1)}" y1="{fnum(y1)}" x2="{fnum(x2)}" y2="{fnum(y2)}" '
                   f'{_paint(None, stroke, sw, **kw)}{a}/>')

    @staticmethod
    def _bbox(pts: Points) -> tuple[float, float, float, float]:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    def poly(self, pts: Points, fill: Color | None = None, stroke: Color | None = None,
             sw: float = 1.0, **kw: Any) -> None:
        a = self._finish_anchor(self._bbox(pts))
        p = " ".join(f"{fnum(x)},{fnum(y)}" for x, y in pts)
        self._emit(f'<polygon points="{p}" {_paint(fill, stroke, sw, **kw)}{a}/>')

    def polyline(self, pts: Points, stroke: Color, sw: float = 1.0, **kw: Any) -> None:
        a = self._finish_anchor(self._bbox(pts))
        p = " ".join(f"{fnum(x)},{fnum(y)}" for x, y in pts)
        self._emit(f'<polyline points="{p}" {_paint(None, stroke, sw, **kw)}{a}/>')

    def circle(self, cx: float, cy: float, r: float, fill: Color | None = None,
               stroke: Color | None = None, sw: float = 1.0, **kw: Any) -> None:
        a = self._finish_anchor((cx - r, cy - r, 2 * r, 2 * r))
        self._emit(f'<circle cx="{fnum(cx)}" cy="{fnum(cy)}" r="{fnum(r)}" '
                   f'{_paint(fill, stroke, sw, **kw)}{a}/>')

    def path(self, d: str, fill: Color | None = None, stroke: Color | None = None,
             sw: float = 1.0, bbox: tuple[float, float, float, float] | None = None,
             **kw: Any) -> None:
        """Raw path data (M/L/C/Q/A/Z). Give `bbox` if it carries an anchor."""
        a = self._finish_anchor(bbox)
        self._emit(f'<path d="{esc(d)}" {_paint(fill, stroke, sw, **kw)}{a}/>')

    def dashed(self, pts: Points, stroke: Color, sw: float = 1.0, dash: float = 6.0,
               gap: float = 4.0, **kw: Any) -> None:
        """Dashed polyline as explicit segments (MuPDF ignores dasharray)."""
        if self._pending is not None:
            raise ValueError("a dashed line cannot carry an anchor; use add_anchor")
        on, run, cur = True, 0.0, [pts[0]]
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            seg = math.hypot(x1 - x0, y1 - y0)
            pos = 0.0
            while seg - pos > 1e-9:
                left = (dash if on else gap) - run
                step = min(left, seg - pos)
                pos += step
                run += step
                t = pos / seg
                pt = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
                if on:
                    cur.append(pt)
                if run >= (dash if on else gap) - 1e-9:
                    if on and len(cur) > 1:
                        self.polyline(cur, stroke, sw, cap="round", **kw)
                    on, run, cur = not on, 0.0, [pt]
        if on and len(cur) > 1:
            self.polyline(cur, stroke, sw, cap="round", **kw)

    # ---- text ---------------------------------------------------------------
    def text(self, s: Any, x: float, y: float, px: float = 13, fill: Color = "#1a1a1a",
             bold: bool = False, anchor: str = "lt", max_w: float | None = None,
             opacity: float | None = None) -> float:
        """`anchor` = horizontal l/c/r + vertical t (y = cap top), m (middle
        of caps) or b (baseline). Truncates with '..' to max_w. Returns the
        drawn width."""
        if len(anchor) != 2 or anchor[0] not in "lcr" or anchor[1] not in "tmb":
            raise ValueError(f"text anchor must be [lcr][tmb], got {anchor!r}")
        s = str(s)
        if max_w is not None and text_width(s, px, bold) > max_w:
            while len(s) > 1 and text_width(s + "..", px, bold) > max_w:
                s = s[:-1]
            s = s.rstrip() + ".."
        w = text_width(s, px, bold)
        x0 = x - w if anchor[0] == "r" else (x - w / 2.0 if anchor[0] == "c" else x)
        cap = cap_height(px, bold)
        yb = y + cap if anchor[1] == "t" else (y + cap / 2.0 if anchor[1] == "m" else y)
        a = self._finish_anchor((x0, yb - cap, w, cap))
        wt = ' font-weight="bold"' if bold else ""
        op = f' opacity="{float(opacity):.3f}"' if opacity is not None else ""
        self._emit(f'<text x="{fnum(x0)}" y="{fnum(yb)}" font-family="{FONT}" '
                   f'font-size="{fnum(px)}"{wt} fill="{hex_color(fill)}"{op}{a}>'
                   f'{esc(s)}</text>')
        return w

    # ---- composites ---------------------------------------------------------
    def chip(self, x: float, y: float, w: float, h: float, s: Any, px: float, fill: Color,
             fg: Color | None = None, bold: bool = True, rx: float = 3) -> None:
        self.rect(x, y, w, h, fill=fill, rx=rx)
        self.text(s, x + w / 2.0, y + h / 2.0, px, fg or on_color(fill), bold, "cm",
                  max_w=w - 6)

    def bar(self, x: float, y: float, w: float, h: float, frac: float, fill: Color,
            back: Color = (226, 224, 220)) -> None:
        self.rect(x, y, w, h, fill=back)
        f = max(0.0, min(1.0, float(frac)))
        if f > 0:
            self.rect(x, y, max(1.0, w * f), h, fill=fill)

    # ---- groups and layers --------------------------------------------------
    @contextmanager
    def group(self, dx: float = 0.0, dy: float = 0.0, opacity: float | None = None
              ) -> Iterator[Svg]:
        """translate(dx, dy) group; anchors inside are offset accordingly."""
        if self._pending is not None:
            raise ValueError("an anchor cannot tag a group; declare it inside")
        attrs = []
        if dx or dy:
            attrs.append(f'transform="translate({fnum(dx)},{fnum(dy)})"')
        if opacity is not None:
            attrs.append(f'opacity="{float(opacity):.3f}"')
        self._emit("<g" + "".join(" " + a for a in attrs) + ">")
        self._stack.append((self._dx, self._dy))
        self._dx += float(dx)
        self._dy += float(dy)
        try:
            yield self
        finally:
            self._dx, self._dy = self._stack.pop()
            self._emit("</g>")

    @contextmanager
    def layer(self, name: str) -> Iterator[Svg]:
        """Top-level <g id="bgrl-<name>"> (static | dynamic | overlay)."""
        if name not in LAYERS:
            raise ValueError(f"layer must be one of {LAYERS}, got {name!r}")
        if self._stack or self._layers:
            raise ValueError("layers are top level and do not nest")
        self._layers.append(name)
        self._emit(f'<g id="bgrl-{name}">')
        try:
            yield self
        finally:
            self._layers.pop()
            self._emit("</g>")

    def raw_parts(self) -> list[str]:
        return list(self.parts)

    def tostring(self) -> str:
        if self._pending is not None:
            raise ValueError(f"anchor {self._pending['id']!r} has no element")
        return (f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1" '
                f'width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">\n'
                + "\n".join(self.parts) + "\n</svg>\n")


__all__ = ["Svg", "FONT", "FONT_DIR", "LAYERS", "ELEMENTS", "text_width", "cap_height",
           "font_path", "esc", "fnum", "hex_color", "on_color", "points_path", "rect_path",
           "svg_body", "svg_size", "compose",
           "canonical"]

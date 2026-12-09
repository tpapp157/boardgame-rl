"""Overlay primitives drawn on anchor geometry.

    Overlay(highlight={anchor: style}, arrows=[(from, to, style)],
            badges={anchor: text}, heat={anchor: v}, scale='seq01' |
            'diverging', legend=None)

Styles form a CLOSED set (unknown -> ValueError): good, bad, neutral,
accent, seat:N, hatch, selected, legal. An overlay naming an anchor the
render does not have is skipped and counted (never an error: views of a
past ply may lack an anchor), so renderers stay free to omit zones.
Heat opacity follows the theme's heat style (theme.heat_fill).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from bgrl.render import theme as T
from bgrl.render.output import Anchor
from bgrl.render.svg import Svg

STYLES = ("good", "bad", "neutral", "accent", "hatch", "selected", "legal")
_SEAT = re.compile(r"seat:(\d+)")
HEAT_ALPHA = T.HEAT_ALPHA


def check_style(style: str) -> str:
    if style in STYLES or (isinstance(style, str) and _SEAT.fullmatch(style)):
        return style
    raise ValueError(f"unknown overlay style {style!r} (closed set: {STYLES} + seat:N)")


def style_color(style: str) -> str:
    check_style(style)
    m = _SEAT.fullmatch(style)
    if m:
        return T.seat_color(int(m.group(1)))
    return T.NAMED[style]


@dataclass(frozen=True)
class Overlay:
    highlight: Mapping[str, str] = field(default_factory=dict)
    arrows: Sequence[tuple[str, str, str]] = ()
    badges: Mapping[str, str] = field(default_factory=dict)
    heat: Mapping[str, float] = field(default_factory=dict)
    scale: str = "seq01"
    legend: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "arrows", tuple(tuple(a) for a in self.arrows))
        for st in self.highlight.values():
            check_style(st)
        for a in self.arrows:
            if len(a) != 3:
                raise ValueError(f"arrow must be (from, to, style), got {a!r}")
            check_style(a[2])
        if self.scale not in T.SCALES:
            raise ValueError(f"heat scale must be one of {T.SCALES}, got {self.scale!r}")
        for v in self.heat.values():
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
                raise ValueError(f"heat values must be finite numbers, got {v!r}")

    @property
    def empty(self) -> bool:
        return not (self.highlight or self.arrows or self.badges or self.heat)

    def to_json(self) -> dict[str, Any]:
        return {"highlight": dict(self.highlight), "arrows": [list(a) for a in self.arrows],
                "badges": dict(self.badges), "heat": dict(self.heat), "scale": self.scale,
                "legend": self.legend}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Overlay:
        return cls(highlight=dict(d.get("highlight") or {}),
                   arrows=tuple(tuple(a) for a in d.get("arrows") or ()),
                   badges=dict(d.get("badges") or {}), heat=dict(d.get("heat") or {}),
                   scale=d.get("scale", "seq01"), legend=d.get("legend"))

    def merged(self, other: Overlay) -> Overlay:
        """`other` drawn on top (its keys win)."""
        return Overlay(highlight={**self.highlight, **other.highlight},
                       arrows=tuple(self.arrows) + tuple(other.arrows),
                       badges={**self.badges, **other.badges},
                       heat={**self.heat, **other.heat},
                       scale=other.scale if other.heat else self.scale,
                       legend=other.legend or self.legend)


@dataclass
class DrawStats:
    drawn: int = 0
    skipped: int = 0                 # no such anchor
    faint: int = 0                   # heat too weak to draw (theme.HEAT_MIN)
    missing: list[str] = field(default_factory=list)

    def miss(self, a: str) -> None:
        self.skipped += 1
        if a not in self.missing:
            self.missing.append(a)


def _shape(svg: Svg, a: Anchor, fill: str | None, stroke: str | None, sw: float,
           fill_opacity: float | None = None) -> None:
    d = a.hit_path or a.path
    if d is not None:
        svg.path(d, fill=fill, stroke=stroke, sw=sw, fill_opacity=fill_opacity)
    else:
        x, y, w, h = a.bbox
        svg.rect(x, y, w, h, fill=fill, stroke=stroke, sw=sw, rx=3,
                 fill_opacity=fill_opacity)


def _hatch(svg: Svg, a: Anchor, color: str, step: float = 7.0) -> None:
    """45-degree lines clipped to the bbox analytically (no clipPath in the
    subset)."""
    x, y, w, h = a.bbox
    k = -h
    while k < w:
        x0, y0 = x + max(k, 0.0), y + max(-k, 0.0)            # enter (left / top)
        t = min(w - max(k, 0.0), h - max(-k, 0.0))
        if t > 0:
            svg.line(x0, y0 + t, x0 + t, y0, color, 1.2, stroke_opacity=0.8)
        k += step


def _arrow(svg: Svg, a: Anchor, b: Anchor, color: str) -> None:
    (x0, y0), (x1, y1) = a.center, b.center
    dx, dy = x1 - x0, y1 - y0
    n = math.hypot(dx, dy)
    if n < 1e-6:
        return
    ux, uy = dx / n, dy / n
    hx, hy = x1 - 12 * ux, y1 - 12 * uy
    svg.line(x0, y0, hx, hy, color, 3.0, cap="round", stroke_opacity=0.9)
    px, py = -uy * 6, ux * 6
    svg.poly([(x1, y1), (hx + px, hy + py), (hx - px, hy - py)], fill=color, opacity=0.9)


def draw_overlay(svg: Svg, anchors: Mapping[str, Anchor], overlay: Overlay | None,
                 skip: Sequence[str] = (), heat_style: str | None = None) -> DrawStats:
    """Draw `overlay` into `svg` (normally inside its 'overlay' layer).
    `skip` names primitives the renderer drew natively (native_overlays).
    heat_style: one of theme.HEAT_STYLES (None: the theme's current one)."""
    st = DrawStats()
    if overlay is None or overlay.empty:
        return st
    if overlay.heat and "heat" not in skip:
        for aid, v in sorted(overlay.heat.items()):
            a = anchors.get(aid)
            if a is None:
                st.miss(aid)
                continue
            fill = T.heat_fill(v, overlay.scale, heat_style)
            if fill is None:
                st.faint += 1
                continue
            _shape(svg, a, fill[0], None, 0, fill_opacity=fill[1])
            st.drawn += 1
    if overlay.highlight and "highlight" not in skip:
        for aid, style in sorted(overlay.highlight.items()):
            a = anchors.get(aid)
            if a is None:
                st.miss(aid)
                continue
            col = style_color(style)
            if style == "hatch":
                _hatch(svg, a, col)
            elif style in ("selected", "legal"):
                _shape(svg, a, col, col, 3.0 if style == "selected" else 2.0,
                       fill_opacity=0.25 if style == "selected" else 0.12)
            else:
                _shape(svg, a, None, col, 3.0)
            st.drawn += 1
    if overlay.arrows and "arrows" not in skip:
        for f, t, style in overlay.arrows:
            a, b = anchors.get(f), anchors.get(t)
            if a is None or b is None:
                st.miss(f if a is None else t)
                continue
            _arrow(svg, a, b, style_color(style))
            st.drawn += 1
    if overlay.badges and "badges" not in skip:
        for aid, text in sorted(overlay.badges.items()):
            a = anchors.get(aid)
            if a is None:
                st.miss(aid)
                continue
            x, y, w, _ = a.bbox
            s = str(text)
            bw = max(18.0, 8.0 + 6.5 * len(s))
            svg.chip(x + w - bw / 2, y - 9, bw, 18, s, 11, T.INK)
            st.drawn += 1
    return st


def draw_legend(svg: Svg, x: float, y: float, scale: str, label: str | None = None,
                w: float = 120, h: float = 10, steps: int = 12) -> None:
    """A stepped colour bar with 0 / 1 (or - / +) end labels."""
    if scale not in T.SCALES:
        raise ValueError(f"heat scale must be one of {T.SCALES}, got {scale!r}")
    sw = w / steps
    for i in range(steps):
        svg.rect(x + i * sw, y, sw + 0.5, h, fill=T.heat_color((i + 0.5) / steps, scale))
    svg.rect(x, y, w, h, stroke=T.RULE, sw=1)
    lo, hi = ("0", "1") if scale == "seq01" else ("-", "+")
    svg.text(lo, x, y + h + 3, px=10, fill=T.MUTED, anchor="lt")
    svg.text(hi, x + w, y + h + 3, px=10, fill=T.MUTED, anchor="rt")
    if label:
        svg.text(label, x + w / 2, y + h + 3, px=10, fill=T.MUTED, anchor="ct")


__all__ = ["STYLES", "Overlay", "DrawStats", "check_style", "style_color", "draw_overlay",
           "draw_legend", "HEAT_ALPHA"]

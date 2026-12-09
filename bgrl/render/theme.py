"""Named colours, seat colours, heat scales.

Seat colours come from the Okabe-Ito colour-blind-safe set, ordered so the
first seats are the most separable; test_theme checks pairwise CIEDE2000
>= 20 under simulated deuteranopia and protanopia (Vienot et al. 1999
matrices in linear RGB), the same model `cvd_simulate` implements here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

PAPER = "#faf8f3"
INK = "#1a1a1a"
RULE = "#c8c4bb"
MUTED = "#8a867e"
GOOD = "#009e73"      # Okabe-Ito bluish green
BAD = "#d55e00"       # vermillion
NEUTRAL = "#7f7f7f"
ACCENT = "#e69f00"    # orange
HATCH = "#5b5750"
SELECTED = "#0072b2"  # blue
LEGAL = "#56b4e9"     # sky blue

NAMED = {"paper": PAPER, "ink": INK, "rule": RULE, "muted": MUTED, "good": GOOD, "bad": BAD,
         "neutral": NEUTRAL, "accent": ACCENT, "hatch": HATCH, "selected": SELECTED,
         "legal": LEGAL}

# Okabe-Ito. Order from an exhaustive search with blue /
# vermillion fixed as seats 0-1 (2-player games): it maximises the prefix
# whose pairwise min CIEDE2000 over normal, deutan and protan vision is >=
# 20. No ordering of the 8 gets more than 5 seats past 20 (6th: 18.5).
_SEATS = ("#0072b2", "#d55e00", "#000000", "#f0e442", "#56b4e9", "#009e73", "#cc79a7",
          "#e69f00")
MAX_SEATS = len(_SEATS)
# the number of leading seat colours that pass the CVD check (test_theme
# asserts it); seats beyond are distinct for normal vision (dE >= 20) but
# may be confusable under CVD -- pair them with labels / patterns.
CVD_SAFE_SEATS = 5


def seat_colors(n: int) -> list[str]:
    if not 1 <= int(n) <= MAX_SEATS:
        raise ValueError(f"seat_colors supports 1..{MAX_SEATS} seats, got {n}")
    return list(_SEATS[:int(n)])


def seat_color(i: int) -> str:
    return _SEATS[int(i) % MAX_SEATS]


# ---- colour maths -------------------------------------------------------------
def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def rgb_hex(rgb: Sequence[float]) -> str:
    return "#" + "".join(f"{max(0, min(255, int(round(c)))):02x}" for c in rgb[:3])


def mix(a: str, b: str, t: float) -> str:
    """Linear sRGB-space blend a -> b (t in [0, 1])."""
    t = max(0.0, min(1.0, float(t)))
    ra, rb = hex_rgb(a), hex_rgb(b)
    return rgb_hex([x + (y - x) * t for x, y in zip(ra, rb)])


def _lin(c: float) -> float:
    c /= 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _gam(c: float) -> float:
    c = max(0.0, min(1.0, c))
    return 255.0 * (12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055)


_CVD = {  # Vienot, Brettel & Mollon 1999, linear RGB
    "protan": ((0.11238, 0.88762, 0.0), (0.11238, 0.88762, 0.0),
               (0.00401, -0.00401, 1.0)),
    "deutan": ((0.29275, 0.70725, 0.0), (0.29275, 0.70725, 0.0),
               (-0.02234, 0.02234, 1.0)),
}


def cvd_simulate(h: str, kind: str) -> str:
    m = _CVD[kind]
    lin = [_lin(c) for c in hex_rgb(h)]
    out = [sum(m[i][j] * lin[j] for j in range(3)) for i in range(3)]
    return rgb_hex([_gam(c) for c in out])


def _lab(h: str) -> tuple[float, float, float]:
    r, g, b = (_lin(c) for c in hex_rgb(h))
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883

    def f(t: float) -> float:
        return t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116
    fx, fy, fz = f(x), f(y), f(z)
    return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


def ciede2000(a: str, b: str) -> float:
    """CIEDE2000 colour difference (Sharma et al. 2005)."""
    L1, a1, b1 = _lab(a)
    L2, a2, b2 = _lab(b)
    C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - math.sqrt(Cm ** 7 / (Cm ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360
    h2p = math.degrees(math.atan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    if C1p * C2p == 0:
        dh = 0.0
    elif dh > 180:
        dh -= 360
    elif dh < -180:
        dh += 360
    dHp = 2 * math.sqrt(C1p * C2p) * math.sin(math.radians(dh) / 2)
    Lpm, Cpm = (L1 + L2) / 2, (C1p + C2p) / 2
    if C1p * C2p == 0:
        hpm = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hpm = (h1p + h2p) / 2
    else:
        hpm = (h1p + h2p + 360) / 2 if h1p + h2p < 360 else (h1p + h2p - 360) / 2
    T = (1 - 0.17 * math.cos(math.radians(hpm - 30)) + 0.24 * math.cos(math.radians(2 * hpm))
         + 0.32 * math.cos(math.radians(3 * hpm + 6))
         - 0.20 * math.cos(math.radians(4 * hpm - 63)))
    dtheta = 30 * math.exp(-(((hpm - 275) / 25) ** 2))
    Rc = 2 * math.sqrt(Cpm ** 7 / (Cpm ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lpm - 50) ** 2 / math.sqrt(20 + (Lpm - 50) ** 2)
    Sc = 1 + 0.045 * Cpm
    Sh = 1 + 0.015 * Cpm * T
    Rt = -math.sin(math.radians(2 * dtheta)) * Rc
    return math.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2
                     + Rt * (dCp / Sc) * (dHp / Sh))


# ---- heat scales --------------------------------------------------------------
SCALES = ("seq01", "diverging")
# documented stops (test_theme): seq01 0 -> paper-ish, .5 -> mid, 1 -> deep blue;
# diverging 0 -> vermillion (bad), .5 -> light grey, 1 -> blue (good for the viewer)
SEQ01 = ("#f7fbff", "#6baed6", "#08306b")
DIVERGING = ("#d55e00", "#f0f0f0", "#0072b2")


def heat_color(v: float, scale: str = "seq01") -> str:
    if scale not in SCALES:
        raise ValueError(f"heat scale must be one of {SCALES}, got {scale!r}")
    stops = SEQ01 if scale == "seq01" else DIVERGING
    v = 0.0 if v is None or math.isnan(float(v)) else max(0.0, min(1.0, float(v)))
    return mix(stops[0], stops[1], v * 2) if v <= 0.5 else mix(stops[1], stops[2], v * 2 - 1)


# Heat styles (the theme switch). 'fade': opacity grows with sqrt(strength)
# from a small floor and anchors under HEAT_MIN are not drawn, so a spread
# policy does not cover the board. 'flat': every anchor at HEAT_ALPHA.
HEAT_STYLES = ("fade", "flat")
HEAT_ALPHA = 0.55             # opacity at full strength
HEAT_FLOOR = 0.08             # 'fade': least opacity of a drawn anchor
HEAT_MIN = 0.01               # 'fade': strengths below this are skipped
_heat_style = "fade"


def heat_style() -> str:
    return _heat_style


def set_heat_style(style: str) -> str:
    """Select the process-wide heat style; returns the previous one."""
    global _heat_style
    if style not in HEAT_STYLES:
        raise ValueError(f"heat style must be one of {HEAT_STYLES}, got {style!r}")
    prev, _heat_style = _heat_style, style
    return prev


def heat_fill(v: float, scale: str = "seq01", style: str | None = None
              ) -> tuple[str, float] | None:
    """(colour, fill opacity) of heat value v, None = not drawn. The strength
    is v on 'seq01' and the distance from the neutral 0.5 (doubled) on
    'diverging'."""
    style = _heat_style if style is None else style
    if style not in HEAT_STYLES:
        raise ValueError(f"heat style must be one of {HEAT_STYLES}, got {style!r}")
    if style == "flat":
        return heat_color(v, scale), HEAT_ALPHA
    x = max(0.0, min(1.0, float(v)))
    x = x if scale == "seq01" else abs(x - 0.5) * 2
    if x < HEAT_MIN:
        return None
    r = math.sqrt(x)
    # seq01 is near-white at low values: the same root keeps a thin fill visible
    return (heat_color(r if scale == "seq01" else v, scale),
            max(HEAT_FLOOR, round(HEAT_ALPHA * r, 3)))


__all__ = ["PAPER", "INK", "RULE", "MUTED", "GOOD", "BAD", "NEUTRAL", "ACCENT", "HATCH",
           "SELECTED", "LEGAL", "NAMED", "MAX_SEATS", "CVD_SAFE_SEATS", "seat_colors",
           "seat_color", "mix", "hex_rgb", "rgb_hex", "cvd_simulate", "ciede2000", "SCALES",
           "SEQ01", "DIVERGING", "heat_color", "HEAT_STYLES", "HEAT_ALPHA", "HEAT_FLOOR",
           "HEAT_MIN", "heat_style", "set_heat_style", "heat_fill"]

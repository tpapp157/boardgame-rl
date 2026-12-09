"""Dashboard theme: every colour, font and size the page and the figures use.

One token set per mode. Only LIGHT is filled; DARK is declared and empty: a
dark theme is a second token set with the same keys (its own steps, checked
against its own surface), not an automatic flip. Exported two ways:
  css(mode)              ':root{--surface:...}' served as /theme.css
  plotly_template(mode)  one Plotly layout template the figure builders apply

Run colours: four highlight slots (compare 1-4 runs) chosen so that
EVERY pair stays apart (lines cross, so all pairs matter): worst OKLab
dE x100 17.0 for normal vision and 11.3 under simulated deutan / protan
vision (palette_report() recomputes it; the tests assert the floors 15 /
8). Every run colour is >= 15.9 from each status hue (good / warning /
serious / critical), which are never run colours, and >= 4.1:1 contrast
on white. Run identity still also comes from a legend or a direct label.
Interactive outlines use border_control (>= 3:1 on surface and page; the
plain `border` is for card edges only).
Diverging: blue <-> orange with a grey midpoint. Torch-free.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Mapping

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

LIGHT: dict[str, Any] = {
    # chrome and ink
    "surface": "#ffffff",            # chart surface
    "page": "#f9f9f9",               # page plane behind cards
    "text": "#191919",               # primary ink
    "text2": "#666666",              # secondary ink: ticks, axis titles, legend
    "grid": "#e7e7e7",               # hairline gridlines
    "axis": "#c2c2c2",               # baseline / axis line
    "border": "rgba(11,11,11,0.10)",  # card / panel edges (decorative, beside a shadow)
    # interactive outlines (buttons, inputs, selects, chips): >= 3:1 on the
    # surface AND the page plane (WCAG 1.4.11)
    "border_control": "#8a8a8a",
    "context": "#c8c8c8",            # non-highlighted runs (1 px)
    # boards drawn by bgrl.render sit on its paper colour, framed by its rule
    # (= bgrl.render.theme PAPER / RULE): a board reads as a board, not as a pasted image in a white card
    "paper": "#faf8f3",
    "rule": "#c8c4bb",
    "hover_bg": "#ffffff",
    # status: shape + word + colour, never colour alone
    "ok": "#0aac23",
    "warn": "#fbb315",
    "serious": "#f18a59",
    "bad": "#dc3c3d",
    "muted": "#9c9c9c",
    "ok_text": "#006c10",            # 'good' as text (contrast-safe)
    # alarm tiers
    "alarm_hard": "#dc3c3d",
    "alarm_soft": "#fbb315",
    "alarm_tint": 0.10,              # opacity of episode / out-of-bounds bands
    # runs: four highlight slots (module docstring)
    "runs": ["#257de0", "#8c5a2b", "#00857a", "#7b2f9e"],   # blue, brown, teal, grape
    # Gallery: one fixed colour per move across checkpoints (5 + 'other'); moves
    # are also named in the legend, the hover and the move table (worst pair
    # dE x100 13.2 normal / 5.3 deutan-protan: never colour alone)
    "moves": ["#257de0", "#d3581a", "#00857a", "#7b2f9e", "#8c5a2b"],
    "move_other": "#c8c8c8",
    # scales
    "sequential": ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac",
                   "#0e3d7e"],
    "diverging": ["#0f4a96", "#2370cd", "#6aabf1", "#b6d5f8", "#efefef", "#fbd0b9",
                  "#f59a6b", "#d3581a", "#8f3a0c"],
    # marks
    "line_width": 2,
    "context_width": 1,
    "marker_size": 8,
    "marker_size_thin": 4,           # dots when more than 2 runs share a panel
    "area_opacity": 0.10,
    "fork_prefix_opacity": 0.40,
    "font": FONT,
    "font_size": 14,                 # figures: tick / legend / hover text
    "title_size": 16,                # figures: title
    "annot_size": 13,                # figures: panel titles, end labels, notes
    "annot_size_small": 12,          # figures: margin labels (threshold names)
    # page type scale: page title / section / body / meta
    "size_title": 20,
    "size_section": 15,
    "size_body": 13,
    "size_meta": 12,
    "weight_strong": "600",
    "mono": 'ui-monospace, "Cascadia Mono", Consolas, monospace',
    # spacing steps (--space-1..5) and shape
    "space": ["4px", "8px", "12px", "16px", "24px"],
    "radius": "6px",
    "radius_sm": "4px",
    "elevation": "0 1px 2px rgba(11,11,11,0.06), 0 1px 1px rgba(11,11,11,0.04)",
    "elevation_pop": "0 4px 16px rgba(11,11,11,0.14)",
    # interaction: selected = a filled chip (not an underline), focus ring
    "accent": "#2b3a55",             # selected chip / active nav fill (slate)
    "on_accent": "#ffffff",          # text on the accent (11.6:1)
    "hover": "#f0f0f0",              # hover fill on the surface
    "focus": "#257de0",              # focus ring (2 px outline)
}
DARK: dict[str, Any] = {}            # declared, empty: no dark theme yet
TOKENS: dict[str, dict[str, Any]] = {"light": LIGHT, "dark": DARK}
MODES = ("light",)                   # modes with a complete token set


def tokens(mode: str = "light") -> dict[str, Any]:
    t = TOKENS.get(mode)
    if not t:
        raise ValueError(f"theme mode {mode!r} has no token set (available: {MODES})")
    return t


def rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha:g})"


def css(mode: str = "light") -> str:
    """CSS custom properties for the page (served as /theme.css)."""
    t = tokens(mode)
    lines = [":root {", f"  color-scheme: {mode};"]
    for k, v in t.items():
        name = k.replace("_", "-")
        if isinstance(v, list):
            for i, c in enumerate(v):
                lines.append(f"  --{name}-{i + 1}: {c};")
        elif isinstance(v, str):
            lines.append(f"  --{name}: {v};")
        else:
            unit = "px" if ("size" in k or "width" in k) and isinstance(v, (int, float)) else ""
            lines.append(f"  --{name}: {v}{unit};")
    lines.append("}")
    return "\n".join(lines) + "\n"


def plotly_template(mode: str = "light") -> dict[str, Any]:
    """{'layout': {...}}: the one Plotly template (font, surfaces, recessive
    hairline grid, no zero line, hover label, legend)."""
    t = tokens(mode)
    axis = {"gridcolor": t["grid"], "gridwidth": 1, "linecolor": t["axis"], "linewidth": 1,
            "showline": True, "zeroline": False, "ticks": "outside", "tickcolor": t["axis"],
            "ticklen": 4, "tickfont": {"color": t["text2"], "size": t["annot_size"]},
            "title": {"font": {"color": t["text2"], "size": t["font_size"]}},
            "automargin": True}
    return {"layout": {
        "font": {"family": t["font"], "size": t["font_size"], "color": t["text"]},
        "paper_bgcolor": t["surface"], "plot_bgcolor": t["surface"],
        "colorway": list(t["runs"]),
        # a hairline x spike under the hover; the page draws
        # the same x on the other panels of a grid (lib.js)
        "xaxis": {**axis, "showspikes": True, "spikemode": "across", "spikesnap": "cursor",
                  "spikethickness": 1, "spikedash": "solid", "spikecolor": t["text2"]},
        "yaxis": dict(axis),
        "hoverlabel": {"bgcolor": t["hover_bg"], "bordercolor": t["axis"],
                       "font": {"family": t["font"], "color": t["text"],
                                "size": t["font_size"]}},
        # never below the x axis: top right, above the plot area
        "legend": {"font": {"color": t["text2"]}, "orientation": "h", "y": 1.02,
                   "yanchor": "bottom", "x": 1, "xanchor": "right",
                   "bgcolor": "rgba(0,0,0,0)"},
        "title": {"font": {"size": t["title_size"], "color": t["text"]}, "x": 0,
                  "xanchor": "left"},
        "margin": {"l": 56, "r": 24, "t": 40, "b": 48},
        "hovermode": "closest",
        "colorscale": {"sequential": _scale(t["sequential"]),
                       "diverging": _scale(t["diverging"])},
    }}


def _scale(stops: list[str]) -> list[list[Any]]:
    n = len(stops) - 1
    return [[round(i / n, 4), c] for i, c in enumerate(stops)]


# ---- palette check (OKLab dE x100, all pairs, normal and simulated CVD) ---------
def _lin(c: float) -> float:
    c /= 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def oklab(hex_colour: str) -> tuple[float, float, float]:
    h = hex_colour.lstrip("#")
    r, g, b = (_lin(int(h[i:i + 2], 16)) for i in (0, 2, 4))
    lm = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
          0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
          0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    l, m, s = (math.copysign(abs(x) ** (1 / 3), x) for x in lm)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def delta_e(a: str, b: str) -> float:
    """OKLab distance x100."""
    return 100.0 * math.dist(oklab(a), oklab(b))


def contrast(fg: str, bg: str) -> float:
    def lum(h: str) -> float:
        h = h.lstrip("#")
        r, g, b = (_lin(int(h[i:i + 2], 16)) for i in (0, 2, 4))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    a, b = lum(fg), lum(bg)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def palette_report(colours: list[str], surface: str = "#ffffff") -> dict[str, Any]:
    """Worst all-pairs dE for normal vision and simulated deutan / protan
    (bgrl.render.theme.cvd_simulate, Vienot), and contrast on the surface."""
    from bgrl.render.theme import cvd_simulate
    pairs = list(itertools.combinations(colours, 2))
    normal = min(delta_e(a, b) for a, b in pairs) if pairs else math.inf
    cvd = min((delta_e(cvd_simulate(a, k), cvd_simulate(b, k))
               for a, b in pairs for k in ("deutan", "protan")), default=math.inf)
    return {"normal_min": normal, "cvd_min": cvd,
            "contrast": {c: round(contrast(c, surface), 2) for c in colours}}


def check_tokens(t: Mapping[str, Any], reference: Mapping[str, Any] = LIGHT) -> list[str]:
    """Keys of `reference` missing from a token set (a dark set must define
    every light key)."""
    return sorted(set(reference) - set(t))


__all__ = ["LIGHT", "DARK", "TOKENS", "MODES", "FONT", "tokens", "rgba", "css",
           "plotly_template", "oklab", "delta_e", "contrast", "palette_report",
           "check_tokens"]

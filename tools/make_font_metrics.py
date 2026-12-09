"""Build bgrl/render/fonts/metrics.json from the bundled DejaVu TTFs.
Kept so the table can be regenerated:

    python -I tools/make_font_metrics.py

Per face: units per em, cap height, ascender, descender (font units) and the
advance width of every covered codepoint in Latin-1 plus a set of common
symbols. Kerning is NOT applied (the web client sets font-kerning: none so
browser widths match these advances).
"""

from __future__ import annotations

import json
import os
import sys

from fontTools.ttLib import TTFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, "..", "bgrl", "render", "fonts")
FACES = {"regular": "DejaVuSans.ttf", "bold": "DejaVuSans-Bold.ttf"}
SYMBOLS = ("–—‘’“”•…←↑→↓"
           "↔↺↻−≤≥≠∞★☆♠♣"
           "♥♦✓✗▲▼◀▶●○■□"
           "€№™⚐⚑⚔⚖⚙⚠")


def codepoints() -> list[int]:
    return list(range(32, 127)) + list(range(160, 256)) + [ord(c) for c in SYMBOLS]


def face_metrics(path: str) -> dict:
    f = TTFont(path)
    cmap = f.getBestCmap()
    hmtx = f["hmtx"]
    os2 = f["OS/2"]
    hhea = f["hhea"]
    widths = {}
    for cp in codepoints():
        g = cmap.get(cp)
        if g is not None:
            widths[str(cp)] = hmtx[g][0]
    return {"file": os.path.basename(path), "upm": f["head"].unitsPerEm,
            "cap_height": getattr(os2, "sCapHeight", 0) or 1493,
            "ascender": hhea.ascent, "descender": hhea.descent,
            "missing": hmtx[".notdef"][0], "widths": widths}


def main() -> int:
    out = {"family": "DejaVu Sans", "source": "matplotlib mpl-data/fonts/ttf (DejaVu 2.x)",
           "faces": {k: face_metrics(os.path.join(FONTS, v)) for k, v in FACES.items()}}
    dst = os.path.join(FONTS, "metrics.json")
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=None, separators=(",", ":"), sort_keys=True)
        fh.write("\n")
    n = {k: len(v["widths"]) for k, v in out["faces"].items()}
    print(f"wrote {dst}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

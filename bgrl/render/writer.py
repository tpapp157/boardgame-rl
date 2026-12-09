"""Palette-stable frame writer.

Frames are indexed PNGs with up to 256 colours: smaller than JPEG and
sharper, because most distinct colours of a frame are antialiasing.
  * ONE palette for the life of the writer: quantizing each frame moves the
    bins, so a semantic colour would change between frames.
  * semantic colours (render.theme + the caller's game palette, e.g. a
    theme_colors hook result) are RESERVED EXACTLY in the palette, not shown
    to the quantizer as swatches: median-cut allocates by pixel volume and
    would merge them. Only the remaining entries are median-cut from the
    first frame (antialiasing ramps).
  * mapping by an EXACT nearest-colour search over the frame's UNIQUE
    colours: PIL's quantize(palette=) is approximate and misses most exact
    colours.

GIF uses the same palette (one 'P' image per frame). PIL is imported lazily
(bgrl[play]).
"""

from __future__ import annotations

import io
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bgrl.core.io import atomic_open, ensure_dir
from bgrl.render import theme as T
from bgrl.render.svg import hex_color


def _pil() -> Any:
    try:
        from PIL import Image
    except ImportError as e:                                    # pragma: no cover
        raise ImportError("PaletteWriter needs Pillow (pip install bgrl[play])") from e
    return Image


def theme_colors() -> list[str]:
    """Every colour render.theme declares: named colours, seat colours and
    heat-scale stops, plus pure black / white (what text and rules land on
    after antialiasing)."""
    cols = list(T.NAMED.values()) + T.seat_colors(T.MAX_SEATS) + list(T.SEQ01) + \
        list(T.DIVERGING) + ["#000000", "#ffffff"]
    return list(dict.fromkeys(hex_color(c) for c in cols))


def to_rgb(img: Any) -> np.ndarray:
    """HxWx3 uint8 from PNG bytes, a PIL image or an array (RGB / RGBA)."""
    if isinstance(img, (bytes, bytearray)):
        img = _pil().open(io.BytesIO(bytes(img)))
    if hasattr(img, "convert"):
        img = np.asarray(img.convert("RGB"))
    a = np.asarray(img)
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(f"expected an HxWx3 image, got shape {a.shape}")
    return np.ascontiguousarray(a[:, :, :3].astype(np.uint8, copy=False))


class PaletteWriter:
    """Writes frames as indexed PNG (and GIF) against ONE fixed palette.

    semantic: extra colours to reserve exactly (the game's palette);
    render.theme's colours are reserved too unless include_theme=False.
    The palette is fitted on the first frame written (or fit())."""

    def __init__(self, colors: int = 256, semantic: Iterable[Any] = (), *,
                 include_theme: bool = True):
        if not 2 <= int(colors) <= 256:
            raise ValueError(f"colors must be in [2, 256], got {colors}")
        self.colors = int(colors)
        cols = (theme_colors() if include_theme else []) + [hex_color(c) for c in semantic]
        self.semantic = list(dict.fromkeys(cols))[:self.colors]
        self.palette: np.ndarray | None = None              # (colors, 3) int32

    # ------------------------------------------------------------------
    def fit(self, img: Any) -> np.ndarray:
        """Reserve the semantic colours, median-cut the rest from `img`."""
        Image = _pil()
        rgb = to_rgb(img)
        sem = np.array([T.hex_rgb(c) for c in self.semantic], dtype=np.int32).reshape(-1, 3)
        n_ramp = self.colors - len(sem)
        ramp = np.zeros((0, 3), dtype=np.int32)
        if n_ramp > 0:
            q = Image.fromarray(rgb, "RGB").quantize(colors=n_ramp, method=Image.MEDIANCUT,
                                                     dither=Image.Dither.NONE)
            pal = q.getpalette() or []
            used = sorted(set(np.asarray(q).ravel().tolist()))
            ramp = np.array([pal[3 * i:3 * i + 3] for i in used], dtype=np.int32).reshape(-1, 3)
        full = np.concatenate([sem, ramp], axis=0)[:self.colors]
        # drop ramp entries duplicating a semantic colour (keeps ties exact)
        _, first = np.unique(full, axis=0, return_index=True)
        self.palette = full[np.sort(first)]
        return self.palette

    def indices(self, img: Any) -> np.ndarray:
        """HxW uint8 palette indices: exact nearest colour per UNIQUE colour."""
        rgb = to_rgb(img)
        if self.palette is None:
            self.fit(rgb)
        pal = self.palette
        flat = rgb.reshape(-1, 3).astype(np.uint32)
        key = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
        uniq, inv = np.unique(key, return_inverse=True)
        uc = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255],
                      axis=1).astype(np.int32)
        near = np.empty(len(uc), dtype=np.int64)
        step = max(1, 2_000_000 // max(1, len(pal)))          # bounded scratch memory
        for i in range(0, len(uc), step):
            d = ((uc[i:i + step, None, :] - pal[None, :, :]) ** 2).sum(2)
            near[i:i + step] = d.argmin(1)
        return near.astype(np.uint8)[inv.ravel()].reshape(rgb.shape[:2])

    def _pimage(self, img: Any) -> Any:
        Image = _pil()
        idx = self.indices(img)
        out = Image.fromarray(idx, "P")
        flat = self.palette.astype(np.uint8).ravel().tolist()
        out.putpalette(flat + [0] * (768 - len(flat)))
        return out

    def encode(self, img: Any) -> bytes:
        """Indexed PNG bytes."""
        buf = io.BytesIO()
        self._pimage(img).save(buf, format="PNG", optimize=True)
        return buf.getvalue()

    def write(self, img: Any, path: str | os.PathLike) -> Path:
        """One indexed PNG (atomic write)."""
        data = self.encode(img)
        with atomic_open(path, "wb") as f:
            f.write(data)
        return Path(path)

    def write_sequence(self, frames: Iterable[Any], out_dir: str | os.PathLike,
                       pattern: str = "frame_{:04d}.png", start: int = 0) -> list[Path]:
        d = ensure_dir(out_dir)
        return [self.write(fr, d / pattern.format(start + i)) for i, fr in enumerate(frames)]

    def write_gif(self, frames: Sequence[Any], path: str | os.PathLike,
                  duration_ms: int = 800, loop: int = 0) -> Path:
        """Animated GIF, every frame on the writer's palette."""
        ims = [self._pimage(fr) for fr in frames]
        if not ims:
            raise ValueError("write_gif needs at least one frame")
        buf = io.BytesIO()
        ims[0].save(buf, format="GIF", save_all=True, append_images=ims[1:],
                    duration=int(duration_ms), loop=int(loop), optimize=False, disposal=1)
        with atomic_open(path, "wb") as f:
            f.write(buf.getvalue())
        return Path(path)


def exact_fraction(a: Any, b: Any) -> float:
    """Fraction of pixels identical between two images."""
    x, y = to_rgb(a), to_rgb(b)
    if x.shape != y.shape:
        raise ValueError(f"shape {x.shape} != {y.shape}")
    return float(np.all(x == y, axis=2).mean())


__all__ = ["PaletteWriter", "theme_colors", "to_rgb", "exact_fraction"]

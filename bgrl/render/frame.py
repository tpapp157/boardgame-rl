"""Frame composer.

    header band (full width)
    +-----------------------------+-------------+
    | board RenderOutput          | panel       |
    | (game render, chrome=board) | panel       |
    |                             | ...         |
    +-----------------------------+-------------+

SIZE IS CONSTANT PER GAMELOG: the layout is fixed by
the FIRST frame's board size plus the fixed panel column (widths and the
capacity-derived panel heights, panels.py). FrameComposer remembers that
layout and refuses a later board that does not fit or a panel list whose
capacities changed; a smaller board is centred horizontally, top-aligned.

A board may be 'svg' (embedded as a translate group: the strict SVG subset
has no <image>) or 'png' (a game that wraps an existing raster renderer): a
png board is pasted onto the rasterized frame by Frame.png(). That is why
compose() returns a Frame rather than a bare SVG string.

text_board() turns a text view into an SVG board on a fixed character grid
(games without render replay as text frames). The bundled
DejaVu Sans is proportional, so every character is placed in its own cell.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass

from bgrl.render import theme as T
from bgrl.render.output import Anchor, RenderOutput
from bgrl.render.panels import (HEADER_H, PANEL_GAP, SIDE_W, HeaderVM, PanelVM, capacity_key,
                                draw_header, draw_panel, panel_height)
from bgrl.render.raster import png_size, rasterize
from bgrl.render.svg import Svg, compose as compose_svg, esc, fnum, svg_body, text_width

MARGIN = 10


@dataclass(frozen=True)
class Layout:
    width: int
    height: int
    header_h: int
    board_box: tuple[int, int, int, int]                   # x, y, w, h
    panel_x: int
    panel_w: int
    panel_ys: tuple[int, ...]
    capacities: tuple[tuple, ...]


def layout_for(board_size: tuple[int, int] | None, panels: Sequence[PanelVM], *,
               side_w: int = SIDE_W, header_h: int = HEADER_H,
               min_board: tuple[int, int] = (320, 240)) -> Layout:
    """The layout for a board of `board_size` (None: text-less / board-less
    frame, min_board) and this panel list."""
    bw, bh = board_size if board_size is not None else min_board
    bw, bh = int(bw), int(bh)
    heights = [panel_height(p) for p in panels]
    col_h = sum(heights) + PANEL_GAP * max(0, len(heights) - 1)
    body_h = max(bh, col_h)
    pw = int(side_w) if panels else 0
    width = MARGIN + bw + (MARGIN + pw if panels else 0) + MARGIN
    height = int(header_h) + MARGIN + body_h + MARGIN
    ys, y = [], int(header_h) + MARGIN
    for h in heights:
        ys.append(y)
        y += h + PANEL_GAP
    return Layout(width=width, height=height, header_h=int(header_h),
                  board_box=(MARGIN, int(header_h) + MARGIN, bw, body_h),
                  panel_x=MARGIN + bw + MARGIN, panel_w=pw, panel_ys=tuple(ys),
                  capacities=tuple(capacity_key(p) for p in panels))


@dataclass(frozen=True)
class Frame:
    """A composed frame. svg: the full frame (a png board is a blank box
    here); board_png / board_xy: the png board pasted by png(); anchors:
    the board's anchors in FRAME coordinates."""
    svg: str
    width: int
    height: int
    layout: Layout
    board_png: bytes | None = None
    board_xy: tuple[int, int] = (0, 0)
    anchors: dict[str, Anchor] | None = None

    def png(self, scale: float = 1.0) -> bytes:
        """PNG bytes at `scale` (raster.rasterize; text as outlines)."""
        data = rasterize(self.svg, scale)
        if self.board_png is None:
            return data
        from PIL import Image
        base = Image.open(io.BytesIO(data)).convert("RGB")
        brd = Image.open(io.BytesIO(self.board_png)).convert("RGB")
        if scale != 1.0:
            bw, bh = png_size(self.board_png)
            brd = brd.resize((round(bw * scale), round(bh * scale)), Image.LANCZOS)
        base.paste(brd, (round(self.board_xy[0] * scale), round(self.board_xy[1] * scale)))
        out = io.BytesIO()
        base.save(out, format="PNG")
        return out.getvalue()


def _shift(a: Anchor, dx: float, dy: float) -> Anchor:
    # path strings cannot be re-translated cheaply; keep geometry boxes only
    x, y, w, h = a.bbox
    return Anchor.from_bbox(x + dx, y + dy, w, h, z=a.z)


def compose(header: HeaderVM, board: RenderOutput | None, panels: Sequence[PanelVM] = (),
            size: Layout | tuple[int, int] | None = None) -> Frame:
    """One frame: header band, board (left), panels (right column).
    size: a Layout (from an earlier frame; enforces constancy), a board box
    (w, h) to lay out for, or None (the board's own size)."""
    panels = tuple(panels)
    if isinstance(size, Layout):
        lay = size
        caps = tuple(capacity_key(p) for p in panels)
        if caps != lay.capacities:
            raise ValueError(f"panel capacities changed within one frame sequence: "
                             f"{caps} != {lay.capacities} (the frame size must stay constant)")
    else:
        bsz = tuple(size) if size is not None else \
            ((board.width, board.height) if board is not None else None)
        lay = layout_for(bsz, panels)
    bx, by, bw, bh = lay.board_box
    s = Svg(lay.width, lay.height)
    s.rect(0, 0, lay.width, lay.height, fill=T.PAPER)
    draw_header(s, header, 0, 0, lay.width, lay.header_h)
    png, xy, anchors = None, (bx, by), {}
    if board is None:
        s.rect(bx, by, bw, bh, fill="#f3f1ec", stroke=T.RULE)
        s.text("(no board)", bx + bw / 2, by + bh / 2, 13, T.MUTED, False, "cm")
    else:
        if board.width > bw or board.height > bh:
            raise ValueError(f"board {board.width}x{board.height} does not fit the frame's "
                             f"board box {bw}x{bh} (frame size is fixed by the first "
                             f"frame)")
        ox = bx + (bw - board.width) // 2
        oy = by                       # top-aligned: the panel column may be taller
        xy = (ox, oy)
        anchors = {k: _shift(a, ox, oy) for k, a in board.anchors.items()}
        if board.format == "svg":
            s.parts.append(f'<g transform="translate({fnum(ox)},{fnum(oy)})">')
            s.parts.append(svg_body(board.data))
            s.parts.append("</g>")
        else:
            s.rect(ox, oy, board.width, board.height, fill=T.PAPER)
            png = bytes(board.data)
    for vm, y in zip(panels, lay.panel_ys):
        draw_panel(s, vm, lay.panel_x, y, lay.panel_w)
    return Frame(svg=s.tostring(), width=lay.width, height=lay.height, layout=lay,
                 board_png=png, board_xy=xy, anchors=anchors)


class FrameComposer:
    """compose() with the layout fixed by the first frame (constant size per
    GameLog). board_size: fix the board box up front (e.g. the max over a
    game's text boards) instead of taking the first board's size."""

    def __init__(self, board_size: tuple[int, int] | None = None):
        self.layout: Layout | None = None
        self._board_size = board_size

    def compose(self, header: HeaderVM, board: RenderOutput | None,
                panels: Sequence[PanelVM] = ()) -> Frame:
        if self.layout is None:
            bsz = self._board_size or ((board.width, board.height) if board is not None
                                       else None)
            self.layout = layout_for(bsz, tuple(panels))
        return compose(header, board, panels, self.layout)


# ---------------------------------------------------------------------------
# boards
# ---------------------------------------------------------------------------
def board_from_layers(static: RenderOutput | None, dynamic: RenderOutput,
                      overlay_svg: str | None = None) -> RenderOutput:
    """One 'svg' board from render_static + render (+ an overlay document),
    anchors merged (dynamic wins), as Session.render composes 'full'."""
    if dynamic.format != "svg" or (static is not None and static.format != "svg"):
        raise ValueError("board_from_layers composes svg layers only")
    if static is not None and (static.width, static.height) != (dynamic.width, dynamic.height):
        raise ValueError(f"static {static.width}x{static.height} != dynamic "
                         f"{dynamic.width}x{dynamic.height}")
    bodies = [svg_body(static.data)] if static is not None else []
    bodies.append(svg_body(dynamic.data))
    if overlay_svg:
        bodies.append(svg_body(overlay_svg))
    anchors = {**(dict(static.anchors) if static is not None else {}), **dict(dynamic.anchors)}
    return RenderOutput("svg", compose_svg(dynamic.width, dynamic.height, *bodies),
                        dynamic.width, dynamic.height, anchors, tuple(dynamic.native_overlays))


TEXT_PX = 13
CELL_W = 8.4          # px per cell at TEXT_PX: DejaVu digits are 8.27 (tabular); M / W
#                       overhang their cell slightly, which keeps text compact
LINE_H = 17


def text_grid(text: str) -> tuple[int, int]:
    """(columns, rows) a text needs."""
    lines = str(text).split("\n")
    return max([len(ln) for ln in lines] + [1]), max(1, len(lines))


def text_board_size(cols: int, rows: int, px: float = TEXT_PX) -> tuple[int, int]:
    k = float(px) / TEXT_PX
    return (int(2 * MARGIN + cols * CELL_W * k + 0.999), int(2 * MARGIN + rows * LINE_H * k
                                                             + 0.999))


def text_board(text: str, cols: int | None = None, rows: int | None = None,
               px: float = TEXT_PX) -> RenderOutput:
    """A fixed-grid text board (svg). cols / rows fix the size (pass the max
    over a game for constant frames); longer lines / extra rows are cut."""
    c0, r0 = text_grid(text)
    cols = int(cols) if cols is not None else c0
    rows = int(rows) if rows is not None else r0
    w, h = text_board_size(cols, rows, px)
    k = float(px) / TEXT_PX
    cw, lh = CELL_W * k, LINE_H * k
    s = Svg(w, h)
    s.rect(0, 0, w, h, fill="#ffffff", stroke=T.RULE)
    for r, line in enumerate(str(text).split("\n")[:rows]):
        y = MARGIN + r * lh + lh * 0.75
        for c, ch in enumerate(line[:cols]):
            if ch == " ":
                continue
            # one glyph per cell, centred (proportional font on a grid)
            gx = MARGIN + c * cw + (cw - min(cw, text_width(ch, px))) / 2
            s.parts.append(f'<text x="{fnum(gx)}" y="{fnum(y)}" font-family="DejaVu Sans" '
                           f'font-size="{fnum(px)}" fill="{T.INK}">{esc(ch)}</text>')
    return RenderOutput("svg", s.tostring(), w, h, {})


__all__ = ["Layout", "Frame", "FrameComposer", "layout_for", "compose", "board_from_layers",
           "text_board", "text_grid", "text_board_size", "MARGIN"]

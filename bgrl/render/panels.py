"""Replay / report panels as SVG.

Panels take plain VIEW-MODEL dataclasses owned here, never play types: the
caller (bgrl-replay, analysis figures) maps snapshots / Analyzer outputs
onto them. Layout rule: NOTHING MOVES OR CHANGES SIZE BETWEEN FRAMES UNLESS
IT MEANS SOMETHING -- every panel's height is a function of its
view model's CAPACITY fields (max_rows, max_lines, ...), never of its
content; option ties sort on the original index; value charts are pinned to
[lo, hi] (an auto-scaled axis makes a confident position and a hopeless one
look alike); a placeholder ('--') is drawn where a number is missing.

    HeaderVM   game, turn, phase, ply, flags, title (+ total_plies, to_move)
    PlayersVM  rows of (seat chip, label, cells) with optional column titles
    PolicyVM   moves [(label, prob, chosen)], entropy, top1 (+ seat, n_legal)
    ValueVM    series per stream / seat over plies, current marker
    EventsVM   lines with chips (seat-coloured or neutral)
    ExtrasVM   Analyzer extras [(label, text)]
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from bgrl.render import theme as T
from bgrl.render.svg import Svg

HEADER_H = 44
SIDE_W = 400                 # default width of the panel column (frame.py)
PAD = 12
TITLE_H = 24                 # panel title band
ROW_H = 20
PANEL_GAP = 8
BACK = "#efece5"             # panel background
BAR_BACK = "#e2e0dc"
CHOSEN_BACK = "#e2e0dc"


def _pct(p: float | None) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    return f"{100.0 * float(p):.1f}%"


def _num(v: float | None) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    v = float(v)
    return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"


# ---------------------------------------------------------------------------
# view models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HeaderVM:
    game: str
    turn: int | None = None
    phase: str = ""
    ply: int = 0
    flags: tuple[str, ...] = ()
    title: str = ""
    total_plies: int | None = None
    to_move: int | None = None


@dataclass(frozen=True)
class PlayerRow:
    seat: int
    label: str
    cells: tuple[str, ...] = ()
    active: bool = False


@dataclass(frozen=True)
class PlayersVM:
    rows: tuple[PlayerRow, ...]
    columns: tuple[str, ...] = ()
    title: str = "PLAYERS"
    max_rows: int = 4


@dataclass(frozen=True)
class PolicyVM:
    """moves: (label, prob, chosen) in legal order; drawn sorted by prob
    (ties on legal order). The chosen move is always visible."""
    moves: tuple[tuple[str, float, bool], ...]
    entropy: float | None = None          # normalised by log(n_legal)
    top1: float | None = None
    seat: int | None = None
    n_legal: int | None = None
    title: str = "POLICY"
    note: str = ""
    max_rows: int = 10


@dataclass(frozen=True)
class ValueSeries:
    label: str
    points: tuple[float | None, ...]      # one per ply (None = gap)
    seat: int | None = None               # colour; None -> neutral ink
    current: float | None = None


@dataclass(frozen=True)
class ValueVM:
    series: tuple[ValueSeries, ...]
    current_ply: int | None = None
    total: int | None = None              # x extent in plies (constant per game)
    lo: float = 0.0
    hi: float = 1.0
    chance: float | None = None           # dashed reference line (e.g. 1/n)
    title: str = "VALUE"
    max_series: int = 4
    chart_h: int = 140


@dataclass(frozen=True)
class EventLine:
    text: str
    chips: tuple[tuple[str, int | None], ...] = ()    # (text, seat | None)


@dataclass(frozen=True)
class EventsVM:
    lines: tuple[EventLine, ...]
    title: str = "EVENTS"
    max_lines: int = 8


@dataclass(frozen=True)
class ExtrasVM:
    items: tuple[tuple[str, str], ...]
    title: str = "EXTRAS"
    max_rows: int = 4


PanelVM = PlayersVM | PolicyVM | ValueVM | EventsVM | ExtrasVM
PANEL_TYPES = (PlayersVM, PolicyVM, ValueVM, EventsVM, ExtrasVM)


# ---------------------------------------------------------------------------
# sizes (functions of capacity only)
# ---------------------------------------------------------------------------
def panel_height(vm: PanelVM) -> int:
    """Fixed height of a panel: title band + capacity rows + padding."""
    if isinstance(vm, PlayersVM):
        body = ROW_H * (int(vm.max_rows) + (1 if vm.columns else 0))
    elif isinstance(vm, PolicyVM):
        body = ROW_H * (int(vm.max_rows) + 1)          # + the summary line
    elif isinstance(vm, ValueVM):
        body = int(vm.chart_h) + 6 + ROW_H * int(vm.max_series)
    elif isinstance(vm, EventsVM):
        body = ROW_H * int(vm.max_lines)
    elif isinstance(vm, ExtrasVM):
        body = ROW_H * int(vm.max_rows)
    else:
        raise TypeError(f"not a panel view model: {type(vm).__name__}")
    return TITLE_H + body + PAD


def capacity_key(vm: PanelVM) -> tuple:
    """What fixes a panel's size (frame.py asserts it is constant)."""
    if isinstance(vm, PlayersVM):
        return ("players", vm.max_rows, bool(vm.columns))
    if isinstance(vm, PolicyVM):
        return ("policy", vm.max_rows)
    if isinstance(vm, ValueVM):
        return ("value", vm.max_series, vm.chart_h)
    if isinstance(vm, EventsVM):
        return ("events", vm.max_lines)
    if isinstance(vm, ExtrasVM):
        return ("extras", vm.max_rows)
    raise TypeError(f"not a panel view model: {type(vm).__name__}")


# ---------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------
def _seat_chip(svg: Svg, seat: int | None, x: float, y: float, h: float = 15) -> float:
    if seat is None:
        return 0.0
    w = 28
    svg.chip(x, y + (ROW_H - h) / 2, w, h, f"P{int(seat)}", 10, T.seat_color(int(seat)))
    return w + 6


def draw_header(svg: Svg, vm: HeaderVM, x: float, y: float, w: float,
                h: float = HEADER_H) -> None:
    svg.rect(x, y, w, h, fill=BACK)
    svg.line(x, y + h - 0.5, x + w, y + h - 0.5, T.RULE, 1)
    cy = y + h / 2
    cx = x + PAD
    cx += svg.text(vm.game, cx, cy, 17, T.INK, True, "lm", max_w=w * 0.3) + 16
    ply = f"ply {vm.ply}" + (f" / {vm.total_plies}" if vm.total_plies is not None else "")
    turn = f"turn {vm.turn}" if vm.turn is not None else "turn --"
    cx += svg.text(f"{ply}   {turn}   {vm.phase or '--'}", cx, cy, 13, T.MUTED, False,
                   "lm", max_w=w * 0.3) + 16
    if vm.to_move is not None:
        svg.text("to move", cx, cy, 11, T.MUTED, False, "lm")
        cx += 50
        svg.chip(cx, cy - 8, 30, 16, f"P{int(vm.to_move)}", 10, T.seat_color(int(vm.to_move)))
        cx += 40
    rx = x + w - PAD
    for f in reversed(tuple(vm.flags)):
        fw = max(40.0, len(str(f)) * 7.5 + 12)
        rx -= fw
        svg.chip(rx, cy - 9, fw, 18, str(f), 10, T.ACCENT)
        rx -= 6
    if vm.title:
        svg.text(vm.title, rx - 8, cy, 13, T.INK, False, "rm", max_w=max(10.0, rx - cx - 16))


def _frame(svg: Svg, vm: PanelVM, x: float, y: float, w: float) -> float:
    h = panel_height(vm)
    svg.rect(x, y, w, h, fill=BACK, stroke=T.RULE, sw=1)
    svg.text(vm.title, x + PAD, y + 8, 11, T.MUTED, True, "lt")
    return y + TITLE_H


def _players(svg: Svg, vm: PlayersVM, x: float, y: float, w: float) -> None:
    top = _frame(svg, vm, x, y, w)
    ncol = max([len(vm.columns)] + [len(r.cells) for r in vm.rows] + [0])
    lab_w = 120
    col_w = (w - 2 * PAD - 34 - lab_w) / ncol if ncol else 0
    x0 = x + PAD + 34 + lab_w
    if vm.columns:
        for j, c in enumerate(vm.columns):
            svg.text(c, x0 + (j + 1) * col_w - 4, top + ROW_H / 2, 10, T.MUTED, True, "rm",
                     max_w=col_w - 4)
        top += ROW_H
    for i, r in enumerate(vm.rows[:int(vm.max_rows)]):
        ry = top + i * ROW_H
        if r.active:
            svg.rect(x + 4, ry, w - 8, ROW_H, fill=CHOSEN_BACK)
        _seat_chip(svg, r.seat, x + PAD, ry)
        svg.text(r.label, x + PAD + 34, ry + ROW_H / 2, 12, T.INK, r.active, "lm",
                 max_w=lab_w - 6)
        for j, c in enumerate(r.cells[:ncol]):
            svg.text(c, x0 + (j + 1) * col_w - 4, ry + ROW_H / 2, 12, T.INK, False, "rm",
                     max_w=col_w - 4)


def _policy_rows(vm: PolicyVM) -> tuple[list[int], int]:
    """Indices to draw (prob desc, ties on legal order) and how many are
    folded into the '+ k more' row."""
    n = len(vm.moves)
    order = sorted(range(n), key=lambda i: (-float(vm.moves[i][1]), i))
    cap = int(vm.max_rows)
    if n <= cap:
        return order, 0
    shown = order[:cap - 1]
    chosen = [i for i in range(n) if vm.moves[i][2]]
    if chosen and chosen[0] not in shown:
        shown[-1] = chosen[0]
    return shown, n - len(shown)


def _policy(svg: Svg, vm: PolicyVM, x: float, y: float, w: float) -> None:
    top = _frame(svg, vm, x, y, w)
    if vm.seat is not None:
        svg.chip(x + w - PAD - 28, y + 5, 28, 15, f"P{int(vm.seat)}", 10,
                 T.seat_color(int(vm.seat)))
    n = vm.n_legal if vm.n_legal is not None else len(vm.moves)
    summ = (f"{n} legal   uniform {_pct(1.0 / n) if n else '--'}   top1 {_pct(vm.top1)}   "
            f"entropy {_num(vm.entropy) if vm.entropy is not None else '--'}")
    if vm.note:
        summ += "   " + vm.note
    svg.text(summ, x + PAD, top + ROW_H / 2, 11, T.MUTED, False, "lm", max_w=w - 2 * PAD)
    top += ROW_H
    if not vm.moves:
        svg.text("--", x + PAD, top + ROW_H / 2, 12, T.MUTED, False, "lm")
        return
    rows, folded = _policy_rows(vm)
    bar_w, num_w = 90, 52
    lab_w = w - 2 * PAD - 16 - bar_w - num_w - 8
    for k, i in enumerate(rows):
        label, p, chosen = vm.moves[i]
        ry = top + k * ROW_H
        if chosen:
            svg.rect(x + 4, ry + 1, w - 8, ROW_H - 2, fill=CHOSEN_BACK)
            svg.text(">", x + PAD, ry + ROW_H / 2, 12, T.INK, True, "lm")
        svg.text(label, x + PAD + 16, ry + ROW_H / 2, 12, T.INK, bool(chosen), "lm",
                 max_w=lab_w)
        bx = x + w - PAD - num_w - bar_w
        svg.bar(bx, ry + 6, bar_w, 8, float(p), T.INK if chosen else T.SELECTED,
                back=BAR_BACK)
        svg.text(_pct(p), x + w - PAD, ry + ROW_H / 2, 12, T.INK, bool(chosen), "rm")
    if folded:
        rest = [i for i in range(len(vm.moves)) if i not in set(rows)]
        tot = sum(float(vm.moves[i][1]) for i in rest)
        ry = top + len(rows) * ROW_H
        svg.text(f"+ {folded} more   {_pct(tot)} total", x + PAD + 16, ry + ROW_H / 2, 11,
                 T.MUTED, True, "lm")


def _series_color(s: ValueSeries, k: int) -> str:
    if s.seat is not None:
        return T.seat_color(int(s.seat))
    return (T.INK, T.MUTED, T.ACCENT, T.GOOD)[k % 4]


def _value(svg: Svg, vm: ValueVM, x: float, y: float, w: float) -> None:
    top = _frame(svg, vm, x, y, w)
    lo, hi = float(vm.lo), float(vm.hi)
    if not hi > lo:
        raise ValueError(f"ValueVM needs hi > lo, got [{lo}, {hi}]")
    cx0, cw, ch = x + PAD + 22, w - 2 * PAD - 22, float(vm.chart_h)

    def ypos(v: float) -> float:
        f = (min(hi, max(lo, float(v))) - lo) / (hi - lo)
        return top + ch * (1 - f)

    svg.rect(cx0, top, cw, ch, fill="#faf9f7", stroke=T.RULE)
    for f in (0.25, 0.5, 0.75):
        svg.line(cx0, top + ch * (1 - f), cx0 + cw, top + ch * (1 - f), T.RULE, 0.8)
    for f in (0.0, 0.5, 1.0):
        v = lo + (hi - lo) * f
        svg.text(f"{v:g}", cx0 - 4, top + ch * (1 - f), 9, T.MUTED, False, "rm")
    if vm.chance is not None and lo < float(vm.chance) < hi:
        yc = ypos(vm.chance)
        svg.dashed([(cx0, yc), (cx0 + cw, yc)], T.MUTED, 1.0, 4, 4)
    longest = max([len(s.points) for s in vm.series] + [1])
    total = max(2, int(vm.total) if vm.total else longest)

    def xpos(i: int) -> float:
        return cx0 + cw * i / (total - 1)

    if vm.current_ply is not None:
        nx = xpos(min(int(vm.current_ply), total - 1))
        svg.line(nx, top, nx, top + ch, T.INK, 1.0, stroke_opacity=0.35)
    series = tuple(vm.series[:int(vm.max_series)])
    for k, s in enumerate(series):
        run: list[tuple[float, float]] = []
        col = _series_color(s, k)
        for i, v in enumerate(s.points[:total]):
            if v is None or (isinstance(v, float) and math.isnan(v)):
                if len(run) > 1:
                    svg.polyline(run, col, 1.8, join="round")
                run = []
                continue
            run.append((xpos(i), ypos(v)))
        if len(run) > 1:
            svg.polyline(run, col, 1.8, join="round")
        elif len(run) == 1:
            svg.circle(run[0][0], run[0][1], 2, fill=col)
    ly = top + ch + 6
    for k, s in enumerate(series):
        ry = ly + k * ROW_H
        col = _series_color(s, k)
        svg.rect(x + PAD, ry + 6, 10, 8, fill=col)
        svg.text(s.label, x + PAD + 16, ry + ROW_H / 2, 11, T.INK, False, "lm",
                 max_w=w - 2 * PAD - 160)
        cur = s.current
        if cur is not None and not (isinstance(cur, float) and math.isnan(cur)):
            f = (min(hi, max(lo, float(cur))) - lo) / (hi - lo)
            svg.bar(x + w - PAD - 130, ry + 6, 70, 8, f, col, back=BAR_BACK)
        svg.text(_num(cur), x + w - PAD, ry + ROW_H / 2, 11, T.INK, False, "rm")


def _events(svg: Svg, vm: EventsVM, x: float, y: float, w: float) -> None:
    top = _frame(svg, vm, x, y, w)
    cap = int(vm.max_lines)
    lines = list(vm.lines)
    if not lines:
        svg.text("--", x + PAD, top + ROW_H / 2, 12, T.MUTED, False, "lm")
        return
    over = len(lines) > cap
    show = lines[:cap - 1] if over else lines
    for i, ln in enumerate(show):
        ry = top + i * ROW_H
        cx = x + PAD
        for text, seat in ln.chips:
            fill = T.seat_color(int(seat)) if seat is not None else T.NEUTRAL
            cw = max(24.0, len(str(text)) * 6.5 + 10)
            svg.chip(cx, ry + 3, cw, ROW_H - 6, str(text), 9, fill)
            cx += cw + 4
        svg.text(ln.text, cx + 2, ry + ROW_H / 2, 12, T.INK, False, "lm",
                 max_w=max(10.0, x + w - PAD - cx - 2))
    if over:
        svg.text(f"+ {len(lines) - len(show)} more", x + PAD, top + len(show) * ROW_H
                 + ROW_H / 2, 11, T.MUTED, True, "lm")


def _extras(svg: Svg, vm: ExtrasVM, x: float, y: float, w: float) -> None:
    top = _frame(svg, vm, x, y, w)
    if not vm.items:
        svg.text("--", x + PAD, top + ROW_H / 2, 12, T.MUTED, False, "lm")
        return
    for i, (label, text) in enumerate(vm.items[:int(vm.max_rows)]):
        ry = top + i * ROW_H
        svg.text(label, x + PAD, ry + ROW_H / 2, 12, T.MUTED, False, "lm", max_w=w * 0.45)
        svg.text(text, x + w - PAD, ry + ROW_H / 2, 12, T.INK, True, "rm", max_w=w * 0.5)


_DRAW = {PlayersVM: _players, PolicyVM: _policy, ValueVM: _value, EventsVM: _events,
         ExtrasVM: _extras}


def draw_panel(svg: Svg, vm: PanelVM, x: float, y: float, w: float) -> int:
    """Draw one panel at (x, y) with width w; returns its (fixed) height."""
    fn = _DRAW.get(type(vm))
    if fn is None:
        raise TypeError(f"not a panel view model: {type(vm).__name__}")
    fn(svg, vm, x, y, w)
    return panel_height(vm)


def panel_svg(vm: PanelVM | HeaderVM, w: int = SIDE_W) -> str:
    """One panel as a standalone SVG document (live UI / tests)."""
    if isinstance(vm, HeaderVM):
        s = Svg(w, HEADER_H)
        draw_header(s, vm, 0, 0, w)
        return s.tostring()
    s = Svg(w, panel_height(vm))
    draw_panel(s, vm, 0, 0, w)
    return s.tostring()


def policy_vm(moves: Sequence[tuple[str, float, bool]], *, seat: int | None = None,
              max_rows: int = 10, title: str = "POLICY", note: str = "") -> PolicyVM:
    """PolicyVM with entropy (normalised by log n) and top1 computed."""
    ps = [max(0.0, float(p)) for _, p, _ in moves]
    n = len(ps)
    ent = -sum(p * math.log(p) for p in ps if p > 0)
    return PolicyVM(moves=tuple((str(a), float(p), bool(c)) for a, p, c in moves),
                    entropy=(ent / math.log(n)) if n > 1 else 0.0,
                    top1=max(ps) if ps else None, seat=seat, n_legal=n, title=title,
                    note=note, max_rows=max_rows)


__all__ = ["HEADER_H", "SIDE_W", "PANEL_GAP", "HeaderVM", "PlayerRow", "PlayersVM", "PolicyVM",
           "ValueSeries", "ValueVM", "EventLine", "EventsVM", "ExtrasVM", "PanelVM",
           "PANEL_TYPES", "panel_height", "capacity_key", "draw_header", "draw_panel",
           "panel_svg", "policy_vm"]

"""The interactive hooks of mygame: the position as text, typed moves, a
drawn board, clickable moves.

The board has the piles on top and one row per seat below. A viewer sees
its own hand face up and every other hand as card backs, so a drawing never
shows a card the viewer cannot see. Playing a card takes two clicks: the
card in your hand, then a pile. A swap has no place on the board, so the
client shows it as a button.

Anchors (the named, clickable parts of the drawing):
  pile:<i>    pile i (0-based), in the static layer
  card:<v>    the card of value v in the viewer's own hand
"""

from __future__ import annotations

from typing import Any

from mygame import engine

CARD_W, CARD_H, GAP = 34, 46, 6
PILE_W, LEFT, ROW_H, TOP = 118, 96, 60, 10


def notation(state: Any, move: Any) -> str:
    """What a player types: "7>2" plays a 7 on pile 2; "swap" swaps."""
    move = tuple(move)
    return "swap" if move == engine.SWAP else f"{move[1]}>{move[2] + 1}"


def move_visibility(state: Any, move: Any) -> str:
    """Every move is played face up: a card onto a pile, or a discarded hand."""
    return "public"


def view_json(state: Any, viewer: Any) -> dict:
    """The position as JSON: shown as tables in the terminal, sent to clients.
    "private" holds what only `viewer` may see: its own hand."""
    view = {
        "players": [{"seat": s, "score": state.scores[s],
                     "cards": sum(state.hands[s].values())} for s in range(state.num_players)],
        "public": {"deck": sum(state.deck.values()),
                   "piles": [f"prize {prize}: " + (" ".join(f"P{s}:{c}" for s, c in pile) or "-")
                             if prize else "closed"
                             for prize, pile in zip(state.prizes, state.piles)]},
    }
    if isinstance(viewer, int) and 0 <= viewer < state.num_players:
        view["private"] = {"hand": sorted(state.hands[viewer].elements())}
    return view


def prompt(state: Any, viewer: Any) -> str:
    return "game over" if state.is_terminal() else "play a card on a pile, or swap"


def _layout(spec: dict) -> tuple[int, int, int]:
    """(width, height, pile height): a function of the spec alone."""
    s = {**engine.DEFAULT_SPEC, **spec}
    pile_h = 36 + 18 * s["pile_size"]
    w = max(s["piles"] * (PILE_W + GAP), LEFT + engine.MAX_HAND * (CARD_W + GAP)) + 2 * GAP
    h = TOP + pile_h + GAP + s["num_players"] * ROW_H + GAP
    return w, h, pile_h


def render_size(spec: dict, view: Any = None) -> tuple[int, int]:
    w, h, _ = _layout(spec)
    return w, h


def render_static(spec: dict, view: Any) -> Any:
    """What never changes in a game: the paper, the pile frames, the seats."""
    from bgrl.render import theme as T
    from bgrl.render.output import RenderOutput
    from bgrl.render.svg import Svg
    w, h, pile_h = _layout(spec)
    full = {**engine.DEFAULT_SPEC, **spec}
    s = Svg(w, h)
    with s.layer("static"):
        s.rect(0, 0, w, h, fill=T.PAPER)
        for i in range(full["piles"]):
            s.anchor(f"pile:{i}")
            s.rect(GAP + i * (PILE_W + GAP), TOP, PILE_W, pile_h, fill="#ffffff",
                   stroke=T.RULE, rx=4)
        for seat in range(full["num_players"]):
            s.chip(GAP, TOP + pile_h + GAP + seat * ROW_H + 8, 26, 18, f"P{seat}", 11,
                   T.seat_color(seat))
    return RenderOutput("svg", s.tostring(), w, h, s.get_anchors())


def render(state: Any, view: Any) -> Any:
    """What changes: prizes, the cards on the piles, scores and hands."""
    from bgrl.render import theme as T
    from bgrl.render.output import RenderOutput
    from bgrl.render.svg import Svg
    w, h, pile_h = _layout(state.spec)
    held = set(view.seats)
    me = state.current_player if state.current_player in held else \
        (min(held) if len(held) == 1 else None)
    s = Svg(w, h)
    with s.layer("dynamic"):
        for i, prize in enumerate(state.prizes):
            x = GAP + i * (PILE_W + GAP)
            s.text(f"pile {i + 1}: prize {prize}" if prize else f"pile {i + 1}: closed",
                   x + 8, TOP + 10, px=12, bold=True)
            for k, (seat, card) in enumerate(state.piles[i]):
                s.chip(x + 8, TOP + 28 + 18 * k, 40, 16, str(card), 11, T.seat_color(seat))
        for seat in range(state.num_players):
            y = TOP + pile_h + GAP + seat * ROW_H
            s.text(f"{state.scores[seat]} pts", GAP, y + 36, px=12)
            hand = state.hands[seat]
            if seat in held or view.reveal:              # face up
                for k, card in enumerate(sorted(hand)):
                    x = LEFT + k * (CARD_W + GAP)
                    if seat == me:
                        s.anchor(f"card:{card}")
                    s.rect(x, y + 4, CARD_W, CARD_H, fill="#ffffff",
                           stroke=T.seat_color(seat), sw=2, rx=4)
                    label = str(card) if hand[card] == 1 else f"{card}x{hand[card]}"
                    s.text(label, x + CARD_W / 2, y + 4 + CARD_H / 2, px=14, bold=True,
                           anchor="cm")
            else:                                         # backs: only the count is public
                for k in range(sum(hand.values())):
                    s.rect(LEFT + k * (CARD_W + GAP), y + 4, CARD_W, CARD_H, fill=T.MUTED,
                           stroke=T.INK, rx=4)
    return RenderOutput("svg", s.tostring(), w, h, s.get_anchors())


def move_ui(state: Any, viewer: Any, legal: list) -> list[dict]:
    """One entry per legal move: the clicks that make it. A play is a click
    on the card, then on the pile; a swap has no clicks (a button)."""
    out = []
    for move in legal:
        move = tuple(move)
        if move == engine.SWAP:
            out.append({})
        else:
            out.append({"anchor_paths": [[f"card:{move[1]}", f"pile:{move[2]}"]]})
    return out


def describe_anchor(state: Any, anchor: str, viewer: Any) -> str | None:
    """Hover text for a part of the board."""
    kind, _, key = anchor.partition(":")
    if kind == "pile":
        i = int(key)
        totals = ", ".join(f"P{s} {t}" for s, t in enumerate(state.totals(i)) if t)
        return f"Pile {i + 1}, prize {state.prizes[i]}" + (f": {totals}" if totals else "")
    if kind == "card":
        return f"Your {key}: click it, then a pile"
    return None


def anchor_of_entity(state: Any, seat: int, tensor: str, row: int) -> str | None:
    """Where a row of the encoding is drawn: hand_x rows are the distinct card
    values in ascending order, pile_x rows are the piles."""
    if tensor == "pile_x":
        return f"pile:{row}"
    values = sorted(state.hands[seat])
    if tensor == "hand_x" and 0 <= row < len(values):
        return f"card:{values[row]}"
    return None


HOOKS = dict(notation=notation, move_visibility=move_visibility, view_json=view_json,
             prompt=prompt, render=render,
             render_static=render_static, render_size=render_size, move_ui=move_ui,
             describe_anchor=describe_anchor, anchor_of_entity=anchor_of_entity)

"""Goofspiel interactive hooks.

view_json: players [{seat, label, score, hand_count}], public {prize,
revealed prizes, won prizes per seat}, private {my hand}; prompt
"Bid on the <prize>"; notation "b<n>" (parse accepts "b4", "4", "bid 4").
Bids are 'reveal_later': a bid stays hidden from the other seats until its
round resolves (reveal_ply), so a pending bid never leaks. The resolving
ply emits the bids and the winner as one public event. A small SVG board
comes from render / move_ui / describe_anchor.

Imported by goofspiel.py; duck-typed, no engine import.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

RULES = ("Goofspiel: every player holds bid cards 1..K. Each round a prize card is turned "
         "up and every player secretly bids one card (here: in seat order, bids hidden "
         "until the round resolves). The highest UNIQUE bid takes the prize's points; tied "
         "bids are disqualified, and with no unique bid the prize is discarded. Bid cards "
         "are spent. After K rounds the most points wins (ties split).")


def _viewer_seat(viewer: Any) -> int | None:
    return viewer if isinstance(viewer, int) and viewer >= 0 else None


def describe_move(state: Any, move: Any, viewer: Any = None, form: str = "long") -> str:
    return f"b{int(move)}" if form == "short" else f"Bid {int(move)}"


def notation(state: Any, move: Any) -> str:
    return f"b{int(move)}"


_PARSE = re.compile(r"\s*(?:b|bid)?\s*(\d+)\s*", re.IGNORECASE)


def parse(state: Any, text: str) -> int | None:
    m = _PARSE.fullmatch(text or "")
    return int(m.group(1)) if m else None


def move_visibility(state: Any, move: Any) -> str:
    return "reveal_later"


def reveal_ply(prev: Any, move: Any, cur: Any) -> bool:
    """A ply that resolves a round reveals that round's bids."""
    return cur.round > prev.round


def trace_to_events(prev: Any, move: Any, cur: Any, entries: list) -> list[dict]:
    p = int(prev.current_player)
    out = [{"kind": "move", "text": f"P{p}: Bid {int(move)}", "visibility": "reveal_later"}]
    for e in entries:
        if e.get("kind") == "resolve":
            w = int(e["winner"])
            who = f"P{w}" if w >= 0 else "nobody (tied bids)"
            out.append({"kind": "resolve", "visibility": "public", "auto": True,
                        "text": f"bids {list(e['bids'])}: {who} takes prize {e['prize']}",
                        "data": {"bids": list(e["bids"]), "winner": w, "prize": e["prize"]}})
    return out


def view_json(state: Any, viewer: Any) -> dict[str, Any]:
    n = state.num_players
    won: list[list[int]] = [[] for _ in range(n)]
    for prize, _bids, w in state.history:
        if w >= 0:
            won[w].append(int(prize))
    v: dict[str, Any] = {
        "players": [{"seat": s, "label": f"P{s}", "score": int(state.points[s]),
                     "hand_count": len(state.public_hand(s))} for s in range(n)],
        "public": {"round": int(state.round), "prize": int(state.prize),
                   "revealed_prizes": [int(p) for p, _b, _w in state.history],
                   "won": won},
    }
    s = _viewer_seat(viewer)
    if s is not None and s < n:
        v["private"] = {"hand": [int(x) for x in state.hands[s]]}
    return v


def prompt(state: Any, viewer: Any) -> str:
    if state.is_terminal():
        return "game over"
    return f"Bid on the {state.prize}"


def rules_text(spec: Mapping[str, Any]) -> str:
    return RULES


def hidden_tokens(state: Any, seat: int) -> tuple[str, ...]:
    """Strings `seat` must never see: the other seats' pending bids as the
    move text the framework would print ('P1: Bid 3')."""
    return tuple(f"P{s}: Bid {b}" for s, b in enumerate(state.pending) if s != seat)


# ---- render --------------------------------------------------------------------
# A small SVG board: prize row on top, one row per seat. The viewer's own
# hand is face up with anchors hand:me:<value> (its click targets); every
# other hand is drawn as positional backs hand:p<s>:<i>, so no render
# depends on a card the viewer cannot see. Size depends only on the spec.
CARD_W, CARD_H, GAP, LEFT, TOP, ROW_H = 36, 50, 6, 120, 84, 66


def render_size(spec: Mapping[str, Any], view: Any = None) -> tuple[int, int]:
    k, n = int(spec.get("n_cards", 6)), int(spec.get("num_players", 2))
    return (LEFT + k * (CARD_W + GAP) + 14, TOP + n * ROW_H + 10)


def _view_seat(view: Any) -> int | None:
    seats = list(getattr(view, "seats", ()) or ())
    return int(seats[0]) if len(seats) == 1 else None


def render_static(spec: Mapping[str, Any], view: Any) -> Any:
    from bgrl.render import theme as T
    from bgrl.render.output import RenderOutput
    from bgrl.render.svg import Svg
    w, h = render_size(spec, view)
    n = int(spec.get("num_players", 2))
    me = _view_seat(view)
    s = Svg(w, h)
    with s.layer("static"):
        s.rect(0, 0, w, h, fill=T.PAPER)
        s.text("Prize", 14, 20, px=13, fill=T.MUTED, bold=True)
        s.text("Taken", LEFT + 60, 12, px=11, fill=T.MUTED)
        for seat in range(n):
            y = TOP + seat * ROW_H
            s.rect(6, y - 4, w - 12, ROW_H - 6, stroke=T.RULE, sw=1, rx=4)
            s.chip(14, y + 4, 22, 18, f"P{seat}", 11, T.seat_color(seat))
            if seat == me:
                s.text("you", 40, y + 8, px=11, fill=T.MUTED)
    return RenderOutput("svg", s.tostring(), w, h, s.get_anchors())


def _card(s: Any, x: float, y: float, label: str | None, aid: str | None, color: str,
          dim: bool = False) -> None:
    from bgrl.render import theme as T
    if aid:
        s.anchor(aid)
    if label is None:
        s.rect(x, y, CARD_W, CARD_H, fill=T.MUTED, stroke=T.INK, sw=1, rx=4)
        return
    s.rect(x, y, CARD_W, CARD_H, fill="#ffffff", stroke=color, sw=2, rx=4,
           opacity=0.45 if dim else None)
    s.text(label, x + CARD_W / 2, y + CARD_H / 2, px=18, bold=True, fill=T.INK, anchor="cm")


def render(state: Any, view: Any) -> Any:
    from bgrl.render import theme as T
    from bgrl.render.output import RenderOutput
    from bgrl.render.svg import Svg
    w, h = render_size(state.spec, view)
    n = state.num_players
    held = {int(x) for x in getattr(view, "seats", ()) or ()}
    acting = getattr(view, "acting", None)        # simultaneous round
    if acting is not None and int(acting) in held:
        me = int(acting)
    else:
        me = int(state.current_player) if (not state.is_terminal()
                                           and state.current_player in held) else _view_seat(view)
    reveal = bool(getattr(view, "reveal", False))
    s = Svg(w, h)
    with s.layer("dynamic"):
        if not state.is_terminal():
            _card(s, 60, 12, str(state.prize), "prize", T.ACCENT)
        s.text(f"round {min(state.round + 1, state.n_cards)}/{state.n_cards}", 14, 46,
               px=11, fill=T.MUTED)
        x = LEFT + 100
        for prize, _bids, win in state.history:
            s.chip(x, 8, 22, 18, str(prize), 11, T.seat_color(win) if win >= 0 else T.RULE)
            x += 26
        for seat in range(n):
            y = TOP + seat * ROW_H
            s.anchor(f"score:p{seat}")
            s.text(f"{state.points[seat]} pts", 40, y + 30, px=12, bold=True)
            x0 = LEFT
            if seat in held or reveal:
                hand = list(state.hands[seat])
                for i, v in enumerate(hand):
                    aid = f"hand:me:{v}" if seat == me else f"hand:p{seat}:{i}"
                    _card(s, x0 + i * (CARD_W + GAP), y + 2, str(v), aid,
                          T.seat_color(seat))
                if seat < len(state.pending):
                    s.anchor(f"bid:p{seat}")
                    s.text(f"bid {state.pending[seat]}", w - 60, y + 30, px=12,
                           fill=T.seat_color(seat), bold=True)
            else:
                pub = state.public_hand(seat)
                for i in range(len(pub)):
                    _card(s, x0 + i * (CARD_W + GAP), y + 2, None, f"hand:p{seat}:{i}",
                          T.seat_color(seat))
                if seat < len(state.pending):
                    s.text("bid placed", w - 70, y + 30, px=11, fill=T.MUTED)
    return RenderOutput("svg", s.tostring(), w, h, s.get_anchors())


def legal_for(state: Any, seat: int) -> list[int]:
    """The bids `seat` may make in the open round: its hand while
    it has not bid this round, else []. The bid phase is declared
    simultaneous, so a Session lets every seat bid at once and commits the
    round in seat order (the engine stays serialised)."""
    if state.is_terminal() or not 0 <= int(seat) < state.num_players \
            or int(seat) < len(state.pending):
        return []
    return list(state.hands[int(seat)])


def move_ui(state: Any, viewer: Any, legal: list) -> list[dict[str, Any]]:
    """A bid is a click on that card of the viewer's own hand (any seat
    still to bid this round: simultaneous play)."""
    seat = _viewer_seat(viewer)
    mine = seat is not None and bool(legal_for(state, seat))
    return [{"anchor_paths": [[f"hand:me:{int(m)}"]] if mine else []} for m in legal]


def anchor_of_entity(state: Any, seat: int, tensor: str, row: int) -> str | None:
    """Saliency: row `row` of `seat`'s encoded 'hand_x' is its
    row-th card in ascending order, drawn for that seat as hand:me:<value>."""
    if tensor != "hand_x":
        return None
    hand = list(state.hands[int(seat)])
    return f"hand:me:{int(hand[row])}" if 0 <= int(row) < len(hand) else None


def describe_anchor(state: Any, anchor: str, viewer: Any) -> str | None:
    if anchor == "prize":
        return f"Prize card {state.prize} (round {state.round + 1} of {state.n_cards})"
    parts = anchor.split(":")
    if parts[0] == "hand" and len(parts) == 3:
        if parts[1] == "me":
            return f"Your card {parts[2]}: click to bid it"
        return f"{parts[1].upper()}'s card"
    if parts[0] == "score" and len(parts) == 2:
        seat = int(parts[1][1:])
        if 0 <= seat < state.num_players:
            return f"P{seat}: {state.points[seat]} points"
    if parts[0] == "bid" and len(parts) == 2:
        return f"{parts[1].upper()}'s pending bid"
    return None


__all__ = ["describe_move", "notation", "parse", "move_visibility", "reveal_ply",
           "trace_to_events", "view_json", "prompt", "rules_text", "hidden_tokens", "RULES",
           "render", "render_static", "render_size", "move_ui", "describe_anchor", "legal_for",
           "anchor_of_entity"]

"""Kuhn poker interactive hooks, kept minimal. Bets are public; a seat's card is private until the showdown,
which reveals the live cards as one public event. Duck-typed: no engine
import (kuhn.py imports this module).
"""

from __future__ import annotations

from typing import Any

RANKS = "JQKA"


def _card(c: int) -> str:
    return RANKS[c] if 0 <= c < len(RANKS) else str(c)


def describe_move(state: Any, move: Any, viewer: Any = None, form: str = "long") -> str:
    facing = getattr(state, "bettor", None) is not None
    if move == "b":
        return "call" if facing else "bet"
    return "fold" if facing else "check"


def notation(state: Any, move: Any) -> str:
    return str(move)


def move_visibility(state: Any, move: Any) -> str:
    return "public"


def trace_to_events(prev: Any, move: Any, cur: Any, entries: list) -> list[dict]:
    p = int(prev.current_player)
    out = [{"kind": "move", "visibility": "public",
            "text": f"P{p}: {describe_move(prev, move)}"}]
    for e in entries:
        if e.get("kind") == "showdown":
            cards = ", ".join(f"P{s} {_card(c)}" for s, c in zip(e["live"], e["cards"]))
            out.append({"kind": "showdown", "visibility": "public", "auto": True,
                        "text": f"showdown: {cards}; P{e['winner']} wins the pot",
                        "data": {"live": list(e["live"]), "winner": int(e["winner"])}})
    return out


def view_json(state: Any, viewer: Any) -> dict[str, Any]:
    n = state.num_players
    v: dict[str, Any] = {
        "players": [{"seat": s, "label": f"P{s}", "chips_in": int(state.contrib[s])}
                    for s in range(n)],
        "public": {"pot": int(sum(state.contrib)), "actions": "".join(state.history)},
    }
    if isinstance(viewer, int) and 0 <= viewer < n and state.cards is not None:
        v["private"] = {"card": _card(int(state.cards[viewer]))}
    return v


def prompt(state: Any, viewer: Any) -> str:
    if state.is_terminal():
        return "game over"
    return "call or fold" if state.bettor is not None else "check or bet"


__all__ = ["describe_move", "notation", "move_visibility", "trace_to_events", "view_json",
           "prompt"]

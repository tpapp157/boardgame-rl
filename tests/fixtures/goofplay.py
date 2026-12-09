"""Goofspiel with minimal interactive hooks, for the play tests.

Replaces the bundled game's hooks with describe_move (required), view_json,
reveal_later bids revealed when the round resolves, and a trace_to_events
mapping so the resolving ply's events carry both the bid and the resolution.
No render, no move_ui.
"""

import dataclasses

from bgrl.core.game import GameHooks
from bgrl.games import goofspiel as G


def describe_move(state, move, viewer=None, form="long"):
    return f"bid {int(move)}" if form == "short" else f"Bid {int(move)}"


def move_visibility(state, move):
    return "reveal_later"


def reveal_ply(prev, move, cur):
    return cur.round > prev.round


def trace_to_events(prev, move, cur, entries):
    p = int(prev.current_player)
    out = [{"kind": "move", "text": f"P{p}: Bid {int(move)}", "visibility": "reveal_later"}]
    for e in entries:
        if e.get("kind") == "resolve":
            w = e["winner"]
            who = f"P{w}" if w >= 0 else "nobody"
            out.append({"kind": "resolve", "visibility": "public", "auto": True,
                        "text": f"bids {e['bids']}: {who} takes prize {e['prize']}",
                        "data": {"bids": list(e["bids"]), "winner": w}})
    return out


def view_json(state, viewer):
    pub = {"round": state.round, "prize": state.prize, "points": list(state.points)}
    v = {"players": [{"seat": s, "label": f"P{s}", "points": state.points[s]}
                     for s in range(state.num_players)],
         "public": pub}
    if viewer is not None and viewer >= 0:
        v["private"] = {"hand": list(state.hands[viewer])}
    return v


HOOKS = GameHooks(describe_move=describe_move, move_visibility=move_visibility,
                  reveal_ply=reveal_ply, trace_to_events=trace_to_events,
                  view_json=view_json)
GM = dataclasses.replace(G.GOOFSPIEL, hooks=HOOKS)
GAME_PATH = "fixtures.goofplay:GM"
SPEC = {"num_players": 2, "n_cards": 4}

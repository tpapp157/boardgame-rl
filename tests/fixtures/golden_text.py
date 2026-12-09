"""Golden text cases: the text fallback for each Goofspiel phase and
viewer kind. Used by tests/unit/play/test_textview.py and by
`python -I tools/update_golden.py [--update]`, which writes
tests/golden/text/<game>/<case>.txt."""

from __future__ import annotations

from pathlib import Path

from bgrl.core.game import CHANCE_PLAYER
from bgrl.play.history import History
from bgrl.play.hooks import Hooks
from bgrl.play.textview import render_text
from bgrl.play.types import Awaiting, Principal, SlotView
from bgrl.play.views import SessionView, build_snapshot, events_for, over_of
from fixtures import goofplay as GP

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "golden" / "text"
SEED = 20261113
MOVES = [3, 1, 2, 4, 4, 2]     # a complete 2-player, 4-card game (round 4 is settled)

P0 = Principal("p0", "seat", frozenset({0}))
P1 = Principal("p1", "seat", frozenset({1}))
SPECTATOR = Principal("spec", "spectator")
HOTSEAT = Principal("hot", "seat", frozenset({0, 1}))
HOST = Principal("host", "host", frozenset(), may_reveal=True)


def history(n_plies: int) -> History:
    h = History(Hooks(GP.GM), GP.SPEC, SEED)
    for m in MOVES[:n_plies]:
        h.apply(m)
    return h


def session_view(h: History, **kw) -> SessionView:
    st = h.state
    if st.is_terminal():
        aw, over = Awaiting("over"), over_of(GP.GM, st)
    else:
        cp = int(st.current_player)
        aw, over = Awaiting("external", (cp,) if cp != CHANCE_PLAYER else ()), None
    slots = (SlotView(0, (0,), "external", "P0"), SlotView(1, (1,), "external", "P1"))
    base = dict(game="goofspiel", spec=dict(GP.SPEC), seed=SEED, version=h.head_ply,
                awaiting=aw, over=over, slots=slots)
    base.update(kw)
    return SessionView(**base)


def text(h: History, sv: SessionView, p: Principal, at_ply: int | None = None) -> str:
    hooks = h.hooks
    snap = build_snapshot(hooks, h, sv, p, at_ply)
    return render_text(snap, events_for(h, sv, p, at_ply),
                       branched=bool(h.list_variations()))


def cases() -> dict[str, str]:
    """{case name: rendered text} for game 'goofspiel'."""
    out = {}
    h0 = history(0)
    out["start_seat0"] = text(h0, session_view(h0), P0)
    out["start_spectator"] = text(h0, session_view(h0), SPECTATOR)
    h1 = history(1)
    out["pending_bid_seat1"] = text(h1, session_view(h1), P1)       # P0's bid hidden
    out["pending_bid_seat0"] = text(h1, session_view(h1), P0)       # own bid shown
    h3 = history(3)
    out["after_round_seat1"] = text(h3, session_view(h3), P1)
    out["past_seat0"] = text(h3, session_view(h3), P0, at_ply=1)
    out["diagnostic_spoiled_host"] = text(
        h3, session_view(h3, play_mode="diagnostic", spoiled_by=frozenset({"host"})), HOST)
    out["curtain_hotseat"] = text(h3, session_view(h3, handoff="curtain", curtain_seat=0),
                                  HOTSEAT)
    out["curtain_confirmed"] = text(h3, session_view(h3, handoff="curtain", curtain_seat=1),
                                    HOTSEAT)
    h8 = history(len(MOVES))
    out["over_seat0"] = text(h8, session_view(h8), P0)
    return out


def path(case: str, game: str = "goofspiel") -> Path:
    return GOLDEN_DIR / game / f"{case}.txt"

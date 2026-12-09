"""Events, visibility, redaction.

The game is a mini Goofspiel stub: each round P0 then P1 bid a card; P1's
bid resolves the round (the prize goes to the higher bid). Tests that need
it make bids 'reveal_later' with reveal_ply = "a round resolved".
"""

import copy

import numpy as np
import pytest

from bgrl.core import game as G
from bgrl.core.errors import EngineError
from bgrl.play import events as E
from bgrl.play import hooks as H
from bgrl.play.types import Event, PlayError, Principal
from fixtures import schemas as FX


class FakeEncoder:
    schema = FX.SCHEMA
    actions = FX.ACTIONS
    encoder_version = FX.ENCODER_VERSION

    def encode(self, state, player, view="infoset"):
        return {}

    def move_to_cell(self, state, player, move):
        return (0, 0)


class Goof:
    """Mini Goofspiel, 3 cards, fixed prize order; optional trace."""

    def __init__(self, spec, seed, cfg=None):
        self.n = int(spec.get("n", 3))
        self.num_players = 2
        self.hands = [list(range(1, self.n + 1)) for _ in range(2)]
        self.prizes = list(range(self.n, 0, -1))
        self.score = [0, 0]
        self.pending = None
        self.current_player = 0
        self.turn = 0
        self.phase = "bid"
        self.trace = [] if spec.get("trace") else None

    def legal_moves(self):
        return [("bid", c) for c in self.hands[self.current_player]]

    def apply(self, move):
        _, c = move
        p = self.current_player
        self.hands[p].remove(c)
        if self.trace is not None:
            self.trace.append({"kind": "move", "text": f"P{p} bids {c}",
                               "visibility": "reveal_later"})
        if p == 0:
            self.pending = c
            self.current_player = 1
            return
        a, b = self.pending, c
        prize = self.prizes.pop()
        if a != b:
            self.score[0 if a > b else 1] += prize
        if self.trace is not None:
            self.trace.append({"kind": "prize", "text": f"prize {prize} resolved",
                               "visibility": "public", "chance": True,
                               "chips": [a, b], "auto": True})
        self.pending = None
        self.turn += 1
        self.current_player = 0

    def is_terminal(self):
        return not self.hands[1]

    def returns(self):
        if not self.is_terminal():
            return None
        s = np.asarray(self.score, dtype=np.float64)
        return {"win": G.tie_split(s)}

    def clone(self):
        c = copy.copy(self)
        c.hands = [list(h) for h in self.hands]
        c.prizes = list(self.prizes)
        c.score = list(self.score)
        c.trace = None if self.trace is None else list(self.trace)
        return c


def describe(state, move, viewer=None, form="long"):
    return f"Bid {move[1]}" if form == "long" else str(move[1])


def make_hooks(hidden=True, **hooks):
    hooks.setdefault("describe_move", describe)
    gm = G.GameModule(
        name="goof", max_seats=2, outcome="ffa", streams=(G.StreamSpec("win", "prob"),),
        phases=("bid",), hidden_info=hidden, encoder=FakeEncoder(), new_state=Goof,
        hooks=G.GameHooks(**hooks))
    return H.Hooks(gm)


P0 = Principal("p0", "seat", frozenset({0}))
P1 = Principal("p1", "seat", frozenset({1}))
SPEC = Principal("spec", "spectator")
HOST = Principal("host", "host", frozenset({0, 1}), may_reveal=True)
ALL = (P0, P1, SPEC, HOST)


def play(log, moves, spec=None):
    """Apply `moves` (card values, alternating seats) recording events."""
    st = Goof(spec or {}, 0)
    for ply, c in enumerate(moves):
        prev = st.clone()
        mark = E.trace_len(st)
        st.apply(("bid", c))
        log.record_ply(ply, prev, ("bid", c), st, E.trace_since(st, mark))
    return st


def round_resolved(prev, move, cur):
    return cur.turn != prev.turn


# ------------------------------------------------------------ acceptance

def test_redacted_not_dropped():
    log = E.EventLog(make_hooks(hidden=True))
    play(log, [1, 2, 3, 1])
    seqs = {p.id: [e.seq for e in log.filter(p)] for p in ALL}
    assert seqs["p0"] == seqs["p1"] == seqs["spec"] == seqs["host"] == [0, 1, 2, 3]
    ev0 = log.filter(P0)
    ev1 = log.filter(P1)
    assert not ev0[0].redacted and ev0[0].text == "P0: Bid 1"
    assert ev1[0].redacted and ev1[0].text == "P0 acts in bid" and ev1[0].data == {}
    assert not ev1[1].redacted and ev1[1].text == "P1: Bid 2"
    assert all(e.redacted for e in log.filter(SPEC))
    # the host holds both seats: sees everything without revealing
    assert not any(e.redacted for e in log.filter(HOST))
    for e in ev1:
        assert Event.from_json(e.to_json()) == e


def omni_diff(prev, move, cur):
    return [{"kind": "bid", "text": f"bid {move[1]}", "visibility": "public"},
            {"kind": "deck", "text": f"prizes left {cur.prizes}",
             "visibility": "omniscient"}]


def test_omniscient_dropped():
    log = E.EventLog(make_hooks(diff_events=omni_diff))
    play(log, [1, 2])
    for p in (P0, P1, SPEC, HOST):
        evs = log.filter(p)
        assert [e.seq for e in evs] == [0, 2]
        assert all(e.kind == "bid" for e in evs)
    evs = log.filter(HOST, reveal=True)
    assert [e.seq for e in evs] == [0, 1, 2, 3]
    assert evs[1].text == "prizes left [3, 2, 1]" and not evs[1].redacted
    with pytest.raises(PlayError) as ei:
        log.filter(P0, reveal=True)
    assert ei.value.code == "unauthorized"


def test_omniscient_kinds_declared():
    def diff(prev, move, cur):
        return [{"kind": "deckpeek", "text": "x", "visibility": "public"}]
    log = E.EventLog(make_hooks(diff_events=diff), omniscient_kinds={"deckpeek"})
    play(log, [1])
    assert log.records[0].visibility == "omniscient"
    assert log.filter(P0) == []


def test_fallback_text():
    log = E.EventLog(make_hooks(hidden=False))
    play(log, [2, 3])
    for p in ALL:
        assert [e.text for e in log.filter(p)] == ["P0: Bid 2", "P1: Bid 3"]
        assert all(e.kind == "move" and e.visibility == "public" and e.pause_ms == 0
                   for e in log.filter(p))
    hid = E.EventLog(make_hooks(hidden=True))
    play(hid, [2])
    assert hid.filter(P1)[0].text == "P0 acts in bid"
    assert hid.filter(P0)[0].text == "P0: Bid 2"


def test_fallback_viewer_dependent_labels():
    def desc(state, move, viewer=None, form="long"):
        return f"Bid {move[1]}" + ("" if viewer is None else f" (seen by {viewer})")
    log = E.EventLog(make_hooks(hidden=False, describe_move=desc))
    play(log, [2])
    assert log.filter(SPEC)[0].text == "P0: Bid 2"
    assert log.filter(P1)[0].text == "P0: Bid 2 (seen by 1)"


def test_reveal_later():
    """Goofspiel: bids hidden from the opponent until the round resolves."""
    hooks = make_hooks(move_visibility=lambda s, m: "reveal_later")
    log = E.EventLog(hooks, reveal_ply=round_resolved)
    st = Goof({}, 0)
    prev = st.clone()
    st.apply(("bid", 3))
    log.record_ply(0, prev, ("bid", 3), st)
    assert log.filter(P0)[0].text == "P0: Bid 3"
    assert log.filter(P1)[0].redacted and log.filter(SPEC)[0].redacted
    assert not log.move_revealed(0)
    prev = st.clone()
    st.apply(("bid", 1))
    log.record_ply(1, prev, ("bid", 1), st)
    for p in ALL:
        evs = log.filter(p)
        assert [e.redacted for e in evs] == [False, False]
        assert evs[0].text == "P0: Bid 3"
    assert log.move_revealed(0) and log.move_revealed(1)
    # viewing the past: as of ply 1 the bid was still hidden
    assert log.filter(P1, at_ply=1)[0].redacted
    assert not log.move_revealed(0, at_ply=1)
    # the next round's bid is hidden again
    prev = st.clone()
    st.apply(("bid", 2))
    log.record_ply(2, prev, ("bid", 2), st)
    assert log.filter(P1)[2].redacted
    # undo the resolving ply: the reveal goes with it
    log.truncate(1)
    assert log.filter(P1)[0].redacted and len(log.records) == 1
    assert log.next_seq == 1


def test_reveal_later_default_is_game_end():
    log = E.EventLog(make_hooks(move_visibility=lambda s, m: "reveal_later"))
    play(log, [1, 2, 2, 1, 3])
    assert all(e.redacted for e in log.filter(P1) if e.seat == 0)
    play(log2 := E.EventLog(make_hooks(move_visibility=lambda s, m: "reveal_later")),
         [1, 2, 2, 1, 3, 3])
    assert not any(e.redacted for e in log2.filter(SPEC))


# --------------------------------------------------------------- sources

def test_trace_source_wins_and_maps():
    log = E.EventLog(make_hooks(diff_events=omni_diff), reveal_ply=round_resolved)
    play(log, [1, 2], spec={"trace": True})
    kinds = [r.kind for r in log.records]
    assert kinds == ["move", "move", "prize"]            # trace beats diff_events
    prize = log.records[2]
    assert prize.chance and prize.auto and prize.pause_ms == E.DEFAULT_CHANCE_PAUSE_MS
    assert prize.data == {"chips": [1, 2]}
    assert prize.seat == 1
    assert log.filter(SPEC)[2].data == {"chips": [1, 2]}
    assert not log.records[0].chance and log.records[0].pause_ms == 0


def test_trace_hidden_text_never_in_stub():
    def diff(prev, move, cur):
        return [{"kind": "draw", "text": "P0 drew the ACE", "visibility": {"seats": [0]}},
                {"kind": "keep", "text": "P0 kept the KING",
                 "text_public": "P0 kept a card", "visibility": {"seats": [0]}}]
    log = E.EventLog(make_hooks(diff_events=diff))
    play(log, [1])
    e1 = log.filter(P1)
    assert [e.text for e in e1] == ["P0 acts", "P0 kept a card"]
    assert "ACE" not in repr([e.to_json() for e in e1])
    assert [e.text for e in log.filter(P0)] == ["P0 drew the ACE", "P0 kept the KING"]
    assert log.filter(HOST, reveal=True)[0].text == "P0 drew the ACE"


def test_trace_to_events_hook_and_pause_config():
    def t2e(prev, move, cur, entries):
        return [{"kind": "x", "text": f"{len(entries)} entries", "visibility": "public",
                 "chance": True}]
    log = E.EventLog(make_hooks(), trace_to_events=t2e, chance_pause_ms=50)
    play(log, [1, 1], spec={"trace": True})
    assert [r.text_public for r in log.records] == ["1 entries", "2 entries"]
    assert all(r.pause_ms == 50 for r in log.records)


def test_generic_trace_entry_inherits_move_visibility():
    st = Goof({}, 0)
    prev = st.clone()
    st.apply(("bid", 2))
    recs = E.collect_events(make_hooks(hidden=True), prev, ("bid", 2), st,
                            [{"kind": "secret", "card": 7}, "raw entry"], ply=0)
    assert [r.visibility for r in recs] == [{"seats": [0]}, {"seats": [0]}]
    assert recs[0].text_public == "P0 acts" and "7" in recs[0].text_full
    assert recs[1].kind == "trace" and recs[1].text_full == "raw entry"


def test_bad_event_dicts():
    st = Goof({}, 0)
    prev = st.clone()
    st.apply(("bid", 2))
    for bad in ({"kind": "a", "txet": "typo"}, {"kind": "a", "visibility": "secret"},
                {"kind": "a", "data": {"x": object()}}):
        h = make_hooks(diff_events=lambda p, m, c, b=bad: [b])
        with pytest.raises(EngineError):
            E.collect_events(h, prev, ("bid", 2), st, ply=0)


def test_chance_ply():
    st = Goof({}, 0)
    prev = st.clone()
    recs = E.collect_events(make_hooks(hidden=False), prev, ("bid", 1), st, ply=0,
                            mover=G.CHANCE_PLAYER)
    assert recs[0].seat is None and recs[0].chance
    assert recs[0].pause_ms == E.DEFAULT_CHANCE_PAUSE_MS
    assert recs[0].text_public == "chance: Bid 1"


# ------------------------------------------------------------- move view

def test_move_view():
    hooks = make_hooks(hidden=True, notation=lambda s, m: f"b{m[1]}")
    st = Goof({}, 0)
    v = E.move_view(hooks, st, ("bid", 2), P0)
    assert v == {"move": ["bid", 2], "notation": "b2", "label": "Bid 2"}
    stub = E.move_view(hooks, st, ("bid", 2), P1)
    assert stub == {"kind": "move", "redacted": True, "label": "P0 acts in bid"}
    assert E.move_view(hooks, st, ("bid", 2), SPEC)["redacted"]
    assert E.move_view(hooks, st, ("bid", 2), HOST)["label"] == "Bid 2"
    rl = make_hooks(move_visibility=lambda s, m: "reveal_later")
    assert E.move_view(rl, st, ("bid", 2), P1)["redacted"]
    assert E.move_view(rl, st, ("bid", 2), P1, revealed=True)["move"] == ["bid", 2]
    pub = make_hooks(hidden=False)
    assert E.move_view(pub, st, ("bid", 2), SPEC)["notation"] == "Bid 2"


def test_hook_viewer():
    assert E.hook_viewer(SPEC) is None
    assert E.hook_viewer(P1, 0) == 1
    assert E.hook_viewer(HOST, 1) == 1 and E.hook_viewer(HOST) == 0


# ---------------------------------------------------------- since_my_turn

def test_since_my_turn():
    log = E.EventLog(make_hooks(hidden=False))
    play(log, [1, 2, 3, 1, 2])
    assert [e.ply for e in log.since_my_turn(P0)] == []
    assert [e.ply for e in log.since_my_turn(P1)] == [4]
    assert [e.ply for e in log.since_my_turn(P0, at_ply=4)] == [3]
    assert [e.ply for e in log.since_my_turn(SPEC)] == [4]
    fresh = E.EventLog(make_hooks(hidden=False))
    play(fresh, [1])
    assert [e.ply for e in fresh.since_my_turn(P1)] == [0]


def test_record_ply_order_and_replay_determinism():
    log = E.EventLog(make_hooks())
    play(log, [1, 2])
    with pytest.raises(EngineError):
        log.record_ply(5, Goof({}, 0), ("bid", 1), Goof({}, 0))
    again = E.EventLog(make_hooks())
    play(again, [1, 2, 3])
    again.truncate(2)
    assert again.records == log.records


def test_event_record_json_roundtrip():
    log = E.EventLog(make_hooks(move_visibility=lambda s, m: "reveal_later"),
                     reveal_ply=round_resolved)
    play(log, [1, 2, 3], spec={"trace": True})
    log2 = E.EventLog(make_hooks(hidden=True))
    play(log2, [1])
    for r in log.records + log2.records:
        j = r.to_json()
        assert E.EventRecord.from_json(j) == r
    assert log2.records[0].to_json()["text_by_seat"] == {"0": "P0: Bid 1"}

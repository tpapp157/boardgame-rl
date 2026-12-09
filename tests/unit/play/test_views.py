"""Snapshot assembly per principal."""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np

from bgrl.core.gamelog import seed_fingerprint
from bgrl.eval.ratings import ranking_of
from bgrl.play.types import Awaiting, Principal, Snapshot
from bgrl.play.views import build_snapshot, curtain_state, over_of, ranking, undo_depth_for
from fixtures import golden_text as GT
from fixtures import goofplay as GP
from fixtures import playsess as PS

P0, P1, SPECTATOR, HOTSEAT, HOST = GT.P0, GT.P1, GT.SPECTATOR, GT.HOTSEAT, GT.HOST
WATCH1 = Principal("w1", "spectator_seat", frozenset({1}))


def all_principals():
    return [P0, P1, SPECTATOR, HOTSEAT, HOST, WATCH1]


def test_snapshot_schema():
    schema = Snapshot.json_schema()
    for n in range(len(GT.MOVES) + 1):
        h = GT.history(n)
        for kw in ({}, {"handoff": "curtain"}, {"handoff": "curtain", "curtain_seat": 1},
                   {"play_mode": "diagnostic", "spoiled_by": frozenset({"host"})}):
            sv = GT.session_view(h, **kw)
            for p in all_principals():
                for at in {None, 0, n // 2}:
                    snap = build_snapshot(h.hooks, h, sv, p, at)
                    d = json.loads(json.dumps(snap.to_json()))
                    from bgrl.play.jsonschema import validate
                    assert validate(d, schema) == [], (n, kw, p, at)
                    assert Snapshot.from_json(d) == snap


def test_non_awaited_gets_empty_legal():
    h = GT.history(1)                     # P1 to bid
    sv = GT.session_view(h)
    s1 = build_snapshot(h.hooks, h, sv, P1)
    assert [v.id for v in s1.legal] == ["m0", "m1", "m2", "m3"]
    assert s1.acting_seat == 1 and s1.awaiting == Awaiting("external", (1,))
    for p in (P0, SPECTATOR, HOST, WATCH1):
        s = build_snapshot(h.hooks, h, sv, p)
        assert s.legal == (), p
        assert s.awaiting.seats == (1,)
    # an agent decision: nobody gets legal moves
    sv_agent = GT.session_view(h, awaiting=Awaiting("agent", (1,)))
    assert build_snapshot(h.hooks, h, sv_agent, P1).legal == ()
    # viewing the past: no legal moves
    assert build_snapshot(h.hooks, h, sv, P1, at_ply=0).legal == ()


def test_private_view_per_principal():
    h = GT.history(1)
    sv = GT.session_view(h)
    v0 = build_snapshot(h.hooks, h, sv, P0).view
    v1 = build_snapshot(h.hooks, h, sv, P1).view
    vs = build_snapshot(h.hooks, h, sv, SPECTATOR).view
    assert v0["private"]["hand"] == [1, 2, 4] and v1["private"]["hand"] == [1, 2, 3, 4]
    assert "private" not in vs
    w1 = build_snapshot(h.hooks, h, sv, WATCH1)
    assert w1.view == v1 and w1.legal == ()


def test_past_view_and_fields():
    h = GT.history(3)
    sv = GT.session_view(h, version=7, history_epoch=2)
    s = build_snapshot(h.hooks, h, sv, P0, at_ply=1)
    assert (s.ply, s.head_ply, s.viewing_past, s.version, s.history_epoch) == (1, 3, True, 7, 2)
    assert s.view["private"]["hand"] == [1, 2, 4]
    assert [e.ply for e in s.since_my_turn] == []          # P0 moved at ply 0
    assert s.seed_fingerprint == seed_fingerprint(GT.SEED) and str(GT.SEED) not in \
        json.dumps(s.to_json())
    assert s.spec_summary == "n_cards=4, num_players=2" and s.turn_unit == "round"
    head = build_snapshot(h.hooks, h, sv, P0)
    assert not head.viewing_past and head.turn == 1


def test_since_my_turn_redacted():
    h = GT.history(3)
    sv = GT.session_view(h)
    s1 = build_snapshot(h.hooks, h, sv, P1)
    texts = [(e.ply, e.text, e.redacted) for e in s1.since_my_turn]
    assert texts == [(2, "P0 acts in bid", True)]


def test_curtain():
    h = GT.history(3)                  # P1 awaited
    up = GT.session_view(h, handoff="curtain", curtain_seat=0)
    s = build_snapshot(h.hooks, h, up, HOTSEAT)
    assert s.curtain and s.legal == () and s.since_my_turn == () and "private" not in s.view
    assert curtain_state(up, P1) == (False, P1)            # single-seat principals unaffected
    down = GT.session_view(h, handoff="curtain", curtain_seat=1)
    s = build_snapshot(h.hooks, h, down, HOTSEAT)
    assert not s.curtain and len(s.legal) == 3 and s.view["private"]["hand"] == [2, 3, 4]
    assert not s.union_view
    nocurtain = build_snapshot(h.hooks, h, GT.session_view(h), HOTSEAT)
    assert nocurtain.union_view and nocurtain.legal


def test_reveal_only_for_spoiled_host():
    h = GT.history(3)
    sv = GT.session_view(h, spoiled_by=frozenset({"host"}))
    s = build_snapshot(h.hooks, h, sv, HOST)
    assert s.spoiled and set(s.view["_revealed"]) == {"0", "1"}
    assert all(not e.redacted for e in s.since_my_turn)
    other = Principal("host2", "host", frozenset(), may_reveal=True)
    s2 = build_snapshot(h.hooks, h, sv, other)
    assert not s2.spoiled and "_revealed" not in s2.view
    assert any(e.redacted for e in s2.since_my_turn)


def test_undo_depth_for():
    h = GT.history(3)                  # plies 0 P0, 1 P1 (flagged), 2 P0
    sv = GT.session_view(h)
    assert undo_depth_for(h, sv, P0) == 1 and undo_depth_for(h, sv, P1) == 0
    assert undo_depth_for(h, GT.session_view(h, play_mode="diagnostic"), P1) == 3
    assert undo_depth_for(h, GT.session_view(h, play_mode="diagnostic"), WATCH1) == 0
    from bgrl.play.types import Capabilities
    off = GT.session_view(h, capabilities=Capabilities(normal_undo=False, reasons=("x",)))
    assert undo_depth_for(h, off, P0) == 0


def test_views_are_pure():
    h = GT.history(3)
    sv = GT.session_view(h)
    before = (h.state.state_digest(), {k: g.bit_generator.state
                                       for k, g in h.state._streams.items()},
              list(h.state.trace), len(h.events.records))
    np_state = np.random.get_state()[1].copy()
    for p in all_principals():
        for at in (None, 0, 2):
            build_snapshot(h.hooks, h, sv, p, at)
    after = (h.state.state_digest(), {k: g.bit_generator.state
                                      for k, g in h.state._streams.items()},
             list(h.state.trace), len(h.events.records))
    assert before == after
    assert (np.random.get_state()[1] == np_state).all()


def test_ranking():
    assert ranking([0.5, 0.5]) == (0, 0)
    assert ranking([0.0, 1.0, 0.0]) == (1, 0, 1)
    assert ranking([0.2, 0.5, 0.3]) == (2, 0, 1)


def test_ranking_rank_key_breaks_ties_only():
    # 0/1 win stream, 3 players: 1-2-3 by the tie-break chain
    assert ranking([0.0, 1.0, 0.0], [(5,), (1,), (9,)]) == (2, 0, 1)
    # it never overrides the primary stream, and equal keys stay tied
    assert ranking([1.0, 0.0, 0.0], [(0, 0), (9, 1), (9, 1)]) == (0, 1, 1)
    assert ranking([0.5, 0.5, 0.0], [(3, 1), (3, 2), (9, 9)]) == (1, 0, 2)


def _win_only(hook):
    """A finished 3p state with a 0/1 win stream, and a module with `hook`."""
    gm = dataclasses.replace(GP.GM, hooks=dataclasses.replace(GP.HOOKS, rank_key=hook))
    st = SimpleNamespace(points=[4, 10, 7], returns=lambda: {"win": [0.0, 1.0, 0.0]})
    return gm, st


def test_over_of_uses_rank_key_like_the_ledger(caplog):
    for hook in (lambda s: [(p,) for p in s.points],
                 lambda s: [np.array([p]) for p in s.points],
                 lambda s: [(np.int64(p),) for p in s.points]):
        gm, st = _win_only(hook)
        assert over_of(gm, st).ranking == (2, 0, 1)
    row = {"returns": st.returns(), "rank_key": [[p] for p in st.points]}
    assert ranking_of(row, "win") == [(1,), (2,), (0,)]
    assert not caplog.records
    gm, st = _win_only(None)
    assert over_of(gm, st).ranking == (1, 0, 1)


def test_failing_rank_key_falls_back_with_one_log_line(caplog):
    def boom(state):
        raise RuntimeError("rank hook bug")
    for hook, text in ((boom, "rank hook bug"), (lambda s: [(1,)], "seat count"),
                       (lambda s: [("a",), ("b",), ("c",)], "must be numbers")):
        caplog.clear()
        gm, st = _win_only(hook)
        for _ in range(3):                                  # every snapshot re-ranks
            assert over_of(gm, st).ranking == (1, 0, 1)
        assert len(caplog.records) == 1 and text in caplog.text and "rank_key" in caplog.text


def test_three_player_session_places_by_rank_key():
    """A played 3p game: the winner first, the losers (0 win each) by points."""
    gm = dataclasses.replace(GP.GM, hooks=dataclasses.replace(
        GP.HOOKS, rank_key=lambda s: [(int(x),) for x in s.points]))
    placed = set()
    for seed in range(6):
        s = PS.session("bot:random", "bot:random", "bot:random", gm=gm, seed=seed,
                       spec={"num_players": 3, "n_cards": 6})
        try:
            while (snap := s.observe(s.host).snapshot).over is None:
                s.step_agent(s.host, snap.version, n=1)
            pts = list(s.history.state.points)
            assert snap.over.ranking == tuple(sum(y > x for y in pts) for x in pts)
            placed.add(tuple(sorted(snap.over.ranking)))
        finally:
            s.close()
    assert (0, 1, 2) in placed

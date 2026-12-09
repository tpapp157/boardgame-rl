"""Simultaneous phases in sessions. Goofspiel declares its bid phase
simultaneous and provides legal_for, so every seat bids at once and the
round commits in seat order."""

import json

import pytest

from bgrl.games import goofspiel as G
from bgrl.play.session import Session
from bgrl.play.types import Capabilities, Playback, PlayError, SessionSettings

SPEC = {"num_players": 2, "n_cards": 4}


def _sess(slots=("external:a", "external:b"), spec=SPEC, seed=7, **kw):
    st = SessionSettings(spec=dict(spec), seed=seed, slots=tuple(slots),
                         playback=Playback("manual", 0), **kw)
    return Session(G.GOOFSPIEL, st, capabilities=Capabilities())


def _bid(s, slot, card, version=None):
    p = s.principal_for_slot(slot)
    v = s.observe(p).snapshot.version if version is None else version
    return s.submit(p, f"b{card}", v)


def test_round_awaits_a_set_and_commits_in_canonical_order():
    s = _sess()
    p0, p1 = s.principal_for_slot(0), s.principal_for_slot(1)
    aw = s.observe(p0).snapshot.awaiting
    assert (aw.kind, aw.seats, aw.simultaneous, aw.submitted) == ("external", (0, 1), (0, 1), ())
    snap1 = s.observe(p1).snapshot
    assert snap1.legal and snap1.legal_seat == 1                 # P1 bids before P0
    assert [v.notation for v in snap1.legal] == ["b1", "b2", "b3", "b4"]
    assert all(v.anchor_paths == ((f"hand:me:{v.move}",),) for v in snap1.legal)
    snap1 = _bid(s, 1, 2)
    assert s.history.head_ply == 0                               # buffered, not committed
    assert [(x.seat, x.label) for x in snap1.submitted] == [(1, "Bid 2")]
    assert snap1.legal_seat == 1 and snap1.legal                 # may still replace it
    snap0 = s.observe(p0).snapshot
    assert snap0.awaiting.seats == (0,) and snap0.awaiting.submitted == (1,)
    assert snap0.submitted == () and snap0.legal_seat == 0
    _bid(s, 0, 4)
    assert s.history.head_ply == 2
    assert [(r.seat, s.history.engine_move(r.ply)) for r in s.history.plies] == [(0, 4), (1, 2)]
    nxt = s.observe(p0).snapshot
    assert nxt.awaiting.simultaneous == (0, 1) and nxt.awaiting.submitted == ()
    assert nxt.submitted == () and s._sim_buf == {}
    s.close()


def _play(order, bids, seed=7):
    """A full game; per round the slots submit in `order` with the version
    each read at the start of the round (concurrent clients)."""
    s = _sess(seed=seed)
    for rnd in range(SPEC["n_cards"] - 1):          # the last round is forced (settle)
        vs = {k: s.observe(s.principal_for_slot(k)).snapshot.version for k in (0, 1)}
        for k in order:
            _bid(s, k, bids[k][rnd], version=vs[k])
    g = s.gamelog().to_json()
    s.close()
    return g


def test_either_order_produces_the_same_gamelog():
    bids = {0: [1, 2, 3, 4], 1: [4, 1, 3, 2]}
    a, b = _play((0, 1), bids), _play((1, 0), bids)
    assert a["result"] is not None and a["result"]["reason"] == "terminal"
    for g in (a, b):
        g.pop("created", None)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert [p["seat"] for p in a["plies"]] == [0, 1] * (SPEC["n_cards"] - 1)


def test_withdraw_before_commit():
    s = _sess()
    p0 = s.principal_for_slot(0)
    _bid(s, 0, 1)
    snap = s.withdraw(p0, s.observe(p0).snapshot.version)
    assert snap.submitted == () and snap.awaiting.submitted == ()
    with pytest.raises(PlayError) as e:
        s.withdraw(p0, snap.version)
    assert e.value.code == "not_found"
    _bid(s, 0, 2)
    _bid(s, 0, 3)                                   # a second submit replaces the first
    assert [x.label for x in s.observe(p0).snapshot.submitted] == ["Bid 3"]
    _bid(s, 1, 1)
    assert s.history.engine_move(0) == 3 and s.history.head_ply == 2
    with pytest.raises(PlayError) as e:             # the round committed: too late
        s.withdraw(p0, snap.version)
    assert e.value.code == "stale_version"
    s.close()


def test_version_rule_tolerates_buffer_changes_only():
    s = _sess()
    v0 = s.observe(s.principal_for_slot(0)).snapshot.version
    _bid(s, 1, 2)
    _bid(s, 0, 1, version=v0)                       # older than P1's buffer change: fine
    assert s.history.head_ply == 2
    with pytest.raises(PlayError) as e:             # but not older than a commit
        _bid(s, 0, 2, version=v0)
    assert e.value.code == "stale_version" and "snapshot" in e.value.details
    s.close()


def test_pending_choice_never_reaches_the_other_seat():
    def view_of_p1(card):
        s = _sess()
        _bid(s, 0, card)
        obs = s.observe(s.principal_for_slot(1), forms=("json", "text", "text_delta"))
        out = json.dumps(obs.to_json(), sort_keys=True)
        r = s.render(s.principal_for_slot(1), overlays=("last_move", "recent")).data
        s.close()
        return out, r
    assert view_of_p1(1) == view_of_p1(4)
    s = _sess()
    _bid(s, 0, 3)
    obs = s.observe(s.spectator, forms=("json", "text"))
    assert obs.snapshot.awaiting.submitted == (0,) and obs.snapshot.submitted == ()
    assert "Bid 3" not in json.dumps(obs.to_json())
    s.close()


def test_agent_seats_decide_in_canonical_order():
    spec = {"num_players": 3, "n_cards": 3}
    s = _sess(slots=("external:a", "bot:random", "external:c"), spec=spec)
    aw = s.observe(s.host).snapshot.awaiting
    assert aw.kind == "external" and aw.simultaneous == (0, 2)
    _bid(s, 2, 1)
    assert s.history.head_ply == 0
    _bid(s, 0, 2)                                   # P0 commits, then the bot's turn
    assert s.history.head_ply == 1
    snap = s.observe(s.host).snapshot
    assert snap.awaiting.kind == "agent" and snap.awaiting.submitted == (2,)
    s.step_agent(s.host, snap.version, n=1)         # bot, then P2's buffered bid
    assert [r.seat for r in s.history.plies] == [0, 1, 2]
    assert s.history.engine_move(2) == 1
    s.close()


def test_agent_first_then_external_set_with_auto_playback():
    spec = {"num_players": 3, "n_cards": 3}
    st = SessionSettings(spec=spec, seed=3, slots=("bot:random", "external:b", "external:c"),
                         playback=Playback("auto", 0))
    s = Session(G.GOOFSPIEL, st, capabilities=Capabilities())
    try:
        obs = s.observe(s.host)
        while obs.snapshot.awaiting.kind != "external":
            obs = s.observe(s.host, since_version=obs.snapshot.version, timeout_s=5)
        assert obs.snapshot.awaiting.simultaneous == (1, 2) and s.history.head_ply == 1
        _bid(s, 2, 3)
        _bid(s, 1, 2)
        obs = s.observe(s.host)
        while s.history.head_ply < 4:                # the bot opens round 2
            obs = s.observe(s.host, since_version=obs.snapshot.version, timeout_s=5)
        assert [r.seat for r in s.history.plies[:3]] == [0, 1, 2]
    finally:
        s.close()


def test_hotseat_curtain_one_seat_at_a_time():
    s = _sess(slots=("external:hot", "external:hot"), handoff="curtain")
    h = s.host
    snap = s.observe(h).snapshot
    assert snap.curtain and not snap.legal
    snap = s.set(h, snap.version, curtain_confirm=0)
    assert not snap.curtain and snap.legal_seat == 0
    snap = s.submit(h, "b2", snap.version)
    assert snap.curtain and snap.awaiting.seats == (1,)        # pass the device
    snap = s.set(h, snap.version, curtain_confirm=1)
    assert snap.legal_seat == 1 and snap.submitted == ()       # P0's bid is not shown
    s.submit(h, "b3", snap.version)
    assert s.history.head_ply == 2
    s.close()


def test_union_view_render_marks_the_deciding_seat():
    s = _sess(slots=("external:hot", "external:hot"))
    h = s.host
    snap = s.submit(h, "b1", s.observe(h).snapshot.version)    # P0 buffered
    assert snap.legal_seat == 1 and s.view_spec(h).acting == 1
    anchors = s.render(h).anchors
    for v in snap.legal:
        assert all(a in anchors for path in v.anchor_paths for a in path)
    s.close()


def test_serial_only_gestures_are_refused_and_tensor_form():
    s = _sess()
    p0, p1 = s.principal_for_slot(0), s.principal_for_slot(1)
    v = s.observe(p0).snapshot.version
    with pytest.raises(PlayError) as e:
        s.submit_selection(p0, "bid", [1], v)
    assert e.value.code == "bad_request"
    assert s.macros(p0, "hand:me:1") == []
    with pytest.raises(PlayError) as e:
        s.submit(s.spectator, "b1", v)
    assert e.value.code in ("unauthorized", "not_awaited")
    assert s.observe(p0, forms=("tensor",)).forms["tensor"]["seat"] == 0
    assert s.observe(p1, forms=("tensor",)).forms["tensor"] is None   # not the engine's turn
    s.close()


def test_epoch_change_and_resign_clear_the_buffer():
    s = _sess(play_mode="diagnostic")
    _bid(s, 0, 1)
    _bid(s, 1, 1)
    _bid(s, 0, 2)
    assert s._sim_buf
    snap = s.undo(s.host, s.observe(s.host).snapshot.version)
    assert s._sim_buf == {} and snap.awaiting.submitted == ()
    _bid(s, 1, 4)
    s.resign(s.principal_for_slot(0), s.observe(s.host).snapshot.version)
    assert s._sim_buf == {} and s.observe(s.host).snapshot.awaiting.kind == "over"
    s.close()


def test_lone_human_vs_bot_stays_serial_and_host_retry_is_stale():
    s = _sess(slots=("external:a", "bot:random"))
    aw = s.observe(s.host).snapshot.awaiting
    assert aw.simultaneous == () and aw.seats == (0,)
    assert s.macros(s.principal_for_slot(0), "hand:me:1")          # serial gestures work
    s.close()
    s = _sess(slots=("external:hot", "external:hot"))
    v = s.observe(s.host).snapshot.version
    s.submit(s.host, "b1", v)                                     # P0
    with pytest.raises(PlayError) as e:                           # a retry must not bid for P1
        s.submit(s.host, "b1", v)
    assert e.value.code == "stale_version" and s._sim_buf.keys() == {0}
    s.close()


def test_simultaneous_false_plays_serially():
    st = SessionSettings(spec=SPEC, seed=7, slots=("external:a", "external:b"),
                         playback=Playback("manual", 0))
    s = Session(G.GOOFSPIEL, st, capabilities=Capabilities(), simultaneous=False)
    aw = s.observe(s.host).snapshot.awaiting
    assert aw.seats == (0,) and aw.simultaneous == ()
    _bid(s, 0, 1)
    assert s.history.head_ply == 1
    with pytest.raises(PlayError):
        s.withdraw(s.principal_for_slot(0), s.version)
    s.close()


def test_text_view_shows_the_round():
    from bgrl.play.textview import render_text
    s = _sess()
    snap = _bid(s, 0, 2)
    txt = render_text(snap)
    assert "simultaneous round; submitted: P0" in txt
    assert "your submission for P0: Bid 2" in txt
    s.close()

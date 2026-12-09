"""Sessions: undo, branch, save/load, restart, resign, reveal, curtain."""

import numpy as np
import pytest

from bgrl.core.gamelog import GameLog, LoadReport, default_digest
from bgrl.play.session import Session
from bgrl.play.types import Capabilities, PlayError, Principal
from fixtures import goofplay as GP
from fixtures import playsess as PS

SPEC3 = {"num_players": 3, "n_cards": 4}


def err(fn, *a, **kw):
    with pytest.raises(PlayError) as ei:
        fn(*a, **kw)
    return ei.value


def fingerprint(state):
    return (default_digest(state), state.state_digest(), list(state.trace),
            {k: g.bit_generator.state for k, g in state._streams.items()})


def play(s, p, refs):
    snap = s.observe(p).snapshot
    for r in refs:
        snap = s.submit(p, r, snap.version)
    return snap


def test_normal_undo_stops_at_flag_and_other_controller():
    s = PS.session("external:a", "external:b", "bot:random", spec=SPEC3)
    p0, p1, host = s.principal_for_slot(0), s.principal_for_slot(1), s.host
    snap = play(s, host, ["m0", "m0"])                  # P0, P1
    snap = s.step_agent(host, snap.version).snapshot     # bot P2: the round resolves (flag)
    snap = play(s, host, ["m0", "m0"])                   # P0 ply 3, P1 ply 4
    assert snap.head_ply == 5
    assert s.undo_depth(p1) == 1                         # stops at P0's ply
    assert s.undo_depth(p0) == 0                         # last ply is not P0's
    assert s.undo_depth(host) == 2                       # hotseat: stops at the bot's ply
    assert s.undo_depth(s.spectator) == 0
    snap = s.undo(p1, snap.version)
    assert snap.head_ply == 4 and snap.history_epoch == 1 and snap.awaiting.seats == (1,)
    assert err(s.undo, p1, snap.version).code == "bad_request"
    snap = s.undo(host, snap.version)
    assert snap.head_ply == 3 and s.undo_depth(host) == 0
    assert err(s.undo, host, snap.version).code == "bad_request"   # flagged ply 2
    # the undone plies are not kept as variations
    assert s.history.list_variations() == []


def test_diagnostic_undo_through_all_exact_restore():
    s = PS.session("external:a", "bot:random")
    host = s.host
    rng = np.random.default_rng(0)
    states = [fingerprint(s.history.state)]
    snap = s.observe(host).snapshot
    while snap.awaiting.kind != "over":
        if snap.awaiting.kind == "agent":
            snap = s.step_agent(host, snap.version).snapshot
        else:
            snap = s.submit(host, snap.legal[int(rng.integers(len(snap.legal)))].id,
                            snap.version)
        states.append(fingerprint(s.history.state))
    assert s.undo_depth(host) == 0                       # over: no normal undo
    snap = s.set(host, snap.version, play_mode="diagnostic")
    assert snap.play_mode == "diagnostic" and snap.undo_depth == snap.head_ply
    seat_p = s.principal_for_slot(0)
    assert err(s.set, seat_p, snap.version, play_mode="normal").code == "unauthorized"
    for k in range(len(states) - 2, -1, -1):
        snap = s.undo(seat_p, snap.version)
        assert snap.head_ply == k and snap.over is None
        assert fingerprint(s.history.state) == states[k]
    assert snap.history_epoch == len(states) - 1
    assert err(s.undo, seat_p, snap.version).code == "bad_request"


def test_same_seed_restart_requires_host():
    s = PS.session("external:a", "external:b")
    p0 = s.principal_for_slot(0)
    snap = play(s, p0, ["m1"])
    assert err(s.restart, p0, True, snap.version).code == "unauthorized"
    assert err(s.restart, s.spectator, False, snap.version).code == "unauthorized"
    seed = s.seed
    snap = s.restart(s.host, True, snap.version)
    assert s.seed == seed and snap.head_ply == 0 and snap.history_epoch == 1
    snap = s.restart(p0, False, snap.version)
    assert s.seed != seed and snap.history_epoch == 2


def test_curtain_hides_private_until_confirm():
    s = PS.session("external:a", "external:b", handoff="curtain")
    host = s.host                                        # holds seats 0 and 1
    snap = s.observe(host).snapshot
    assert snap.curtain and snap.legal == () and "private" not in snap.view
    assert err(s.submit, host, "m0", snap.version).code == "not_awaited"
    assert err(s.set, host, snap.version, curtain_confirm=5).code == "unauthorized"
    snap = s.set(host, snap.version, curtain_confirm=0)
    assert not snap.curtain and len(snap.legal) == 4 and snap.view["private"]["hand"]
    snap = s.submit(host, "m3", snap.version)
    assert snap.curtain and snap.awaiting.seats == (1,) and snap.since_my_turn == ()
    snap = s.set(host, snap.version, curtain_confirm=1)
    assert not snap.curtain and snap.view["private"]["hand"] == [1, 2, 3, 4]
    assert [e.text for e in snap.since_my_turn] == ["P0 acts in bid"]    # P0's bid hidden
    # single-seat principals never see a curtain
    assert not s.observe(s.principal_for_slot(0)).snapshot.curtain


def test_spoil_is_per_principal():
    s = PS.session("external:a", "external:b")
    host, p0 = s.host, s.principal_for_slot(0)
    other_host = Principal("host2", "host", frozenset(), may_reveal=True)
    snap = play(s, p0, ["m2"])
    assert err(s.set, p0, snap.version, reveal=True).code == "unauthorized"
    snap = s.set(host, snap.version, reveal=True)
    assert snap.spoiled and "_revealed" in snap.view
    assert all(not e.redacted for e in s.log(host)["events"])
    s1 = s.observe(s.principal_for_slot(1)).snapshot
    assert not s1.spoiled and any(e.redacted for e in s1.since_my_turn)
    s2 = s.observe(other_host).snapshot
    assert not s2.spoiled and "_revealed" not in s2.view
    assert s.gamelog().spoiled_by == ["host"]
    assert err(s.set, host, s.version, reveal=False).code == "bad_request"


def test_stateful_agent_rebuilt():
    agent = PS.FirstMove()
    s = PS.session("external:a", "py:a", py={"a": agent})
    host = s.host
    snap = play(s, host, ["m3"])
    snap = s.step_agent(host, snap.version).snapshot
    snap = play(s, host, ["m0"])
    seen_before = list(agent.seen)
    assert agent.starts == [1] and len(seen_before) == 3
    snap = s.set(host, snap.version, play_mode="diagnostic")
    snap = s.undo(host, snap.version)
    assert agent.starts == [1, 1] and agent.seen == seen_before[:2]
    snap = s.undo(host, snap.version)
    assert agent.starts == [1, 1, 1] and agent.seen == seen_before[:1]
    # stateless agents are left alone
    agent.stateless = True
    s.undo(host, snap.version)
    assert agent.starts == [1, 1, 1]


def test_branch_keeps_variation_and_respects_mode():
    s = PS.session("external:a", "external:b")
    host = s.host
    snap = play(s, host, ["m0", "m1", "m2"])
    assert err(s.branch, host, 0, snap.version).code == "bad_request"   # normal: too far
    snap = s.branch(host, 2, snap.version)                   # = one undo, kept
    assert snap.head_ply == 2 and snap.history_epoch == 1
    assert s.history_view(host)["variations"] == [{"at_ply": 2, "length": 1, "path": [[2, 0]]}]
    assert err(s.branch, host, 2, snap.version).code == "bad_request"   # nothing after
    snap = s.set(host, snap.version, play_mode="diagnostic")
    snap = s.branch(host, 0, snap.version)
    assert snap.head_ply == 0
    assert [(v["at_ply"], v["length"]) for v in s.history.list_variations()] == [(0, 2), (2, 1)]
    nob = Session(GP.GM, PS.settings("external:a", "external:b"), game=GP.GAME_PATH,
                  capabilities=Capabilities(branch=False, save_load=False,
                                            reasons=("save_load/branch disabled: C-rng",)))
    snap = play(nob, nob.host, ["m0"])
    assert err(nob.branch, nob.host, 0, snap.version).code == "bad_request"
    assert err(nob.load, nob.host, s.gamelog()).code == "bad_request"


def test_resign():
    s = PS.session("external:a", "external:b")
    p1 = s.principal_for_slot(1)
    assert err(s.resign, s.spectator, 0).code == "unauthorized"
    snap = s.resign(p1, 0)
    assert snap.over.reason == "resign:1" and snap.over.returns == {"win": (1.0, 0.0)}
    assert snap.over.ranking == (0, 1) and snap.awaiting.kind == "over"
    assert err(s.resign, p1, snap.version).code == "bad_request"
    assert s.gamelog().result == {"returns": {"win": [1.0, 0.0]}, "raw_outcome": None,
                                  "truncated": True, "reason": "resign:1"}


def test_save_full_vs_viewer():
    s = PS.session("external:a", "external:b")
    p0, p1, host = s.principal_for_slot(0), s.principal_for_slot(1), s.host
    play(s, p0, ["m2"])
    v1 = s.save(p1)
    assert isinstance(v1, dict) and v1["format"] == "viewer" and "seed" not in v1
    assert v1["plies"][0]["redacted"] is True
    assert not s.observe(host).snapshot.spoiled
    full = s.save(host)
    assert isinstance(full, GameLog) and full.seed == s.seed
    assert s.observe(host).snapshot.spoiled and full.spoiled_by == ["host"]
    s.resign(p1, s.version)
    assert isinstance(s.save(p1), GameLog)                   # anyone after the game ends


def test_load_roundtrip_ply_and_divergence():
    a = PS.session("external:a", "external:b")
    snap = play(a, a.host, ["m0", "m1", "m2", "m0"])
    a.set(a.host, snap.version, play_mode="diagnostic")
    a.branch(a.host, 3, a.version)
    snap = play(a, a.host, ["m1"])
    log = a.gamelog()
    b = PS.session("external:a", "external:b", seed=1)
    snap = b.load(b.host, log.to_json())
    want = a.observe(a.host).snapshot
    assert snap.head_ply == want.head_ply and snap.view == want.view
    assert [l.id for l in snap.legal] == [l.id for l in want.legal]
    assert b.history.list_variations() == a.history.list_variations()
    assert b.play_mode == "diagnostic" and b.seed == a.seed
    assert fingerprint(b.history.state) == fingerprint(a.history.state)
    assert err(b.load, b.principal_for_slot(0), log).code == "unauthorized"
    snap = b.load(b.host, log, ply=2)
    assert snap.head_ply == 2 and snap.history_epoch == 2
    bad = log.to_json()
    bad["plies"][1]["move"] = 99
    e = err(b.load, b.host, bad)
    assert e.code == "bad_request" and e.details["report"]["ply"] == 1
    assert e.details["report"]["error"] == "illegal_move"
    bad = log.to_json()
    bad["plies"][2]["digest"]["points"] = [9, 9]
    e = err(b.load, b.host, bad)
    assert e.details["report"]["error"] == "diverged" and "points" in e.details["report"]["fields"]
    assert err(b.load, b.host, log, version=0).code == "stale_version"


def test_load_expect_error_and_resign_state(tmp_path):
    spec = dict(GP.SPEC, crash_at=1)
    c = PS.session("external:a", "external:b", gm=PS.CRASH_GM, spec=spec, runs_root=tmp_path)
    c.submit(c.host, "m0", 0)
    path = err(c.submit, c.host, "m1", 1).details["crash_log"]
    d = PS.session("external:a", "external:b", gm=PS.CRASH_GM, spec=spec, runs_root=tmp_path)
    rep = d.load(d.host, path, expect_error=True)
    assert isinstance(rep, LoadReport) and rep.ok and rep.error_reproduced
    snap = d.observe(d.host).snapshot
    assert snap.head_ply == 1 and snap.awaiting.kind == "external"
    ok = PS.session("external:a", "external:b")
    rep = ok.load(ok.host, ok.gamelog(), expect_error=True)
    assert not rep.ok and rep.error == "no_error_recorded"
    # resign state survives a save / load
    r = PS.session("external:a", "external:b")
    snap = r.resign(r.principal_for_slot(0), 0)
    r2 = PS.session("external:a", "external:b")
    snap2 = r2.load(r2.host, r.gamelog())
    assert snap2.over == snap.over

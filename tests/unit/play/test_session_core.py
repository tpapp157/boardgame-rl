"""Session core: single writer, controllers, playback, failure policy."""

import threading

import numpy as np
import pytest

from bgrl.play import gamelog as PG
from bgrl.play.controllers import parse_controller
from bgrl.play.session import Session
from bgrl.play.types import PlayError, SessionSettings
from fixtures import goofplay as GP
from fixtures import playsess as PS


def code_of(fn, *a, **kw):
    with pytest.raises(PlayError) as ei:
        fn(*a, **kw)
    return ei.value


def test_parse_controller():
    assert parse_controller("bot:random").text == "bot:random"
    assert parse_controller("human").text == "external:human"
    for bad in ("", "bot", "robot:x", "bot:"):
        assert code_of(parse_controller, bad).code == "bad_request"
    assert code_of(PS.session, "external:me", "agent:run/1").code == "bad_request"
    assert code_of(PS.session, "external:me", "py:nope").code == "bad_request"
    assert code_of(PS.session, "external:me").code == "bad_request"      # 1 slot, 2 seats


def test_principals_and_snapshot():
    s = PS.session("external:me", "bot:random")
    assert s.principal_for_slot(0).kind == "seat" and s.principal_for_slot(0).seats == {0}
    assert s.principal_for_slot(1).kind == "spectator_seat"
    assert s.host.seats == {0} and s.host.may_reveal
    snap = s.observe(s.principal_for_slot(0)).snapshot
    assert snap.version == 0 and snap.awaiting.kind == "external" and len(snap.legal) == 4
    assert [sl.controller_kind for sl in snap.slots] == ["external", "bot"]
    assert s.observe(s.spectator).snapshot.legal == ()


def test_submit_illegal_not_awaited_stale():
    s = PS.session("external:a", "external:b")
    p0, p1 = s.principal_for_slot(0), s.principal_for_slot(1)
    e = code_of(s.submit, p0, "m9", 0)
    assert e.code == "illegal_move" and e.details["move_ref"] == "m9"
    e = code_of(s.submit, p0, "Bid", 0)
    assert e.code == "ambiguous_move" and e.details["candidates"] == ["m0", "m1", "m2", "m3"]
    e = code_of(s.submit, p1, "m0", 0)
    assert e.code == "not_awaited" and e.details["awaiting"]["seats"] == [0]
    snap = s.submit(p0, "Bid 3", 0)
    assert snap.version == 1 and snap.head_ply == 1 and snap.awaiting.seats == (1,)
    e = code_of(s.submit, p1, "m0", 0)                     # stale version
    assert e.code == "stale_version" and e.details["snapshot"]["version"] == 1
    assert e.http_status == 409 and e.cli_exit == 2
    e = code_of(s.submit, s.spectator, "m0", 1)
    assert e.code == "unauthorized"
    s.submit(p1, "m0", 1)                                  # by id
    assert s.history.head_ply == 2 and s.history.plies[1].controller_kind == "external"


def test_cas_discards_stale_decision():
    gate = threading.Event()
    agent = PS.FirstMove(gate=gate)
    s = PS.session("py:block", "external:b", py={"block": agent})
    host = s.host
    out = {}

    def step():
        try:
            out["r"] = s.step_agent(host, 0)
        except PlayError as e:
            out["e"] = e

    t = threading.Thread(target=step)
    t.start()
    assert agent.started.wait(5)
    assert s.observe(host).snapshot.awaiting.thinking
    s.set(host, 0, playback={"delay_ms": 5})               # bumps the version to 1
    gate.set()
    t.join(5)
    assert out["e"].code == "stale_version"
    assert s.history.head_ply == 0 and s.version == 1
    assert not s.observe(host).snapshot.awaiting.thinking


def test_manual_step_requires_version_and_two_threads_one_stale():
    barrier = threading.Barrier(2)
    agent = PS.FirstMove(barrier=barrier)
    s = PS.session("py:a", "bot:random", py={"a": agent})
    host = s.host
    assert code_of(s.step_agent, host, None).code == "stale_version"
    assert code_of(s.step_agent, host, 5).code == "stale_version"
    results = []

    def step():
        try:
            results.append(s.step_agent(host, 0))
        except PlayError as e:
            results.append(e)

    ts = [threading.Thread(target=step) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    ok = [r for r in results if not isinstance(r, PlayError)]
    stale = [r for r in results if isinstance(r, PlayError)]
    assert len(ok) == 1 and len(stale) == 1 and stale[0].code == "stale_version"
    assert ok[0].decisions == 1 and s.history.head_ply == 1


def test_step_agent_until_external_and_auto_rejected():
    s = PS.session("external:me", "bot:random")
    p0 = s.principal_for_slot(0)
    snap = s.submit(p0, "m0", 0)
    assert snap.awaiting.kind == "agent"
    r = s.step_agent(p0, snap.version, until="external")
    assert r.decisions == 1 and r.stopped == "external"
    assert r.snapshot.awaiting.kind == "external"
    r2 = s.step_agent(p0, r.snapshot.version)
    assert r2.decisions == 0 and r2.stopped == "external"
    s2 = PS.session("external:me", "bot:random", playback="auto")
    assert code_of(s2.step_agent, s2.host, 0).code == "bad_request"
    s2.close()


def test_goofspiel_script_vs_random_completes():
    rng = np.random.default_rng(3)
    s = PS.session("external:me", "bot:random")
    p0 = s.principal_for_slot(0)
    snap = s.observe(p0).snapshot
    while snap.awaiting.kind != "over":
        if snap.awaiting.kind == "agent":
            snap = s.step_agent(p0, snap.version, until="external").snapshot
        else:
            k = int(rng.integers(len(snap.legal)))
            snap = s.submit(p0, snap.legal[k].id, snap.version)
    assert snap.over is not None and snap.over.reason == "terminal"
    assert abs(sum(snap.over.returns["win"]) - 1.0) < 1e-9
    log = s.gamelog()
    assert log.result["reason"] == "terminal"
    assert PG.verify_replay(GP.GM, PG.load(log.to_json())).ok
    assert [p["controller_kind"] for p in log.plies[:2]] == ["external", "bot"]


def test_auto_runner_stops_at_external_and_at_game_over():
    s = PS.session("external:me", "bot:random", playback="auto")
    p0 = s.principal_for_slot(0)
    snap = s.submit(p0, "m0", 0)
    snap = PS.wait_until(s, p0, lambda x: x.awaiting.kind == "external")
    assert snap.head_ply == 2 and snap.history_epoch == 0
    s.close()
    assert s.closed and s._runner is None or not s._runner.is_alive()

    s2 = PS.session("bot:random", "bot:random", playback="auto")
    snap = PS.wait_until(s2, s2.spectator, lambda x: x.awaiting.kind == "over")
    assert snap.over.reason == "terminal"
    s2.close()


def test_auto_runner_mode_switch():
    s = PS.session("bot:random", "bot:random")            # manual: nothing happens
    assert s.observe(s.host, since_version=0, timeout_s=0.1) is None
    s.set(s.host, 0, playback="auto")
    snap = PS.wait_until(s, s.spectator, lambda x: x.awaiting.kind == "over")
    assert snap.playback.mode == "auto"
    s.close()


def test_long_poll_wakes_on_commit_and_times_out():
    s = PS.session("external:a", "external:b")
    p0 = s.principal_for_slot(0)
    assert s.observe(p0, since_version=0, timeout_s=0.05) is None
    got = {}

    def waiter():
        got["obs"] = s.observe(s.spectator, since_version=0, timeout_s=5)

    t = threading.Thread(target=waiter)
    t.start()
    s.submit(p0, "m1", 0)
    t.join(5)
    assert got["obs"] is not None and got["obs"].snapshot.version == 1
    # already newer -> immediate
    assert s.observe(p0, since_version=0, timeout_s=0).snapshot.version == 1


def test_engine_error_crashes_session_writes_gamelog(tmp_path):
    spec = dict(GP.SPEC, crash_at=2)
    s = PS.session("external:a", "external:b", gm=PS.CRASH_GM, spec=spec, runs_root=tmp_path)
    p0, p1 = s.principal_for_slot(0), s.principal_for_slot(1)
    s.submit(p0, "m0", 0)
    s.submit(p1, "m0", 1)
    e = code_of(s.submit, p0, "m0", 2)
    assert e.code == "engine_error" and e.http_status == 500
    path = e.details["crash_log"]
    assert path.endswith("crash_2.json") and str(tmp_path) in path
    snap = s.observe(p0).snapshot
    assert snap.awaiting.kind == "crashed" and snap.head_ply == 2 and snap.over is None
    log = PG.load(path)
    assert log.error["ply"] == 2 and log.error["kind"] == "engine" and len(log.plies) == 3
    rep = PG.verify_replay(PS.CRASH_GM, log, expect_error=True)
    assert rep.ok and rep.error_reproduced
    assert code_of(s.submit, p0, "m0", snap.version).code == "not_awaited"


def test_agent_lifecycle_and_hidden_moves():
    agent = PS.FirstMove()
    s = PS.session("external:me", "py:a", py={"a": agent})
    p0 = s.principal_for_slot(0)
    assert agent.starts == [1]
    snap = s.submit(p0, "Bid 4", 0)
    assert agent.seen == [{"kind": "move", "redacted": True, "label": "P0 acts in bid"}]
    s.step_agent(p0, snap.version)
    assert agent.seen[1] == 1                     # its own bid, visible
    assert s.history.plies[1].agent_info["sampled"] is False


def test_failure_policy_forfeit_and_random_move():
    s = PS.session("external:me", "py:r", py={"r": PS.Raiser()})
    p0 = s.principal_for_slot(0)
    snap = s.submit(p0, "m0", 0)
    r = s.step_agent(p0, snap.version)
    assert r.stopped in ("n", "over") and r.snapshot.awaiting.kind == "over"
    assert r.snapshot.over.reason == "forfeit:1" and r.snapshot.over.returns == {"win": (1.0, 0.0)}
    assert r.snapshot.slots[1].forfeited
    assert s.gamelog().result["truncated"] is True

    s2 = PS.session("external:me", "py:r", py={"r": PS.Raiser()},
                    on_failure=("forfeit", "random_move"))
    snap = s2.submit(s2.principal_for_slot(0), "m0", 0)
    r = s2.step_agent(s2.host, snap.version)
    assert r.decisions == 1 and r.snapshot.head_ply == 2
    assert s2.history.plies[1].agent_info["fallback"] == "random_move"
    assert any("random move" in w for w in r.snapshot.warnings)

    s3 = PS.session("external:me", "py:r", py={"r": PS.Raiser()},
                    on_failure=("forfeit", "abandon"))
    snap = s3.submit(s3.principal_for_slot(0), "m0", 0)
    r = s3.step_agent(s3.host, snap.version)
    assert r.snapshot.awaiting.kind == "crashed" and s3.crash_log.exists()


def test_observe_forms():
    s = PS.session("external:me", "bot:random")
    obs = s.observe(s.principal_for_slot(0), forms=("json", "text"))
    assert "legal moves:" in obs.forms["text"] and "[m0] Bid 1" in obs.forms["text"]
    assert s.observe(s.host, forms=("tensor",)).forms["tensor"]["cells"]
    assert s.observe(s.spectator, forms=("tensor",)).forms["tensor"] is None
    assert code_of(s.observe, s.host, forms=("xml",)).code == "bad_request"


def test_seating_and_preset():
    s = Session(GP.GM, SessionSettings(seed=5, preset="default/0",
                                       slots=("external:a", "bot:random")),
                seating=(1, 0), game=GP.GAME_PATH)
    assert s.spec == {"num_players": 2, "n_cards": 6}
    assert s.principal_for_slot(0).seats == {1} and s.principal_for_seat(1).id == "slot0"
    assert s.observe(s.host).snapshot.awaiting.kind == "agent"     # seat 0 is the bot
    r = Session(GP.GM, SessionSettings(seed=5, spec=GP.SPEC, slots=("external:a", "bot:random")),
                seating="random")
    assert sorted(r.seat_of_slot) == [0, 1]
    assert code_of(Session, GP.GM, SessionSettings(preset="nope")).code == "not_found"


def test_closed_session_refuses():
    s = PS.session("external:a", "external:b")
    s.close()
    s.close()
    assert code_of(s.submit, s.host, "m0", 0).code == "not_found"

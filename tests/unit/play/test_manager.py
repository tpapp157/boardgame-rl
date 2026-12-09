"""SessionManager, autosave / resume, the Python API facade."""

import threading
import time

import pytest

from bgrl.play import api
from bgrl.play import manager as M
from bgrl.play.types import Capabilities, PlayError
from fixtures import goofplay as GP
from fixtures import playsess as PS


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def mgr(tmp_path, **kw):
    kw.setdefault("reaper_interval_s", None)
    return M.SessionManager(GP.GM, game=GP.GAME_PATH, runs_root=tmp_path, **kw)


def err(fn, *a, **kw):
    with pytest.raises(PlayError) as ei:
        fn(*a, **kw)
    return ei.value


def test_limits_and_ttl(tmp_path):
    clock = FakeClock()
    m = mgr(tmp_path, max_sessions=2, idle_ttl_s=100.0, clock=clock)
    a = m.create(PS.settings("external:a", "bot:random"))
    clock.t += 60
    b = m.create(PS.settings("external:a", "bot:random"))
    assert len(m) == 2 and {r["sid"] for r in m.list()} == {a.sid, b.sid}
    assert err(m.create, PS.settings("external:a", "bot:random")).code == "bad_request"
    clock.t += 50                         # a idle 110 s, b idle 50 s
    assert m.reap() == [a.sid]
    assert a.session.closed and not b.session.closed
    assert err(m.get, a.sid).code == "not_found"
    c = m.create(PS.settings("external:a", "bot:random"))
    clock.t += 90
    m.get(b.sid)                          # touch: b stays alive
    clock.t += 20
    assert m.reap() == [c.sid]
    row = m.list()[0]
    assert row["sid"] == b.sid and row["idle_s"] == 20 and row["awaiting"]["kind"] == "external"
    m.close(b.sid)
    assert err(m.close, b.sid).code == "not_found" and len(m) == 0
    m.shutdown()


def test_reaper_thread(tmp_path):
    clock = FakeClock()
    m = mgr(tmp_path, idle_ttl_s=10.0, clock=clock, reaper_interval_s=0.02)
    a = m.create(PS.settings("external:a", "bot:random"))
    clock.t += 11
    deadline = time.monotonic() + 5
    while len(m) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(m) == 0 and a.session.closed
    m.shutdown()


def test_tokens_map_to_principals(tmp_path):
    m = mgr(tmp_path)
    c = m.create(PS.settings("external:a", "bot:random"))
    t = c.tokens
    assert set(t) == {"host", "slots"} and set(t["slots"]) == {"0", "1"}
    assert m.principal_for(c.sid, t["host"]) is c.session.host
    p0 = m.principal_for(c.sid, t["slots"]["0"])
    assert p0.kind == "seat" and p0.seats == {0}
    p1 = m.principal_for(c.sid, t["slots"]["1"])
    assert p1.kind == "spectator_seat" and p1.read_only
    assert m.principal_for(c.sid, None) is c.session.spectator
    assert err(m.principal_for, c.sid, "nope").code == "unauthorized"
    assert err(m.principal_for, "nosid", t["host"]).code == "not_found"
    assert len({t["host"], *t["slots"].values()}) == 3
    m2 = mgr(tmp_path / "b", allow_spectators=False)
    c2 = m2.create(PS.settings("external:a", "bot:random"))
    assert err(m2.principal_for, c2.sid, "").code == "unauthorized"
    m.shutdown()
    m2.shutdown()


def test_capability_cache(tmp_path, monkeypatch):
    calls = []

    def fake(gm, spec, **kw):
        calls.append(dict(spec))
        return Capabilities(normal_undo=False, reasons=("normal undo disabled: test",))

    monkeypatch.setattr(M, "check_capabilities", fake)
    m = mgr(tmp_path)
    for _ in range(3):
        c = m.create(PS.settings("external:a", "bot:random"))
    m.create(PS.settings("external:a", "bot:random", spec={"num_players": 2, "n_cards": 5}))
    assert len(calls) == 2
    snap = c.session.observe(c.session.host).snapshot
    assert not snap.capabilities.normal_undo and "normal undo disabled: test" in snap.warnings
    m.shutdown()


def play_some(s, p, n):
    snap = s.observe(p).snapshot
    for _ in range(n):
        if snap.awaiting.kind == "agent":
            snap = s.step_agent(p, snap.version).snapshot
        else:
            snap = s.submit(p, snap.legal[-1].id, snap.version)
    return snap


def test_autosave_and_resume_identical_snapshot(tmp_path):
    m = mgr(tmp_path)
    c = m.create(PS.settings("external:a", "external:b", "bot:random",
                             spec={"num_players": 3, "n_cards": 5}))
    s = c.session
    snap = play_some(s, s.host, 4)
    snap = s.set(s.host, snap.version, play_mode="diagnostic")
    snap = s.branch(s.host, 2, snap.version)
    snap = play_some(s, s.host, 2)
    auto = tmp_path / "sessions" / c.sid / M.AUTOSAVE
    assert auto.exists()
    from bgrl.play.gamelog import load
    assert len(load(auto).plies) == snap.head_ply
    gone = m.create(PS.settings("external:a", "external:b", "bot:random",
                                spec={"num_players": 3, "n_cards": 5}))
    m.close(gone.sid)
    before = {k: s.observe(p, forms=("json", "text")).to_json()
              for k, p in (("host", s.host), ("p1", s.principal_for_slot(1)),
                           ("spec", s.spectator))}
    m.shutdown()                                   # not closed: resumable

    m2 = mgr(tmp_path)
    assert [r["sid"] for r in m2.list()] == [c.sid]  # the closed one is not resumed
    s2 = m2.get(c.sid)
    after = {k: s2.observe(p, forms=("json", "text")).to_json()
             for k, p in (("host", m2.principal_for(c.sid, c.tokens["host"])),
                          ("p1", m2.principal_for(c.sid, c.tokens["slots"]["1"])),
                          ("spec", s2.spectator))}
    assert after == before
    assert s2.history.list_variations() == s.history.list_variations()
    # the resumed session keeps autosaving
    snap = play_some(s2, s2.host, 1)
    assert len(load(auto).plies) == snap.head_ply
    m2.shutdown()


def test_resume_auto_playback_and_skip_foreign(tmp_path):
    m = mgr(tmp_path)
    c = m.create(PS.settings("external:a", "bot:random", playback="auto"))
    s = c.session
    s.submit(s.host, "m0", 0)
    PS.wait_until(s, s.host, lambda x: x.awaiting.kind == "external")
    m.shutdown()
    other = M.SessionManager(GP.GM, game="other.module:GAME", runs_root=tmp_path,
                             reaper_interval_s=None)
    assert len(other) == 0
    m2 = mgr(tmp_path)
    s2 = m2.get(c.sid)
    snap = s2.observe(s2.host).snapshot
    assert snap.playback.mode == "auto" and snap.head_ply == 2
    s2.submit(s2.host, "m0", snap.version)
    PS.wait_until(s2, s2.host, lambda x: x.head_ply == 4)
    m2.shutdown()


def test_new_local_session():
    s, me = api.new_local_session(GP.GM, vs=["bot:random"], spec=GP.SPEC, seed=3,
                                  game=GP.GAME_PATH, capabilities=Capabilities())
    assert me.seats == {0} and s.settings.slots == ("external:human", "bot:random")
    assert s.play_mode == "normal" and s.observe(me).snapshot.legal
    s2, me2 = api.new_local_session(GP.GM, seat=1, spec={"num_players": 3, "n_cards": 4},
                                    vs=["bot:random", "bot:match"],
                                    capabilities=Capabilities())
    assert s2.settings.slots == ("bot:random", "external:human", "bot:match")
    assert me2.seats == {1}
    assert err(api.new_local_session, GP.GM, seat=5, spec=GP.SPEC).code == "bad_request"
    for name in api.__all__:
        assert hasattr(api, name)


def test_concurrent_creates_respect_limit(tmp_path):
    m = mgr(tmp_path, max_sessions=3)
    out = []

    def go():
        try:
            out.append(m.create(PS.settings("external:a", "bot:random")).sid)
        except PlayError as e:
            out.append(e.code)

    ts = [threading.Thread(target=go) for _ in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    assert sum(1 for x in out if x == "bad_request") == 3 and len(m) == 3
    m.shutdown()

"""Subprocess protocol v1, ExternalAgent, ProgramController,
bgrl-agent-check (conformance check T21)."""

import ctypes
import io
import json
import os
import subprocess
import sys
import time

import pytest

from bgrl.core.agents import RandomBot, SeatAssignment
from bgrl.core.config import PlayConfig
from bgrl.core.errors import AgentError
from bgrl.core.play import Multiplexer, play_game
from bgrl.core.rng import GameSeeds
from bgrl.games.goofspiel import GOOFSPIEL
from bgrl.play import agent_check
from bgrl.play.external import ExternalAgent, ExternalDispatcher, drive_multiplexed
from bgrl.play.session import Session
from bgrl.play.types import Capabilities, Playback, SessionSettings, Timeouts

pytestmark = pytest.mark.slow

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(os.path.dirname(HERE), "..", "bgrl", "play", "reference_agent.py")
REF = os.path.normpath(REF)
MIS = os.path.join(HERE, "agents", "misbehave.py")
SPEC = {"num_players": 2, "n_cards": 4}
PY = sys.executable


def mis(*flags):
    return {"cmd": [PY, "-I", MIS, *flags]}


REGISTRY = {"rand": {"cmd": [PY, "-I", REF]},
            "never": mis("--never"),
            "crash": mis("--crash-after", "1"),
            "noisy": mis("--noise", "150"),
            "stale": mis("--stale"),
            "resign": mis("--resign"),
            "illegal": mis("--illegal"),
            "slow": mis("--sleep-first", "2"),
            "observer": mis("--observe")}


@pytest.fixture
def disp(tmp_path):
    d = ExternalDispatcher(GOOFSPIEL, REGISTRY, spec=SPEC, log_dir=tmp_path / "agent_logs",
                           startup_s=10.0, decide_s=10.0,
                           pool_kw={"backoff_s": (0.01,), "max_restarts": 3})
    yield d
    d.close()


def _session(disp, slots, *, decide_s=10.0, on_failure=(), seed=1):
    st = SessionSettings(spec=SPEC, seed=seed, slots=slots, on_failure=on_failure,
                         playback=Playback("auto", 0), timeouts=Timeouts(decide_s=decide_s))
    return Session(GOOFSPIEL, st, capabilities=Capabilities(), programs=disp)


def _wait_over(s, timeout=30.0):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        obs = s.observe(s.host, since_version=s.version, timeout_s=0.5)
        snap = (obs or s.observe(s.host)).snapshot
        if snap.over is not None or snap.awaiting.kind == "crashed":
            return snap
    raise AssertionError("session did not finish")


# ---------------------------------------------------------------- T21
def test_t21_agent_check_passes_for_reference_agent(tmp_path):
    out = io.StringIO()
    code = agent_check.main(["--log-dir", str(tmp_path), PY, "-I", REF], out=out)
    text = out.getvalue()
    assert code == 0, text
    for name in ("handshake", "games", "timeout", "stale", "rewind"):
        assert any(line.startswith(name) and "PASS" in line for line in text.splitlines()), text


def test_t21_agent_check_console_script():
    r = subprocess.run([PY, "-I", "-m", "bgrl.play.agent_check", PY, "-I", REF],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().endswith("PASS")


def test_t21_agent_check_fails_a_silent_agent(tmp_path):
    res = agent_check.run_checks([PY, "-I", MIS, "--never-hello"], startup_s=1.0,
                                 log_dir=str(tmp_path))
    assert [r.name for r in res] == ["handshake"] and not res[0].ok
    res = agent_check.run_checks([PY, "-I", MIS, "--never"], deadline_s=0.5,
                                 log_dir=str(tmp_path))
    assert res[0].ok and not all(r.ok for r in res)
    assert agent_check.main(["--deadline-s", "0.5", PY, "-I", MIS, "--illegal"],
                            out=io.StringIO()) == 1


# ---------------------------------------------------------------- sessions
def test_session_external_rand_vs_bot_random_completes(disp):
    s = _session(disp, ("external:rand", "bot:random"))
    try:
        snap = _wait_over(s)
        assert snap.over.reason == "terminal"
        kinds = {p["seat"]: p["controller_kind"] for p in s.gamelog().plies}
        assert kinds[0] == "program" and kinds[1] == "bot"
        assert snap.slots[0].controller_kind == "external"
        assert s.principal_for_slot(0).read_only        # driven by the session
    finally:
        s.close()
    assert disp.pool("rand").processes[0].alive          # shared, persistent


def test_session_timeout_forfeit_is_recorded(disp):
    s = _session(disp, ("external:never", "bot:random"), decide_s=0.3)
    try:
        snap = _wait_over(s)
        assert snap.over.reason == "forfeit:0"
        assert snap.slots[0].forfeited
        assert s.gamelog().result["reason"] == "forfeit:0"
        assert disp.pool("never").processes[0].counts["timeouts"] >= 1
    finally:
        s.close()


def test_session_timeout_random_move_finishes(disp):
    s = _session(disp, ("external:never", "bot:random"), decide_s=0.2,
                 on_failure=("random_move", "forfeit"))
    try:
        snap = _wait_over(s, 60)
        assert snap.over.reason == "terminal"
        assert any("random move" in w for w in s.warnings)
    finally:
        s.close()


def test_session_crash_forfeits_then_restarts(disp):
    s = _session(disp, ("external:crash", "bot:random"))
    try:
        assert _wait_over(s).over.reason == "forfeit:0"
    finally:
        s.close()
    pool = disp.pool("crash")
    s2 = _session(disp, ("external:crash", "bot:random"), seed=2)    # restarted process
    try:
        assert _wait_over(s2).over.reason == "forfeit:0"
    finally:
        s2.close()
    assert len(pool._restarts) == 1


def test_session_resign_and_illegal(disp):
    s = _session(disp, ("external:resign", "bot:random"), on_failure=("random_move", "forfeit"))
    try:
        assert _wait_over(s).over.reason == "resign:0"       # never replaced by random
    finally:
        s.close()
    s = _session(disp, ("external:illegal", "bot:random"))
    try:
        assert _wait_over(s).over.reason == "forfeit:0"
    finally:
        s.close()


def test_stale_replies_dropped_and_noise_limit(disp):
    s = _session(disp, ("external:stale", "bot:random"))
    try:
        assert _wait_over(s).over.reason == "terminal"
        assert disp.pool("stale").processes[0].counts["stale"] >= 2
    finally:
        s.close()
    s = _session(disp, ("external:noisy", "bot:random"))
    try:
        assert _wait_over(s).over.reason == "forfeit:0"
        assert disp.pool("noisy").processes[0].counts["noise"] > 100
    finally:
        s.close()


def test_session_undo_sends_sync_and_end(disp, tmp_path):
    st = SessionSettings(spec=SPEC, seed=4, slots=("external:human", "external:observer"),
                         playback=Playback("auto", 0), play_mode="diagnostic")
    s = Session(GOOFSPIEL, st, capabilities=Capabilities(), programs=disp)
    def human_turn(min_ply):
        t_end = time.monotonic() + 10
        while time.monotonic() < t_end:
            snap = s.observe(s.host).snapshot
            if snap.awaiting.kind == "external" and snap.head_ply >= min_ply:
                return snap
            time.sleep(0.02)
        raise AssertionError("the program never moved")

    try:
        snap = human_turn(0)
        s.submit(s.host, snap.legal[0].id, snap.version)
        human_turn(2)                                  # the program answered ply 1
        s.undo(s.host, s.version)                      # -> on_game_start + replay
        snap = human_turn(0)
        s.submit(s.host, snap.legal[-1].id, snap.version)
        human_turn(snap.head_ply + 2)                  # sync sent before this decide
        s.resign(s.host, s.version)
    finally:
        s.close()
    time.sleep(0.3)
    logtext = (tmp_path / "agent_logs" / "observer.log").read_text(encoding="utf-8")
    msgs = [json.loads(x) for x in logtext.splitlines() if x.startswith("{")]
    kinds = [m["type"] for m in msgs]
    assert "new_game" in kinds and "observe" in kinds and "sync" in kinds and "end" in kinds
    # the decide carries every form the agent asked for
    dec = [m["obs"] for m in msgs if m["type"] == "decide"]
    assert dec and all(set(o) == {"json", "text", "text_delta"} for o in dec)
    assert dec[0]["text_delta"]["private_diff"][0]["path"] == "/hand"
    assert "legal:" in dec[0]["text"] and dec[0]["text_delta"]["legal"]


# ---------------------------------------------------------------- ExternalAgent
class _Timed(ExternalAgent):
    ended_at = None

    def on_game_end(self, record):
        self.ended_at = time.monotonic()
        super().on_game_end(record)


def _gen(agent, i):
    seats = SeatAssignment(agents=(agent, RandomBot()))
    return play_game(GOOFSPIEL, dict(SPEC), "default", GameSeeds.for_game("ext", 0, i), seats,
                     PlayConfig(), game_idx=i)


def test_external_agent_multiplexed_k4_slow_agent_does_not_stall(disp):
    agents = [_Timed(disp, "slow")] + [_Timed(disp, "rand") for _ in range(3)]
    disp.pool("slow").acquire()                     # spawn both before timing
    disp.pool("rand").acquire()
    it = iter(range(4))

    def make():
        i = next(it, None)
        return None if i is None else _gen(agents[i], i)

    t0 = time.monotonic()
    recs = drive_multiplexed(Multiplexer(make, 4), None, disp)
    total = time.monotonic() - t0
    assert len(recs) == 4 and all(r["meta"]["finished"] for r in recs)
    fast = [a.ended_at - t0 for a in agents[1:]]
    slow = agents[0].ended_at - t0
    assert max(fast) < 1.5, fast                  # not stalled behind the 2 s sleep
    assert slow >= 2.0 and total < 6.0, (slow, total)


def test_external_agent_failure_policies(disp):
    a = ExternalAgent(disp, "never", decide_s=0.2)                    # forfeit -> abandoned
    recs = drive_multiplexed(Multiplexer(iter([_gen(a, 0), None]).__next__, 1), None, disp)
    m = recs[0]["meta"]
    assert m["abandoned"] and m["error"]["kind"] == "agent" and "timed out" in \
        m["error"]["message"]
    a = ExternalAgent(disp, "never", decide_s=0.1, on_failure="random_move")
    recs = drive_multiplexed(Multiplexer(iter([_gen(a, 1), None]).__next__, 1), None, disp)
    assert recs[0]["meta"]["finished"] and a.failures["timeout"] >= 1
    with pytest.raises(Exception):
        ExternalAgent(disp, "nope")


# ---------------------------------------------------------------- Job Object
def _alive(pid):
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    h = k32.OpenProcess(0x1000, False, int(pid))            # QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    k32.GetExitCodeProcess(h, ctypes.byref(code))
    k32.CloseHandle(h)
    return code.value == 259                                 # STILL_ACTIVE


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object")
def test_killing_the_server_kills_the_agent_tree(tmp_path):
    srv = subprocess.Popen([PY, "-I", os.path.join(HERE, "agents", "job_server.py"),
                            str(tmp_path)], stdout=subprocess.PIPE, text=True)
    try:
        info = json.loads(srv.stdout.readline())
        pids = [info["agent_pid"], info["child_pid"]]
        assert all(pids) and all(_alive(p) for p in pids)
    finally:
        srv.kill()                                            # TerminateProcess: no cleanup
        srv.wait(10)
    t_end = time.monotonic() + 10
    while any(_alive(p) for p in pids) and time.monotonic() < t_end:
        time.sleep(0.05)
    assert not any(_alive(p) for p in pids)


def test_dispatcher_close_kills_processes(tmp_path):
    d = ExternalDispatcher(GOOFSPIEL, {"m": mis("--spawn-child")}, log_dir=tmp_path)
    p = d.pool("m").acquire()
    child = p.hello_reply["child_pid"]
    d.close()
    assert not p.alive
    if sys.platform == "win32":
        t_end = time.monotonic() + 10
        while _alive(child) and time.monotonic() < t_end:
            time.sleep(0.05)
        assert not _alive(child)
    with pytest.raises(Exception):
        d.new_game("m", 0)


def test_unknown_program_and_bad_registry():
    from bgrl.core.errors import ConfigError
    from bgrl.play.external import registry_from
    with pytest.raises(ConfigError):
        registry_from({"x": {"cmd": "python"}})
    with pytest.raises(ConfigError):
        registry_from({"x": {"cmd": ["a"], "shell": True}})


def test_startup_failure_is_agent_error(tmp_path):
    d = ExternalDispatcher(GOOFSPIEL, {"x": {"cmd": [str(tmp_path / "nope.exe")]}},
                           log_dir=tmp_path)
    try:
        with pytest.raises(AgentError):
            d.new_game("x", 0)
    finally:
        d.close()

"""HTTP server, security, long-poll, HttpClient, CLI --url, shutdown."""

import io
import os
import subprocess
import sys
import threading
import time

import pytest

from bgrl.games import goofspiel as G
from bgrl.play import cli
from bgrl.play.client import HttpClient
from bgrl.play.http import PlayServer
from bgrl.play.manager import SessionManager
from bgrl.play.types import PlayError
from bgrl.testing import interactive as I
from bgrl.testing.conformance import KitConfig

pytestmark = pytest.mark.slow
GAME = "bgrl.games.goofspiel:GAME"
SPEC = {"num_players": 2, "n_cards": 4}


@pytest.fixture
def server(tmp_path):
    mgr = SessionManager(G.GOOFSPIEL, game=GAME, runs_root=tmp_path, reaper_interval_s=None,
                         resume=False)
    with PlayServer(mgr, long_poll_s=0.6) as srv:
        yield srv


def _new(srv, slots=("external:human", "bot:random"), seed=5):
    d = HttpClient.create(srv.base_url, srv.secret,
                          {"spec": SPEC, "seed": seed, "slots": list(slots),
                           "playback": {"mode": "manual", "delay_ms": 0}})
    return d, HttpClient(srv.base_url, srv.secret, d["sid"], d["tokens"]["host"])


def test_t22_all_refused():
    r = I.check_t22(G.GOOFSPIEL, KitConfig(games=4, max_seconds=60))
    assert r.passed and r.stats["cases"] >= 12, r.details


def test_goofspiel_playable_via_httpclient(server):
    _d, c = _new(server)
    snap = c.state()
    assert snap.legal and snap.awaiting.kind == "external"
    while snap.over is None:
        if snap.awaiting.kind == "agent":
            snap = c.ai(None).snapshot
            continue
        snap = c.move(snap.legal[-1].id)
    assert snap.over.reason == "terminal"
    meta = HttpClient.request(server.base_url, server.secret, "GET", "/api/v1/meta")
    assert meta["protocol"] == 1 and meta["render"] is True and "bot:random" in \
        meta["controllers"]["bots"]
    r = c.render(layer="full", overlays="last_move,recent")
    assert r["format"] == "svg" and r["data"].startswith("<svg")
    assert "prize" not in r["anchors"]                       # game over: no prize card
    g = c.gamelog()
    assert len(g["plies"]) >= SPEC["n_cards"] and g["result"] is not None
    assert c.save("final").endswith("final.json") and "final" in c.saves()


def test_long_poll_204_and_wake(server):
    _d, c = _new(server, slots=("external:human", "external:human"))
    v = c.state().version
    t0 = time.monotonic()
    assert c.wait(v) is None                                   # 204 after long_poll_s
    assert 0.4 < time.monotonic() - t0 < 5
    other = HttpClient(server.base_url, server.secret, c.sid, c.token)

    def later():
        time.sleep(0.2)
        other.move("b1", version=v)
    th = threading.Thread(target=later)
    th.start()
    obs = c.wait(v)
    th.join()
    assert obs is not None and obs.snapshot.version == v + 1


def test_stale_returns_snapshot(server):
    _d, c = _new(server, slots=("external:human", "external:human"))
    v = c.state().version
    c.move("b2", version=v)
    with pytest.raises(PlayError) as e:
        c.move("b3", version=v)
    assert e.value.code == "stale_version"
    assert e.value.details["snapshot"]["version"] == v + 1


def test_tokens_principals_and_macros(server):
    d, host = _new(server, slots=("external:human", "external:human"))
    p0 = HttpClient(server.base_url, server.secret, d["sid"], d["tokens"]["slots"]["0"])
    p1 = HttpClient(server.base_url, server.secret, d["sid"], d["tokens"]["slots"]["1"])
    spec = HttpClient(server.base_url, server.secret, d["sid"], None)
    # two human seats: a simultaneous round, both may bid now
    assert p0.state().legal and p1.state().legal and not spec.state().legal
    with pytest.raises(PlayError) as e:
        spec.move("b1")
    assert e.value.code == "unauthorized"
    assert p0.macros("hand:me:3") == []                    # macros are serial-only
    # one human seat vs a bot: serial play, macros over HTTP
    d, host = _new(server)
    p0 = HttpClient(server.base_url, server.secret, d["sid"], d["tokens"]["slots"]["0"])
    p1 = HttpClient(server.base_url, server.secret, d["sid"], d["tokens"]["slots"]["1"])
    assert p0.state().legal and not p1.state().legal
    with pytest.raises(PlayError) as e:
        p1.move("b1")
    assert e.value.code in ("not_awaited", "unauthorized")
    ms = p0.macros("hand:me:3")
    assert len(ms) == 1 and ms[0]["cost"] == 1
    r = p0.macro(ms[0]["id"])
    assert r["applied"] == 1 and r["snapshot"].version == 1
    assert "bid placed" in p1.render(overlays="")["data"]
    assert p0.describe_anchor("prize").startswith("Prize card")


def test_cli_over_url(server):
    out = io.StringIO()
    code = cli.main(["--game", GAME, "--url", server.url, "--spec",
                     '{"num_players": 2, "n_cards": 3}', "--seed", "2", "--json",
                     "--exit-on-error"], stdin=io.StringIO("move m0\nmove m0\n"),
                    stdout=out)
    assert code == 0, out.getvalue()
    assert '"over"' in out.getvalue()


def test_ctrl_break_shutdown(tmp_path):
    if os.name != "nt":
        pytest.skip("CTRL_BREAK_EVENT is Windows-only")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "BGRL_RUNS": str(tmp_path)}
    p = subprocess.Popen([sys.executable, "-I", "-m", "bgrl.play.http", "--game", GAME],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                         creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    try:
        line = ""
        t0 = time.monotonic()
        while "http://127.0.0.1:" not in line and time.monotonic() - t0 < 30:
            line = p.stdout.readline()
        assert "/?k=" in line, line
        import signal
        p.send_signal(signal.CTRL_BREAK_EVENT)
        t1 = time.monotonic()
        p.wait(timeout=10)
        assert time.monotonic() - t1 < 3.0
    finally:
        if p.poll() is None:
            p.kill()


def test_variation_switch_over_http(server):
    """POST /variation switches lines; the path comes from /history."""
    _d, c = _new(server, slots=("external:human", "external:human"))
    c.set(play_mode="diagnostic")
    for _ in range(4):
        c.move(c.state().legal[0].id)
    c.branch(1)
    c.move(c.state().legal[-1].id)
    (v,) = c.history()["variations"]
    assert v == {"at_ply": 1, "length": 3, "path": [[1, 0]]}
    snap = c.switch_variation(v["path"])
    assert snap.head_ply == 4
    assert c.history()["variations"] == [{"at_ply": 1, "length": 1, "path": [[1, 0]]}]
    with pytest.raises(PlayError) as ei:
        HttpClient.request(server.base_url, server.secret, "POST",
                           f"/api/v1/sessions/{c.sid}/variation",
                           body={"version": snap.version, "path": "1:0"}, token=c.token)
    assert ei.value.code == "bad_request"

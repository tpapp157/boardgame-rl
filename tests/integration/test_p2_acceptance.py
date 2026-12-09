"""Play acceptance. T19 three ways (LocalClient, CLI --local, HttpClient)
with identical GameLogs on Goofspiel and, when installed, an external card
game; two concurrent HTTP clients stepping one session; T22 against a real
bgrl-serve process (conformance checks T16, T19, T22)."""

import io
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from bgrl.core.game import load_game
from bgrl.play import cli
from bgrl.play.client import HttpClient, LocalClient
from bgrl.play.http import PlayServer
from bgrl.play.manager import AUTOSAVE, SessionManager
from bgrl.play.types import PlayError, SessionSettings
from bgrl.testing.interactive import _comparable, _raw

pytestmark = pytest.mark.slow

GAMES = [("bgrl.games.goofspiel:GAME", {"num_players": 2, "n_cards": 5})]


def _drive(client, rule):
    """Play to the end: agents via ai(None), the human by `rule(ply, legal)`;
    returns the notations the human played."""
    played = []
    snap = client.state()
    while snap.over is None:
        if snap.awaiting.kind == "agent":
            snap = client.ai(None).snapshot
            continue
        v = rule(snap.head_ply, snap.legal)
        played.append(v.notation)
        snap = client.move(v.id)
    return played


def _rule(ply, legal):
    return legal[(ply * 7 + 3) % len(legal)]


@pytest.mark.parametrize("game,spec", GAMES, ids=[g.split(":")[0] for g, _ in GAMES])
def test_t19_three_ways_identical_gamelogs(tmp_path, game, spec):
    gm = load_game(game)
    settings = SessionSettings(spec=spec, seed=31, slots=("external:human", "bot:random"))
    # 1 LocalClient
    mgr = SessionManager(gm, game=game, runs_root=tmp_path / "local", reaper_interval_s=None,
                         resume=False)
    c = mgr.create(settings)
    local = LocalClient(c.session, c.session.host, mgr.session_dir(c.sid))
    notations = _drive(local, _rule)
    g_local = c.session.save(c.session.host).to_json()
    mgr.shutdown()
    # 2 HttpClient against an in-process server
    mgr2 = SessionManager(gm, game=game, runs_root=tmp_path / "http", reaper_interval_s=None,
                          resume=False)
    with PlayServer(mgr2) as srv:
        d = HttpClient.create(srv.base_url, srv.secret, settings.to_json())
        hc = HttpClient(srv.base_url, srv.secret, d["sid"], d["tokens"]["host"])
        assert _drive(hc, _rule) == notations
        g_http = hc.gamelog()
    # 3 the CLI (--local), the same human moves by notation, agents autostepped
    out = io.StringIO()
    root3 = tmp_path / "cli"
    code = cli.main(["--game", game, "--spec", json.dumps(spec), "--seed", "31",
                     "--runs-root", str(root3), "--json", "--exit-on-error"],
                    stdin=io.StringIO("".join(f"move {n}\n" for n in notations)), stdout=out)
    assert code == 0, out.getvalue()[-2000:]
    sid = json.loads(out.getvalue().splitlines()[0])["session"]
    g_cli = json.loads((root3 / "sessions" / sid / AUTOSAVE).read_text(encoding="utf-8"))
    assert g_local["result"] is not None
    assert _comparable(g_local) == _comparable(g_http) == _comparable(g_cli)


def test_two_concurrent_http_clients(tmp_path):
    gm = load_game(GAMES[0][0])
    mgr = SessionManager(gm, runs_root=tmp_path, reaper_interval_s=None, resume=False)
    with PlayServer(mgr) as srv:
        d = HttpClient.create(srv.base_url, srv.secret,
                              {"spec": GAMES[0][1], "seed": 2,
                               "slots": ["external:human", "external:human"],
                               "playback": {"mode": "manual", "delay_ms": 0}})
        a = HttpClient(srv.base_url, srv.secret, d["sid"], d["tokens"]["host"])
        b = HttpClient(srv.base_url, srv.secret, d["sid"], d["tokens"]["host"])
        for _ in range(6):
            v = a.state().version
            b.state()
            results = []

            def go(cl, ref):
                try:
                    cl.move(ref, version=v)
                    results.append("ok")
                except PlayError as e:
                    results.append(e.code)
            legal = a.state().legal
            ts = [threading.Thread(target=go, args=(cl, legal[i % len(legal)].id))
                  for i, cl in enumerate((a, b))]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            assert sorted(results) == ["ok", "stale_version"], results
            if a.state().over is not None:
                break


def test_t22_against_a_bgrl_serve_process(tmp_path):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "BGRL_RUNS": str(tmp_path)}
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}
    p = subprocess.Popen([sys.executable, "-I", "-m", "bgrl.play.http", "--game",
                          GAMES[0][0]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env=env, **kw)
    try:
        line, t0 = "", time.monotonic()
        while "/?k=" not in line and time.monotonic() - t0 < 30:
            line = p.stdout.readline()
        url = line.strip().split(": ", 1)[1]
        port = int(url.split(":")[2].split("/")[0])
        secret = url.split("k=")[1]
        api = {"X-BGRL-Secret": secret}
        assert _raw(port, "GET", "/api/v1/meta", api)[0] == 200
        assert _raw(port, "GET", "/api/v1/meta", {**api, "Host": "evil.example"})[0] == 403
        assert _raw(port, "GET", "/api/v1/meta", {})[0] == 403
        js = {**api, "Content-Type": "application/json"}
        st, d = _raw(port, "POST", "/api/v1/sessions", js,
                     json.dumps({"slots": ["py:os:system", "external:human"]}).encode())
        assert st == 400 and d["error"]["code"] == "bad_request"
        st, _ = _raw(port, "POST", "/api/v1/sessions", {**js, "Origin": "http://evil.example"},
                     b"{}")
        assert st == 403
        st, _ = _raw(port, "GET", "/web/index.html")
        assert st == 200
    finally:
        if os.name == "nt":
            import signal
            p.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            p.terminate()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()

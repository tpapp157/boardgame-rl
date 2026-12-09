"""Simultaneous phases over HTTP: Goofspiel with two HTTP clients bidding in
either order produces the same GameLog; withdraw before commit works."""

import json
import threading

import pytest

from bgrl.games import goofspiel as G
from bgrl.play.client import HttpClient
from bgrl.play.http import PlayServer
from bgrl.play.manager import SessionManager
from bgrl.play.types import PlayError

pytestmark = pytest.mark.slow
GAME = "bgrl.games.goofspiel:GAME"
SPEC = {"num_players": 2, "n_cards": 5}
BIDS = {0: [5, 1, 4, 2], 1: [3, 2, 5, 1]}


@pytest.fixture
def server(tmp_path):
    mgr = SessionManager(G.GOOFSPIEL, game=GAME, runs_root=tmp_path, reaper_interval_s=None,
                         resume=False)
    with PlayServer(mgr, long_poll_s=0.6) as srv:
        yield srv


def _clients(srv, seed=11):
    d = HttpClient.create(srv.base_url, srv.secret,
                          {"spec": SPEC, "seed": seed, "slots": ["external:a", "external:b"],
                           "playback": {"mode": "manual", "delay_ms": 0}})
    host = HttpClient(srv.base_url, srv.secret, d["sid"], d["tokens"]["host"])
    seats = [HttpClient(srv.base_url, srv.secret, d["sid"], d["tokens"]["slots"][str(k)])
             for k in (0, 1)]
    return host, seats


def _game(srv, order):
    host, seats = _clients(srv)
    for rnd in range(SPEC["n_cards"] - 1):              # the last round is forced
        for c in seats:
            c.state()                                    # both read the round's version
        for k in order:
            snap = seats[k].move(f"b{BIDS[k][rnd]}")     # the other may have bid since
            assert snap.legal_seat in (k, None)
    g = host.gamelog()
    g.pop("created", None)
    return g


def test_two_http_clients_either_order_same_gamelog(server):
    a = _game(server, (0, 1))
    b = _game(server, (1, 0))
    assert a["result"]["reason"] == "terminal"
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_two_http_clients_concurrently(server):
    host, seats = _clients(server)
    vs = [c.state().version for c in seats]
    errs = []

    def bid(k):
        try:
            seats[k].move(f"b{BIDS[k][0]}", version=vs[k])
        except PlayError as e:                           # pragma: no cover - reported below
            errs.append(e)
    ths = [threading.Thread(target=bid, args=(k,)) for k in (0, 1)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(10)
    assert not errs
    g = host.gamelog()
    assert [(p["seat"], p["move"]) for p in g["plies"]] == [(0, BIDS[0][0]), (1, BIDS[1][0])]


def test_withdraw_over_http(server):
    host, (c0, c1) = _clients(server)
    snap = c0.move("b2")
    assert [s.label for s in snap.submitted] == ["Bid 2"]
    assert c1.state().awaiting.submitted == (0,) and c1.state().submitted == ()
    snap = c0.withdraw()
    assert snap.submitted == () and snap.awaiting.submitted == ()
    with pytest.raises(PlayError) as e:
        c0.withdraw()
    assert e.value.code == "not_found"
    with pytest.raises(PlayError) as e:                  # seat 0 is not slot 1's
        c1.withdraw(seat=0)
    assert e.value.code == "not_found"
    c0.move("b4")
    c1.move("b1")
    g = host.gamelog()
    assert [(p["seat"], p["move"]) for p in g["plies"]] == [(0, 4), (1, 1)]

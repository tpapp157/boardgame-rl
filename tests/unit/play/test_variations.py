"""Variation browsing: switch_variation in History, Session, LocalClient
and the CLI."""

import io

import numpy as np
import pytest

from bgrl.play import cli
from bgrl.play.client import LocalClient
from bgrl.play.history import History
from bgrl.play.hooks import Hooks
from bgrl.play.types import Capabilities, PlayError
from fixtures import goofplay as GP
from fixtures import playsess as PS

SPEC = {"num_players": 3, "n_cards": 6}
SEED = 4242


def play_random(h, n, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    out = []
    for _ in range(n):
        legal = h.state.legal_moves()
        m = legal[int(rng.integers(len(legal)))]
        h.apply(m)
        out.append(m)
    return out


def tree(h):
    return h.to_gamelog_plies(), h.head_variations_json(), h.list_variations()


def test_switch_promotes_and_switching_back_restores():
    h = History(Hooks(GP.GM), SPEC, SEED)
    main = play_random(h, 8)
    head = h.plies[-1].digest
    h.branch(4)
    alt = play_random(h, 3, rng_seed=5)
    alt_head = h.plies[-1].digest
    before = tree(h)
    assert [(v["at_ply"], v["length"]) for v in h.list_variations()] == [(4, 4)]

    h.switch_variation([(4, 0)])
    assert [r.move for r in h.plies[4:]] == main[4:] and h.plies[-1].digest == head
    assert [(v["at_ply"], v["length"]) for v in h.list_variations()] == [(4, 3)]
    assert [r.move for r in h.variation([(4, 0)]).plies] == alt
    s = GP.GM.new_state(dict(SPEC), SEED, None)          # state_at / head are exact
    for m in main:
        s.apply(m)
    assert s.state_digest() == h.state.state_digest()

    h.switch_variation([(4, 0)])                          # and back
    assert h.plies[-1].digest == alt_head
    assert tree(h) == before


def test_switch_nested_path_and_siblings():
    h = History(Hooks(GP.GM), SPEC, SEED)
    play_random(h, 8)
    h.branch(6)                                  # A at 6 (2 plies)
    play_random(h, 2, rng_seed=1)
    h.branch(3)                                  # B at 3 (5 plies, holds A at 6)
    play_random(h, 1, rng_seed=2)                # current line: 4 plies
    vs = h.list_variations()
    assert [v["path"] for v in vs] == [((3, 0),), ((3, 0), (6, 0))]
    a_moves = [r.move for r in h.variation(vs[1]["path"]).plies]
    h.switch_variation(vs[1]["path"])            # into A: B's prefix + A
    assert [r.move for r in h.plies[6:]] == a_moves and h.head_ply == 8
    got = sorted((v["at_ply"], v["length"]) for v in h.list_variations())
    assert got == [(3, 1), (6, 2)]               # the old line at 3, B's tail at 6


def test_switch_validates_before_mutating():
    h = History(Hooks(GP.GM), SPEC, SEED)
    play_random(h, 6)
    h.branch(3)
    play_random(h, 1, rng_seed=3)
    node = h.variation([(3, 0)])
    bad = node.plies[1]
    node.plies[1] = type(bad)(**{**bad.__dict__, "move": 99})   # not a legal bid
    before = tree(h)
    with pytest.raises(PlayError) as ei:
        h.switch_variation([(3, 0)])
    assert ei.value.code == "bad_request" and tree(h) == before
    with pytest.raises(PlayError) as ei:
        h.switch_variation([(5, 0)])
    assert ei.value.code == "not_found"


def test_session_switch_variation_rights_and_history_view(tmp_path):
    s = PS.session("external:a", "external:b", spec={"num_players": 2, "n_cards": 4},
                   play_mode="diagnostic")
    host = s.host
    c = LocalClient(s, host, tmp_path)
    for _ in range(4):
        snap = c.move(c.state().legal[0].id)
    snap = c.branch(1)
    snap = c.move(snap.legal[-1].id)
    hv = c.history()
    assert hv["variations"] == [{"at_ply": 1, "length": 3, "path": [[1, 0]]}]
    epoch = snap.history_epoch
    snap = c.switch_variation(hv["variations"][0]["path"])
    assert snap.head_ply == 4 and snap.history_epoch == epoch + 1
    assert c.history()["variations"] == [{"at_ply": 1, "length": 1, "path": [[1, 0]]}]
    with pytest.raises(PlayError) as ei:                   # spectators are read-only
        s.switch_variation(s.spectator, [[1, 0]], s.version)
    assert ei.value.code == "unauthorized"
    with pytest.raises(PlayError) as ei:
        c.switch_variation([])
    assert ei.value.code == "bad_request"

    s2 = PS.session("external:a", "external:b", spec={"num_players": 2, "n_cards": 4})
    s2.capabilities = Capabilities(branch=False, reasons=("test: no branch",))
    with pytest.raises(PlayError, match="disabled"):
        s2.switch_variation(s2.host, [[0, 0]], s2.version)


def test_session_switch_survives_save_load(tmp_path):
    s = PS.session("external:a", "external:b", spec={"num_players": 2, "n_cards": 4},
                   play_mode="diagnostic")
    c = LocalClient(s, s.host, tmp_path)
    for _ in range(4):
        c.move(c.state().legal[0].id)
    c.branch(2)
    c.move(c.state().legal[-1].id)
    c.switch_variation([[2, 0]])
    log = s.save(s.host)
    s2 = PS.session("external:a", "external:b", spec={"num_players": 2, "n_cards": 4})
    s2.load(s2.host, log, version=s2.version)
    assert s2.history_view(s2.host)["variations"] == s.history_view(s.host)["variations"]
    assert s2.gamelog().plies == s.gamelog().plies


def test_cli_variation_command(tmp_path):
    out = io.StringIO()
    script = "diag\n" + "move m0\n" * 4 + "branch 1\nhistory variations\nvariation 0\n" \
        "history variations\nhistory\nvariation 7\nquit\n"
    code = cli.main(["--game", "fixtures.goofplay:GM", "--spec",
                     '{"num_players": 2, "n_cards": 4}', "--seed", "7", "--seats", "0,1",
                     "--runs-root", str(tmp_path)], stdin=io.StringIO(script), stdout=out)
    text = out.getvalue()
    assert code == 0, text
    assert "#0 at ply 1: 3 plies" in text                  # before the switch
    assert "#0 at ply 1: 0 plies" not in text
    assert "not_found" in text                              # variation 7

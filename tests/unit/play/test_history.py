"""History with keyframes and variations."""

import numpy as np
import pytest

from bgrl.core.errors import EngineError
from bgrl.core.gamelog import default_digest
from bgrl.play.history import History, PlyRecord
from bgrl.play.hooks import Hooks
from bgrl.play.types import PlayError
from fixtures import goofplay as GP

SPEC = {"num_players": 3, "n_cards": 6}
SEED = 4242


def hooks():
    return Hooks(GP.GM)


def rng_states(s):
    return {k: g.bit_generator.state for k, g in s._streams.items()}


def assert_same(a, b):
    assert default_digest(a) == default_digest(b)
    assert a.state_digest() == b.state_digest()
    assert (a.prizes, a.pending, a.history, a.points) == (b.prizes, b.pending, b.history, b.points)
    assert rng_states(a) == rng_states(b)
    assert a.trace == b.trace
    assert a.last_ply_blocks_undo == b.last_ply_blocks_undo


def play_random(h, n=None, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    moves = []
    while not h.state.is_terminal() and (n is None or len(moves) < n):
        legal = h.state.legal_moves()
        m = legal[int(rng.integers(len(legal)))]
        h.apply(m, slot=h.state.current_player, controller_kind="external")
        moves.append(m)
    return moves


@pytest.mark.parametrize("k", [1, 4, 32])
def test_state_at_equals_live(k):
    h = History(hooks(), SPEC, SEED, keyframe_every=k)
    live = GP.GM.new_state(dict(SPEC), SEED, None)
    live.trace = []
    snaps = [live.clone()]
    rng = np.random.default_rng(1)
    while not h.state.is_terminal():
        legal = h.state.legal_moves()
        m = legal[int(rng.integers(len(legal)))]
        h.apply(m)
        live.apply(m)
        snaps.append(live.clone())
    assert h.head_ply == len(snaps) - 1
    assert h.keyframe_plies == [i for i in range(h.head_ply + 1) if i % k == 0]
    for i, s in enumerate(snaps):
        got = h.state_at(i)
        assert_same(got, s)
    # pure read: head unchanged, repeated reads equal
    assert_same(h.state, snaps[-1])
    assert_same(h.state_at(3), h.state_at(3))
    with pytest.raises(PlayError):
        h.state_at(h.head_ply + 1)


def test_ply_records():
    h = History(hooks(), SPEC, SEED)
    play_random(h, 3)
    r0, r1, r2 = h.plies
    assert [r.ply for r in h.plies] == [0, 1, 2]
    assert [r.seat for r in h.plies] == [0, 1, 2]
    assert r0.label == f"Bid {r0.move}" and r0.notation == r0.label and r0.phase == "bid"
    # the third bid of a 3-player round resolves it: Goofspiel flags it
    assert (r0.blocks_undo, r1.blocks_undo, r2.blocks_undo) == (False, False, True)
    assert r2.digest == h.state.state_digest()
    assert [e.kind for e in r2.events] == ["move", "resolve"]
    assert [e.ply for e in h.events.records] == [0, 1, 2, 2]
    d = r2.to_gamelog_ply()
    assert PlyRecord.from_gamelog_ply(d) == PlyRecord(**{**r2.__dict__, "events": ()})


def test_truncate_restores_exactly_and_keeps_no_variation():
    h = History(hooks(), SPEC, SEED)
    play_random(h, 7)
    want = h.state_at(4)
    removed = h.truncate(4)
    assert len(removed) == 3 and h.head_ply == 4
    assert_same(h.state, want)
    assert h.list_variations() == []
    assert max(e.ply for e in h.events.records) == 3
    assert h.keyframe_plies == [0, 1, 2, 3, 4]
    assert h.truncate(4) == []


@pytest.mark.parametrize("trial", range(5))
def test_branch_consistency(trial):
    h = History(hooks(), SPEC, SEED, keyframe_every=[1, 3, 32][trial % 3])
    moves = play_random(h, rng_seed=trial)
    head_digest = h.plies[-1].digest
    rets = h.state.returns()
    events = list(h.events.records)
    k = int(np.random.default_rng(100 + trial).integers(0, len(moves)))
    node = h.branch(k)
    assert node is not None and node.start == k and node.length == len(moves) - k
    assert h.head_ply == k
    for m in moves[k:]:
        h.apply(m)
    assert h.plies[-1].digest == head_digest
    for s, v in rets.items():
        np.testing.assert_array_equal(h.state.returns()[s], v)
    assert h.events.records == events
    assert h.list_variations()[0]["at_ply"] == k


def test_variation_kept_and_listed():
    h = History(hooks(), SPEC, SEED)
    moves = play_random(h, 8)
    h.branch(6)                                  # variation A at 6: plies 6, 7
    alt = [m for m in h.state.legal_moves() if m != moves[6]][0]
    h.apply(alt)
    h.apply(h.state.legal_moves()[0])
    h.branch(3)                                  # variation B at 3 holds A at 6 inside it
    vs = h.list_variations()
    assert [(v["at_ply"], v["length"]) for v in vs] == [(3, 5), (6, 2)]
    assert vs[1]["path"] == ((3, 0), (6, 0))
    b = h.variation(vs[0]["path"])
    assert [r.ply for r in b.plies] == [3, 4, 5, 6, 7] and b.plies[3].move == alt
    a = h.variation(vs[1]["path"])
    assert [r.move for r in a.plies] == moves[6:8]
    with pytest.raises(PlayError) as ei:
        h.variation([(9, 0)])
    assert ei.value.code == "not_found"

    # a second branch at the same ply is a sibling
    h.apply(h.state.legal_moves()[-1])
    h.branch(3)
    assert [(v["at_ply"], v["length"]) for v in h.list_variations()] == \
        [(3, 5), (6, 2), (3, 1)]

    # GameLog round trip of the tree (variations at the head included)
    h.apply(moves[3])
    plies = h.to_gamelog_plies()
    assert len(plies[3]["variations"]) == 2
    h2 = History(hooks(), SPEC, SEED)
    for p in plies:
        h2.apply_logged(p)
    h2.attach_variations(plies, h.head_variations_json())
    assert h2.list_variations() == h.list_variations()
    assert h2.to_gamelog_plies() == plies


def test_truncate_drops_variations_after_cut():
    h = History(hooks(), SPEC, SEED)
    play_random(h, 6)
    h.branch(4)
    h.apply(h.state.legal_moves()[0])
    assert h.list_variations()[0]["at_ply"] == 4
    h.truncate(4)                                # variation at 4 is now at the head
    assert len(h.list_variations()) == 1 and h.head_variations_json()
    h.truncate(2)                                # its prefix is gone
    assert h.list_variations() == []


def test_engine_error_restores_head():
    h = History(hooks(), SPEC, SEED)
    play_random(h, 2)
    before = h.state.clone()
    with pytest.raises(EngineError):
        h.apply(99)
    assert_same(h.state, before)
    assert h.head_ply == 2 and len(h.events.records) == 2


def test_apply_logged_rejects_illegal():
    h = History(hooks(), SPEC, SEED)
    with pytest.raises(PlayError) as ei:
        h.apply_logged({"ply": 0, "seat": 0, "move": 42})
    assert ei.value.code == "bad_request"
    with pytest.raises(PlayError):
        h.apply_logged({"ply": 0, "seat": 1, "move": 1})


def test_undo_depth():
    h = History(hooks(), SPEC, SEED)
    rng = np.random.default_rng(0)
    kinds = ["external", "external", "bot", "external", "external"]
    for i, kind in enumerate(kinds):
        legal = h.state.legal_moves()
        h.apply(legal[int(rng.integers(len(legal)))], controller_kind=kind)
    # plies: 0 P0 ext, 1 P1 ext, 2 P2 bot (resolves, flagged), 3 P0 ext, 4 P1 ext
    assert h.undo_depth({1}, diagnostic=False) == 1          # stops at P0's ply 3
    assert h.undo_depth({0, 1}, diagnostic=False) == 2       # hotseat: stops at bot ply
    assert h.undo_depth({0}, diagnostic=False) == 0
    assert h.undo_depth(set(), diagnostic=True) == 5

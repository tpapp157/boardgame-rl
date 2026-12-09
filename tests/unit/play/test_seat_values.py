"""Per-seat values of seat_vector streams reach the replies and the
Analyzer, rotated from relative to absolute seats; replies of models without
seat_vector streams have no seat block; in a hidden-information game the block
depends only on the encoded seat's information (no leak). CPU."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bgrl.core import wire_ipc as w
from bgrl.core.agents import InferRequest
from bgrl.core.game import StreamSpec
from bgrl.core.policy import observe
from bgrl.games.goofspiel import GOOFSPIEL
from bgrl.games.kuhn import KUHN3
from bgrl.nn.forward import Forwarder
from bgrl.nn.model import ModelConfig, build_for_game
from bgrl.nn.testing import sample_items
from bgrl.nn.wrap import PolicyValue
from bgrl.play.analyzer import Analyzer


def _forwarder(gm, fams, seed=0):
    torch.manual_seed(seed)
    m = PolicyValue(build_for_game(gm, ModelConfig(dim=8, heads=2, value_family=fams)),
                    gm.encoder.actions, gm.streams)
    f = Forwarder("cpu")
    f.add_model("m", m, gm=gm)
    return f


def _reqs(gm, n=6):
    items, legal = sample_items(gm, max_items=n)
    n = gm.max_seats                                # KUHN3 always fills the table; tables
    #                                                 below max_seats: nn/test_player_count.py
    return [InferRequest("m", e, lg, player_count=n) for e, lg in zip(items, legal)] + \
        [InferRequest("m", items[0], legal[0], want="value", player_count=n)]


def test_forward_reply_carries_seat_block():
    gm = KUHN3
    f = _forwarder(gm, {s.name: "seat_vector" for s in gm.streams
                        if s.kind == "prob"})
    sv = [s.name for s in gm.streams if s.kind == "prob"]
    reps = f.run("m", _reqs(gm))
    for r in reps:
        assert set(r["seat"]) == set(sv)
        for s in sv:
            v = r["seat"][s]
            assert v.dtype == np.float32 and v.shape == (gm.max_seats,)
            assert v[0] == pytest.approx(r["values"][s], abs=1e-6)     # slot 0 = values
            assert v.sum() == pytest.approx(1.0, abs=1e-5)             # softmax over live seats
    assert reps[-1]["priors"] is None and "seat" in reps[-1]           # value-only request too
    # the IPC item keeps it
    out = w.make_out(reps[0]["priors"], reps[0]["values"], reps[0]["seat"])
    assert set(out["seat"]) == set(sv)


def test_scalar_model_replies_unchanged():
    f = _forwarder(GOOFSPIEL, {})
    for r in f.run("m", _reqs(GOOFSPIEL)):
        assert set(r) == {"priors", "values"}
    assert w.make_out({}, {"win": 0.5})["seat"] is None


def _analyzer(n, streams=(StreamSpec("win", "prob"),)):
    gm = SimpleNamespace(outcome="ffa", streams=streams, encoder=SimpleNamespace(actions=None))
    return Analyzer(gm, forward=None)


def test_analyzer_rotates_relative_to_absolute():
    """A 5-wide head (max_seats 5) at a 3-player table: slots 0..2 live,
    slot j = seat (encoded + j) % n."""
    a = _analyzer(3)
    rel = np.array([0.5, 0.3, 0.2, 0.0, 0.0], np.float32)
    rep = {"values": {"win": 0.5}, "seat": {"win": rel}}
    assert a.viewer_values(rep, seat=0, n=3)["win"] == pytest.approx({0: .5, 1: .3, 2: .2})
    assert a.viewer_values(rep, seat=1, n=3)["win"] == pytest.approx({1: .5, 2: .3, 0: .2})
    assert a.viewer_values(rep, seat=2, n=3)["win"] == pytest.approx({2: .5, 0: .3, 1: .2})
    # a real stream is scaled to game units like 'values'
    a2 = _analyzer(3, (StreamSpec("margin", "real", scale=10.0),))
    rep2 = {"values": {"margin": 0.1}, "seat": {"margin": np.array([.1, -.2, .3, 0, 0])}}
    assert a2.viewer_values(rep2, seat=2, n=3)["margin"] == pytest.approx(
        {2: 1.0, 0: -2.0, 1: 3.0})
    # without a seat block: the encoded seat only (2p prob: the other seat is 1 - v)
    assert a.viewer_values({"values": {"win": 0.7}}, seat=1, n=3)["win"] == {1: 0.7}
    assert a.viewer_values({"values": {"win": 0.7}}, seat=1, n=2)["win"] == \
        pytest.approx({0: 0.3, 1: 0.7})


def _kuhn_states(seat):
    """Kuhn 3p initial decision states that differ only in OTHER seats'
    cards: same card for `seat`, same history."""
    by_card = {}
    for seed in range(200):
        st = KUHN3.new_state({"num_players": 3}, seed)
        by_card.setdefault(st.cards[seat], []).append(st)
    for card, sts in by_card.items():
        others = {tuple(c for i, c in enumerate(s.cards) if i != seat) for s in sts}
        if len(others) >= 2:
            seen, out = set(), []
            for s in sts:
                k = tuple(c for i, c in enumerate(s.cards) if i != seat)
                if k not in seen:
                    seen.add(k)
                    out.append(s)
            return out
    raise AssertionError("no two deals share the seat's card")


def test_hidden_information_no_leak():
    """The per-seat block from seat k's encoding is the same whatever the
    other seats hold (T15 applied to the reply): it is seat k's belief."""
    f = _forwarder(KUHN3, {"win": "seat_vector"}, seed=3)
    an = Analyzer(KUHN3, forward=lambda model, reqs: f.run(model, reqs))
    for seat in range(3):
        sts = _kuhn_states(seat)
        assert len(sts) >= 2
        vals = [an.value_series([s], seat, "m")[0]["win"] for s in sts]
        assert len(vals[0]) == 3                               # every seat, not just one
        for v in vals[1:]:
            assert v == pytest.approx(vals[0], abs=1e-6)
        # ...while the encoded seat's OWN card does change it (so the check above
        # is not vacuous: the model is not ignoring its input)
        other = next(s for seed in range(200)
                     for s in [KUHN3.new_state({"num_players": 3}, seed)]
                     if s.cards[seat] != sts[0].cards[seat])
        mine = an.value_series([other], seat, "m")[0]["win"]
        assert max(abs(mine[i] - vals[0][i]) for i in range(3)) > 1e-4
    # the encoding itself: the reply block is max_seats wide
    enc = observe(KUHN3, sts[0], 0, with_moves=False).enc
    assert f.run("m", [InferRequest("m", enc, want="value", player_count=3)])[0]["seat"]["win"].shape == \
        (KUHN3.max_seats,)

"""seat_vector values at tables below max_seats. Inference must know the
player count, or the softmax gives empty seats a share and the live seats sum
to < 1. Goofspiel (max 4) at 2 / 3 / 4 players, CPU."""

import multiprocessing as mp
import threading

import numpy as np
import pytest
import torch

from bgrl.core import wire_ipc as w
from bgrl.core.agents import InferRequest, NNAgent, SeatAssignment
from bgrl.core.batching import collate
from bgrl.core.config import PlayConfig
from bgrl.core.errors import SchemaError
from bgrl.core.play import _bootstrap_requests, play_game, run_sync
from bgrl.core.policy import observe
from bgrl.core.rng import GameSeeds
from bgrl.games.goofspiel import GOOFSPIEL as GM
from bgrl.nn.epoch import snapshot_forward_many
from bgrl.nn.forward import Forwarder
from bgrl.nn.learner import Learner, LearnerOptions
from bgrl.nn.local import LocalInference
from bgrl.nn.model import ModelConfig, build_for_game
from bgrl.nn.server import ServerConfig, serve
from bgrl.nn.wrap import PolicyValue
from bgrl.play.analyzer import Analyzer

ENC = GM.encoder
S = GM.max_seats
FAMS = {"win": "seat_vector", "margin": "seat_vector"}      # softmax, identity


def _net(fams=FAMS):
    return build_for_game(GM, ModelConfig(dim=16, blocks=1, heads=2, value_family=fams))


def _pv(fams=FAMS, seed=0):
    torch.manual_seed(seed)
    return PolicyValue(_net(fams), ENC.actions, GM.streams)


def _states(n, k=4):
    """k decision states of one random n-player game."""
    rng = np.random.default_rng(n)
    st = GM.new_state({"num_players": n, "n_cards": 6}, 10 + n)
    out = []
    while len(out) < k:
        out.append(st.clone())
        moves = st.legal_moves()
        st.apply(moves[int(rng.integers(len(moves)))])
    return out


def _req(st, mid="m", want="policy+value"):
    o = observe(GM, st, st.current_player)
    assert o.num_players == st.num_players
    return InferRequest(mid, o.enc, o.legal, want=want, player_count=o.num_players)


def _mixed():
    """(requests, counts) with the player counts interleaved."""
    by_n = {n: _states(n) for n in (2, 3, 4)}
    sts = [by_n[n][i] for i in range(4) for n in (2, 3, 4)]
    return [_req(s) for s in sts], [s.num_players for s in sts]


def _check_seats(rep, n):
    win = np.asarray(rep["seat"]["win"])
    assert win[:n].sum() == pytest.approx(1.0, abs=1e-5) and (win[:n] > 0).all()
    assert (win[n:] == 0).all() and (np.asarray(rep["seat"]["margin"])[n:] == 0).all()
    assert rep["values"]["win"] == pytest.approx(float(win[0]), abs=1e-6)


def _same(a, b, atol=1e-5):
    for h in a["priors"]:
        np.testing.assert_allclose(a["priors"][h], b["priors"][h], atol=atol)
    for s in a["values"]:
        assert a["values"][s] == pytest.approx(b["values"][s], abs=atol)
        np.testing.assert_allclose(a["seat"][s], b["seat"][s], atol=atol)


# ---------------------------------------------------------------------------
def test_live_seats_sum_to_one_locally_and_mixed_batch_equals_singles():
    li = LocalInference(gm=GM)
    li.add_model("m", _pv())
    reqs, counts = _mixed()
    together = li.forward("m", reqs)
    for r, rep, n in zip(reqs, together, counts):
        _check_seats(rep, n)
        _same(li.forward("m", [r])[0], rep)


def test_live_seats_sum_to_one_through_the_server():
    pv = _pv()
    li = LocalInference(gm=GM)
    li.add_model("m", pv)
    reqs, counts = _mixed()
    kill = threading.Event()
    actor, srv = mp.Pipe(duplex=True)
    ctrl, srv_ctrl = mp.Pipe(duplex=True)
    cfg = ServerConfig(device="cpu", flush_ms=1.0, stats_every_s=0.0, max_batch=8)
    t = threading.Thread(target=serve, args=(cfg, {0: srv}, srv_ctrl, kill), daemon=True,
                         kwargs={"models": {"m": pv}, "pinned": ["m"], "schema": ENC.schema})
    t.start()
    try:
        assert ctrl.poll(20) and ctrl.recv()[0] == "ready"
        msg = w.req(0, 1, [(i, "m", w.pack_enc(r.enc, r.legal, r.player_count))
                           for i, r in enumerate(reqs)])
        assert w.validate(msg, deep=True) == "req"
        actor.send(msg)
        assert actor.poll(20)
        outs = w.check_reply(actor.recv(), 1, list(range(len(reqs))))
        for i, (r, n) in enumerate(zip(reqs, counts)):
            _check_seats(outs[i], n)
            _same(li.forward("m", [r])[0], outs[i])
    finally:
        kill.set()
        for _ in range(100):                      # keep reading: 'perf' may fill the pipe
            if not t.is_alive():
                break
            try:
                if ctrl.poll(0.05):
                    ctrl.recv()
            except (EOFError, OSError):
                break
        t.join(5)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_logged_value_equals_snapshot_value(n):
    """Self-play's logged value:<s> is what the learner recomputes."""
    torch.manual_seed(3)
    L = Learner(_net, ENC.schema, ENC.actions, GM.streams, LearnerOptions(lr=1e-3))
    f = Forwarder("cpu")
    f.add_model("m", L.snapshot, gm=GM)
    a = NNAgent(GM, "m")
    seats = SeatAssignment(agents=(a,) * n, learner_seats=frozenset(range(n)),
                           log_seats=frozenset(range(n)), entry="mirror")
    [rec] = run_sync([play_game(GM, {"num_players": n, "n_cards": 4}, "small",
                                GameSeeds.for_game("t", 0, n), seats, PlayConfig(),
                                bootstrap_model="m", generator="m")], f.run)
    ref = (0, 0)
    [(vals, probs, _)] = snapshot_forward_many(L, {ref: rec}, [(ref, 0)])
    for s in ("win", "margin"):
        logged = np.asarray(rec["steps"][f"value:{s}"], np.float64)
        assert logged.size >= n
        np.testing.assert_allclose(logged, vals[s], atol=1e-5)
    np.testing.assert_allclose(np.asarray(rec["steps"]["behavior_prob"]), probs, atol=1e-5)


def test_policy_and_full_table_values_do_not_depend_on_the_count():
    """The count changes seat_vector values below max_seats and nothing else."""
    pv = _pv()
    f = Forwarder("cpu")
    f.add_model("m", pv, gm=GM)
    reqs, counts = _mixed()
    pv.eval()
    batch, _ = collate(ENC.schema, [r.enc for r in reqs], legal=[r.legal for r in reqs],
                       actions=ENC.actions)
    with torch.inference_mode():
        old = pv({k: torch.as_tensor(v) for k, v in batch.items()})      # no player_count
    for i, (rep, n) in enumerate(zip(f.run("m", reqs), counts)):
        for h, p in rep["priors"].items():
            q = old["probs"][h][i].numpy().reshape(-1)
            assert p.sum() == pytest.approx(q.sum(), abs=1e-5)
            np.testing.assert_allclose(np.sort(p)[::-1], np.sort(q)[::-1][:p.size], atol=1e-5)
        was = old["value_seats"]["win"][i].numpy()
        if n == S:
            np.testing.assert_allclose(rep["seat"]["win"], was, atol=1e-5)
        else:
            assert was[:n].sum() < 0.97                  # without the count, empty seats get a share
            np.testing.assert_allclose(rep["seat"]["win"][:n], was[:n] / was[:n].sum(),
                                       atol=1e-5)


def test_missing_count_raises_only_for_softmax_seat_vector():
    reqs, _ = _mixed()
    bare = [InferRequest("m", r.enc, r.legal) for r in reqs]
    f = Forwarder("cpu")
    f.add_model("m", _pv(), gm=GM)
    with pytest.raises(SchemaError, match="player_count"):
        f.run("m", bare)
    with pytest.raises(SchemaError, match="player_count"):
        f.run("m", [*reqs[:2], bare[2]])                 # one missing is enough
    with pytest.raises(SchemaError, match="player_count"):
        f.run("m", [reqs[0].enc])                        # a bare enc dict has no count
    for fams in ({}, {"margin": "seat_vector"}):         # scalar heads; identity seats
        f.add_model("m", _pv(fams), gm=GM)
        assert len(f.run("m", bare)) == len(bare)
        a, b = f.run("m", reqs), f.run("m", [*bare[:1], *reqs[1:]])
        for x, y in zip(a, b):                           # slot 0 is the same either way
            assert x["values"] == pytest.approx(y["values"], abs=1e-5)


def test_ipc_round_trip_keeps_the_count():
    r = _req(_states(3)[0])
    enc, legal, n = w.unpack_enc(w.pack_enc(r.enc, r.legal, r.player_count))
    assert n == 3 and type(n) is int and set(enc) == set(r.enc) and set(legal) == set(r.legal)
    assert w.unpack_enc(w.pack_enc(r.enc, None))[1:] == ({}, None)
    # a game tensor that happens to be called player_count is left alone
    enc, _, n = w.unpack_enc(w.pack_enc({"player_count": np.zeros(2)}, None, 2))
    assert n == 2 and enc["player_count"].shape == (2,)


def test_bootstrap_and_analyzer_requests_carry_the_count():
    st = _states(3)[1]
    assert [r.player_count for r in _bootstrap_requests(GM, st, range(3), "m")] == [3] * 3
    f = Forwarder("cpu")
    f.add_model("m", _pv(), gm=GM)
    an = Analyzer(GM, f.run)
    p = st.current_player
    for win in (an.position(st, p, ["m"])["values"]["win"],
                an.value_series([st], p, "m")[0]["win"]):
        assert len(win) == 3 and sum(win.values()) == pytest.approx(1.0, abs=1e-3)
    sal = an.saliency(st, p, "m")
    assert sal["base"] == pytest.approx(an.value_series([st], p, "m")[0]["win"][p], abs=1e-3)

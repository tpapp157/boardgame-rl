"""Encode-time symmetry.

Game: the tic-tac-toe left-right mirror of tests/fixtures/conformance_fakes2
(SYM_OK, also the T12 control)."""

from __future__ import annotations

import numpy as np
import pytest

from bgrl.core import agents as A
from bgrl.core import policy as P
from bgrl.core.agents import SeatAssignment
from bgrl.core.config import PlayConfig
from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.play import play_game, run_sync
from bgrl.core.records import decode_moves, replay, step_view
from bgrl.core.rng import GameSeeds
from fixtures import conformance_fakes2 as F2

GM = F2.SYM_OK
ACTIONS = GM.encoder.actions
MIRROR = F2.MIRROR
# orbit of each cell under the mirror: (row, distance from the centre column)
ORBIT = np.array([3 * (c // 3) + min(c % 3, 2 - c % 3) for c in range(9)])
W_FEAT = np.array([0.0, 1.3, -0.7])
B_ORBIT = np.linspace(-1.0, 1.0, 9)


def equivariant_forward(mid, reqs):
    """Logits depend on the cell's own board row and its mirror orbit only,
    so the model is exactly equivariant under MIRROR."""
    out = []
    for r in reqs:
        board = np.asarray(r.enc["board"], dtype=np.float64)
        logits = {"cell": board @ W_FEAT + B_ORBIT[ORBIT]}
        pri = P.joint_softmax_np(logits, r.legal)
        out.append(A.InferReply(priors={k: v.reshape(-1) for k, v in pri.items()},
                                values={"win": 0.5}))
    return out


def skewed_forward(mid, reqs):
    """NOT equivariant: prefers low cell indices."""
    out = []
    for r in reqs:
        pri = P.joint_softmax_np({"cell": -0.8 * np.arange(9.0)}, r.legal)
        out.append(A.InferReply(priors={k: v.reshape(-1) for k, v in pri.items()},
                                values={"win": 0.5}))
    return out


def drive(gen, forward):
    reqs = next(gen)
    try:
        gen.send(forward("m", reqs))
    except StopIteration as stop:
        return stop.value, reqs
    raise AssertionError("agent yielded twice")


def mid_state():
    s = GM.new_state({}, 0)
    for m in (0, 4):          # X top-left, O centre: the mirror changes the board
        s.apply(m)
    return s


def untransformed_probs(state, forward=equivariant_forward):
    obs = P.observe(GM, state, state.current_player)
    rep = forward("m", [A.InferRequest("m", obs.enc, obs.legal)])[0]
    return obs, P.infoset_policy(rep.priors, obs.cell_head, obs.cell_flat, actions=ACTIONS)


# ---------------------------------------------------------------------------
def test_apply_symmetry_contract():
    s = mid_state()
    obs = P.observe(GM, s, s.current_player)
    sym = GM.encoder.symmetries({})[0]
    t = P.apply_symmetry(obs, sym, ACTIONS, sym_id=0, schema=GM.encoder.schema)
    assert t.num_players == obs.num_players and obs.num_players is not None
    assert t.sym_id == 0 and obs.sym_id == -1
    assert t.moves is obs.moves
    assert [t.cell(i) for i in range(len(t.moves))] == \
        [(0, MIRROR[obs.cell(i)[1]]) for i in range(len(obs.moves))]
    np.testing.assert_array_equal(t.enc["board"], F2._perm_rows(obs.enc["board"], MIRROR))
    np.testing.assert_array_equal(t.legal["cell"],
                                  F2._perm_rows(obs.legal["cell"], MIRROR))
    # the input observation is untouched
    np.testing.assert_array_equal(obs.enc["board"], GM.encoder.encode(s, s.current_player)["board"])
    # tuple form and the Symmetry dataclass are accepted alike
    tup = (sym.enc_fn, sym.cell_fn, sym.inv_cell_fn)
    t2 = P.apply_symmetry(obs, tup, ACTIONS, sym_id=0)
    t3 = P.apply_symmetry(obs, P.Symmetry(*tup), ACTIONS, sym_id=0)
    for x in (t2, t3):
        np.testing.assert_array_equal(x.cell_flat, t.cell_flat)


def test_apply_symmetry_errors():
    s = mid_state()
    obs = P.observe(GM, s, s.current_player)
    sym = GM.encoder.symmetries({})[0]
    bad_inv = (sym.enc_fn, sym.cell_fn, F2._cell_by(F2.TRANSPOSE))
    with pytest.raises(SchemaError, match="inv_cell_fn"):
        P.apply_symmetry(obs, bad_inv, ACTIONS, sym_id=0)
    with pytest.raises(SchemaError):
        P.apply_symmetry(obs, (sym.enc_fn,), ACTIONS, sym_id=0)
    with pytest.raises(SchemaError):
        P.apply_symmetry(obs, sym, ACTIONS, sym_id=200)
    with pytest.raises(SchemaError):     # enc_fn breaks the schema
        P.apply_symmetry(obs, (lambda e: {"board": e["board"][:, :2]}, sym.cell_fn,
                               sym.inv_cell_fn), ACTIONS, sym_id=0, schema=GM.encoder.schema)


def test_nnagent_symmetry_needs_symmetries():
    from fixtures.tictactoe import TICTACTOE
    with pytest.raises(ConfigError, match="symmetries"):
        A.NNAgent(TICTACTOE, "m", symmetry=True)
    ag = A.NNAgent(GM, "m", symmetry=True)
    with pytest.raises(ConfigError, match="spec"):
        drive(ag.act(mid_state(), 1, np.random.default_rng(0)), equivariant_forward)


def test_mu_exact():
    """Exactly equivariant model: the logged mu of the chosen move equals the
    UNTRANSFORMED infoset_policy probability of that move (pi/mu == 1)."""
    s = mid_state()
    obs0, p0 = untransformed_probs(s)
    ag = A.NNAgent(GM, "m", symmetry=True)
    ag.on_game_start({}, 0)
    seen = set()
    for seed in range(40):
        (move, info), reqs = drive(ag.act(s, s.current_player, np.random.default_rng(seed),
                                          sym_rng=np.random.default_rng(1000 + seed),
                                          spec={}), equivariant_forward)
        seen.add(info.obs.sym_id)
        i = obs0.moves.index(move)
        assert info.behavior_prob == pytest.approx(p0[i], rel=1e-12, abs=1e-15)
        assert info.cell == info.obs.cell(i)
        assert reqs[0].enc is info.obs.enc          # requested on the transformed enc
        if info.obs.sym_id == 0:
            assert info.cell == (0, MIRROR[obs0.cell(i)[1]])
        else:
            assert info.cell == obs0.cell(i)
    assert seen == {-1, 0}


def test_mu_is_sampled_distribution_when_not_equivariant():
    """A non-equivariant model: mu is still exact under the distribution
    actually sampled (the transformed one)."""
    s = mid_state()
    ag = A.NNAgent(GM, "m", symmetry=True)
    for seed in range(20):
        (move, info), reqs = drive(ag.act(s, s.current_player, np.random.default_rng(seed),
                                          sym_rng=np.random.default_rng(seed), spec={}),
                                   skewed_forward)
        o = info.obs
        rep = skewed_forward("m", reqs)[0]
        p = P.infoset_policy(rep.priors, o.cell_head, o.cell_flat, actions=ACTIONS)
        assert info.behavior_prob == pytest.approx(p[o.moves.index(move)])


def _play(seed, forward=equivariant_forward):
    ag = A.make_agent(GM, "m", play_cfg=PlayConfig(symmetry=True))
    assert ag.symmetry
    seats = SeatAssignment.mirror(ag, 2)
    gen = play_game(GM, {}, "default", GameSeeds.for_game("sym", 0, seed), seats,
                    PlayConfig(symmetry=True), bootstrap_model="m")
    return run_sync([gen], forward)[0]


def test_logged_pair():
    """Stored enc / cell / legal are the transformed ones; `moves` holds the
    untransformed engine moves, so replay works; mu matches the
    untransformed policy (equivariant model)."""
    sym = GM.encoder.symmetries({})[0]
    seen = set()
    for seed in range(6):
        rec = _play(seed)
        assert rec["meta"]["finished"]
        moves = decode_moves(rec["moves"])
        states = [(s.clone(), seat, m)          # replay yields the LIVE state
                  for s, seat, m in replay(GM, {}, rec["meta"]["seed"], rec["moves"])]
        assert len(states) == len(moves)
        T = len(rec["steps"]["ply"])
        assert T == len(moves)
        for t in range(T):
            v = step_view(rec, t, schema=GM.encoder.schema, actions=ACTIONS)
            state, seat, move = states[int(v["ply"])]
            obs, p = untransformed_probs(state)
            i = obs.moves.index(move)
            k = int(v["sym_id"])
            seen.add(k)
            want = obs if k < 0 else P.apply_symmetry(obs, sym, ACTIONS, sym_id=k)
            np.testing.assert_array_equal(v["enc"]["board"], want.enc["board"])
            np.testing.assert_array_equal(v["legal"]["cell"], want.legal["cell"])
            assert tuple(v["cell"]) == want.cell(i)
            assert v["behavior_prob"] == pytest.approx(p[i], rel=1e-6)
    assert seen == {-1, 0}


def test_sym_stream_is_separate_and_replayable():
    a, b = _play(3), _play(3)
    assert a["moves"] == b["moves"]
    np.testing.assert_array_equal(a["steps"]["sym_id"], b["steps"]["sym_id"])
    # without symmetry every step logs sym_id -1
    ag =A.make_agent(GM, "m")
    gen = play_game(GM, {}, "default", GameSeeds.for_game("sym", 0, 3),
                    SeatAssignment.mirror(ag, 2), PlayConfig(), bootstrap_model="m")
    rec = run_sync([gen], equivariant_forward)[0]
    assert (rec["steps"]["sym_id"] == -1).all()


def test_static_tensor_must_be_unchanged():
    from bgrl.core.schema import TensorSchema, TensorSpec
    schema = TensorSchema(tensors=(TensorSpec("board", (9, 3), "float32", role="global",
                                              static=True),))
    s = mid_state()
    obs = P.observe(GM, s, s.current_player)
    with pytest.raises(SchemaError, match="static"):
        P.apply_symmetry(obs, GM.encoder.symmetries({})[0], ACTIONS, sym_id=0, schema=schema)

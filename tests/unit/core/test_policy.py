"""Cells, legal masks, observe, joint softmax, decode, infoset_policy,
sample."""

import copy
from pathlib import Path

import numpy as np
import pytest

from bgrl.core import game as G
from bgrl.core import policy as P
from bgrl.core.batching import collate, slice_back
from bgrl.core.errors import EngineError, SchemaError
from bgrl.core.schema import ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec
from fixtures import schemas as FX

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "policy_parity.npz"
CLAIM, DISCARD, DRAW = 0, 1, 2


# ---------------------------------------------------------------------------
# a fake game on the example schema of fixtures.schemas
# ---------------------------------------------------------------------------
class FakeState:
    num_players = 2
    current_player = 0
    turn = 0
    phase = "main"

    def __init__(self, n_node=5, n_edge=6, n_hand=3, seed=0, moves=None):
        self.dims = dict(n_node=n_node, n_edge=n_edge, n_hand=n_hand)
        self.seed = seed
        self.moves = moves if moves is not None else (
            [("claim", e) for e in range(0, n_edge, 2)]
            + [("discard", h) for h in range(n_hand)]
            + [("draw", k) for k in (0, 3, 5)])
        self.legal_calls = 0

    def legal_moves(self):
        self.legal_calls += 1
        return list(self.moves)

    def apply(self, move):
        raise AssertionError("observe must not apply moves")

    def is_terminal(self):
        return False

    def returns(self):
        return None

    def clone(self):
        return copy.deepcopy(self)


class FakeEncoder:
    schema = FX.SCHEMA
    actions = FX.ACTIONS
    encoder_version = FX.ENCODER_VERSION

    def __init__(self, collide=False):
        self.encode_calls = 0
        self.cell_calls = 0
        self.collide = collide

    def encode(self, state, player, view="infoset"):
        self.encode_calls += 1
        return FX.make_item(**state.dims, n_opp=2 if view == "privileged" else None,
                            seed=state.seed)

    def move_to_cell(self, state, player, move):
        self.cell_calls += 1
        kind, arg = move
        if self.collide and kind == "draw":
            return (DRAW, 0)
        return ({"claim": CLAIM, "discard": DISCARD, "draw": DRAW}[kind], arg)


class FastEncoder(FakeEncoder):
    def legal_cells(self, state, player):
        pairs = [FakeEncoder.move_to_cell(self, state, player, m) for m in state.moves]
        self.cell_calls = 0               # count only the framework's own calls
        return (np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]))


def make_gm(encoder):
    return G.GameModule(name="fake", max_seats=2, outcome="ffa",
                        streams=(G.StreamSpec("win", "prob"),), phases=("main",),
                        hidden_info=False, encoder=encoder,
                        new_state=lambda spec, seed, cfg: FakeState())


# ---------------------------------------------------------------------------
def test_infoset_parity():
    fx = np.load(FIXTURE)
    n = int(fx["n_cases"])
    assert n >= 15
    seen_T, seen_uniform = set(), 0
    for c in range(n):
        pre = f"c{c:02d}_"
        T = float(fx[pre + "T"])
        priors = {"a": fx[pre + "h0"], "b": fx[pre + "h1"]}
        got = P.infoset_policy(priors, fx[pre + "cell_head"], fx[pre + "cell_flat"], T,
                               actions=("a", "b"))
        exp = fx[pre + "expected"]
        assert got.dtype == np.float64
        np.testing.assert_allclose(got, exp, rtol=0, atol=1e-12)
        assert abs(got.sum() - 1.0) < 1e-12
        seen_T.add(T)
        seen_uniform += bool(np.allclose(exp, 1.0 / exp.size))
    assert seen_T == {0.5, 1.0, 2.0}
    assert seen_uniform >= 3                      # all-zero priors per T


def test_infoset_policy_edges():
    # sequence priors indexed by head; T flattens / sharpens
    pri = [np.array([0.7, 0.2, 0.1])]
    h = np.zeros(3, np.int8)
    f = np.arange(3, dtype=np.int32)
    p1 = P.infoset_policy(pri, h, f)
    np.testing.assert_allclose(p1, [0.7, 0.2, 0.1])
    assert P.infoset_policy(pri, h, f, 2.0)[0] < 0.7 < P.infoset_policy(pri, h, f, 0.5)[0]
    assert P.infoset_policy(pri, h[:0], f[:0]).shape == (0,)
    # decode gathers in legal order, no renorm
    d = P.decode({"x": np.array([0.1, 0.2]), "y": np.array([[0.3, 0.4]])},
                 np.array([1, 0, 1]), np.array([1, 0, 0]), actions=("x", "y"))
    np.testing.assert_allclose(d, [0.4, 0.1, 0.3])
    with pytest.raises(SchemaError, match="actions"):
        P.decode({"x": np.ones(2)}, np.array([0]), np.array([0]))
    with pytest.raises(SchemaError, match="out of range"):
        P.decode([np.ones(2)], np.array([0]), np.array([2]))
    with pytest.raises(SchemaError, match="no priors"):
        P.decode({"x": np.ones(2)}, np.array([1]), np.array([0]), actions=FX.ACTIONS)


def test_joint_softmax():
    rng = np.random.default_rng(1)
    logits = {"a": rng.normal(size=(4, 3)) * 5, "b": rng.normal(size=7) * 5}
    legal = {"a": rng.random((4, 3)) < 0.5, "b": rng.random(7) < 0.5}
    legal["b"][0] = True
    p = P.joint_softmax_np(logits, legal)
    assert abs(sum(v.sum() for v in p.values()) - 1.0) < 1e-12
    for k in p:
        assert p[k].dtype == np.float64 and p[k].shape == logits[k].shape
        assert np.all(p[k][~legal[k]] == 0.0)
        assert np.all(p[k][legal[k]] > 0.0)
    # reference: one softmax over the concatenated legal logits
    cat = np.concatenate([logits["a"][legal["a"]], logits["b"][legal["b"]]])
    ref = np.exp(cat - cat.max())
    ref /= ref.sum()
    np.testing.assert_allclose(np.concatenate([p["a"][legal["a"]], p["b"][legal["b"]]]),
                               ref, atol=1e-14)
    # huge logits stay finite (shared max)
    big = P.joint_softmax_np({"a": np.array([1e5, 1e5 - 1]), "b": np.array([-1e5])},
                             {"a": np.array([True, True]), "b": np.array([True])})
    assert np.isfinite(big["a"]).all() and abs(big["a"].sum() + big["b"].sum() - 1) < 1e-12
    # all-illegal -> zeros, not NaN, not uniform; a missing legal head is illegal
    z = P.joint_softmax_np(logits, {"a": np.zeros((4, 3), bool)})
    for v in z.values():
        assert not np.isnan(v).any() and np.all(v == 0.0)
    with pytest.raises(SchemaError):
        P.joint_softmax_np({"a": np.zeros(3)}, {"a": np.ones(3, bool), "b": np.ones(2, bool)})
    # batched: each row normalised independently; an all-illegal row is zero
    bl = {"a": rng.normal(size=(3, 4, 3)), "b": rng.normal(size=(3, 7))}
    bm = {"a": rng.random((3, 4, 3)) < 0.5, "b": rng.random((3, 7)) < 0.5}
    bm["a"][2] = False
    bm["b"][2] = False
    bm["b"][:2, 0] = True
    bp = P.joint_softmax_np(bl, bm, batched=True)
    for i in range(2):
        row = P.joint_softmax_np({k: v[i] for k, v in bl.items()}, {k: v[i] for k, v in bm.items()})
        for k in row:
            np.testing.assert_allclose(bp[k][i], row[k], atol=1e-14)
    assert all(np.all(bp[k][2] == 0) for k in bp)


def test_injective():
    gm = make_gm(FakeEncoder(collide=True))
    with pytest.raises(EngineError, match="not injective"):
        P.observe(gm, FakeState(), 0)
    with pytest.raises(EngineError, match="not injective"):
        P.cells_for(FakeEncoder(), FakeState(), 0, [("draw", 1), ("claim", 0), ("draw", 1)])


def test_observe_once():
    enc = FakeEncoder()
    gm = make_gm(enc)
    st = FakeState()
    before = copy.deepcopy(st.__dict__)
    obs = P.observe(gm, st, 0)
    assert enc.encode_calls == 1 and st.legal_calls == 1
    assert enc.cell_calls == len(st.moves)
    before["legal_calls"] = 1
    assert st.__dict__ == before                  # state not mutated
    assert not any(isinstance(v, P.Observation) for v in vars(st).values())
    assert obs.moves == st.moves and obs.sym_id == -1
    assert obs.cell_head.dtype == np.int8 and obs.cell_flat.dtype == np.int32
    assert obs.sizes == {"node": 5, "edge": 6, "hand": 3}
    assert set(obs.legal) == {"claim", "discard", "draw"}
    assert obs.legal["claim"].shape == (6,) and obs.legal["draw"].shape == (6,)
    np.testing.assert_array_equal(obs.legal["claim"], [1, 0, 1, 0, 1, 0])
    np.testing.assert_array_equal(obs.legal["discard"], [1, 1, 1])
    np.testing.assert_array_equal(obs.legal["draw"], [1, 0, 0, 1, 0, 1])
    assert obs.cell(3) == (DISCARD, 0)
    assert "opp_x" not in obs.enc
    assert "opp_x" in P.observe(gm, st, 0, view="privileged").enc
    # observe again: computed afresh (never cached)
    P.observe(gm, st, 0)
    assert enc.encode_calls == 3


def test_observe_fast_path_and_errors():
    slow = P.observe(make_gm(FakeEncoder()), FakeState(), 0)
    fe = FastEncoder()
    fast = P.observe(make_gm(fe), FakeState(), 0)
    assert fe.cell_calls == 0
    np.testing.assert_array_equal(fast.cell_head, slow.cell_head)
    np.testing.assert_array_equal(fast.cell_flat, slow.cell_flat)
    for k in slow.legal:
        np.testing.assert_array_equal(fast.legal[k], slow.legal[k])
    gm = make_gm(FakeEncoder())
    with pytest.raises(EngineError, match="no legal moves"):
        P.observe(gm, FakeState(moves=[]), 0)
    with pytest.raises(SchemaError, match="out of range"):
        P.observe(gm, FakeState(moves=[("claim", 6)]), 0)
    # value-only observation for a seat not to move
    v = P.observe(gm, FakeState(moves=[]), 1, with_moves=False)
    assert v.moves == [] and v.cell_head.size == 0
    assert not any(m.any() for m in v.legal.values())


def test_empty_hand_and_masks():
    obs = P.observe(make_gm(FakeEncoder()), FakeState(n_hand=0, moves=[("draw", 2)]), 0)
    assert obs.legal["discard"].shape == (0,)
    oh = P.onehot(FX.ACTIONS, obs.sizes, obs.cell(0))
    np.testing.assert_array_equal(oh["draw"], [0, 0, 1, 0, 0, 0])
    assert not oh["claim"].any() and oh["discard"].shape == (0,)
    with pytest.raises(SchemaError):
        P.legal_masks(FX.ACTIONS, obs.sizes, np.array([5], np.int8), np.array([0], np.int32))


def test_pointer_over_uncarried_axis():
    """A pointer head may point over a declared axis no tensor carries;
    its size then comes from encoder.axis_sizes."""
    schema = TensorSchema(axes=(AxisSpec("colour"),),
                          tensors=(TensorSpec("global", (4,), role="global"),))
    actions = ActionSchema(heads=(HeadSpec("play", "pointer", ("colour",)),
                                  HeadSpec("seat", "seat")), max_seats=3)

    class Enc:
        encoder_version = "c1"

        def __init__(self, sizes):
            self.schema, self.actions, self._sizes = schema, actions, sizes
            if sizes is not None:
                self.axis_sizes = lambda state, player: {"colour": 5}

        def encode(self, state, player, view="infoset"):
            return {"global": np.zeros(4, np.float32)}

        def move_to_cell(self, state, player, move):
            return move

    gm = G.GameModule(name="c", max_seats=3, outcome="ffa", streams=(G.StreamSpec("win", "prob"),),
                      phases=("main",), hidden_info=False, encoder=Enc(True),
                      new_state=lambda *a: None)
    st = FakeState(moves=[(0, 4), (0, 1), (1, 1)])
    obs = P.observe(gm, st, 0)
    np.testing.assert_array_equal(obs.legal["play"], [0, 1, 0, 0, 1])
    np.testing.assert_array_equal(obs.legal["seat"], [0, 1])
    gm2 = G.GameModule(name="c", max_seats=3, outcome="ffa", streams=(G.StreamSpec("win", "prob"),),
                       phases=("main",), hidden_info=False, encoder=Enc(None),
                       new_state=lambda *a: None)
    with pytest.raises(SchemaError, match="axis_sizes"):
        P.observe(gm2, st, 0)


def test_round_trip_through_batching():
    """observe -> collate -> fake model logits -> slice_back -> joint softmax
    -> infoset_policy: Cell.flat is unpadded and gathers correctly."""
    gm = make_gm(FakeEncoder())
    states = [FakeState(5, 6, 3, seed=1), FakeState(9, 11, 0, seed=2,
                                                    moves=[("claim", 10), ("draw", 1)])]
    obs = [P.observe(gm, s, 0) for s in states]
    batch, sizes = collate(FX.SCHEMA, [o.enc for o in obs], legal=[o.legal for o in obs],
                           actions=FX.ACTIONS)
    rng = np.random.default_rng(3)
    logits = {h.name: rng.normal(size=batch[f"legal:{h.name}"].shape) for h in FX.ACTIONS.heads}
    for i, o in enumerate(obs):
        own = slice_back(FX.ACTIONS, logits, sizes, i)
        legal = {k: v.reshape(-1) for k, v in o.legal.items()}
        pri = P.joint_softmax_np(own, legal)
        probs = P.infoset_policy(pri, o.cell_head, o.cell_flat, actions=FX.ACTIONS)
        # reference: softmax over the legal moves' own logits
        z = np.array([own[FX.ACTIONS.heads[h].name][f] for h, f in zip(o.cell_head, o.cell_flat)])
        ref = np.exp(z - z.max())
        np.testing.assert_allclose(probs, ref / ref.sum(), atol=1e-12)


def test_sample():
    rng = np.random.default_rng(0)
    assert P.sample(np.array([0.2, 0.4, 0.4]), rng, greedy=True) == 1
    assert P.sample(np.array([0.5, 0.5]), rng, greedy=True) == 0
    p = np.array([0.1, 0.25, 0.05, 0.6])
    N = 20_000
    draws = np.array([P.sample(p, rng) for _ in range(N)])
    counts = np.bincount(draws, minlength=4)
    sigma = np.sqrt(N * p * (1 - p))
    assert np.all(np.abs(counts - N * p) < 4 * sigma)
    a = [P.sample(p, np.random.default_rng(7)) for _ in range(3)]
    assert len(set(a)) == 1                       # deterministic given the rng
    with pytest.raises(EngineError):
        P.sample(np.zeros(0), rng)


def test_core_reexports():
    import bgrl.core as C
    assert C.GameModule is G.GameModule and C.StreamSpec is G.StreamSpec
    assert C.GameHooks is G.GameHooks and C.EmptyGameConfig is G.EmptyGameConfig
    assert C.observe is P.observe and C.infoset_policy is P.infoset_policy
    assert C.Observation is P.Observation

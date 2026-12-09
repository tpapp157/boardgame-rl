"""Requests, ActInfo, bots, RandomBot, NNAgent, SeatAssignment, make_agent."""

import copy
import math

import numpy as np
import pytest

from bgrl.core import agents as A
from bgrl.core import game as G
from bgrl.core import policy as P
from bgrl.core.config import PlayConfig, RunClocks, Schedule
from bgrl.core.errors import AgentError, ConfigError, SchemaError
from fixtures import schemas as FX

MOVES = ([("claim", e) for e in (0, 2, 4)] + [("discard", h) for h in range(3)]
         + [("draw", k) for k in (0, 3, 5)])
HEAD = {"claim": 0, "discard": 1, "draw": 2}


class FakeState:
    num_players = 2
    current_player = 0
    turn = 0
    phase = "main"

    def __init__(self, moves=None):
        self.moves = list(MOVES if moves is None else moves)

    def legal_moves(self):
        return list(self.moves)

    def apply(self, move):
        raise AssertionError("agents must not apply moves")

    def is_terminal(self):
        return False

    def clone(self):
        return copy.deepcopy(self)


class FakeEncoder:
    schema = FX.SCHEMA
    actions = FX.ACTIONS
    encoder_version = FX.ENCODER_VERSION

    def encode(self, state, player, view="infoset"):
        return FX.make_item(n_node=5, n_edge=6, n_hand=3, seed=0)

    def move_to_cell(self, state, player, move):
        return (HEAD[move[0]], move[1])


def first_legal(state, rng):
    return state.legal_moves()[0]


def make_gm(bots=None):
    return G.GameModule(name="fake", max_seats=2, outcome="ffa",
                        streams=(G.StreamSpec("win", "prob"),), phases=("main",),
                        hidden_info=False, encoder=FakeEncoder(),
                        new_state=lambda spec, seed, cfg: FakeState(),
                        bots=bots or {})


def drive(gen, replies=None):
    """Run an act generator; feed `replies` (a function of the yielded list)."""
    try:
        reqs = next(gen)
    except StopIteration as stop:
        return stop.value, None
    try:
        gen.send(replies(reqs))
    except StopIteration as stop:
        return stop.value, reqs
    raise AssertionError("agent yielded twice")


def fixed_priors(seed=3):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(15))
    return {"claim": p[:6], "discard": p[6:9], "draw": p[9:]}


# ---------------------------------------------------------------------------
def test_bot_never_yields():
    calls = []

    @A.bot
    def mybot(state, rng):
        calls.append(1)
        return list(state.legal_moves()[-1])          # list spelling of a tuple move

    assert isinstance(mybot, A.BotAgent) and mybot.id == "bot:mybot"
    assert mybot.models == frozenset() and mybot.cost == "fast"
    gen = mybot.act(FakeState(), 0, np.random.default_rng(0))
    with pytest.raises(StopIteration) as stop:
        next(gen)
    move, info = stop.value.value
    assert move == ("draw", 5) and isinstance(move, tuple)   # engine's own move
    assert math.isnan(info.behavior_prob) and info.sampled is False
    assert mybot(FakeState(), np.random.default_rng(0)) == ["draw", 5]  # plain fn still
    assert mybot.policy(FakeState(), 0) is None

    slow = A.bot(name="planner", cost="slow")(first_legal)
    assert slow.id == "bot:planner" and slow.cost == "slow"
    with pytest.raises(ConfigError):
        A.bot(first_legal, cost="medium")


def test_bot_policy_logs_mu():
    def pol(state):
        return {("claim", 0): 0.25, ("draw", 3): 0.75}

    b = A.bot(name="pol", policy=pol)
    rng = np.random.default_rng(1)
    seen = {}
    for _ in range(2000):
        (move, info), _ = drive(b.act(FakeState(), 0, rng))
        assert info.sampled is True
        seen[move] = info.behavior_prob
    assert seen == {("claim", 0): 0.25, ("draw", 3): 0.75}
    assert b.policy(FakeState(), 0) == pol(None)
    bad = A.bot(name="bad", policy=lambda s: {("claim", 0): 0.5})
    with pytest.raises(AgentError):
        drive(bad.act(FakeState(), 0, rng))


def test_bot_illegal():
    st = FakeState()
    assert A.validate_move(st, ["claim", 2]) == ("claim", 2)
    assert A.move_key(("a", (1, np.int64(2)))) == A.move_key(["a", [1, 2]])
    with pytest.raises(AgentError) as e:
        A.validate_move(st, ("claim", 1), agent_id="bot:x")
    assert e.value.context["agent"] == "bot:x"
    cheat = A.bot(lambda s, r: ("claim", 99), name="cheat")
    with pytest.raises(AgentError):
        drive(cheat.act(st, 0, np.random.default_rng(0)))


def test_random_mu():
    rb = A.RandomBot()
    assert rb.id == "bot:random" and rb.models == frozenset()
    rng = np.random.default_rng(0)
    st = FakeState()
    L = len(MOVES)
    counts = {m: 0 for m in MOVES}
    N = 9000
    for _ in range(N):
        gen = rb.act(st, 0, rng)
        with pytest.raises(StopIteration) as stop:
            next(gen)
        move, info = stop.value.value
        assert info.behavior_prob == 1.0 / L and info.sampled is True
        counts[move] += 1
    sigma = math.sqrt(N / L * (1 - 1 / L))
    assert all(abs(c - N / L) < 4 * sigma for c in counts.values())
    pol = rb.policy(st, 0)
    assert set(pol) == set(MOVES) and all(v == 1.0 / L for v in pol.values())
    # deterministic given the rng
    a = [drive(rb.act(st, 0, np.random.default_rng(5)))[0][0] for _ in range(3)]
    assert len(set(a)) == 1


@pytest.mark.parametrize("T", [1.0, 2.0])
def test_nnagent_roundtrip(T):
    gm = make_gm()
    priors = fixed_priors()
    ag = A.NNAgent(gm, "m1", temperature=T)
    assert ag.models == frozenset({"m1"}) and ag.id == "m1"
    st = FakeState()
    obs = P.observe(gm, st, 0)
    want = P.infoset_policy(priors, obs.cell_head, obs.cell_flat, T,
                            actions=gm.encoder.actions)
    rng = np.random.default_rng(11)
    N = 20_000
    counts = np.zeros(len(MOVES), dtype=np.int64)
    reply = A.InferReply(priors=priors, values={"win": 0.6})
    for k in range(N):
        (move, info), reqs = drive(ag.act(st, 0, rng), lambda r: [reply])
        i = MOVES.index(move)
        counts[i] += 1
        if k < 50:
            assert len(reqs) == 1 and isinstance(reqs[0], A.InferRequest)
            assert reqs[0].model_id == "m1" and reqs[0].want == "policy+value"
            assert set(reqs[0].legal) == {"claim", "discard", "draw"}
            assert info.behavior_prob == pytest.approx(want[i], rel=1e-12)
            assert info.sampled is True and info.temperature == T
            assert info.values == {"win": 0.6}
            assert info.obs is not None and info.obs.moves[i] == move
            assert info.cell == (HEAD[move[0]], move[1])
    sigma = np.sqrt(N * want * (1 - want))
    assert np.all(np.abs(counts - N * want) < 4 * sigma + 1)

    # wire-dict replies are accepted too
    (move, info), _ = drive(ag.act(st, 0, rng),
                            lambda r: [{"priors": priors, "values": {"win": 0.1}}])
    assert info.values == {"win": 0.1}

    g = A.NNAgent(gm, "m1", temperature=T, greedy=True)
    (move, info), _ = drive(g.act(st, 0, rng), lambda r: [reply])
    assert MOVES.index(move) == int(np.argmax(want))
    assert info.sampled is False and info.behavior_prob == pytest.approx(want.max())


def test_nnagent_temperature_fn_and_errors():
    gm = make_gm()
    priors = fixed_priors()
    ag = A.NNAgent(gm, "m", temperature_fn=lambda s: 0.5)
    (_, info), _ = drive(ag.act(FakeState(), 0, np.random.default_rng(0)),
                         lambda r: [A.InferReply(priors)])
    assert info.temperature == 0.5
    with pytest.raises(SchemaError):
        drive(ag.act(FakeState(), 0, np.random.default_rng(0)), lambda r: [])
    with pytest.raises(SchemaError):
        drive(ag.act(FakeState(), 0, np.random.default_rng(0)),
              lambda r: [A.InferReply(None)])
    with pytest.raises(ConfigError):
        A.NNAgent(gm, "m", symmetry=True)
    with pytest.raises(ConfigError):
        A.NNAgent(gm, "m", temperature=0.0)


def test_seat_assignment():
    rb = A.RandomBot()
    nn = A.NNAgent(make_gm(), "m1")
    nn2 = A.NNAgent(make_gm(), "m2")
    m = A.SeatAssignment.mirror(nn, 3)
    assert m.slots == (0, 1, 2) and m.learner_seats == frozenset({0, 1, 2})
    assert m.log_seats == m.learner_seats and m.entry == "mirror"
    assert m.agent(1) is nn and m.model_ids() == frozenset({"m1"})
    assert m.num_players == 3 and m.unique_agents() == [nn]
    s = A.SeatAssignment(agents=[nn, rb, nn2], learner_seats={0},
                         log_seats={0, 2}, entry="vs_mix")
    assert s.agents == (nn, rb, nn2) and s.log_seats == frozenset({0, 2})
    assert s.model_ids() == frozenset({"m1", "m2"})
    with pytest.raises(ConfigError):
        A.SeatAssignment(agents=(nn, rb), learner_seats={2})
    with pytest.raises(ConfigError):
        A.SeatAssignment(agents=(nn, rb), slots=(0,))
    with pytest.raises(ConfigError):
        A.SeatAssignment(agents=(nn, "bot:random"))
    with pytest.raises(ConfigError):
        A.SeatAssignment(agents=())


def test_make_agent():
    planner = A.bot(first_legal, name="planner", cost="slow")
    gm = make_gm(bots={"first": first_legal, "planner": planner})
    assert isinstance(A.make_agent(gm, "bot:random"), A.RandomBot)
    b = A.make_agent(gm, "bot:first")
    assert isinstance(b, A.BotAgent) and b.id == "bot:first"
    assert A.make_agent(gm, "bot:planner") is planner
    nn = A.make_agent(gm, "run1/step100", model_id="m7",
                      play_cfg=PlayConfig(temperature=2.0, greedy=True))
    assert isinstance(nn, A.NNAgent) and nn.id == "run1/step100"
    assert nn.models == frozenset({"m7"}) and nn.temperature == 2.0 and nn.greedy
    sch = PlayConfig(temperature=Schedule(clock="step", at=(0, 10), value=(2.0, 1.0)))
    nn = A.make_agent(gm, "m", play_cfg=sch, clocks=RunClocks())
    assert nn.temperature == 2.0 and nn.models == frozenset({"m"})
    for bad in ("bot:nope", "bot:minimax_x", "bot:minimax_0", "external:x", "", None):
        with pytest.raises(ConfigError):
            A.make_agent(gm, bad)

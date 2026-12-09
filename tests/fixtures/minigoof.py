"""A Goofspiel-like game for the records / gamelog tests.

2 seats, K prize rounds; seats bid in turn from their hands, or 'pass'
(bid 0, keeps the card), so hand sizes stay ragged. Encoder: a ragged
'hand' set (store float16), a fixed global vector, a STATIC rules tensor
and a store='dedup' board tensor that changes only every 10 rounds.
Heads: 'bid' (pointer over hand) and 'pass' (fixed (1,)).
spec['crash_at'] = k makes apply() raise on decision k (crash-dump tests).
"""

from __future__ import annotations

import numpy as np

from bgrl.core.game import GameModule, StreamSpec, tie_split
from bgrl.core.policy import observe, sample
from bgrl.core.records import StepBuffer, make_record
from bgrl.core.rng import RngStreams
from bgrl.core.schema import ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec

SCHEMA = TensorSchema(
    axes=(AxisSpec("hand"),),
    tensors=(
        TensorSpec("hand_x", ("hand", 2), "float32", store_dtype="float16",
                   role="entities:hand"),
        TensorSpec("global", (6,), "float32", role="global"),
        TensorSpec("rules", (4,), "float32", static=True, role="global"),
        TensorSpec("board", (3,), "float32", store="dedup", role="global"),
    ))
ACTIONS = ActionSchema(heads=(HeadSpec("bid", "pointer", ("hand",), source="hand"),
                              HeadSpec("pass", "fixed", (1,), source="global")))


class Encoder:
    schema = SCHEMA
    actions = ACTIONS
    encoder_version = "minigoof-1"

    def encode(self, s, p, view="infoset"):
        K = s.K
        hand = sorted(s.hands[p])
        return {
            "hand_x": np.array([[v / K, 1.0] for v in hand], dtype=np.float32).reshape(-1, 2),
            "global": np.array([s.prize / K, s.round / K, s.points[p] / K,
                                s.points[1 - p] / K, len(hand) / K, p], dtype=np.float32),
            "rules": np.array([K, 2, 1.0, 0.5], dtype=np.float32),
            "board": np.array([s.round // 10, 0.0, 1.0], dtype=np.float32),
        }

    def move_to_cell(self, s, p, move):
        if move[0] == "pass":
            return (1, 0)
        return (0, sorted(s.hands[p]).index(move[1]))


class State(RngStreams):
    phase = "bid"

    def __init__(self, spec, seed):
        super().__init__(seed)
        self.K = int(spec.get("n_cards", 6))
        self.crash_at = spec.get("crash_at")
        self.num_players = 2
        self.hands = [set(range(1, self.K + 1)) for _ in range(2)]
        self.prizes = list(self.rng_for("deck").permutation(np.arange(1, self.K + 1)))
        self.points = [0, 0]
        self.round = 0
        self.bids: list[int] = []
        self.current_player = 0
        self.decisions = 0

    @property
    def prize(self):
        return int(self.prizes[self.round]) if self.round < self.K else 0

    @property
    def turn(self):
        return self.round

    def legal_moves(self):
        return [("bid", v) for v in sorted(self.hands[self.current_player])] + [("pass",)]

    def apply(self, move):
        if self.crash_at is not None and self.decisions == self.crash_at:
            raise RuntimeError(f"engine bug at decision {self.decisions}")
        move = tuple(move)
        p = self.current_player
        bid = 0 if move[0] == "pass" else int(move[1])
        if bid:
            self.hands[p].remove(bid)
        self.bids.append(bid)
        self.decisions += 1
        if len(self.bids) == 2:
            if self.bids[0] != self.bids[1]:
                self.points[int(np.argmax(self.bids))] += self.prize
            self.bids = []
            self.round += 1
        self.current_player = len(self.bids)

    def is_terminal(self):
        return self.round >= self.K

    def returns(self):
        if not self.is_terminal():
            return None
        pts = np.array(self.points, dtype=np.float64)
        return {"win": tie_split(pts), "margin": pts - pts[::-1]}

    def clone(self):
        c = State.__new__(State)
        c.__dict__.update({k: (v.copy() if hasattr(v, "copy") else v)
                           for k, v in self.__dict__.items() if k != "_streams"})
        c.hands = [set(h) for h in self.hands]
        self._copy_streams_into(c)
        return c

    def state_digest(self):
        return {"round": self.round, "points": list(self.points),
                "hands": [sorted(h) for h in self.hands], "cp": self.current_player}


def new_state(spec, seed, cfg):
    return State(spec, seed)


GM = GameModule(name="minigoof", max_seats=2, outcome="ffa",
                streams=(StreamSpec("win", "prob"), StreamSpec("margin", "real", scale=10.0)),
                phases=("bid",), hidden_info=True, encoder=Encoder(), new_state=new_state)
GAME_PATH = "fixtures.minigoof:GM"
STREAMS = ("win", "margin")


def play(spec, seed, *, rng_seed=0, log_seats=(0, 1), learner_seats=(0,),
         check_static=False, opening=0):
    """A mini play loop: random moves, every logged
    decision appended to a StepBuffer. Returns (record, observations)."""
    rng = np.random.default_rng(rng_seed)
    s = new_state(spec, seed, None)
    buf = StepBuffer(SCHEMA, ACTIONS, GM.streams, GM.phases, check_static=check_static)
    moves, obs_list = [], []
    while not s.is_terminal():
        p = s.current_player
        obs = observe(GM, s, p)
        L = len(obs.moves)
        probs = np.full(L, 1.0 / L)
        i = sample(probs, rng)
        if p in log_seats:
            ply = len(moves)
            buf.append(player=p, role=0 if p in learner_seats else 1, phase=s.phase,
                       turn_id=s.turn, ply=ply, cell=obs.cell(i),
                       behavior_prob=probs[i], temperature=1.0,
                       sampled=ply >= opening, values={"win": 0.5, "margin": 0.0},
                       enc=obs.enc, legal=obs.legal, sizes=obs.sizes,
                       target_policy=([obs.cell(j) for j in range(L)], probs)
                       if ply % 3 == 0 else None)
            obs_list.append(obs)
        moves.append([p, obs.moves[i]])
        s.apply(obs.moves[i])
    rets = s.returns()
    meta = dict(game=GAME_PATH, spec=dict(spec), spec_family="default", seed=seed, context=0,
                game_idx=0, num_players=2, slots=[0, 1], seat_agents=["nn:a", "bot:random"],
                learner_seats=list(learner_seats), log_seats=list(log_seats),
                seating_entry="mirror", generator="", finished=True, truncated=False,
                truncation_reason=None, n_decisions=len(moves), n_turns=s.turn,
                opening_plies=opening, encoder_version=Encoder.encoder_version)
    rec = make_record(meta=meta, moves=moves, returns=rets, buffer=buf,
                      raw_outcome={"points": s.points}, diag={"note": "x"})
    return rec, obs_list

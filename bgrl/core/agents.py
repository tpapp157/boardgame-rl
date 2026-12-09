"""Agents, inference requests, bots and seat assignments.

An agent's act() is a GENERATOR: it yields lists of requests (inference or
external), receives the matching replies, and returns (move, ActInfo). Bots
never yield. This lets one loop (core.play) multiplex many games over one
batched forward without the agent knowing.

greedy1 / minimax_k are planning bots that every suitable game gets for free.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from bgrl.core.config import PlayConfig, RunClocks, resolve
from bgrl.core.errors import AgentError, ConfigError, NoLegalMovesError, SchemaError
from bgrl.core.game import CHANCE_PLAYER, planning_state
from bgrl.core.policy import (SYM_ID_MAX, Observation, apply_symmetry, infoset_policy,
                              observe, sample)
from bgrl.core.records import move_key as _records_move_key
from bgrl.core.schema import Cell

Move = Any
BOT_PREFIX = "bot:"
BOT_COSTS = ("fast", "slow")
# ids resolved by the runtime and play layers, never NN models
FOREIGN_PREFIXES = ("external:", "py:", "human:")
PROB_ATOL = 1e-6


# ---------------------------------------------------------------------------
# requests and replies
# ---------------------------------------------------------------------------
@dataclass
class InferRequest:
    """One unbatched model input. legal: head name -> bool (head-shaped).
    player_count: seats in the game the input comes from. Below max_seats a
    seat_vector value needs it to leave the empty seats out."""

    model_id: str
    enc: dict
    legal: dict = field(default_factory=dict)
    want: str = "policy+value"          # 'value' for truncation bootstraps
    tag: Any = None                     # free for the caller (seat, ...)
    player_count: int | None = None     # Observation.num_players


@dataclass
class InferReply:
    """priors: head name -> flat item-sized probabilities (post joint
    softmax), None for want='value'. values: stream -> TRANSFORMED value."""

    priors: dict | None
    values: dict = field(default_factory=dict)
    extras: dict = field(default_factory=dict)


@dataclass
class ExternalRequest:
    """A decision answered by a human or an external program (bgrl.play)."""

    seat: int
    observation: dict


Request = InferRequest | ExternalRequest
Reply = Any        # InferReply, or the wire dict {'priors', 'values', ...}


@dataclass
class ActInfo:
    """What an agent reports about its decision. behavior_prob is mu of the
    chosen move under the distribution actually sampled (nan: no mu)."""

    behavior_prob: float = math.nan
    sampled: bool = False
    temperature: float = 1.0
    values: dict = field(default_factory=dict)
    obs: Observation | None = None      # reused by play_game: encode ONCE
    cell: Cell | None = None            # (after symmetry, if any)
    target_policy: tuple | None = None  # (cells, probs)
    target_value: dict | None = None


ActGen = Generator[list, list, tuple[Move, ActInfo]]


# ---------------------------------------------------------------------------
# protocol and base
# ---------------------------------------------------------------------------
@runtime_checkable
class Agent(Protocol):
    id: str
    models: frozenset

    def act(self, state: Any, player: int, rng: np.random.Generator) -> ActGen: ...
    def on_game_start(self, spec: dict, seat: int) -> None: ...
    def observe(self, move: Move) -> None: ...
    def on_game_end(self, record: Any) -> None: ...


class AgentBase:
    """No-op lifecycle hooks; no resident models; no policy()."""

    id: str = "agent"
    models: frozenset = frozenset()
    cost: str = "fast"

    def act(self, state: Any, player: int, rng: np.random.Generator) -> ActGen:
        raise NotImplementedError
        yield  # pragma: no cover  (makes act a generator)

    def on_game_start(self, spec: dict, seat: int) -> None:
        pass

    def observe(self, move: Move) -> None:
        pass

    def on_game_end(self, record: Any) -> None:
        pass

    def policy(self, state: Any, player: int) -> dict | None:
        return None

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.id!r})"


# ---------------------------------------------------------------------------
# move comparison (JSON form: tuples == lists)
# ---------------------------------------------------------------------------
def move_key(move: Move) -> str:
    """Canonical JSON text of a move; equal for tuple / list spellings.
    core.records.move_key, but a move with no JSON form (or a non-str dict
    key) -> AgentError."""
    try:
        return _records_move_key(move)
    except (TypeError, ValueError) as exc:
        raise AgentError(f"move {move!r} has no JSON form") from exc


def freeze_move(move: Move) -> Any:
    """A hashable spelling of a move (lists -> tuples, recursively)."""
    if isinstance(move, (list, tuple)):
        return tuple(freeze_move(v) for v in move)
    if isinstance(move, np.ndarray):
        return freeze_move(move.tolist())
    return move


def validate_move(state: Any, move: Move, legal: Sequence | None = None, *,
                  agent_id: str = "?") -> Move:
    """The engine's own legal move equal to `move` in JSON form; AgentError
    if `move` is not legal."""
    moves = list(state.legal_moves()) if legal is None else legal
    k = move_key(move)
    for m in moves:
        if m == move or move_key(m) == k:
            return m
    raise AgentError(f"agent {agent_id} chose illegal move {move!r}",
                     context={"agent": agent_id, "move": move,
                              "phase": getattr(state, "phase", None),
                              "player": getattr(state, "current_player", None),
                              "n_legal": len(moves)})


def _legal_or_raise(state: Any) -> list:
    moves = list(state.legal_moves())
    if not moves:
        raise NoLegalMovesError("no legal moves at a non-terminal decision",
                                context={"phase": getattr(state, "phase", None),
                                         "player": getattr(state, "current_player", None)})
    return moves


# ---------------------------------------------------------------------------
# bots
# ---------------------------------------------------------------------------
class BotAgent(AgentBase):
    """fn(state, rng) -> move, called for EVERY decision of its seat.
    With `policy` (state -> {move: p}) act samples from it and logs mu
    exactly; otherwise behavior_prob = nan, sampled = False. Still callable
    as the plain move function."""

    def __init__(self, fn: Callable | None, *, name: str, cost: str = "fast",
                 policy: Callable | None = None):
        if fn is None and policy is None:
            raise ConfigError(f"bot {name!r}: needs a move function or a policy")
        if not isinstance(name, str) or not name:
            raise ConfigError(f"bot name must be a non-empty str, got {name!r}")
        if cost not in BOT_COSTS:
            raise ConfigError(f"bot {name!r}: cost must be one of {BOT_COSTS}, got {cost!r}")
        self.fn = fn
        self.name = name
        self.id = BOT_PREFIX + name
        self.cost = cost
        self._policy = policy

    def __call__(self, state: Any, rng: np.random.Generator) -> Move:
        if self.fn is None:
            return self._sample_policy(state, rng)[0]
        return self.fn(state, rng)

    def policy(self, state: Any, player: int) -> dict | None:
        return None if self._policy is None else dict(self._policy(state))

    def _sample_policy(self, state: Any, rng: np.random.Generator) -> tuple[Move, float]:
        dist = self._policy(state)
        keys = list(dist.keys())
        p = np.asarray([dist[k] for k in keys], dtype=np.float64)
        if not keys or not np.all(np.isfinite(p)) or (p < 0).any() \
                or abs(p.sum() - 1.0) > PROB_ATOL:
            raise AgentError(f"bot {self.id}: policy is not a distribution "
                             f"(n={len(keys)}, sum={p.sum() if keys else 0.0})",
                             context={"agent": self.id})
        p = p / p.sum()
        i = int(rng.choice(p.size, p=p))
        return keys[i], float(p[i])

    def act(self, state: Any, player: int, rng: np.random.Generator) -> ActGen:
        if False:  # noqa: SIM108 -- a generator that never yields
            yield []
        if self._policy is not None:
            move, mu = self._sample_policy(state, rng)
            info = ActInfo(behavior_prob=mu, sampled=True)
        else:
            move = self.fn(state, rng)
            info = ActInfo()
        return validate_move(state, move, agent_id=self.id), info


def bot(fn: Callable | None = None, *, name: str | None = None, cost: str = "fast",
        policy: Callable | None = None) -> Any:
    """Decorator: fn(state, rng) -> move  ==>  BotAgent ('bot:<name>').
    Usable bare (@bot), with arguments (@bot(name=..., cost='slow')), or as
    bot(fn, name=...). The runtime reads cost='slow' to route games to
    actors."""
    def wrap(f: Callable | None) -> BotAgent:
        n = name or getattr(f, "__name__", None) or getattr(policy, "__name__", None)
        return BotAgent(f, name=n, cost=cost, policy=policy)
    if fn is None and policy is None:
        return wrap
    return wrap(fn)


class RandomBot(AgentBase):
    """'bot:random': uniform over legal moves; mu = 1/L exactly."""

    id = BOT_PREFIX + "random"
    name = "random"
    cost = "fast"

    def __call__(self, state: Any, rng: np.random.Generator) -> Move:
        moves = _legal_or_raise(state)
        return moves[int(rng.integers(len(moves)))]

    def policy(self, state: Any, player: int) -> dict:
        moves = _legal_or_raise(state)
        return {freeze_move(m): 1.0 / len(moves) for m in moves}

    def act(self, state: Any, player: int, rng: np.random.Generator) -> ActGen:
        if False:  # noqa: SIM108 -- a generator that never yields
            yield []
        moves = _legal_or_raise(state)
        i = int(rng.integers(len(moves)))
        return moves[i], ActInfo(behavior_prob=1.0 / len(moves), sampled=True)


# ---------------------------------------------------------------------------
# NN agent
# ---------------------------------------------------------------------------
def _reply_parts(reply: Any) -> tuple[Any, dict]:
    if isinstance(reply, Mapping):
        return reply.get("priors"), dict(reply.get("values") or {})
    return reply.priors, dict(reply.values or {})


def _spec_key(spec: Mapping) -> str:
    return json.dumps(spec, sort_keys=True, default=repr)


class NNAgent(AgentBase):
    """Yields one InferRequest per decision and samples from infoset_policy
    at temperature T (temperature_fn(state) if given), or argmax if greedy.
    The logged mu is the TEMPERED probability of the chosen move.

    symmetry=True: per decision draw k uniformly from
    {identity} + encoder.symmetries(spec) with the game's 'sym' stream
    (play_game passes sym_rng; a caller without one falls back to the
    action rng), request on the transformed enc'/legal', sample move i at
    cells'[i] and report obs = the transformed Observation (sym_id = k, -1
    for identity) and cell = cells'[i]. The engine move is untransformed, so
    mu is exact under the distribution actually sampled."""

    def __init__(self, gm: Any, model_id: str, *, temperature: float = 1.0,
                 temperature_fn: Callable[[Any], float] | None = None,
                 greedy: bool = False, symmetry: bool = False,
                 agent_id: str | None = None):
        if not isinstance(model_id, str) or not model_id:
            raise ConfigError(f"NNAgent: model_id must be a non-empty str, got {model_id!r}")
        if symmetry and getattr(gm.encoder, "symmetries", None) is None:
            raise ConfigError(f"NNAgent: symmetry=True but the encoder of "
                              f"{getattr(gm, 'name', '?')!r} declares no "
                              f"symmetries(spec)")
        if not (isinstance(temperature, (int, float)) and temperature > 0):
            raise ConfigError(f"NNAgent: temperature must be > 0, got {temperature!r}")
        self.gm = gm
        self.model_id = model_id
        self.id = agent_id or model_id
        self.models = frozenset({model_id})
        self.temperature = float(temperature)
        self.temperature_fn = temperature_fn
        self.greedy = bool(greedy)
        self.symmetry = bool(symmetry)
        self._syms: dict[str, list] = {}
        self._last_spec: dict | None = None

    def on_game_start(self, spec: dict, seat: int) -> None:
        self._last_spec = dict(spec)

    def symmetries_for(self, spec: Mapping) -> list:
        """encoder.symmetries(spec) (or the plain list attribute), cached
        per spec; ConfigError if it has more than SYM_ID_MAX entries."""
        key = _spec_key(spec)
        syms = self._syms.get(key)
        if syms is None:
            src = self.gm.encoder.symmetries
            syms = list(src(dict(spec)) if callable(src) else src)
            if len(syms) > SYM_ID_MAX + 1:
                raise ConfigError(f"NNAgent: {len(syms)} symmetries; sym_id is int8 "
                                  f"(at most {SYM_ID_MAX + 1})")
            self._syms[key] = syms
        return syms

    def _symmetric(self, obs: Observation, state: Any, rng: np.random.Generator,
                   sym_rng: np.random.Generator | None, spec: Mapping | None
                   ) -> Observation:
        if spec is None:
            spec = getattr(state, "spec", None)
        if spec is None:
            spec = self._last_spec
        if spec is None:
            raise ConfigError(f"NNAgent {self.id}: symmetry needs the game spec (pass "
                              f"spec=, give the state a .spec, or call on_game_start)")
        syms = self.symmetries_for(spec)
        g = sym_rng if sym_rng is not None else rng
        k = int(g.integers(len(syms) + 1)) - 1          # -1: identity
        if k < 0:
            return obs
        return apply_symmetry(obs, syms[k], self.gm.encoder.actions, sym_id=k,
                              schema=self.gm.encoder.schema)

    def act(self, state: Any, player: int, rng: np.random.Generator, *,
            sym_rng: np.random.Generator | None = None,
            spec: Mapping | None = None) -> ActGen:
        obs = observe(self.gm, state, player)
        if self.symmetry:
            obs = self._symmetric(obs, state, rng, sym_rng, spec)
        replies = yield [InferRequest(self.model_id, obs.enc, obs.legal,
                                      player_count=obs.num_players)]
        if replies is None or len(replies) != 1:
            raise SchemaError(f"NNAgent {self.id}: expected 1 reply, got "
                              f"{None if replies is None else len(replies)}")
        priors, values = _reply_parts(replies[0])
        if priors is None:
            raise SchemaError(f"NNAgent {self.id}: reply has no priors")
        T = float(self.temperature_fn(state)) if self.temperature_fn else self.temperature
        if not T > 0:
            raise ConfigError(f"NNAgent {self.id}: temperature_fn gave {T}")
        probs = infoset_policy(priors, obs.cell_head, obs.cell_flat, T,
                               actions=self.gm.encoder.actions)
        i = sample(probs, rng, self.greedy)
        return obs.moves[i], ActInfo(behavior_prob=float(probs[i]),
                                     sampled=not self.greedy, temperature=T,
                                     values=values, obs=obs, cell=obs.cell(i))


# ---------------------------------------------------------------------------
# seat assignment
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SeatAssignment:
    """Who plays each absolute seat. slots: seat -> slot (ffa: identity).
    log_seats defaults to learner_seats (pass it explicitly for log_others)."""

    agents: tuple
    slots: tuple[int, ...] = ()
    learner_seats: frozenset[int] = frozenset()
    log_seats: frozenset[int] | None = None
    entry: str = "mirror"

    def __post_init__(self) -> None:
        n = len(self.agents)
        object.__setattr__(self, "agents", tuple(self.agents))
        slots = tuple(int(s) for s in self.slots) if self.slots else tuple(range(n))
        object.__setattr__(self, "slots", slots)
        learner = frozenset(int(s) for s in self.learner_seats)
        object.__setattr__(self, "learner_seats", learner)
        log = learner if self.log_seats is None else frozenset(int(s) for s in self.log_seats)
        object.__setattr__(self, "log_seats", log)
        if n < 1:
            raise ConfigError("SeatAssignment: no agents")
        if len(slots) != n:
            raise ConfigError(f"SeatAssignment: {len(slots)} slots for {n} seats")
        for name, seats in (("learner_seats", learner), ("log_seats", log)):
            bad = [s for s in seats if not 0 <= s < n]
            if bad:
                raise ConfigError(f"SeatAssignment: {name} {sorted(bad)} out of [0, {n})")
        for s, a in enumerate(self.agents):
            if not hasattr(a, "act") or not isinstance(getattr(a, "id", None), str):
                raise ConfigError(f"SeatAssignment: seat {s} holds {a!r}, not an Agent")

    @classmethod
    def mirror(cls, agent: Any, n: int) -> SeatAssignment:
        """One agent in every seat, all seats learner (and logged)."""
        return cls(agents=(agent,) * n, learner_seats=frozenset(range(n)), entry="mirror")

    @property
    def num_players(self) -> int:
        return len(self.agents)

    def agent(self, seat: int) -> Any:
        return self.agents[seat]

    def model_ids(self) -> frozenset[str]:
        out: set[str] = set()
        for a in self.agents:
            out |= set(getattr(a, "models", ()) or ())
        return frozenset(out)

    def unique_agents(self) -> list:
        """Distinct agent objects in seat order (lifecycle hooks call each
        once per seat it holds; this is for resource bookkeeping)."""
        seen: dict[int, Any] = {}
        for a in self.agents:
            seen.setdefault(id(a), a)
        return list(seen.values())


# ---------------------------------------------------------------------------
# free planning bots
# ---------------------------------------------------------------------------
TIE_EPS = 1e-12


def _value_of(state: Any, p: int, stream: str, *, need_heuristic: str) -> float:
    """Root player's value of `state`: returns() at a terminal (chance
    nodes in explicit mode are averaged), else heuristic_value(p)."""
    if state.is_terminal():
        return float(np.asarray(state.returns()[stream], dtype=np.float64)[p])
    if state.current_player == CHANCE_PLAYER:
        return _chance_mean(state, lambda c: _value_of(c, p, stream,
                                                       need_heuristic=need_heuristic))
    hv = getattr(state, "heuristic_value", None)
    if hv is None:
        raise ConfigError(f"{need_heuristic} needs state.heuristic_value(player), "
                          f"an optional member of the game state")
    return float(np.asarray(hv(p)[stream], dtype=np.float64)[p])


def _chance_mean(state: Any, fn: Callable[[Any], float]) -> float:
    outs = getattr(state, "chance_outcomes", None)
    if outs is None or getattr(state, "apply_chance", None) is None:
        raise ConfigError("a chance node without chance_outcomes()/apply_chance()")
    tot = 0.0
    for outcome, prob in outs():
        c = state.clone()
        c.apply_chance(outcome)
        tot += float(prob) * fn(c)
    return tot


def _pick(scores: list[float], rng: np.random.Generator) -> int:
    best = max(scores)
    ties = [i for i, s in enumerate(scores) if s >= best - TIE_EPS]
    return ties[0] if len(ties) == 1 else ties[int(rng.integers(len(ties)))]


def _matching(planning: Any, move: Move) -> Move:
    """The planning state's own legal move equal to `move` in JSON form."""
    return validate_move(planning, move, agent_id="planner")


class Greedy1(AgentBase):
    """'bot:greedy1': 1-ply argmax of heuristic_value(player)[primary]
    (returns() at terminals), rng tie-break. The search runs on
    planning_state(gm, state, p, rng), computed ONCE per decision, so
    hidden-info games go through resample_hidden and never a raw clone,
    which would let the bot see hidden information. Plain bot: behavior_prob nan, sampled False."""

    planning = True
    cost = "fast"

    def __init__(self, gm: Any):
        self.gm = gm
        self.name = "greedy1"
        self.id = BOT_PREFIX + "greedy1"
        self.stream = gm.primary_stream

    def choose(self, state: Any, player: int, rng: np.random.Generator) -> Move:
        moves = _legal_or_raise(state)
        if getattr(state, "heuristic_value", None) is None:
            raise ConfigError(f"{self.id} needs state.heuristic_value(player), "
                              f"an optional member of the game state")
        root = planning_state(self.gm, state, player, rng)
        scores = []
        for m in moves:
            c = root.clone()
            c.apply(_matching(root, m))
            scores.append(_value_of(c, player, self.stream, need_heuristic=self.id))
        return moves[_pick(scores, rng)]

    def __call__(self, state: Any, rng: np.random.Generator) -> Move:
        return self.choose(state, state.current_player, rng)

    def act(self, state: Any, player: int, rng: np.random.Generator) -> ActGen:
        if False:  # noqa: SIM108 -- a generator that never yields
            yield []
        return self.choose(state, player, rng), ActInfo()


def minimax_refusal(gm: Any, state: Any = None) -> str | None:
    """Why minimax_k may not play gm (None if it may): 2 seats, perfect
    information, and chance either absent or walkable."""
    if gm.max_seats != 2:
        return f"minimax_k needs a 2-seat game; {gm.name!r} has max_seats={gm.max_seats}"
    if gm.hidden_info:
        return (f"minimax_k needs perfect information; {gm.name!r} has hidden_info=True "
                f"(use greedy1, which resamples)")
    if gm.has_chance and state is not None and not (
            hasattr(state, "chance_outcomes") and hasattr(state, "apply_chance")):
        return (f"minimax_k: {gm.name!r} declares has_chance but its state has no "
                f"chance_outcomes()/apply_chance() for expectimax (a clone would "
                f"replay the hidden rng)")
    return None


class Minimax(AgentBase):
    """'bot:minimax_<k>': alpha-beta to depth k (decisions; chance nodes
    are expectations and do not count) on the root player's primary-stream
    value (zero-sum 2p: the opponent minimises it). heuristic_value at the
    depth limit, returns() at terminals. rng breaks exact root ties."""

    planning = True
    cost = "slow"

    def __init__(self, gm: Any, k: int):
        why = minimax_refusal(gm)
        if why:
            raise ConfigError(why)
        self.gm = gm
        self.k = int(k)
        self.name = f"minimax_{self.k}"
        self.id = BOT_PREFIX + self.name
        self.stream = gm.primary_stream

    def _search(self, s: Any, p: int, depth: int, alpha: float, beta: float) -> float:
        if s.is_terminal() or depth == 0:
            return _value_of(s, p, self.stream, need_heuristic=self.id)
        if s.current_player == CHANCE_PLAYER:
            return _chance_mean(s, lambda c: self._search(c, p, depth, alpha, beta))
        maxing = s.current_player == p
        best = -math.inf if maxing else math.inf
        for m in s.legal_moves():
            c = s.clone()
            c.apply(m)
            v = self._search(c, p, depth - 1, alpha, beta)
            if maxing:
                best = max(best, v)
                alpha = max(alpha, v)
            else:
                best = min(best, v)
                beta = min(beta, v)
            if alpha >= beta:
                break
        return best

    def choose(self, state: Any, player: int, rng: np.random.Generator) -> Move:
        why = minimax_refusal(self.gm, state)
        if why:
            raise ConfigError(why)
        moves = _legal_or_raise(state)
        scores: list[float] = []
        best = -math.inf
        for m in moves:
            c = state.clone()          # perfect information: a clone is fair
            c.apply(m)
            # window just below the best so exact ties come back exact
            v = self._search(c, player, self.k - 1, best - 1e-9, math.inf)
            scores.append(v)
            best = max(best, v)
        return moves[_pick(scores, rng)]

    def __call__(self, state: Any, rng: np.random.Generator) -> Move:
        return self.choose(state, state.current_player, rng)

    def act(self, state: Any, player: int, rng: np.random.Generator) -> ActGen:
        if False:  # noqa: SIM108 -- a generator that never yields
            yield []
        return self.choose(state, player, rng), ActInfo()


# ---------------------------------------------------------------------------
# make_agent
# ---------------------------------------------------------------------------
def make_agent(gm: Any, agent_id: str, *, model_id: str | None = None,
               play_cfg: PlayConfig | None = None,
               clocks: RunClocks | Mapping[str, float] | None = None) -> Any:
    """'bot:random' | 'bot:<gm.bots key>' | an NN model id (the runtime
    resolves checkpoint ids to model ids first) | the free planning bots
    'bot:greedy1' and 'bot:minimax_<k>'. Unknown bot or foreign prefix ->
    ConfigError."""
    if not isinstance(agent_id, str) or not agent_id:
        raise ConfigError(f"agent id must be a non-empty str, got {agent_id!r}")
    if agent_id.startswith(BOT_PREFIX):
        name = agent_id[len(BOT_PREFIX):]
        if name == "random":
            return RandomBot()
        if name == "greedy1":
            return Greedy1(gm)
        if name.startswith("minimax_"):
            k = name[len("minimax_"):]
            if not k.isdigit() or int(k) < 1:
                raise ConfigError(f"agent {agent_id!r}: depth must be an int >= 1 "
                                  f"('bot:minimax_<k>')")
            return Minimax(gm, int(k))
        bots = getattr(gm, "bots", {}) or {}
        if name not in bots:
            raise ConfigError(f"unknown bot {agent_id!r}; game "
                              f"{getattr(gm, 'name', '?')!r} has "
                              f"{sorted(bots)} plus 'random'")
        fn = bots[name]
        if hasattr(fn, "act"):                 # already an agent (@bot-decorated)
            return fn
        return BotAgent(fn, name=name)
    for pre in FOREIGN_PREFIXES:
        if agent_id.startswith(pre):
            raise ConfigError(f"agent {agent_id!r}: {pre!r} ids are resolved by the "
                              f"runtime / play layers, not core.make_agent")
    cfg = play_cfg if play_cfg is not None else PlayConfig()
    T = resolve(cfg.temperature, clocks if clocks is not None else RunClocks())
    return NNAgent(gm, model_id or agent_id, temperature=T, greedy=cfg.greedy,
                   symmetry=cfg.symmetry, agent_id=agent_id)


__all__ = ["Move", "Request", "Reply", "InferRequest", "InferReply", "ExternalRequest",
           "ActInfo", "Agent", "AgentBase", "BotAgent", "bot", "RandomBot", "NNAgent",
           "SeatAssignment", "make_agent", "validate_move", "move_key", "freeze_move",
           "BOT_PREFIX", "BOT_COSTS", "Greedy1", "Minimax", "minimax_refusal"]

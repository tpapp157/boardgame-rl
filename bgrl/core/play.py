"""The play loop.

play_game is a GENERATOR: it yields lists of Requests (InferRequest for a
model, ExternalRequest for a human / program) and is sent the matching list
of replies. Drivers own transport: run_sync (in-process, tests / notebooks),
Multiplexer (the transport-free core of the actors' loop).

Truncated games are recorded as truncated and bootstrapped, never
adjudicated: that would give an unfinished game a made-up result. Killed
games raise Killed and leave no record. Engine / agent
failures abandon the game with a crash dump; the runtime never writes an
abandoned record to a shard (records.to_wire refuses it).
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from typing import Any

import numpy as np

from bgrl.core.agents import (ActInfo, ExternalRequest, InferReply, InferRequest,
                              _reply_parts, move_key, validate_move)
from bgrl.core.config import PlayConfig, RunClocks, resolve
from bgrl.core.errors import (AgentError, BgrlError, ConfigError, EngineError, InfraError,
                              Killed, SchemaError, NoLegalMovesError)
from bgrl.core.game import CHANCE_PLAYER, check_returns, read_game_time
from bgrl.core.gamelog import write_crash_dump
from bgrl.core.metrics import PERF
from bgrl.core.mixture import draw_seating, draw_spec
from bgrl.core.policy import Observation, observe
from bgrl.core.records import ROLE_LEARNER, ROLE_OTHER, StepBuffer, make_record
from bgrl.core.rng import GameSeeds, derive

GameRecord = dict
PlayGen = Generator[list, list, GameRecord]


# ---------------------------------------------------------------------------
# decide / commit
# ---------------------------------------------------------------------------
def _is_bot(agent: Any) -> bool:
    return not (getattr(agent, "models", None) or ())


def decide(agent: Any, state: Any, seat: int, rng: np.random.Generator, *,
           sym_rng: np.random.Generator | None = None, spec: Mapping | None = None
           ) -> Generator[list, list, tuple[Any, ActInfo]]:
    """`agent.act` plus validation of EVERY agent's move (returns the
    engine's own legal move) and PERF timing of bot calls under
    'bot:<id>'. A non-framework exception from the agent becomes
    AgentError. sym_rng / spec (the game's 'sym' stream and spec) go only
    to agents with symmetry=True."""
    aid = getattr(agent, "id", "?")
    try:
        if _is_bot(agent):
            name = aid if aid.startswith("bot:") else "bot:" + aid
            with PERF.timer(name):
                move, info = yield from agent.act(state, seat, rng)
        elif getattr(agent, "symmetry", False) is True:
            move, info = yield from agent.act(state, seat, rng, sym_rng=sym_rng, spec=spec)
        else:
            move, info = yield from agent.act(state, seat, rng)
    except BgrlError:
        raise
    except Exception as exc:  # noqa: BLE001 -- agent code is untrusted
        raise AgentError(f"agent {aid} raised {type(exc).__name__}: {exc}",
                         context={"agent": aid, "player": seat,
                                  "phase": getattr(state, "phase", None)}) from exc
    if info is None:
        info = ActInfo()
    return validate_move(state, move, agent_id=aid), info


def commit(state: Any, move: Any) -> None:
    """state.apply(move); foreign engine exceptions become EngineError with
    context {phase, player, move}."""
    try:
        state.apply(move)
    except BgrlError:
        raise
    except Exception as exc:  # noqa: BLE001 -- engine code is untrusted
        raise EngineError(f"apply({move!r}) raised {type(exc).__name__}: {exc}",
                          context={"phase": getattr(state, "phase", None),
                                   "player": getattr(state, "current_player", None),
                                   "move": move}) from exc


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def game_path(gm: Any) -> str:
    """'module:attr' of a GameModule: the path load_game recorded on it
    (gm.game_ref), else found by identity in the module that defines its
    new_state, else in any loaded module (a GAME defined in game.py with
    new_state in engine.py); falls back to gm.name."""
    ref = getattr(gm, "game_ref", None)
    if isinstance(ref, str) and ref:
        return ref
    mod = getattr(getattr(gm, "new_state", None), "__module__", None) or ""
    pkg = mod.split(".")[0]
    hits: list[str] = []
    for name, m in list(sys.modules.items()):
        if m is None or name == "__main__":        # __main__:X does not load elsewhere
            continue
        try:
            items = list(vars(m).items())
        except TypeError:
            continue
        hits += [f"{name}:{k}" for k, v in items if v is gm]
    if hits:
        # the new_state module, then the game's own package, then anything
        hits.sort(key=lambda h: (h.split(":")[0] != mod, h.split(".")[0].split(":")[0] != pkg,
                                 len(h)))
        return hits[0]
    return str(getattr(gm, "name", "?"))


def _scalar(v: Any, what: str) -> float:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.size != 1:
        raise SchemaError(f"{what}: expected a scalar value, got shape {np.shape(v)}")
    return float(a[0])


def _scalar_values(values: Mapping[str, Any] | None) -> dict[str, float]:
    return {k: _scalar(v, f"value {k!r}") for k, v in (values or {}).items()}


def _cell_of(obs: Observation, move: Any) -> tuple[int, int]:
    for i, m in enumerate(obs.moves):
        if m is move or m == move:
            return obs.cell(i)
    k = move_key(move)
    for i, m in enumerate(obs.moves):
        if move_key(m) == k:
            return obs.cell(i)
    raise SchemaError(f"move {move!r} not among the observation's legal moves")


def _bootstrap_requests(gm: Any, state: Any, seats: Sequence[int],
                        model_id: str) -> list[InferRequest]:
    out = []
    for q in seats:
        obs = observe(gm, state, q, with_moves=False)
        out.append(InferRequest(model_id, obs.enc, obs.legal, want="value", tag=q,
                                player_count=obs.num_players))
    return out


# ---------------------------------------------------------------------------
# play_game
# ---------------------------------------------------------------------------
def play_game(gm: Any, spec: dict, family: str, seeds: GameSeeds, seats: Any,
              play_cfg: PlayConfig, game_cfg: Any = None, *,
              clocks: Any = None, context: int = 0, game_idx: int = 0,
              generator: str = "", bootstrap_model: str | None = None,
              crash_dir: Any = None, should_stop: Callable[[], bool] | None = None,
              check_static: bool = False, game: str | None = None) -> PlayGen:
    """One game as a generator of request lists -> GameRecord.

    seats: a SeatAssignment. Logged seats are seats.log_seats, plus every
    non-learner seat when play_cfg.log_others != 'none' (role 1).
    bootstrap_model is ALWAYS the learner's model id; required when a
    seat is logged and play_cfg.bootstrap needs model values."""
    clocks = clocks if clocks is not None else RunClocks()
    game = game or game_path(gm)
    if game_cfg is None:
        game_cfg = gm.config_cls()                 # as records.replay does
    if spec.get("explicit_chance"):
        # explicit-chance mode is for tree walks (bench, tests); spec
        # generators never emit it and the loop refuses it
        raise ConfigError("play_game: spec has explicit_chance=True; explicit chance "
                          "nodes are for tree walks only")
    n = gm.num_players(spec)
    if seats.num_players != n:
        raise ConfigError(f"seat assignment has {seats.num_players} seats, spec has {n}")
    learner = frozenset(seats.learner_seats)
    log_seats = set(seats.log_seats)
    if play_cfg.log_others != "none":
        log_seats |= set(range(n)) - learner
    log_sorted = sorted(log_seats)
    mode = play_cfg.bootstrap
    blend_w = resolve(play_cfg.bootstrap_blend, clocks) if mode == "heuristic_blend" else 0.0
    needs_model = mode == "value" or (mode == "heuristic_blend" and blend_w < 1.0)
    if log_sorted and needs_model and not bootstrap_model:
        raise ConfigError(f"bootstrap={mode!r} needs bootstrap_model (the learner's "
                          f"model id)")
    rng = seeds.gen("action")
    open_rng = seeds.gen("opening")
    sym_rng = seeds.gen("sym")                     # encode-time symmetry
    agents =[seats.agent(s) for s in range(n)]
    seat_agents = [a.id for a in agents]
    buf = StepBuffer(gm.encoder.schema, gm.encoder.actions, gm.streams, gm.phases,
                     check_static=check_static)
    moves: list[list] = []
    state = None
    n_open = 0
    p = None
    pending: Any = None            # an illegal move an agent chose (AgentError)
    applying = False               # True while commit() runs: moves[-1] failed

    phi_fn = getattr(getattr(gm, "hooks", None), "shaping_potential", None)

    def potential(st: Any) -> dict[str, np.ndarray]:
        """{stream: (n,)} game units from hooks.shaping_potential."""
        raw = phi_fn(st)
        out = {}
        unknown = sorted(set(dict(raw)) - {s.name for s in gm.streams})
        if unknown:
            raise EngineError(f"shaping_potential names undeclared streams {unknown}")
        for k, v in dict(raw).items():
            a = np.asarray(v, dtype=np.float64).reshape(-1)
            if a.shape != (n,) or not np.isfinite(a).all():
                raise EngineError(f"shaping_potential[{k!r}] must be {n} finite values, got "
                                  f"{a.tolist()}")
            out[k] = a
        return out

    def log_step(p: int, obs: Observation, cell: tuple[int, int], info: ActInfo) -> None:
        phi = None
        if phi_fn is not None:
            phi = {k: float(v[p]) for k, v in potential(state).items()}
        buf.append(player=p, role=ROLE_LEARNER if p in learner else ROLE_OTHER,
                   phase=state.phase, turn_id=int(state.turn), ply=len(moves), cell=cell,
                   behavior_prob=float(info.behavior_prob), temperature=float(info.temperature),
                   sampled=bool(info.sampled), values=_scalar_values(info.values),
                   enc=obs.enc, legal=obs.legal, sizes=obs.sizes, sym_id=int(obs.sym_id),
                   target_policy=info.target_policy, target_value=info.target_value, phi=phi,
                   game_time=read_game_time(state))

    def meta(**kw: Any) -> dict:
        d = dict(game=game, spec=dict(spec), spec_family=family, seed=int(seeds.engine),
                 context=int(context), game_idx=int(game_idx), num_players=n,
                 slots=[int(s) for s in seats.slots], seat_agents=seat_agents,
                 learner_seats=sorted(int(s) for s in learner),
                 log_seats=[int(s) for s in log_sorted], seating_entry=seats.entry,
                 generator=generator, finished=False, truncated=False,
                 truncation_reason=None, n_decisions=len(moves),
                 n_turns=int(getattr(state, "turn", 0) or 0), opening_plies=n_open,
                 encoder_version=getattr(gm.encoder, "encoder_version", None))
        d.update(kw)
        return d

    zeros = {s.name: np.zeros(n, dtype=np.float32) for s in gm.streams}
    try:
        state = gm.new_state(spec, seeds.engine, game_cfg)
        for s in range(n):
            agents[s].on_game_start(spec, s)
        cap = play_cfg.turn_cap or gm.turn_cap(spec)
        dcap = gm.decision_cap(spec) if callable(getattr(gm, "decision_cap", None)) else None
        reason = None
        while True:
            if state.is_terminal():
                break
            if getattr(state, "is_truncated", None) is not None and state.is_truncated():
                reason = "game"
                break
            if cap is not None and state.turn >= cap:
                reason = "turn_cap"
                break
            if dcap is not None and len(moves) >= dcap:
                # the GAME's hard bound: an engine bug (a loop), never a truncation
                raise EngineError(f"game exceeded GameModule.decision_cap={dcap} decisions "
                                  f"(engine loop?)",
                                  context={"phase": getattr(state, "phase", None),
                                           "turn": int(getattr(state, "turn", -1))})
            if len(moves) >= play_cfg.max_decisions:
                reason = "decision_cap"
                break
            if should_stop is not None and should_stop():
                raise Killed(f"game {context}/{game_idx} stopped at decision {len(moves)}")
            p = state.current_player
            pending = None
            if p == CHANCE_PLAYER:
                raise EngineError("play_game: explicit chance nodes are not supported; "
                                  "apply() must resolve chance")
            if n_open < play_cfg.random_opening_plies:
                # random opening: uniform, unsampled, logged with mu = 1/L
                obs = observe(gm, state, p) if p in log_seats else None
                legal = obs.moves if obs is not None else list(state.legal_moves())
                if not legal:
                    raise NoLegalMovesError("no legal moves at a non-terminal decision",
                                            context={"phase": getattr(state, "phase", None)})
                i = int(open_rng.integers(len(legal)))
                move = legal[i]
                if obs is not None:
                    log_step(p, obs, obs.cell(i), ActInfo(behavior_prob=1.0 / len(legal),
                                                          sampled=False))
                n_open += 1
            else:
                agent = agents[p]
                try:
                    move, info = yield from decide(agent, state, p, rng,
                                                   sym_rng=sym_rng, spec=spec)
                except AgentError as exc:
                    pending = (exc.context or {}).get("move")
                    raise
                if p in log_seats:
                    obs = info.obs if info.obs is not None else observe(gm, state, p)
                    cell = info.cell if info.cell is not None else _cell_of(obs, move)
                    log_step(p, obs, cell, info)
            moves.append([p, move])
            applying = True
            with PERF.timer(f"apply@{state.phase}"):      # per-phase engine time
                commit(state, move)
            applying = False
            for s in range(n):
                agents[s].observe(move)

        finished = bool(state.is_terminal())
        if finished:
            reason = None
            rets = state.returns()
            check_returns(gm, rets, n)
            returns = {k: np.asarray(v, dtype=np.float32) for k, v in rets.items()}
        else:
            returns = zeros
        bootstrap = None
        if not finished and mode != "none":
            bootstrap = {s.name: np.full(n, np.nan, dtype=np.float32) for s in gm.streams}
            vals: dict[int, dict[str, float]] = {}
            if log_sorted and needs_model:
                reqs = _bootstrap_requests(gm, state, log_sorted, bootstrap_model)
                replies = yield reqs                         # ONE list, so the seats share a batch
                if replies is None or len(replies) != len(reqs):
                    raise SchemaError(f"bootstrap: expected {len(reqs)} replies, got "
                                      f"{None if replies is None else len(replies)}")
                for q, r in zip(log_sorted, replies):
                    vals[q] = _scalar_values(_reply_parts(r)[1])
            heur: dict[int, Mapping[str, Any]] = {}
            if mode == "heuristic_blend" and blend_w > 0.0 and log_sorted:
                hv = getattr(state, "heuristic_value", None)
                if hv is None:
                    raise ConfigError("bootstrap='heuristic_blend' needs "
                                      "state.heuristic_value(player)")
                heur = {q: hv(q) for q in log_sorted}
            for s in gm.streams:
                for q in log_sorted:
                    v = 0.0
                    if needs_model:
                        if s.name not in vals[q]:
                            raise SchemaError(f"bootstrap reply for seat {q} lacks "
                                              f"stream {s.name!r}")
                        # model values are normalised (units / scale); records
                        # store game units like returns (the learner divides)
                        v = vals[q][s.name] * s.scale
                    if heur:
                        h = float(np.asarray(heur[q][s.name], dtype=np.float64)[q])
                        v = (1.0 - blend_w) * v + blend_w * h
                    bootstrap[s.name][q] = v
        ro = getattr(state, "raw_outcome", None)
        raw = ro() if callable(ro) else ro
        m = meta(finished=finished, truncated=not finished, truncation_reason=reason)
        end_time = read_game_time(state)
        if end_time is not None:
            m["game_time_end"] = end_time
        phi_end = None
        if phi_fn is not None and not finished and log_sorted:
            phi_end = {k: v.astype(np.float32) for k, v in potential(state).items()}
        record = make_record(meta=m, moves=moves, returns=returns, buffer=buf,
                             bootstrap=bootstrap, raw_outcome=raw, phi_end=phi_end)
        diag_fn = getattr(getattr(gm, "hooks", None), "diag_game", None)
        if diag_fn is not None:
            record["diag"] = dict(diag_fn(state, record))
    except (EngineError, AgentError) as exc:
        record = _abandon(gm, game, spec, seeds, moves, pending, applying, exc, state,
                          seat_agents, seats, context, game_idx, crash_dir, buf, zeros, meta)
    for s in range(n):
        agents[s].on_game_end(record)
    return record


def _abandon(gm, game, spec, seeds, moves, pending, applying, exc, state, seat_agents,
             seats, context, game_idx, crash_dir, buf, zeros, meta) -> GameRecord:
    """Crash dump (if crash_dir) + an abandoned record (never sharded). The
    dump's moves include the failing move (applied or illegal) when known."""
    dump_moves = list(moves)
    if not applying and pending is not None:
        try:
            move_key(pending)
            dump_moves.append([state.current_player if state is not None else -1, pending])
        except BgrlError:            # no JSON form: the dump cannot carry it
            pass
    path = None
    if crash_dir is not None:
        path = write_crash_dump(crash_dir, game=game, spec=spec, seed=int(seeds.engine),
                                moves=dump_moves, error=exc, gm=gm, state=state,
                                decision_idx=len(moves) - 1 if applying else len(moves),
                                seat_agents=seat_agents, slots=list(seats.slots),
                                context=context, game_idx=game_idx)
    kind = "agent" if isinstance(exc, AgentError) else "engine"
    m = meta(abandoned=True, error={"kind": kind, "type": type(exc).__name__,
                                    "message": str(exc)},
             crash_dump=None if path is None else str(path))
    try:
        steps_rec = make_record(meta=m, moves=moves, returns=zeros, buffer=buf)
    except BgrlError:
        steps_rec = make_record(meta=m, moves=moves, returns=zeros, steps={}, static={})
    return steps_rec


# ---------------------------------------------------------------------------
# setup helper
# ---------------------------------------------------------------------------
def draw_setup(gm: Any, specs: Any, seating: Any, *, run_id: str, context: int,
               game_idx: int, game_cfg: Any = None, clocks: Any = None,
               pool_resolver: Any = None) -> tuple[str, dict, Any]:
    """(family, spec, SeatingDraw) for one game, from the 'spec' and
    'seating' streams of rng.derive (GameSeeds has no such streams)."""
    clocks = clocks if clocks is not None else RunClocks()
    g = lambda p: np.random.Generator(np.random.PCG64(derive(run_id, context, game_idx, p)))  # noqa: E731
    family, spec = draw_spec(gm, specs, g("spec"), game_cfg, clocks)
    draw = draw_seating(seating, family=family, num_players=gm.num_players(spec),
                        rng_seating=g("seating"), clocks=clocks, pool_resolver=pool_resolver)
    return family, spec, draw


# ---------------------------------------------------------------------------
# drivers
# ---------------------------------------------------------------------------
Forward = Callable[[str, list], list]


def _start(gen: PlayGen) -> tuple[bool, Any]:
    """Advance a fresh generator: (True, record) or (False, requests)."""
    try:
        return False, next(gen)
    except StopIteration as stop:
        return True, stop.value


def _send(gen: PlayGen, replies: list) -> tuple[bool, Any]:
    try:
        return False, gen.send(replies)
    except StopIteration as stop:
        return True, stop.value


def _serve(pending: Sequence[tuple[Any, list]], forward: Forward) -> dict[Any, list]:
    """Group ALL pending InferRequests by model id (first-seen order), one
    forward call per model, and scatter replies back in order."""
    by_model: dict[str, list[tuple[Any, int]]] = {}
    out: dict[Any, list] = {}
    for key, reqs in pending:
        out[key] = [None] * len(reqs)
        for j, r in enumerate(reqs):
            if isinstance(r, ExternalRequest) or not isinstance(r, InferRequest):
                raise InfraError(f"in-process drivers answer InferRequests only, got "
                                 f"{type(r).__name__}")
            by_model.setdefault(r.model_id, []).append((key, j))
    reqs_of = dict(pending)
    for mid, where in by_model.items():
        replies = forward(mid, [reqs_of[k][j] for k, j in where])
        if replies is None or len(replies) != len(where):
            raise InfraError(f"forward({mid!r}) returned "
                             f"{None if replies is None else len(replies)} replies for "
                             f"{len(where)} requests")
        for (k, j), rep in zip(where, replies):
            out[k][j] = rep
    return out


def run_sync(gens: Sequence[PlayGen], forward: Forward) -> list[GameRecord]:
    """Drive generators in lock-step in-process; records in input order."""
    gens = list(gens)
    results: list[Any] = [None] * len(gens)
    pending: dict[int, list] = {}
    for i, g in enumerate(gens):
        done, v = _start(g)
        if done:
            results[i] = v
        else:
            pending[i] = list(v)
    while pending:
        replies = _serve(sorted(pending.items()), forward)
        nxt: dict[int, list] = {}
        for i in sorted(pending):
            done, v = _send(gens[i], replies[i])
            if done:
                results[i] = v
            else:
                nxt[i] = list(v)
        pending = nxt
    return results


class Multiplexer:
    """k concurrent games refilled from make_game() until it returns None.
    pending() -> [(slot, request)], deliver({slot: replies}), finished()
    drains completed records (slot order within one deliver)."""

    def __init__(self, make_game: Callable[[], PlayGen | None], k: int):
        if k < 1:
            raise ConfigError(f"Multiplexer: k must be >= 1, got {k}")
        self.make_game = make_game
        self.k = int(k)
        self._gens: list[PlayGen | None] = [None] * self.k
        self._reqs: list[list | None] = [None] * self.k
        self._done: list[GameRecord] = []
        self._exhausted = False
        for slot in range(self.k):
            self._refill(slot)

    def _refill(self, slot: int) -> None:
        while not self._exhausted:
            g = self.make_game()
            if g is None:
                self._exhausted = True
                break
            done, v = _start(g)
            if done:
                self._done.append(v)
                continue
            self._gens[slot], self._reqs[slot] = g, list(v)
            return
        self._gens[slot], self._reqs[slot] = None, None

    def refill(self) -> None:
        """make_game may have new games again (an actor took more tokens):
        clear the exhausted flag and fill idle slots."""
        self._exhausted = False
        for slot in range(self.k):
            if self._gens[slot] is None:
                self._refill(slot)

    @property
    def in_flight(self) -> int:
        return sum(g is not None for g in self._gens)

    @property
    def done(self) -> bool:
        """No active game and make_game exhausted (finished() may still hold records)."""
        return self._exhausted and all(g is None for g in self._gens)

    def pending(self) -> list[tuple[int, Any]]:
        return [(slot, r) for slot in range(self.k) if self._reqs[slot] is not None
                for r in self._reqs[slot]]

    def pending_by_slot(self) -> list[tuple[int, list]]:
        return [(slot, self._reqs[slot]) for slot in range(self.k)
                if self._reqs[slot] is not None]

    def deliver(self, replies_by_slot: Mapping[int, list]) -> None:
        for slot in sorted(replies_by_slot):
            g = self._gens[slot]
            if g is None:
                raise InfraError(f"Multiplexer: replies for idle slot {slot}")
            done, v = _send(g, list(replies_by_slot[slot]))
            if done:
                self._done.append(v)
                self._refill(slot)
            else:
                self._reqs[slot] = list(v)

    def finished(self) -> list[GameRecord]:
        out, self._done = self._done, []
        return out

    def run(self, forward: Forward) -> list[GameRecord]:
        """Drive to completion in-process (tests / CPU analysis)."""
        out: list[GameRecord] = []
        while not self.done:
            self.deliver(_serve(self.pending_by_slot(), forward))
            out += self.finished()
        return out + self.finished()


def uniform_forward(model_id: str, requests: Sequence[InferRequest], *,
                    streams: Sequence[Any] = ()) -> list[InferReply]:
    """Priors uniform over each request's legal cells (all heads jointly);
    values 0.5 for prob streams, 0.0 for real ones (streams: StreamSpecs).
    want='value' -> priors None. Stands in for a model."""
    values = {s.name: (0.5 if s.kind == "prob" else 0.0) for s in streams}
    out = []
    for r in requests:
        if r.want == "value":
            out.append(InferReply(priors=None, values=dict(values)))
            continue
        masks = {h: np.asarray(m, dtype=bool).reshape(-1) for h, m in r.legal.items()}
        total = sum(int(m.sum()) for m in masks.values())
        if total == 0:
            raise SchemaError(f"uniform_forward: request for {model_id!r} has no legal cell")
        out.append(InferReply(priors={h: m.astype(np.float32) / total
                                      for h, m in masks.items()},
                              values=dict(values)))
    return out


def uniform_forward_for(gm: Any) -> Forward:
    """uniform_forward with gm's streams bound."""
    return lambda model_id, requests: uniform_forward(model_id, requests,
                                                      streams=gm.streams)


__all__ = ["decide", "commit", "play_game", "run_sync", "Multiplexer", "uniform_forward",
           "uniform_forward_for", "draw_setup", "game_path"]

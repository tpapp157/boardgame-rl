"""Actor process: K multiplexed games per process, refilled from work tokens.

    actor_main(actor_id, game_ref, srv_conn, sup_conn, kill, cfg) -> exit code

Loop: take tokens from sup_conn (non-blocking while games run), keep at
most K games in a core.play.Multiplexer, send ONE ('req', ...) per
round-trip to the server with every pending request, scatter the reply,
ship finished games as ('rec', [...]). Engine / agent failures abandon one
game: play_game writes the crash dump through core.gamelog and the
actor sends ('crash', ...) -- an abandoned game is never sent as a record.

Exit codes: 0 killed / stopped, 2 config error, 3 InfraError. numpy only;
torch is never imported here (the final 'perf' reports sys.modules).

THREADS: OMP/MKL = 1 must be in the child's environment BEFORE numpy is
imported; a spawn child imports numpy while unpickling this target, so the
SUPERVISOR sets them around Process.start() (actor_env()). actor_main sets
them again for anything the actor itself starts.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from bgrl.core import wire_ipc as w
from bgrl.core.agents import ExternalRequest, InferRequest, SeatAssignment, make_agent
from bgrl.core.config import PlayConfig, RunClocks
from bgrl.core.errors import (AgentError, ConfigError, EngineError, InfraError, Killed,
                              SchemaError)
from bgrl.core.game import load_game
from bgrl.core.metrics import PERF
from bgrl.core.play import Multiplexer, game_path, play_game
from bgrl.core.records import decode_moves, move_to_json, to_wire
from bgrl.core.rng import GameSeeds, derive_key

log = logging.getLogger(__name__)

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
EXIT_OK, EXIT_CONFIG, EXIT_INFRA = 0, 2, 3


def actor_env() -> dict[str, str]:
    """Env vars the supervisor puts in os.environ around an actor's start()."""
    return {v: "1" for v in THREAD_VARS}


@dataclass(frozen=True)
class ActorConfig:
    """Per-stage actor settings (picklable; built by the supervisor).
    play: base PlayConfig; a token's limits / opening_plies / temperature
    override it per game. bootstrap_model: the learner's model id."""
    k: int = 8
    play: PlayConfig = field(default_factory=PlayConfig)
    game_cfg: Any = None
    clocks: Mapping[str, float] = field(default_factory=dict)
    generator: str = ""
    bootstrap_model: str | None = None
    crash_dir: str | None = None
    perf_interval_s: float = 5.0
    poll_s: float = w.POLL_S
    group: str = "default"            # actor group: 'default' or 'slow:<bot>'


def _token_play_cfg(base: PlayConfig, tok: Mapping[str, Any]) -> PlayConfig:
    kw: dict[str, Any] = {}
    lim = tok.get("limits") or {}
    if "turn_cap" in lim:
        kw["turn_cap"] = lim["turn_cap"]
    if lim.get("max_decisions"):
        kw["max_decisions"] = int(lim["max_decisions"])
    if tok.get("opening_plies"):
        kw["random_opening_plies"] = int(tok["opening_plies"])
    temp = tok.get("temperature") or {}
    if "temperature" in temp:
        kw["temperature"] = temp["temperature"]
    if "greedy" in temp:
        kw["greedy"] = bool(temp["greedy"])
    return dataclasses.replace(base, **kw) if kw else base


def _game_seeds(tok: Mapping[str, Any]) -> GameSeeds:
    """GameSeeds from the token's seeds_key. An optional token key
    'action_salt' (eval rotations) re-derives ONLY the action stream from
    seeds_key + [salt]: every rotation of one eval game shares the engine /
    chance / opening streams (common random numbers) while each rotation
    draws its own actions."""
    seeds = GameSeeds.from_key(tok["seeds_key"])
    salt = tok.get("action_salt")
    if salt is None:
        return seeds
    return dataclasses.replace(
        seeds, action=derive_key(list(tok["seeds_key"]) + [int(salt)], "action"))


class Actor:
    """The actor loop over real Connections (actor_main) or, in tests, the
    same object driven in a thread."""

    def __init__(self, actor_id: int, game_ref: str, srv_conn: Any, sup_conn: Any,
                 kill: Any, cfg: ActorConfig):
        self.actor_id = int(actor_id)
        self.gm = load_game(game_ref)
        self.game = game_ref if ":" in game_ref else game_path(self.gm)
        self.srv, self.sup, self.kill, self.cfg = srv_conn, sup_conn, kill, cfg
        self.clocks = RunClocks(**dict(cfg.clocks)) if cfg.clocks else RunClocks()
        self.queue: deque[dict] = deque()
        self.tokens: dict[int, dict] = {}       # in-flight game_idx -> token
        self.stopping = False
        self.batch_id = 0
        self.counts = {"tokens": 0, "records": 0, "crashes": 0, "round_trips": 0,
                       "requests": 0, "max_in_flight": 0}
        self._last_perf = time.monotonic()
        self.mux = Multiplexer(self._next_game, max(1, int(cfg.k)))

    # ---- games --------------------------------------------------------------
    def _agents(self, tok: dict, pc: PlayConfig) -> SeatAssignment:
        s = tok["seating"]
        made: dict[str, Any] = {}
        agents = []
        for aid in s["agents"]:
            if aid not in made:
                made[aid] = make_agent(self.gm, aid, play_cfg=pc, clocks=self.clocks)
            agents.append(made[aid])
        return SeatAssignment(agents=tuple(agents), learner_seats=frozenset(s["learner_seats"]),
                              log_seats=frozenset(s["log_seats"]), entry=s["entry"])

    def _spec(self, tok: dict) -> dict:
        if tok["spec"] is not None:
            return dict(tok["spec"])
        gens = self.gm.spec_generators
        if tok["gen"] not in gens:
            raise ConfigError(f"unknown spec generator {tok['gen']!r}; game has {sorted(gens)}",
                              context={"gen": tok["gen"]})
        rng = np.random.Generator(np.random.PCG64(derive_key(tok["seeds_key"], "spec")))
        spec = gens[tok["gen"]](rng, copy.deepcopy(tok["gen_params"]), self._game_cfg())
        if not isinstance(spec, dict):
            raise EngineError(f"spec generator {tok['gen']!r} returned {type(spec).__name__}")
        return spec

    def _game_cfg(self) -> Any:
        return self.cfg.game_cfg if self.cfg.game_cfg is not None else self.gm.config_cls()

    def _next_game(self):
        while self.queue:
            tok = self.queue.popleft()
            try:
                spec = self._spec(tok)
            except (EngineError, AgentError) as exc:
                self._send_crash(tok, {"kind": "engine", "type": type(exc).__name__,
                                       "message": str(exc)}, None, spec=None, moves=[])
                continue
            pc = _token_play_cfg(self.cfg.play, tok)
            seats = self._agents(tok, pc)
            self.tokens[int(tok["game_idx"])] = tok
            return play_game(self.gm, spec, tok["family"], _game_seeds(tok),
                             seats, pc, self._game_cfg(), clocks=self.clocks,
                             context=int(tok["round"]), game_idx=int(tok["game_idx"]),
                             generator=self.cfg.generator,
                             bootstrap_model=self.cfg.bootstrap_model,
                             crash_dir=self.cfg.crash_dir, should_stop=self.kill.is_set,
                             game=self.game)
        return None

    # ---- supervisor side ------------------------------------------------------
    def _send_sup(self, msg: tuple) -> None:
        w.safe_send(self.sup, msg, self.kill)

    def _handle(self, msg: Any) -> None:
        tag = w.validate(msg)
        if tag == w.WORK:
            for tok in msg[1]:
                w.validate_token(tok)
                self.queue.append(tok)
            self.counts["tokens"] += len(msg[1])
        elif tag == w.STOP:
            self.stopping = True
        else:
            raise InfraError(f"actor {self.actor_id}: unexpected {tag!r} from the supervisor")

    def _intake(self, block: bool) -> None:
        """Read every message waiting on sup_conn; when `block`, wait up to
        poll_s for the first. Stops reading once the queue can fill K."""
        try:
            timeout = self.cfg.poll_s if block else 0.0
            while (not self.stopping and len(self.queue) + self.mux.in_flight < 2 * self.mux.k
                   and self.sup.poll(timeout)):
                self._handle(self.sup.recv())
                timeout = 0.0
        except w.PEER_GONE as exc:
            raise w.gone_error(self.kill, "supervisor", exc) from exc
        if self.queue:
            self.mux.refill()

    def _send_crash(self, tok: dict, error: dict, path: str | None, *, spec: Any,
                    moves: list) -> None:
        self.counts["crashes"] += 1
        self._send_sup(w.crash({
            "actor_id": self.actor_id, "game_idx": int(tok["game_idx"]),
            "round": int(tok["round"]), "family": tok["family"],
            "entry": tok["seating"]["entry"], "kind": error.get("kind", "engine"),
            "error": error, "crash_dump": path, "spec": spec,
            "seeds_key": list(tok["seeds_key"]), "moves": moves}))

    def _ship(self) -> None:
        out = []
        for record in self.mux.finished():
            m = record["meta"]
            tok = self.tokens.pop(int(m["game_idx"]), None) or {}
            if m.get("abandoned"):
                moves = [[s, move_to_json(mv)] for s, mv in decode_moves(record["moves"])]
                self._send_crash(tok or {"game_idx": m["game_idx"], "round": m["context"],
                                         "family": m["spec_family"], "seeds_key": [],
                                         "seating": {"entry": m["seating_entry"]}},
                                 m.get("error") or {}, m.get("crash_dump"), spec=m["spec"],
                                 moves=moves)
                continue
            m.update(actor_id=self.actor_id, actor_group=self.cfg.group)
            if tok:
                m.update(gen=tok["gen"], pair_id=tok["pair_id"], pair_pos=tok["pair_pos"],
                         roles={str(k): v for k, v in tok["seating"]["roles"].items()},
                         round=int(tok["round"]))
            diag = record.get("diag")
            wire = to_wire(record)
            if diag is not None:
                wire["diag"] = diag          # round summary input; ShardWriter drops it
            out.append(wire)
        if out:
            self.counts["records"] += len(out)
            self._send_sup(w.rec(out))

    def perf_snapshot(self) -> dict:
        return {"actor_id": self.actor_id, "group": self.cfg.group, "counts": dict(self.counts),
                "in_flight": self.mux.in_flight, "queued": len(self.queue),
                "timers": PERF.snapshot(),
                "modules": {"torch": "torch" in sys.modules}}

    def _maybe_perf(self, force: bool = False) -> None:
        now = time.monotonic()
        if force or now - self._last_perf >= self.cfg.perf_interval_s:
            self._last_perf = now
            self._send_sup(w.perf(self.perf_snapshot()))

    # ---- server side ----------------------------------------------------------
    def _round_trip(self) -> None:
        pend = self.mux.pending_by_slot()
        items, where = [], {}
        replies: dict[int, list] = {}
        for slot, reqs in pend:
            replies[slot] = [None] * len(reqs)
            for j, r in enumerate(reqs):
                if isinstance(r, ExternalRequest) or not isinstance(r, InferRequest):
                    raise InfraError(f"actor {self.actor_id}: cannot serve "
                                     f"{type(r).__name__} (external agents are eval-only)")
                rid = len(items)
                items.append((rid, r.model_id, w.pack_enc(r.enc, r.legal, r.player_count)))
                where[rid] = (slot, j)
        if items:
            self.batch_id += 1
            with PERF.timer("actor:round_trip"):
                w.safe_send(self.srv, w.req(self.actor_id, self.batch_id, items), self.kill)
                outs = w.recv_reply(self.srv, self.batch_id, where, self.kill, self.cfg.poll_s)
            for rid, out in outs.items():
                slot, j = where[rid]
                replies[slot][j] = out
            self.counts["round_trips"] += 1
            self.counts["requests"] += len(items)
        with PERF.timer("actor:scatter"):
            self.mux.deliver(replies)

    # ---- main loop ------------------------------------------------------------
    def run(self) -> int:
        reason, code = "stopped", EXIT_OK
        idle_sent = False
        try:
            while True:
                if self.kill.is_set():
                    raise Killed("kill set")
                self._intake(block=self.mux.in_flight == 0)
                self._ship()                 # games that finished during refill
                n = self.mux.in_flight
                self.counts["max_in_flight"] = max(self.counts["max_in_flight"], n)
                if n == 0:
                    if self.stopping and not self.queue:
                        break
                    if not idle_sent:
                        self._send_sup(w.idle(self.actor_id))
                        idle_sent = True
                    self._maybe_perf()
                    continue
                idle_sent = False
                self._round_trip()
                self._ship()
                self._maybe_perf()
        except Killed:
            reason, code = "killed", EXIT_OK
        except (ConfigError, SchemaError) as exc:
            reason, code = f"config: {exc}", EXIT_CONFIG
        except InfraError as exc:
            reason, code = f"infra: {exc}", EXIT_INFRA
        for msg in (w.perf(self.perf_snapshot()), w.bye(self.actor_id, reason)):
            try:
                self._send_sup(msg)
            except (Killed, InfraError):
                break
        return code


def actor_main(actor_id: int, game_ref: str, srv_conn: Any, sup_conn: Any, kill: Any,
               cfg: ActorConfig) -> int:
    """Process entry (spawn target). Returns / exits with the exit code."""
    os.environ.update(actor_env())
    try:
        actor = Actor(actor_id, game_ref, srv_conn, sup_conn, kill, cfg)
    except (ConfigError, SchemaError, TypeError) as exc:
        try:
            w.safe_send(sup_conn, w.bye(actor_id, f"config: {exc}"), kill)
        except (Killed, InfraError):
            pass
        code = EXIT_CONFIG
    else:
        code = actor.run()
    for c in (srv_conn, sup_conn):
        try:
            c.close()
        except OSError:
            pass
    return code


def actor_process_main(*args: Any) -> None:
    """multiprocessing target: actor_main + sys.exit(code)."""
    sys.exit(actor_main(*args))


__all__ = ["ActorConfig", "Actor", "actor_main", "actor_process_main", "actor_env",
           "THREAD_VARS"]

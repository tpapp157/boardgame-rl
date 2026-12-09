"""Tournament engine.

    res = run_study(study, plan, cfg, game="pkg.mod:GAME", eval_root=dir)

expands a design Plan (eval.design) into WorkTokens -- every cell x
game_in_cell x rotation, explicit spec, shared seed key, eval turn cap --
and plays them on the SAME Supervisor / actor / InferenceServer stack as
self-play. Finished games become ledger rows (eval.ledger); ratings
are recomputed from the ledger only (eval.ratings.fit).

SEATING. Tournaments seat entrants BY DESIGN (the plan's rotations), never
through the self-play seating mixture / OpponentSampler: every token's
seating is built here from one plan arrangement (entry 'eval', no learner
or logged seats). Copies of one entrant are separate players in the game
and one entrant in the ledger and the fit.

SEEDING. seed_key = [crc32(study), cell, game_in_cell] is the
token's seeds_key, shared by every rotation of that game, so the engine,
chance (rng_for) and opening streams are common random numbers and seat
order is the only difference. The action stream adds the rotation index
(token 'action_salt', runtime.actor._game_seeds).

DUPLICATES. When the move list determines the game (no chance, no
hidden info), an exact repeat of (spec, seat arrangement, moves) is
flagged duplicate_of = the first ledgered game_idx; fits exclude it with a
printed count. Games whose state depends on the engine seed also key on it.

DISPATCH. Tokens are grouped by the set of model
checkpoints they seat; groups are ordered so consecutive ones share models
(block order vs given order, whichever touches fewer models per window)
and packed into WINDOWS whose model union fits the server's residency.
Between windows the server unloads / loads models over ctrl_conn. A study
seating only bots runs with a torch-free null server.

RESUME. eval/<study>/plan.json is written before play; re-running the same
plan skips game_idx already in the ledger, a different plan under an
existing study is refused (ConfigError).

Torch-free: torch lives in the server process only.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import logging
import os
import time
import types
from collections import Counter
from dataclasses import dataclass, field
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from bgrl.core import wire_ipc as w
from bgrl.core.agents import make_agent
from bgrl.core.config import PlayConfig
from bgrl.core.errors import ConfigError, InfraError
from bgrl.core.game import load_game
from bgrl.core.io import read_json
from bgrl.core.ranking import rank_keys
from bgrl.core.records import replay_to
from bgrl.core.resolve import Resolved, resolve
from bgrl.eval import ledger as L
from bgrl.eval import ratings as R
from bgrl.eval import stats as S
from bgrl.eval.design import Plan
from bgrl.runtime.actor import ActorConfig
from bgrl.runtime.supervisor import (ActorGroup, Crash, Record, Supervisor, SupervisorConfig,
                                     exit_code)

log = logging.getLogger(__name__)

SEATING_ENTRY = "eval"
SERVER_ENTRY = "bgrl.nn.server:serve_entry"
NULL_SERVER_ENTRY = "bgrl.eval.tournament:null_server"
PLAN_NAME = "plan.json"


def _eval_play() -> PlayConfig:
    return PlayConfig(greedy=True, bootstrap="none")


@dataclass(frozen=True)
class TournamentConfig:
    """Eval settings (the eval section of a run config).

    device: the server's device; 'cpu' (default) hides CUDA from every
    child (CUDA_VISIBLE_DEVICES=-1). play: how NN
    entrants act (default greedy; bots are unaffected). turn_cap: the EVAL
    turn cap, separate from self-play (None: GameModule.turn_cap).
    opening_plies: uniform unsampled opening plies from the shared
    'opening' stream. truncated_as: 'tie' scores a truncated game as a tie
    of all seats, 'exclude' drops it. max_resident_models: server residency;
    dispatch windows never need more."""
    device: str = "cpu"
    actors: int = 2
    k: int = 8
    play: PlayConfig = field(default_factory=_eval_play)
    opening_plies: int = 0
    turn_cap: int | None = None
    truncated_as: str = "tie"
    max_resident_models: int = 8
    server_threads: int = 4
    memory_fraction: float = 0.25
    flag_duplicates: bool = True
    max_abandoned: int = 0
    poll_s: float = 0.25
    stall_s: float = 600.0
    ctrl_timeout_s: float = 120.0
    supervisor: SupervisorConfig = field(default_factory=SupervisorConfig)

    def __post_init__(self) -> None:
        if self.device.split(":")[0] not in ("cpu", "cuda"):
            raise ConfigError(f"eval.device {self.device!r}: 'cpu' | 'cuda'")
        if self.actors < 1 or self.k < 1 or self.max_resident_models < 1:
            raise ConfigError("eval.actors, eval.k and eval.max_resident_models must be >= 1")
        if self.opening_plies < 0:
            raise ConfigError("eval.opening_plies must be >= 0")
        if self.turn_cap is not None and self.turn_cap < 1:
            raise ConfigError("eval.turn_cap must be >= 1 or None")
        if self.truncated_as not in ("tie", "exclude"):
            raise ConfigError("eval.truncated_as must be 'tie' or 'exclude'")


# =============================================================================
# ENTRANTS
# =============================================================================
@dataclass(frozen=True)
class Entrant:
    """A resolved entrant: id is the canonical id (seat agent id, server
    model id and ledger entrant); path is the checkpoint dir of a model."""
    id: str
    kind: str
    weights_hash: str | None = None
    path: str | None = None

    @property
    def is_model(self) -> bool:
        return self.kind == "run"


def canonical_entrants(ids: Sequence[str], runs_root: str | os.PathLike | None = None
                       ) -> list[str]:
    """Canonical ids ('<run>/latest' -> '<run>/<step>') for planning."""
    return [resolve(str(i), runs_root).canonical_id for i in ids]


def resolve_entrants(ids: Sequence[str], gm: Any,
                     runs_root: str | os.PathLike | None = None) -> dict[str, Entrant]:
    """{id: Entrant}. Refusals BEFORE any spawn: unknown run / bot, a
    non-canonical id, external entrants."""
    out: dict[str, Entrant] = {}
    for i in ids:
        r: Resolved = resolve(str(i), runs_root)
        if r.canonical_id != i:
            raise ConfigError(f"plan entrant {i!r} is not canonical (it resolves to "
                              f"{r.canonical_id!r}); plan with canonical_entrants()",
                              context={"id": i, "canonical": r.canonical_id})
        if r.kind == "bot":
            make_agent(gm, r.canonical_id)                # unknown bot -> ConfigError
            out[i] = Entrant(i, "bot")
        elif r.kind == "run":
            out[i] = Entrant(i, "run", r.weights_hash, str(r.path))
        else:
            raise ConfigError(f"entrant {i!r}: {r.kind} entrants are not supported by the "
                              f"tournament engine",
                              context={"id": i, "kind": r.kind})
    return out


# =============================================================================
# TASKS (cells x game_in_cell x rotations -> WorkTokens)
# =============================================================================
@dataclass(frozen=True)
class Task:
    game_idx: int
    cell: int
    game_in_cell: int
    rotation: int
    seats: tuple[str, ...]           # seat -> entrant id
    spec: dict
    spec_family: str
    seed_key: tuple[int, ...]
    token: dict

    def models(self, entrants: Mapping[str, Entrant]) -> tuple[str, ...]:
        return tuple(sorted({e for e in self.seats if entrants[e].is_model}))


def expand(plan: Plan, cfg: TournamentConfig) -> list[Task]:
    """Every cell x game_in_cell x rotation, game_idx in that order. Tokens
    carry explicit specs, seed_key [crc32(study), cell, game_in_cell] for
    all rotations, action_salt = rotation, the eval turn cap, opening plies
    and the eval temperature. Seating comes from the plan only."""
    tasks: list[Task] = []
    temp = {"temperature": cfg.play.temperature, "greedy": bool(cfg.play.greedy)}
    if not isinstance(temp["temperature"], (int, float)):
        raise ConfigError("eval play.temperature must be a number (no schedule in eval)")
    gidx = 0
    for cell in plan.cells:
        n = int(cell["num_players"])
        base_key = [int(x) for x in cell["seed_key"]]
        for g in range(int(cell["games_per_cell"])):
            key = tuple(base_key + [g])
            for r, arr in enumerate(cell["rotations"]):
                seats = tuple(str(e) for e in arr)
                if len(seats) != n:
                    raise ConfigError("plan rotation does not fill the table",
                                      context={"cell": cell["cell"], "rotation": r})
                seating = {"entry": SEATING_ENTRY, "agents": list(seats), "learner_seats": [],
                           "log_seats": [], "roles": {}}
                tok = w.make_token(game_idx=gidx, round=int(cell["cell"]), seating=seating,
                                   seeds_key=key, family=cell["spec_family"], gen="eval",
                                   spec=dict(cell["spec"]),
                                   limits={"turn_cap": cfg.turn_cap, "max_decisions": 0},
                                   opening_plies=cfg.opening_plies, temperature=temp)
                tok["action_salt"] = r
                tasks.append(Task(gidx, int(cell["cell"]), g, r, seats, dict(cell["spec"]),
                                  cell["spec_family"], key, tok))
                gidx += 1
    return tasks


# =============================================================================
# DISPATCH ORDER AND WINDOWS
# =============================================================================
def block_order_groups(group_keys: Sequence[tuple[str, ...]], window: int
                       ) -> list[tuple[str, ...]]:
    """The groups reordered by blocks of models: () first, then per block of B models its own
    groups, then cross-block pairs; 3+-model groups appended in input order.
    B solves B*(B+1)/2 ~ window, so models per window grow ~sqrt(groups)."""
    group_keys = list(group_keys)
    key_set = set(group_keys)
    order, seen = [], set()
    for key in group_keys:
        for p in key:
            if p not in seen:
                seen.add(p)
                order.append(p)
    b = max(1, int(((8 * max(window, 1) + 1) ** 0.5 - 1) // 2))
    blocks = [order[i:i + b] for i in range(0, len(order), b)]
    out: list[tuple[str, ...]] = []
    used: set = set()

    def emit(key: tuple[str, ...]) -> None:
        if key in key_set and key not in used:
            out.append(key)
            used.add(key)

    emit(())
    for bi, block in enumerate(blocks):
        for i, p in enumerate(block):
            emit((p,))
            for q in block[i + 1:]:
                emit(tuple(sorted((p, q))))
        for bj in range(bi + 1, len(blocks)):
            for p in block:
                for q in blocks[bj]:
                    emit(tuple(sorted((p, q))))
    for key in group_keys:
        emit(key)
    return out


def window_span(order: Sequence[tuple[str, ...]], window: int) -> int:
    """Most distinct models any `window` consecutive groups touch."""
    if not order:
        return 0
    return max(len({p for key in order[i:i + window] for p in key})
               for i in range(max(1, len(order) - window + 1)))


def dispatch_order(group_keys: Sequence[tuple[str, ...]], window: int
                   ) -> list[tuple[str, ...]]:
    """The given order or the block order, whichever has the smaller
    window_span (neither wins everywhere)."""
    given = list(group_keys)
    block = block_order_groups(given, window)
    return min((given, block), key=lambda o: window_span(o, window))


def dispatch_windows(tasks: Sequence[Task], entrants: Mapping[str, Entrant], capacity: int
                     ) -> list[tuple[tuple[str, ...], list[Task]]]:
    """[(models, tasks)]: consecutive dispatch groups packed while their
    model union stays <= capacity (the server's residency)."""
    groups: dict[tuple[str, ...], list[Task]] = {}
    for t in tasks:
        groups.setdefault(t.models(entrants), []).append(t)
    out: list[tuple[tuple[str, ...], list[Task]]] = []
    cur: list[Task] = []
    cur_models: set[str] = set()
    for key in dispatch_order(list(groups), capacity):
        if len(key) > capacity:
            raise ConfigError(f"a table seats {len(key)} distinct checkpoints but the "
                              f"server holds {capacity} (eval.max_resident_models)",
                              context={"models": list(key)})
        if cur and len(cur_models | set(key)) > capacity:
            out.append((tuple(sorted(cur_models)), cur))
            cur, cur_models = [], set()
        cur.extend(groups[key])
        cur_models |= set(key)
    if cur:
        out.append((tuple(sorted(cur_models)), cur))
    return out


# =============================================================================
# RECORDS -> LEDGER ROWS
# =============================================================================
def moves_hash(moves: Any) -> str:
    text = moves if isinstance(moves, str) else json.dumps(moves, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _seed_matters(gm: Any) -> bool:
    """True when the engine seed (not only the moves) shapes the game."""
    return bool(getattr(gm, "has_chance", False) or getattr(gm, "hidden_info", False))


def duplicate_key(gm: Any, spec: Mapping[str, Any], seats: Sequence[str], mhash: str,
                  seed: int | None) -> str:
    parts = [json.dumps(dict(spec), sort_keys=True, separators=(",", ":")), list(seats), mhash]
    if _seed_matters(gm):
        parts.append(seed)
    return json.dumps(parts, separators=(",", ":"))


def rank_key_of(gm: Any, record: Mapping[str, Any]) -> list[list] | None:
    """hooks.rank_key(final state) for a finished game (replayed), else None."""
    m = record["meta"]
    if getattr(getattr(gm, "hooks", None), "rank_key", None) is None or not m.get("finished"):
        return None
    return rank_keys(gm, replay_to(gm, m["spec"], int(m["seed"]), record["moves"]))


def record_to_row(record: Mapping[str, Any], task: Task, *, study: str, game: str, gm: Any,
                  entrants: Mapping[str, Entrant], duplicate_of: int | None = None,
                  mhash: str | None = None) -> dict:
    """One ledger row (ledger.make_row) from an actor record."""
    m = record["meta"]
    if int(m["game_idx"]) != task.game_idx or list(m["seat_agents"]) != list(task.seats):
        raise InfraError("record does not match its token (routing)",
                         context={"game_idx": m.get("game_idx"), "task": task.game_idx})
    roles = gm.roles(m["spec"]) if getattr(gm, "role_of", None) is not None else None
    slots = [{"seat": s, "entrant": e, "weights_hash": entrants[e].weights_hash,
              "role": roles[s] if roles else None}
             for s, e in enumerate(task.seats)]
    return L.make_row(
        study=study, game=game, game_idx=task.game_idx, slots=slots,
        returns={k: np.asarray(v, dtype=np.float64).tolist()
                 for k, v in record["returns"].items()},
        finished=bool(m["finished"]), cell=task.cell, rotation=task.rotation,
        spec=m["spec"], spec_family=m["spec_family"], seed_key=list(task.seed_key),
        raw_outcome={k: np.asarray(v).tolist() for k, v in (record.get("raw_outcome") or {}).items()},
        rank_key=rank_key_of(gm, record), turns=int(m.get("n_turns", 0)),
        decisions=int(m.get("n_decisions", 0)), truncation_reason=m.get("truncation_reason"),
        duplicate_of=duplicate_of, moves_hash=mhash or moves_hash(record["moves"]),
        game_in_cell=task.game_in_cell, seed=int(m["seed"]),
        opening_plies=int(m.get("opening_plies", 0)),
        encoder_version=m.get("encoder_version"))


# =============================================================================
# SUMMARY AND RATINGS
# =============================================================================
def summarize(rows: Sequence[Mapping[str, Any]], primary_stream: str = "win", *,
              bounds: tuple[float, float] | None = None) -> dict:
    """Per agent and per absolute seat mean primary return, split by
    (spec_family, num_players). Truncated and
    duplicate games are counted, not averaged. A multi-copy entrant
    contributes each copy. Keys are 'family|Np|id' / 'family|Np|seat k';
    with game roles in the slots also by_role 'family|Np|role|id'.
    Each entry: mean, n and a normal-approximation 95% interval lo / hi.
    bounds=(0, 1) for a 'prob' primary stream (bgrl-eval passes it): the
    interval is boundary-safe (stats.mean_ci: clamped, Wilson when every
    game is lost / won)."""
    by_agent: dict[str, list[float]] = {}
    by_seat: dict[str, list[float]] = {}
    by_role: dict[str, list[float]] = {}
    c = Counter()
    for r in rows:
        c["games"] += 1
        if r.get("duplicate_of") is not None:
            c["duplicates"] += 1
            continue
        if not r.get("finished", True):
            c["truncated"] += 1
            continue
        split = f"{r.get('spec_family')}|{r['num_players']}p"
        vals = r["returns"][primary_stream]
        for s in sorted(r["slots"], key=lambda x: x["seat"]):
            v = float(vals[int(s["seat"])])
            by_agent.setdefault(f"{split}|{s['entrant']}", []).append(v)
            by_seat.setdefault(f"{split}|seat {int(s['seat'])}", []).append(v)
            if s.get("role") is not None:
                by_role.setdefault(f"{split}|{s['role']}|{s['entrant']}", []).append(v)

    def agg(d: Mapping[str, list[float]]) -> dict:
        out = {}
        for k, v in sorted(d.items()):
            m, lo, hi, n = S.mean_ci(v, bounds=bounds)
            out[k] = {"mean": m, "n": n, "lo": lo, "hi": hi}
        return out

    res = {"games": c["games"], "truncated": c["truncated"], "duplicates": c["duplicates"],
           "by_agent": agg(by_agent), "by_seat": agg(by_seat)}
    if by_role:
        res["by_role"] = agg(by_role)
    return res


def rate(rows: Sequence[Mapping[str, Any]], *, primary_stream: str = "win",
         truncated_as: str = "tie", anchor: str | None = None,
         split_by: Sequence[str] = ("num_players", "spec_family"), n_boot: int = 200,
         seed: int = 0, prior: float = 0.0, n_sim: int = 200,
         by_composition: bool = True) -> dict:
    """ratings.fit over ledger rows (the ONLY source of ratings).
    prior > 0: MAP ratings, finite for all-win / all-loss entrants. n_sim: transitive-
    null simulations per split (0 skips the intransitivity audit). by_composition=False:
    no extra fit per seat-count pattern."""
    return R.fit(rows, split_by=split_by, anchor=anchor, truncated_as=truncated_as,
                 n_boot=n_boot, primary_stream=primary_stream, seed=seed, prior=prior,
                 n_sim=n_sim, by_composition=by_composition)


def jsonable_ratings(res: Mapping[str, Any]) -> dict:
    """ratings.fit output with tuple keys / tuples made JSON-ready."""
    def conv(x: Any) -> Any:
        if isinstance(x, Mapping):
            return {("|".join(map(str, k)) if isinstance(k, tuple) else str(k)): conv(v)
                    for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        if isinstance(x, float) and not np.isfinite(x):
            return None
        if isinstance(x, np.generic):
            return conv(x.item())
        return x
    return conv(res)


def format_report(summary: Mapping[str, Any], ratings: Mapping[str, Any] | None = None) -> str:
    """Human-readable tables (the CLI prints them; library code never does)."""
    lines = [f"games {summary['games']}  truncated {summary['truncated']}  "
             f"duplicates {summary['duplicates']} (excluded from fits)"]
    def ci(v: Mapping[str, Any]) -> str:
        lo, hi = v.get("lo"), v.get("hi")
        return "" if lo is None or hi is None or v.get("n", 0) < 2 else \
            f"  [{lo:.3f}, {hi:.3f}]"

    lines.append("by agent (mean primary return):")
    for k, v in summary["by_agent"].items():
        lines.append(f"  {k:<48} {v['mean']:.3f}{ci(v)}  n={v['n']}")
    lines.append("by absolute seat (rotation check):")
    for k, v in summary["by_seat"].items():
        lines.append(f"  {k:<48} {v['mean']:.3f}{ci(v)}  n={v['n']}")
    if summary.get("by_role"):
        lines.append("by game role (mean primary return per role and entrant):")
        for k, v in summary["by_role"].items():
            lines.append(f"  {k:<48} {v['mean']:.3f}{ci(v)}  n={v['n']}")
    if ratings:
        counts = ratings.get("_counts", {})
        lines.append(f"ratings (Elo; rows {counts.get('rows')}, used {counts.get('used')}, "
                     f"duplicates {counts.get('duplicate')}, truncated "
                     f"{counts.get('truncated')}, excluded {counts.get('truncated_excluded')}):")
        for split in sorted(k for k in ratings if not k.startswith("_")):
            sp = ratings[split]
            lines.append(f"  [{split}] games {sp.get('games')}  components "
                         f"{sp.get('components')}  null_p {sp.get('null_p')}")
            ents = sorted(sp.get("entrants", {}).items(), key=lambda kv: -kv[1]["elo"])
            for e, d in ents:
                ci = ("" if d["lo"] is None else f"  [{d['lo']:+.0f}, {d['hi']:+.0f}]")
                lines.append(f"    {e:<44} {d['elo']:+8.1f}{ci}  games={d['games']}")
    return "\n".join(lines)


# =============================================================================
# THE NULL SERVER (bot-only studies; torch-free)
# =============================================================================
def null_server(cfg: Any, conns: Mapping[int, Any], ctrl_conn: Any, kill: Any) -> None:
    """A server entry that serves no models: 'ready' at once, an 'err' for
    any request, drain + return on kill (bot-only studies never ask)."""
    w.safe_send(ctrl_conn, w.ready({"models": [], "pid": os.getpid(), "device": "none"}), kill)
    live = {c: aid for aid, c in conns.items()}
    ctrl = ctrl_conn
    while not kill.is_set():
        watch = list(live) + ([ctrl] if ctrl is not None else [])
        if not watch:
            break
        for c in wait(watch, timeout=w.POLL_S):
            try:
                msg = c.recv()
            except w.PEER_GONE:
                if c is ctrl:
                    ctrl = None
                else:
                    live.pop(c, None)
                c.close()
                continue
            if c is ctrl:
                if isinstance(msg, tuple) and msg and msg[0] == "stop":
                    w.drain(list(live), 2.0)
                    return
                continue
            if isinstance(msg, tuple) and msg and msg[0] == w.REQ:
                with contextlib.suppress(Exception):
                    w.safe_send(c, w.err(msg[2], "ConfigError",
                                         "the null server serves no models"), kill)
    w.drain(list(live), 2.0)


# =============================================================================
# RUN A STUDY
# =============================================================================
@dataclass
class StudyResult:
    study: str
    ledger_path: Path
    plan_path: Path
    planned: int
    skipped: int                    # already in the ledger (resume)
    played: int
    abandoned: int
    duplicates: int
    truncated: int
    windows: int
    exit_code: int
    shutdown: dict | None = None

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["ledger_path"], d["plan_path"] = str(self.ledger_path), str(self.plan_path)
        return d


@contextlib.contextmanager
def _cpu_only(device: str) -> Iterator[None]:
    """device 'cpu': hide CUDA from spawned children with -1, not "" (on
    Windows that unsets the variable)."""
    if device.split(":")[0] != "cpu":
        yield
        return
    old = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old


def _server_spec(cfg: TournamentConfig, game: str, entrants: Mapping[str, Entrant],
                 first_models: Sequence[str]) -> dict:
    if not any(e.is_model for e in entrants.values()):
        return {"entry": NULL_SERVER_ENTRY, "cfg": None}
    from bgrl.nn.server_config import ServerConfig      # torch-free
    scfg = ServerConfig(device=cfg.device, memory_fraction=cfg.memory_fraction,
                        max_resident_models=cfg.max_resident_models,
                        threads=cfg.server_threads, stats_every_s=0.0)
    spec = {"server": scfg, "game": game,
            "models": {m: entrants[m].path for m in first_models}, "pinned": []}
    return {"entry": SERVER_ENTRY, "cfg": spec}


def _actor_config(cfg: TournamentConfig) -> ActorConfig:
    return ActorConfig(k=cfg.k, play=cfg.play, perf_interval_s=30.0)


def _ctrl_call(sup: Supervisor, msg: tuple, want: str, model: str, timeout: float) -> None:
    """Send a ctrl message to the server and wait for (want, model). Only
    called between windows, when no actor traffic is outstanding."""
    if sup.ctrl is None:
        raise InfraError("server ctrl connection is closed")
    sup.ctrl.send(msg)
    deadline = time.monotonic() + timeout
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            raise InfraError(f"server did not answer {msg[0]!r} for {model!r}",
                             context={"timeout_s": timeout})
        ready = wait([sup.ctrl, sup.server.sentinel], timeout=min(left, w.POLL_S))
        if sup.ctrl in ready:
            try:
                rep = sup.ctrl.recv()
            except w.PEER_GONE as exc:
                raise InfraError("server ctrl connection lost") from exc
            if rep[0] == want and rep[1] == model:
                return
            if rep[0] == "ctrl_err":
                raise InfraError(f"server refused {msg[0]} {model!r}: {rep[1]}: {rep[2]}",
                                 context={"model": model})
            if rep[0] == w.BYE:
                raise InfraError(f"server exited: {rep[2]}")
        elif sup.server.sentinel in ready:
            raise InfraError("server died during a model swap",
                             context={"exitcode": sup.server.exitcode})


def _swap_models(sup: Supervisor, resident: set[str], want: Sequence[str],
                 entrants: Mapping[str, Entrant], timeout: float) -> set[str]:
    for m in sorted(resident - set(want)):
        _ctrl_call(sup, ("unload", m), "unloaded", m, timeout)
    for m in sorted(set(want) - resident):
        _ctrl_call(sup, ("load", m, entrants[m].path, False), "loaded", m, timeout)
    return set(want)


def _check_plan_file(path: Path, plan: Plan) -> bool:
    """True when an identical plan exists (resume); ConfigError if another."""
    if not path.exists():
        return False
    old = read_json(path)
    if old != json.loads(json.dumps(plan.to_json())):
        raise ConfigError(f"study {plan.study!r} already exists with a different plan "
                          f"({path}); use a new study name",
                          context={"plan": str(path)})
    return True


def run_study(study: str, plan: Plan, cfg: TournamentConfig | None = None, *, game: str,
              eval_root: str | os.PathLike, runs_root: str | os.PathLike | None = None
              ) -> StudyResult:
    """Play `plan` and ledger every finished game into
    eval_root/<study>/results.jsonl (plan.json beside it). Returns a
    StudyResult; exit_code follows runtime.supervisor.exit_code (4 when more
    games were abandoned than cfg.max_abandoned). Raises ConfigError /
    SchemaError before any spawn on a bad plan, entrant or game."""
    cfg = cfg or TournamentConfig()
    if plan.study != study:
        raise ConfigError(f"plan is for study {plan.study!r}, not {study!r}")
    gm = load_game(game)
    entrants = resolve_entrants(plan.entrants, gm, runs_root)
    study_dir = Path(eval_root) / study
    plan_path, ledger_path = study_dir / PLAN_NAME, study_dir / L.LEDGER_NAME
    tasks = expand(plan, cfg)
    resumed = _check_plan_file(plan_path, plan)
    study_dir.mkdir(parents=True, exist_ok=True)
    if not resumed:
        plan.write(plan_path)
    old_rows = L.read(ledger_path, merge_by_hash=False) if resumed else []
    done = {int(r["game_idx"]) for r in old_rows}
    dup_first: dict[str, int] = {}
    if cfg.flag_duplicates:
        for r in old_rows:
            seats = [s["entrant"] for s in sorted(r["slots"], key=lambda s: s["seat"])]
            dup_first.setdefault(duplicate_key(gm, r["spec"], seats, r["moves_hash"],
                                               r.get("seed")), int(r["game_idx"]))
    todo = [t for t in tasks if t.game_idx not in done]
    res = StudyResult(study, ledger_path, plan_path, planned=len(tasks),
                      skipped=len(tasks) - len(todo), played=0, abandoned=0,
                      duplicates=0, truncated=0, windows=0, exit_code=0)
    if not todo:
        log.info("study %s: all %d games already ledgered", study, len(tasks))
        return res
    windows = dispatch_windows(todo, entrants, cfg.max_resident_models)
    res.windows = len(windows)
    ledger = L.Ledger(ledger_path)
    acfg = _actor_config(cfg)
    holder = types.SimpleNamespace(crash_dir=study_dir / "crash_logs")
    spec = _server_spec(cfg, game, entrants, windows[0][0])
    sup = Supervisor(cfg.supervisor, game, spec, {"default": ActorGroup(cfg.actors, acfg)},
                     holder)
    error: BaseException | None = None
    report = None
    with _cpu_only(cfg.device):
        try:
            sup.start()
            resident = set(windows[0][0])
            for wi, (models, wtasks) in enumerate(windows):
                if wi and spec["entry"] == SERVER_ENTRY:
                    resident = _swap_models(sup, resident, models, entrants, cfg.ctrl_timeout_s)
                log.info("study %s: window %d/%d, %d games, models %s", study, wi + 1,
                         len(windows), len(wtasks), list(models))
                _play_window(sup, wtasks, cfg, res, ledger, gm, game, study, entrants,
                             dup_first)
        except BaseException as exc:
            error = exc
            raise
        finally:
            if sup.started and not sup.stopped:
                report = sup.stop("error" if error is not None else "done")
                res.shutdown = report.to_dict()
                res.exit_code = exit_code(report, error, cfg.max_abandoned)
    log.info("study %s: %d played, %d abandoned, %d duplicates, %d truncated -> %s", study,
             res.played, res.abandoned, res.duplicates, res.truncated, ledger_path)
    return res


def _play_window(sup: Supervisor, tasks: Sequence[Task], cfg: TournamentConfig,
                 res: StudyResult, ledger: L.Ledger, gm: Any, game: str, study: str,
                 entrants: Mapping[str, Entrant], dup_first: dict[str, int]) -> None:
    pending = {t.game_idx: t for t in tasks}
    sup.submit([t.token for t in tasks])
    last = time.monotonic()
    while pending:
        events = sup.poll(cfg.poll_s)
        for ev in events:
            if isinstance(ev, Record):
                m = ev.record["meta"]
                task = pending.pop(int(m["game_idx"]), None)
                if task is None:
                    raise InfraError("record for an unknown or finished game",
                                     context={"game_idx": m.get("game_idx")})
                mh = moves_hash(ev.record["moves"])
                dup = None
                if cfg.flag_duplicates:
                    key = duplicate_key(gm, m["spec"], task.seats, mh, int(m["seed"]))
                    dup = dup_first.setdefault(key, task.game_idx)
                    dup = None if dup == task.game_idx else dup
                row = record_to_row(ev.record, task, study=study, game=game, gm=gm,
                                    entrants=entrants, duplicate_of=dup, mhash=mh)
                ledger.append([row])
                res.played += 1
                res.duplicates += dup is not None
                res.truncated += not row["finished"]
                last = time.monotonic()
            elif isinstance(ev, Crash):
                if pending.pop(int(ev.dump.get("game_idx", -1)), None) is not None:
                    res.abandoned += 1
                    last = time.monotonic()
                log.warning("study %s: game %s abandoned (%s)", study, ev.dump.get("game_idx"),
                            (ev.dump.get("error") or {}).get("message"))
        if time.monotonic() - last > cfg.stall_s:
            raise InfraError(f"tournament stalled: no game finished for {cfg.stall_s} s",
                             context={"pending": len(pending)})


__all__ = ["TournamentConfig", "Entrant", "Task", "StudyResult", "canonical_entrants",
           "resolve_entrants", "expand", "block_order_groups", "window_span",
           "dispatch_order", "dispatch_windows", "moves_hash", "duplicate_key", "rank_key_of",
           "record_to_row", "summarize", "rate", "jsonable_ratings", "format_report",
           "null_server", "run_study", "SEATING_ENTRY"]

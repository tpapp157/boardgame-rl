"""The game conformance kit (docs/reference/conformance_checks.md).

    results = run_conformance(gm, KitConfig(games=50))
    bgrl-test --game bgrl.games.goofspiel:GOOFSPIEL --games 20

Each check is a plain function fn(gm, kit_cfg) -> CheckResult, listed in
CHECKS. bgrl.testing.interactive appends T14-T22 with register_check();
check_names, run_check, run_conformance and pytest_cases import it
themselves. There is no registry of games.

The messages name the contract of core.game that a game breaks:
  C-legal    a non-terminal state has at least one legal move
  C-settle   new_state() and apply() leave no state with a single legal move
  C-moves    legal moves are JSON values and differ in their JSON form
  C-rng      (spec, seed, moves) fixes the game; no global randomness
  C-clone    clone() is an exact, independent copy
  C-returns  returns() fits the declared streams; ffa primaries sum to 1
  C-info     the infoset encoding shows only what the player knows
  C-plan     a planning bot uses only what the player knows
  C-sim      pending simultaneous choices stay hidden

Model-level parts of T7 / T13 (and T23) are HOOKS: when bgrl.nn provides
check_padding_model / check_privileged_model / check_distinct_cells_model
(module bgrl.nn.testing, or bgrl.testing.conformance_nn), they are imported
lazily and called as fn(gm) on the model the game trains
(defaults['model.builder'], default the reference trunk); see _run_nn_hook
for the result contract.

Games are driven by core.play (play_game + run_sync with uniform_forward,
RandomBot and the game's registered bots); no processes. Recorded games are
rebuilt with core.records.replay, and moves are compared by their canonical
JSON form (core.records.move_key). numpy only: nothing here imports torch.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bgrl.core.agents import (AgentBase, NNAgent, RandomBot, SeatAssignment, make_agent,
                              minimax_refusal,
                              validate_move)
from bgrl.core.batching import MIN_WIDTH, cell_to_padded_flat, collate, slice_back, unbatch
from bgrl.core.config import PlayConfig, knob_meta
from bgrl.core.dashdecl import validate as validate_dash
from bgrl.core.errors import BgrlError, ConfigError, EngineError, NoLegalMovesError
from bgrl.core.game import CHANCE_PLAYER, RETURNS_ATOL, check_returns, read_game_time
from bgrl.core.play import (_send, _serve, _start, decide, game_path, play_game, run_sync,
                            uniform_forward_for)
from bgrl.core.policy import (cells_for, check_injective, decode, infoset_policy,
                              legal_masks, observe, onehot)
from bgrl.core.records import (ShardReader, ShardWriter, decode_moves, from_wire,
                               make_header, move_from_json, move_key, move_to_json,
                               replay, replay_to, step_view, to_wire)
from bgrl.core.rng import GameSeeds, RngStreams, check_no_global_random, purpose_key
from bgrl.core.schema import schema_hash, validate_item
from bgrl.testing import deadends as DE

# ---------------------------------------------------------------------------
# framework
# ---------------------------------------------------------------------------
F01 = "game contract"
_BATCH = 32                    # games per run_sync call
_MAX_FAILS = 5                 # failure lines kept per check
_PLAY_CFG = PlayConfig()       # log_others='none', bootstrap='value'
_UNIFORM_MODEL = "conformance:uniform"
PLANNING_BOTS = ("auto", "skip")


@dataclass
class CheckResult:
    name: str
    passed: bool
    details: str = ""
    stats: dict = field(default_factory=dict)

    def line(self, title: str = "") -> str:
        st = " ".join(f"{k}={_fmt(v)}" for k, v in self.stats.items()
                      if not isinstance(v, (dict, list)))
        head = f"{'PASS' if self.passed else 'FAIL'} {self.name:<4} {title}".rstrip()
        return f"{head}  [{st}]" if st else head


@dataclass
class KitConfig:
    """games: per spec generator / eval spec (T1); the other checks use a
    capped share of it. decision_bound None -> GameModule.
    max_decisions_per_turn. cap_share_max: T1 fails if more games than this
    end at a cap instead of a terminal (raise it for a game whose turn cap
    is expected to bind). max_seconds: soft budget per check (T1 stops
    starting new games once it is spent and says so). require_all_phases:
    T1 FAILS (instead of warning) when a declared phase is reached neither
    by random play nor by GameHooks.fixture_states.

    generator_params: {spec generator: [params, ...]}, the params a run
    passes (bgrl-test --run-config reads them from selfplay.specs). The
    draws of a generator cycle through its list, so the number of games does
    not change; a generator that is not listed gets {}. An unknown name is a
    ConfigError. planning_bots: 'auto' also plays the framework's planning
    bots (greedy1, minimax) the game supports, in T1 and T9; 'skip' leaves
    them out (they are slow when a decision has hundreds of legal moves) and
    the result says so. Registered bots always play."""

    games: int = 200
    seed: int = 0
    max_seconds: float = 300.0
    decision_bound: int | None = None
    cap_share_max: float = 0.5
    require_all_phases: bool = False
    generator_params: dict[str, list[dict]] = field(default_factory=dict)
    planning_bots: str = "auto"

    def __post_init__(self) -> None:
        if self.planning_bots not in PLANNING_BOTS:
            raise ConfigError(f"KitConfig.planning_bots must be one of {PLANNING_BOTS}, got "
                              f"{self.planning_bots!r}")
        for name, ps in self.generator_params.items():
            if not isinstance(ps, (list, tuple)) or not all(isinstance(p, dict) for p in ps):
                raise ConfigError(f"KitConfig.generator_params[{name!r}] must be a list of "
                                  f"params dicts, got {ps!r}")


def _fmt(v: Any) -> str:
    return f"{v:.3g}" if isinstance(v, float) else str(v)


class _Fails:
    """Collects failure lines (first _MAX_FAILS kept, all counted)."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.n = 0

    def add(self, msg: str) -> None:
        self.n += 1
        if len(self.lines) < _MAX_FAILS:
            self.lines.append(msg)

    def __bool__(self) -> bool:
        return self.n > 0

    def result(self, name: str, stats: dict, ok_details: str = "") -> CheckResult:
        if not self.n:
            return CheckResult(name, True, ok_details, stats)
        more = f"\n  ... and {self.n - len(self.lines)} more" if self.n > len(self.lines) else ""
        return CheckResult(name, False, "\n".join(self.lines) + more, stats)


def _rng(kit: KitConfig, *parts: str) -> np.random.Generator:
    ss = np.random.SeedSequence(int(kit.seed), spawn_key=tuple(purpose_key(p) for p in parts))
    return np.random.Generator(np.random.PCG64(ss))


def _seeds(kit: KitConfig, purpose: str, idx: int) -> GameSeeds:
    return GameSeeds.for_game(f"conformance:{kit.seed}:{purpose}", 0, idx)


def _generator_params(gm: Any, kit: KitConfig) -> dict[str, list[dict]]:
    """{generator: [params, ...]} for EVERY generator; [{}] unless listed."""
    unknown = sorted(set(kit.generator_params) - set(gm.spec_generators))
    if unknown:
        raise ConfigError(f"KitConfig.generator_params: unknown spec generators {unknown} for "
                          f"game {gm.name!r} (has {sorted(gm.spec_generators)})",
                          context={"unknown": unknown})
    return {name: list(kit.generator_params.get(name) or [{}]) for name in gm.spec_generators}


def _draw(gm: Any, kit: KitConfig, purpose: str, name: str, params: list[dict], n: int
          ) -> list[tuple[dict, dict]]:
    """n (params, spec) draws of one generator, cycling through `params`. The
    first one depends on `purpose`, so that checks with few draws do not all
    test the same entries of a long list."""
    rng, cfg = _rng(kit, purpose, "gen:" + name), gm.config_cls()
    first = purpose_key(purpose) % len(params)
    out = []
    for i in range(n):
        p = params[(first + i) % len(params)]
        out.append((p, dict(gm.spec_generators[name](rng, copy.deepcopy(p), cfg))))
    return out


def _specs(gm: Any, kit: KitConfig, purpose: str, n_gen: int, n_eval: int
           ) -> list[tuple[str, dict]]:
    """(family, spec): n_gen draws from EVERY spec generator with the
    kit's params, then n_eval copies of every eval spec."""
    cfg = gm.config_cls()
    out: list[tuple[str, dict]] = []
    for name, params in _generator_params(gm, kit).items():
        out += [(name, spec) for _p, spec in _draw(gm, kit, purpose, name, params, n_gen)]
    for fam, specs in gm.eval_specs(cfg).items():
        for s in specs:
            out += [("eval:" + fam, dict(s)) for _ in range(n_eval)]
    return out


def _small(kit: KitConfig, cap: int) -> int:
    return max(2, min(int(kit.games), cap))


def _views(gm: Any) -> tuple[str, ...]:
    priv = any(t.role == "privileged" for t in gm.encoder.schema.tensors)
    return ("infoset", "privileged") if priv else ("infoset",)


def _canon(x: Any) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"),
                      default=lambda o: o.tolist() if hasattr(o, "tolist") else repr(o))


def _same_arr(a: np.ndarray, b: np.ndarray) -> bool:
    """Bit-exact: dtype, shape and bytes."""
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and \
        np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def _where(spec: dict, seed: int, ply: int | None = None) -> str:
    s = f"spec={_canon(spec)} seed={seed}"
    return s if ply is None else f"{s} ply={ply}"


# ---------------------------------------------------------------------------
# playing games
# ---------------------------------------------------------------------------
class _Wrap(AgentBase):
    """Delegating agent: `before(state)` runs at each of its decisions,
    `after(info)` after it. Keeps the inner agent's id / models / cost so
    core.play treats it exactly like the inner agent."""

    def __init__(self, inner: Any, before: Callable | None = None,
                 after: Callable | None = None):
        self.inner = inner
        self.id = inner.id
        self.models = getattr(inner, "models", frozenset()) or frozenset()
        self.cost = getattr(inner, "cost", "fast")
        self.before = before
        self.after = after

    def act(self, state: Any, player: int, rng: np.random.Generator):
        if self.before is not None:
            self.before(state)
        move, info = yield from self.inner.act(state, player, rng)
        if self.after is not None:
            self.after(info)
        return move, info

    def on_game_start(self, spec: dict, seat: int) -> None:
        self.inner.on_game_start(spec, seat)

    def observe(self, move: Any) -> None:
        self.inner.observe(move)

    def on_game_end(self, record: Any) -> None:
        self.inner.on_game_end(record)


@dataclass
class _Job:
    family: str
    spec: dict
    seeds: GameSeeds
    seats: SeatAssignment
    idx: int


def _play(gm: Any, jobs: Sequence[_Job], *, deadline: float | None = None
          ) -> tuple[list[tuple[_Job, dict]], bool]:
    """Play jobs in batches of _BATCH through run_sync. Returns ([(job,
    record)], ran_out_of_time)."""
    fwd = uniform_forward_for(gm)
    out: list[tuple[_Job, dict]] = []
    for i in range(0, len(jobs), _BATCH):
        if deadline is not None and time.monotonic() > deadline:
            return out, True
        batch = jobs[i:i + _BATCH]
        gens = [play_game(gm, j.spec, j.family, j.seeds, j.seats, _PLAY_CFG,
                          context=0, game_idx=j.idx, generator="conformance",
                          bootstrap_model=_UNIFORM_MODEL)
                for j in batch]
        out += list(zip(batch, run_sync(gens, fwd)))
    return out, False


def _random_seats(n: int, wrap: Callable[[Any], Any] = lambda a: a) -> SeatAssignment:
    return SeatAssignment(agents=tuple(wrap(RandomBot()) for _ in range(n)),
                          learner_seats=frozenset(), entry="conformance")


def _fixture_games(gm: Any) -> list[tuple[_Job, dict]]:
    """GameHooks.fixture_states() -> [(spec, seed, moves)] as (job, minimal
    record) pairs: meta seed / spec / fixture flag and the move list as
    [[seat, move]] (`moves` are plain engine moves; seats are found by
    replay). The position AFTER the last move counts too (it is usually the
    rare one). Only the state-walking checks read them: T1 phase coverage,
    T4, and the decision-point checks (T6, T9, T10, T12)."""
    hook = getattr(getattr(gm, "hooks", None), "fixture_states", None)
    if hook is None:
        return []
    out = []
    for i, fx in enumerate(hook() if callable(hook) else hook):
        spec, seed, moves = fx
        spec, seed = dict(spec), int(seed)
        pairs = []
        state = gm.new_state(dict(spec), seed, gm.config_cls())
        for mv in moves:
            seat = int(state.current_player)
            legal = {move_key(x): x for x in state.legal_moves()}
            k = move_key(mv)
            if k not in legal:
                raise EngineError(f"fixture_states[{i}]: move {move_to_json(mv)!r} is not legal "
                                  f"at ply {len(pairs)}")
            pairs.append([seat, legal[k]])
            state.apply(legal[k])
        rec = {"meta": {"seed": seed, "spec": spec, "fixture": i},
               "moves": [[s, move_to_json(m)] for s, m in pairs]}
        job = _Job("fixture", spec, GameSeeds.for_game("conformance:fixture", 0, i),
                   _random_seats(gm.num_players(spec)), -1 - i)
        out.append((job, rec))
    return out


def _random_games(gm: Any, kit: KitConfig, purpose: str, n_gen: int, n_eval: int = 1
                  ) -> list[tuple[_Job, dict]]:
    """RandomBot in every seat, nothing logged (no observe() calls)."""
    jobs = [_Job(fam, spec, _seeds(kit, purpose, i),
                 _random_seats(gm.num_players(spec)), i)
            for i, (fam, spec) in enumerate(_specs(gm, kit, purpose, n_gen, n_eval))]
    return _play(gm, jobs)[0]


def _seed_of(rec: dict) -> int:
    return int(rec["meta"]["seed"])


# ---------------------------------------------------------------------------
# state snapshots (T1b, T2, T3)
# ---------------------------------------------------------------------------
def _snap(gm: Any, state: Any, players: Sequence[int] = ()) -> dict:
    """Decision-relevant view of a state: whose turn, legal moves (as
    move_key), state_digest, returns at a terminal, and the encodings of
    `players` in every view (non-terminal only)."""
    term = bool(state.is_terminal())
    s: dict[str, Any] = {"terminal": term, "turn": int(state.turn),
                         "phase": str(state.phase),
                         "player": None if term else int(state.current_player)}
    s["legal"] = [] if term else [move_key(m) for m in state.legal_moves()]
    dg = getattr(state, "state_digest", None)
    s["digest"] = _canon(dg()) if callable(dg) else None
    s["game_time"] = read_game_time(state)
    if term:
        r = state.returns() or {}
        s["returns"] = _canon({k: np.asarray(v, dtype=np.float64) for k, v in r.items()})
    enc = {}
    if not term:
        for q in players:
            for view in _views(gm):
                for k, a in gm.encoder.encode(state, int(q), view).items():
                    enc[(int(q), view, k)] = np.asarray(a)
    s["enc"] = enc
    return s


def _diff(a: dict, b: dict) -> str | None:
    """First difference between two snapshots, as text."""
    for k in ("terminal", "turn", "phase", "player", "legal", "digest", "game_time", "returns"):
        if a.get(k) != b.get(k):
            va, vb = str(a.get(k)), str(b.get(k))
            return f"{k}: {va[:120]} != {vb[:120]}"
    ea, eb = a["enc"], b["enc"]
    if set(ea) != set(eb):
        return f"encoded tensors differ: {sorted(set(ea) ^ set(eb))}"
    for key in ea:
        if not _same_arr(ea[key], eb[key]):
            q, view, name = key
            return f"encode(state, {q}, {view!r})[{name!r}] differs"
    return None


def _trajectory(gm: Any, spec: dict, seed: int, moves: Any, cfg: Any = None, *,
                encode: bool = True) -> list[dict]:
    """Snapshots before every recorded move (with the mover's encodings)
    and after the last one, rebuilt by core.records.replay."""
    snaps = []
    state = None
    for state, seat, _ in replay(gm, spec, seed, moves, cfg):
        snaps.append(_snap(gm, state, [seat] if encode else ()))
    if state is None:
        state = replay_to(gm, spec, seed, [], cfg)
    snaps.append(_snap(gm, state))
    return snaps


def _first_diff(a: list[dict], b: list[dict]) -> str | None:
    if len(a) != len(b):
        return f"trajectory length {len(a)} != {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        d = _diff(x, y)
        if d:
            return f"ply {i}: {d}"
    return None


# ---------------------------------------------------------------------------
# T1 fuzz
# ---------------------------------------------------------------------------
class _Monitor:
    """Per-game C-legal / C-settle / game_time / decisions-per-turn bookkeeping,
    fed by _Wrap.before at every decision."""

    def __init__(self) -> None:
        self.violations: list[str] = []
        self.per_turn: list[int] = []
        self.phases: set[str] = set()
        self._turn: Any = None
        self._count = 0
        self._time: float | None = None
        self._seen = False
        self._plies = 0
        self.dead_ply: int | None = None        # the first decision without a legal move

    def clock(self, now: float | None, where: str) -> None:
        """game_time: always or never there, and never going back."""
        if self._seen and (now is None) != (self._time is None):
            self.violations.append(f"game_time is missing in some states ({where}); give it "
                                   f"in every state or in none")
        elif self._seen and now is not None and now < self._time:
            self.violations.append(f"game_time went back from {self._time} to {now} ({where}); "
                                   f"it must never decrease")
        self._time, self._seen = now, True

    def see(self, state: Any) -> None:
        self.phases.add(str(getattr(state, "phase", "")))
        legal = list(state.legal_moves())
        where = (f"phase={getattr(state, 'phase', '?')!r} turn={getattr(state, 'turn', '?')} "
                 f"player={getattr(state, 'current_player', '?')}")
        if not legal and self.dead_ply is None:
            self.dead_ply = self._plies
        self._plies += 1
        if len(legal) == 1:
            self.violations.append(
                f"C-settle: a state returned by new_state()/apply() has exactly one legal "
                f"move {move_to_json(legal[0])!r} ({where}); end new_state() and apply() "
                f"with bgrl.core.game.settle(self) [{F01} C-settle]")
        self.clock(read_game_time(state), where)
        t = getattr(state, "turn", None)
        if t == self._turn:
            self._count += 1
        else:
            self.flush()
            self._turn, self._count = t, 1

    def flush(self) -> None:
        if self._count:
            self.per_turn.append(self._count)
        self._count = 0


FUZZ_MINIMAX_DEPTH = 2
_PLANNERS = ("bot:greedy1", f"bot:minimax_{FUZZ_MINIMAX_DEPTH}")


_SKIP_NOTE = "planning bots (greedy1, minimax) skipped: planning_bots='skip'"


def _free_planners(gm: Any, kit: KitConfig, specs: Sequence[tuple[str, dict]]) -> list[str]:
    """The framework's free planning bots this game supports:
    greedy1 when the state has heuristic_value, minimax_<d> when
    minimax_refusal says nothing. None with planning_bots='skip'."""
    if not specs or kit.planning_bots == "skip":
        return []
    state = gm.new_state(dict(specs[0][1]), 0, gm.config_cls())
    out = []
    if getattr(state, "heuristic_value", None) is not None:
        out.append("bot:greedy1")
    if minimax_refusal(gm, state) is None:
        out.append(f"bot:minimax_{FUZZ_MINIMAX_DEPTH}")
    return out


def _dead_ends(gm: Any, played: Sequence[tuple[_Job, dict]], mons: Mapping[int, _Monitor],
               fails: _Fails, kit: KitConfig | None = None) -> tuple[list[dict], set[int]]:
    """One failure per phase in which a game had no legal move, with the number
    of games and a short example. Also searches the turn after every fixture
    position and, with `kit`, looks ahead from decisions of the games that
    went well. Returns ([example as a dict], the jobs explained here)."""
    failed: dict[int, tuple[dict, int, list]] = {}
    for job, rec in played:
        mon = mons[job.idx]
        err = rec["meta"].get("error") or {}
        if mon.dead_ply is None and err.get("type") != NoLegalMovesError.__name__:
            continue
        moves = [m for _, m in decode_moves(rec["moves"])]
        failed[job.idx] = (job.spec, int(job.seeds.engine),
                           moves if mon.dead_ply is None else moves[:mon.dead_ply])
    by_phase: dict[str, list] = {}              # phase -> [games, shortest example]
    explained = set()
    for idx, (spec, seed, moves) in failed.items():
        phase = DE.dead_phase(gm, spec, seed, moves)
        if phase is None:
            continue
        explained.add(idx)
        n, short = by_phase.get(phase, (0, None))
        if short is None or len(moves) < len(short[2]):
            short = (spec, seed, moves)
        by_phase[phase] = [n + 1, short]
    found = [(f"{n} of {len(played)} games", DE.explain(gm, *short))
             for n, short in by_phase.values()]
    for idx in failed.keys() - explained:       # met by a planning bot in its own search
        d = DE.explain(gm, *failed[idx])
        if d is not None:
            explained.add(idx)
            if d.phase not in by_phase:
                by_phase[d.phase] = [1, None]
                found.append(("found by a planning bot", d))
    try:
        fixtures = _fixture_games(gm)
    except BgrlError:
        fixtures = []                           # reported with the phase coverage
    for job, rec in fixtures:
        moves = [m for _, m in decode_moves(rec["moves"])]
        d = DE.explain(gm, job.spec, _seed_of(rec), moves, applies=1000)
        if d is not None and d.phase not in by_phase:
            by_phase[d.phase] = [1, None]
            found.append((f"after fixture_states[{rec['meta']['fixture']}]", d))
    if kit is not None:
        clean = [(job.spec, int(job.seeds.engine), [m for _, m in decode_moves(rec["moves"])])
                 for job, rec in played if not rec["meta"].get("abandoned")]
        rng = _seeds(kit, "T1-ahead", 0).gen("action")
        for d in DE.look_ahead(gm, clean, rng, applies=min(10_000, 50 * len(clean)),
                               seconds=min(10.0, 0.1 * float(kit.max_seconds))):
            if d.phase not in by_phase:
                by_phase[d.phase] = [1, None]
                found.append(("no game ran into it; found by looking ahead", d))
    for where, d in found:
        fails.add(f"T1 C-legal: no legal move in phase {d.phase!r} ({where}): {d.describe()}\n"
                  f"      offer only options that can be completed, for example with "
                  f"bgrl.core.completable "
                  f"[docs/topics/multi_part_moves.md, \"Offer only options that can be completed\"]")
    return [d.to_dict() for _, d in found], explained


def check_t1(gm: Any, kit: KitConfig) -> CheckResult:
    """FUZZ (C-legal, C-settle, C-returns) over every spec generator and
    every eval spec; RandomBot everywhere, and each registered bot in each
    seat with the others random."""
    t0 = time.monotonic()
    deadline = t0 + float(kit.max_seconds)
    specs = _specs(gm, kit, "T1", int(kit.games), int(kit.games))
    bot_ids = ["bot:" + b for b in gm.bots] + _free_planners(gm, kit, specs)
    jobs: list[_Job] = []
    mons: dict[int, _Monitor] = {}
    for variant in [None] + bot_ids:
        for g, (fam, spec) in enumerate(specs):
            idx = len(jobs)
            n = gm.num_players(spec)
            mon = mons[idx] = _Monitor()
            agents = []
            for s in range(n):
                inner = make_agent(gm, variant) if variant and s == g % n else RandomBot()
                agents.append(_Wrap(inner, before=mon.see))
            seats = SeatAssignment(agents=tuple(agents), learner_seats=frozenset(),
                                   entry=variant or "random")
            jobs.append(_Job(fam, spec, _seeds(kit, "T1", idx), seats, idx))
    played, timed_out = _play(gm, jobs, deadline=deadline)

    fails = _Fails()
    reasons: dict[str, int] = {}
    by_family: dict[str, int] = {}
    per_turn: list[int] = []
    seen_phases: set[str] = set()
    n_abandoned = 0
    dead_ends, explained = _dead_ends(gm, played, mons, fails, kit)
    for job, rec in played:
        m = rec["meta"]
        mon = mons[job.idx]
        mon.flush()
        if not m.get("abandoned"):
            mon.clock(m.get("game_time_end"), "end of the game")
        per_turn += mon.per_turn
        seen_phases |= mon.phases
        by_family[job.family] = by_family.get(job.family, 0) + 1
        where = f"{_where(job.spec, job.seeds.engine)} seats={list(m['seat_agents'])}"
        for v in dict.fromkeys(mon.violations):
            fails.add(f"T1 {v}; {where}")
        if m.get("abandoned"):
            n_abandoned += 1
            if job.idx in explained:
                reasons["abandoned"] = reasons.get("abandoned", 0) + 1
                continue
            err = m.get("error") or {}
            msg = str(err.get("message", ""))
            planner = any(a in _PLANNERS for a in m["seat_agents"])
            if "returns" in msg or "sums to" in msg:
                contract = f"C-returns [{F01}]"
            elif err.get("kind") == "agent" and planner:
                contract = (f"planning bot failed (a planner searches clone() / "
                            f"resample_hidden(): see T3 C-clone) [{F01}]")
            elif "legal" in msg:
                contract = f"C-legal [{F01}]"
            else:
                contract = "engine/agent error"
            fails.add(f"T1 {contract}: game abandoned with {err.get('type')}: {msg}; {where}")
            reasons["abandoned"] = reasons.get("abandoned", 0) + 1
            continue
        r = "terminal" if m["finished"] else str(m["truncation_reason"])
        reasons[r] = reasons.get(r, 0) + 1
    n_done = len(played) - n_abandoned
    n_cap = n_done - reasons.get("terminal", 0)
    cap_share = n_cap / n_done if n_done else 0.0
    if n_done and cap_share > kit.cap_share_max:
        fails.add(f"T1 caps: {n_cap}/{n_done} games ended at a cap instead of a terminal "
                  f"({reasons}); share {cap_share:.2f} > cap_share_max {kit.cap_share_max} "
                  f"[{F01}: games must end]. Raise KitConfig.cap_share_max only if the game "
                  f"declares a turn cap that is expected to bind")
    bound = kit.decision_bound if kit.decision_bound is not None else gm.max_decisions_per_turn
    dpt_max = max(per_turn) if per_turn else 0
    dpt_p99 = float(np.percentile(per_turn, 99)) if per_turn else 0.0
    if bound is not None and dpt_max > bound:
        fails.add(f"T1 decisions per turn: max {dpt_max} > declared bound {bound} "
                  f"(GameModule.max_decisions_per_turn / KitConfig.decision_bound) "
                  f"[{F01}: turns must end]")
    if not played:
        fails.add("T1: no game was played (max_seconds too small?)")
    # phase coverage: random play + the game's fixture_states
    fixture_phases: set[str] = set()
    try:
        for _job, rec in _fixture_games(gm):
            for st in _replay_states(gm, _job.spec, _seed_of(rec), rec["moves"], last=True):
                fixture_phases.add(str(getattr(st, "phase", "")))
    except BgrlError as exc:
        fails.add(f"T1 fixture_states: a fixture does not replay: {exc}")
    covered = seen_phases | fixture_phases
    unreached = [p for p in gm.phases if p not in covered]
    if unreached and kit.require_all_phases:
        fails.add(f"T1 phases: declared phases {unreached} were never reached by random play "
                  f"or GameHooks.fixture_states (KitConfig.require_all_phases)")
    stats = {"games": len(played), "planned": len(jobs), "terminal": reasons.get("terminal", 0),
             "capped": n_cap, "abandoned": n_abandoned, "decisions": int(sum(per_turn)),
             "cap_share": round(cap_share, 4),
             "dpt_max": dpt_max, "dpt_p99": dpt_p99, "bound": bound,
             "phases": f"{len(covered & set(gm.phases))}/{len(gm.phases)}",
             "seconds": round(time.monotonic() - t0, 2), "timed_out": timed_out,
             "reasons": reasons, "families": by_family, "bots": bot_ids,
             "unreached_phases": unreached, "dead_ends": dead_ends}
    notes = []
    if kit.planning_bots == "skip":
        stats["planning_bots"] = "skip"         # on the result line, also of a failure
        notes.append(_SKIP_NOTE)
    short = {g: len(ps) for g, ps in kit.generator_params.items() if len(ps) > kit.games}
    if short:
        notes.append(f"WARNING: games={kit.games} is less than the number of params of "
                     f"{short}: some were not played. Raise games")
    if timed_out:
        notes.append(f"time budget spent after {len(played)}/{len(jobs)} games")
    if unreached:
        notes.append(f"WARNING: declared phases never reached: {unreached}; every check that "
                     f"samples random play left them untested. Add positions that reach them "
                     f"with GameHooks.fixture_states")
    return fails.result("T1", stats, "; ".join(notes))


# ---------------------------------------------------------------------------
# T1b data-hash rule
# ---------------------------------------------------------------------------
def _perturb(v: Any) -> tuple[bool, Any]:
    if isinstance(v, bool):
        return True, not v
    if isinstance(v, (int, np.integer)):
        return True, int(v) * 2 if v else 1
    if isinstance(v, (float, np.floating)) and math.isfinite(float(v)):
        return True, float(v) * 2.0 if v else 1.0
    return False, None


def check_t1b(gm: Any, kit: KitConfig) -> CheckResult:
    """Every GameConfig field that new_state reads must be cls='data'
    (records store spec, seed and moves, and data_hash covers the data
    fields only)."""
    t0 = time.monotonic()
    base = gm.config_cls()
    fields = [f for f in dataclasses.fields(base) if knob_meta(f).cls != "data"]
    stats: dict[str, Any] = {"fields_checked": 0, "skipped": []}
    fails = _Fails()
    if not fields:
        stats["seconds"] = round(time.monotonic() - t0, 2)
        return CheckResult("T1b", True, "no non-data GameConfig fields", stats)
    games = _random_games(gm, kit, "T1b", _small(kit, 4))
    ref = [(job, rec, _trajectory(gm, job.spec, _seed_of(rec), rec["moves"], base,
                                  encode=False)) for job, rec in games]
    for f in fields:
        ok, new = _perturb(getattr(base, f.name))
        if not ok:
            stats["skipped"].append(f"{f.name} (not numeric / bool)")
            continue
        try:
            cfg = dataclasses.replace(base, **{f.name: new})
        except Exception as exc:  # noqa: BLE001 -- config validation refused the value
            stats["skipped"].append(f"{f.name} ({type(exc).__name__} for {new!r})")
            continue
        stats["fields_checked"] += 1
        for job, rec, want in ref:
            try:
                got = _trajectory(gm, job.spec, _seed_of(rec), rec["moves"], cfg,
                                  encode=False)
                d = _first_diff(want, got)
            except Exception as exc:  # noqa: BLE001 -- any divergence counts
                d = f"{type(exc).__name__}: {exc}"
            if d:
                fails.add(f"T1b data-hash rule: new_state reads cfg.{f.name}, which records "
                          f"do not store: mark it cls='data' or move it into the spec "
                          f"[{F01}]. With {f.name}={new!r} the replay of "
                          f"{_where(job.spec, _seed_of(rec))} diverged: {d}")
                break
    stats["seconds"] = round(time.monotonic() - t0, 2)
    return fails.result("T1b", stats)


# ---------------------------------------------------------------------------
# T2 replay determinism, C-rng, C-moves
# ---------------------------------------------------------------------------
def _source_files(gm: Any) -> list[str]:
    files: list[str] = []
    for obj in (gm.new_state, type(gm.encoder)):
        mod = sys.modules.get(getattr(obj, "__module__", "") or "")
        f = getattr(mod, "__file__", None)
        if f and f not in files:
            files.append(f)
    return files


def _with_global_seed(seed: int, fn: Callable[[], Any]) -> Any:
    """Run fn with numpy's legacy GLOBAL RandomState seeded to `seed`, then
    restore it. T2 perturbs the global state on purpose to prove the game
    never reads it; the kit never DRAWS from it. These three calls are the
    named whitelist entry in tests/unit/core/test_rng.py
    (GLOBAL_RANDOM_WHITELIST)."""
    saved = np.random.get_state()
    np.random.seed(seed)
    try:
        return fn()
    finally:
        np.random.set_state(saved)


def check_t2(gm: Any, kit: KitConfig) -> CheckResult:
    t0 = time.monotonic()
    fails = _Fails()
    hits = []
    for f in _source_files(gm):
        hits += check_no_global_random(f)
    for h in hits:
        fails.add(f"T2 C-rng: global randomness in the game's source: {h}; draw from "
                  f"state.rng_for(purpose) streams [{F01} C-rng]")
    n = _small(kit, 20)
    a = _with_global_seed(12345, lambda: _random_games(gm, kit, "T2", n))
    b = _with_global_seed(54321, lambda: _random_games(gm, kit, "T2", n))
    for (job, ra), (_, rb) in zip(a, b):
        same = ra["moves"] == rb["moves"] and _canon(ra["returns"]) == _canon(rb["returns"]) \
            and _canon(ra.get("raw_outcome")) == _canon(rb.get("raw_outcome"))
        if not same:
            fails.add(f"T2 C-rng: the same (spec, seed, agents' rng) gave different records "
                      f"under a different GLOBAL np.random / random seed; "
                      f"{_where(job.spec, job.seeds.engine)} [{F01} C-rng]")
    n_dec = n_moves = 0
    for job, rec in a:
        seed = _seed_of(rec)
        try:
            ta = _with_global_seed(1, lambda: _trajectory(gm, job.spec, seed, rec["moves"]))
            tb = _with_global_seed(2, lambda: _trajectory(gm, job.spec, seed, rec["moves"]))
        except BgrlError as exc:
            fails.add(f"T2 C-rng: replaying the recorded moves failed: {exc}; "
                      f"{_where(job.spec, seed)} [{F01} C-rng]")
            continue
        d = _first_diff(ta, tb)
        if d:
            fails.add(f"T2 C-rng: two replays of (spec, seed, moves) differ at {d}; "
                      f"{_where(job.spec, seed)} [{F01} C-rng]")
        n_dec += len(ta) - 1
        # C-moves: every legal move JSON round-trips
        for ply, state in enumerate(_replay_states(gm, job.spec, seed, rec["moves"])):
            seen: dict[str, Any] = {}
            for m in state.legal_moves():
                n_moves += 1
                try:
                    back = move_from_json(json.loads(json.dumps(move_to_json(m))))
                except (TypeError, ValueError) as exc:
                    fails.add(f"T2 C-moves: legal move {m!r} has no JSON form ({exc}); "
                              f"moves are nested tuples/lists of int/str/bool "
                              f"{_where(job.spec, seed, ply)} [{F01} C-moves]")
                    continue
                k = move_key(m)
                if move_key(back) != k:
                    fails.add(f"T2 C-moves: move {m!r} does not round-trip through JSON "
                              f"(got {back!r}) {_where(job.spec, seed, ply)} "
                              f"[{F01} C-moves]")
                if k in seen:
                    fails.add(f"T2 C-moves: legal moves {seen[k]!r} and {m!r} have the same "
                              f"JSON form {k}, so records cannot tell them apart "
                              f"{_where(job.spec, seed, ply)} [{F01} C-moves]")
                seen[k] = m
    stats = {"games": len(a), "decisions": n_dec, "moves_checked": n_moves,
             "files_scanned": len(_source_files(gm)),
             "seconds": round(time.monotonic() - t0, 2)}
    return fails.result("T2", stats)


def _replay_states(gm: Any, spec: dict, seed: int, moves: Any, *, last: bool = False):
    """States before every recorded move; with `last`, also the state after
    the final move when it is a decision (fixture positions)."""
    for state, _, _ in replay(gm, spec, seed, moves):
        yield state
    if last:
        end = replay_to(gm, spec, seed, moves)
        if not end.is_terminal() and int(end.current_player) != CHANCE_PLAYER:
            yield end


def _is_fixture(rec: dict) -> bool:
    return rec["meta"].get("fixture") is not None


# ---------------------------------------------------------------------------
# T3 clone
# ---------------------------------------------------------------------------
def _apply_recorded(state: Any, move: Any) -> None:
    state.apply(validate_move(state, move, agent_id="replay"))


def check_t3(gm: Any, kit: KitConfig) -> CheckResult:
    t0 = time.monotonic()
    fails = _Fails()
    rng = _rng(kit, "T3", "plies")
    games = _random_games(gm, kit, "T3", _small(kit, 10))
    n_points = 0
    for job, rec in games:
        seed = _seed_of(rec)
        moves = decode_moves(rec["moves"])
        if not moves:
            continue
        ks = rng.choice(len(moves), size=min(2, len(moves)), replace=False)
        for k in sorted(int(x) for x in ks):
            n_points += 1
            where = _where(job.spec, seed, k)
            state = replay_to(gm, job.spec, seed, moves, upto=k)
            players = range(int(state.num_players))
            before = _snap(gm, state, players)
            try:
                c = state.clone()
                rec_key = move_key(moves[k][1])
                legal = list(c.legal_moves())
                other = [m for m in legal if move_key(m) != rec_key] or legal
                c.apply(other[int(rng.integers(len(other)))])
                for _ in range(100_000):        # play the clone out
                    if c.is_terminal():
                        break
                    lm = list(c.legal_moves())
                    c.apply(lm[int(rng.integers(len(lm)))])
            except Exception as exc:  # noqa: BLE001
                fails.add(f"T3 C-clone: playing a clone raised {type(exc).__name__}: {exc}; "
                          f"{where} [{F01} C-clone]")
                continue
            d = _diff(before, _snap(gm, state, players))
            if d:
                fails.add(f"T3 C-clone: applying moves to a clone changed the ORIGINAL "
                          f"({d}); clone() must copy every mutable container "
                          f"{where} [{F01} C-clone]")
                continue
            c2 = state.clone()
            for j in range(k, len(moves) + 1):
                d = _diff(_snap(gm, state, players), _snap(gm, c2, players))
                if d:
                    fails.add(f"T3 C-clone: clone is not an exact copy: after replaying the "
                              f"same moves to both, ply {j} differs ({d}); clone() must "
                              f"copy all state including rng streams "
                              f"{where} [{F01} C-clone]")
                    break
                if j == len(moves):
                    break
                try:
                    _apply_recorded(state, moves[j][1])
                    _apply_recorded(c2, moves[j][1])
                except BgrlError as exc:
                    fails.add(f"T3 C-clone: replaying recorded move {j} on the original or "
                              f"its clone failed: {exc} {where} [{F01} C-clone]")
                    break
    stats = {"games": len(games), "clone_points": n_points,
             "seconds": round(time.monotonic() - t0, 2)}
    return fails.result("T3", stats)


# ---------------------------------------------------------------------------
# T4 cells
# ---------------------------------------------------------------------------
_G_INJ = ("guideline: collapse equivalent moves into one canonical move; choose the members "
          "of a subset one at a time in canonical order")
_G_MAP = "guideline: move_to_cell gives each legal move one cell inside its head"


def check_t4(gm: Any, kit: KitConfig) -> CheckResult:
    t0 = time.monotonic()
    fails = _Fails()
    enc = gm.encoder
    actions = enc.actions
    fast = getattr(enc, "legal_cells", None)
    games = _random_games(gm, kit, "T4", _small(kit, 20)) + _fixture_games(gm)
    n_dec = 0
    for job, rec in games:
        seed = _seed_of(rec)
        for ply, state in enumerate(_replay_states(gm, job.spec, seed, rec["moves"],
                                                   last=_is_fixture(rec))):
            n_dec += 1
            p = int(state.current_player)
            where = _where(job.spec, seed, ply)
            moves = list(state.legal_moves())
            try:
                head, flat = cells_for(enc, state, p, moves)
            except EngineError as exc:
                fails.add(f"T4 cells: {exc} {where} [{F01} {_G_INJ}]")
                continue
            except BgrlError as exc:
                fails.add(f"T4 cells: move_to_cell failed: {exc} {where} [{F01} {_G_MAP}]")
                continue
            try:
                obs = observe(gm, state, p)
            except BgrlError as exc:
                fails.add(f"T4 cells: observe() failed: {exc} {where} [{F01} {_G_INJ}]")
                continue
            if fast is not None and (not np.array_equal(obs.cell_head, head)
                                     or not np.array_equal(obs.cell_flat, flat)):
                fails.add(f"T4 cells: encoder.legal_cells fast path != move_to_cell over "
                          f"legal_moves() (aligned with legal_moves() order) {where} "
                          f"[{F01}: legal_cells]")
                continue
            try:
                derived = legal_masks(actions, obs.sizes, head, flat)
            except BgrlError as exc:
                fails.add(f"T4 cells: cell out of range: {exc} {where} [{F01} {_G_MAP}]")
                continue
            pop = sum(int(np.count_nonzero(m)) for m in obs.legal.values())
            if pop != len(moves) or any(not np.array_equal(derived[h], obs.legal[h])
                                        for h in derived):
                fails.add(f"T4 masks: legal masks (popcount {pop}) != cells of the "
                          f"{len(moves)} legal moves {where} [{F01} {_G_MAP}]")
                continue
            total = max(pop, 1)
            uni = {h: m.astype(np.float64) / total for h, m in obs.legal.items()}
            pi = infoset_policy(uni, head, flat, 1.0, actions=actions)
            if abs(float(pi.sum()) - 1.0) > 1e-12 or not np.all(pi > 0):
                fails.add(f"T4 infoset_policy(uniform priors) sums to {float(pi.sum())!r} "
                          f"(must be 1 within 1e-12, all positive) {where} [{F01} {_G_MAP}]")
                continue
            for i in range(len(moves)):
                oh = onehot(actions, obs.sizes, (int(head[i]), int(flat[i])))
                got = decode(oh, head, flat, actions=actions)
                want = np.zeros(len(moves))
                want[i] = 1.0
                if not np.array_equal(got, want):
                    fails.add(f"T4 decode(onehot(cell of move {i})) does not select exactly "
                              f"move {moves[i]!r} {where} [{F01} {_G_INJ}]")
                    break
    stats = {"games": len(games), "decisions": n_dec, "fast_path": fast is not None,
             "seconds": round(time.monotonic() - t0, 2)}
    return fails.result("T4", stats)


# ---------------------------------------------------------------------------
# T5 schema
# ---------------------------------------------------------------------------
_HASH_PROBE = (
    "import json, sys; sys.path[:0] = json.loads(sys.argv[2]);"
    "from bgrl.core.game import load_game; from bgrl.core.schema import schema_hash;"
    "gm = load_game(sys.argv[1]); e = gm.encoder;"
    "print(schema_hash(e.schema, e.actions, e.encoder_version))")


def _import_root(module: str) -> str | None:
    mod = sys.modules.get(module)
    f = getattr(mod, "__file__", None)
    if not f:
        return None
    root = os.path.dirname(os.path.abspath(f))
    depth = module.count(".") + (1 if os.path.basename(f) == "__init__.py" else 0)
    for _ in range(depth):
        root = os.path.dirname(root)
    return root


def _game_module_path(gm: Any) -> tuple[str | None, str | None]:
    """('module:attr', import root) of gm, or (None, None) if gm is not
    bound to a module attribute."""
    p = game_path(gm)
    if ":" not in p:
        return None, None
    return p, _import_root(p.split(":")[0])


def _subprocess_hash(path: str, root: str | None) -> str:
    paths = [root] if root else []
    import bgrl
    paths.append(os.path.dirname(os.path.dirname(os.path.abspath(bgrl.__file__))))
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    proc = subprocess.run([sys.executable, "-I", "-c", _HASH_PROBE, path, json.dumps(paths)],
                          capture_output=True, text=True, timeout=120, env=env)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[-500:])
    return proc.stdout.strip().splitlines()[-1]


def _check_item(gm: Any, item: dict, view: str) -> str | None:
    schema = gm.encoder.schema
    try:
        validate_item(schema, item, view=view)
    except BgrlError as exc:
        return f"validate_item: {exc}"
    for t in schema.tensors_for(view):
        a = np.asarray(item[t.name])
        if a.dtype != np.dtype(t.dtype):
            return f"tensor {t.name!r} has dtype {a.dtype}, schema says {t.dtype}"
    return None


def _wire_games(gm: Any, kit: KitConfig) -> list[tuple[_Job, dict, list]]:
    """Uniform-NN mirror games (every seat logged), with the encodings each
    decision actually logged (ActInfo.obs) captured in order."""
    jobs, sinks = [], []
    for i, (fam, spec) in enumerate(_specs(gm, kit, "T5w", _small(kit, 5), 1)):
        sink: list = []
        agent = _Wrap(NNAgent(gm, _UNIFORM_MODEL), after=lambda info, s=sink: s.append(
            None if info is None or info.obs is None
            else {k: np.array(v, copy=True) for k, v in info.obs.enc.items()}))
        seats = SeatAssignment.mirror(agent, gm.num_players(spec))
        jobs.append(_Job(fam, spec, _seeds(kit, "T5w", i), seats, i))
        sinks.append(sink)
    played, _ = _play(gm, jobs)
    return [(job, rec, sinks[job.idx]) for job, rec in played]


def _records_equal(a: dict, b: dict) -> str | None:
    if _canon(a.get("meta")) != _canon(b.get("meta")):
        return "meta differs"
    if a.get("moves") != b.get("moves"):
        return "moves differ"
    for blk in ("returns", "static", "steps", "bootstrap", "raw_outcome"):
        x, y = a.get(blk), b.get(blk)
        if (x is None) != (y is None):
            return f"block {blk!r} present on one side only"
        if x is None:
            continue
        if sorted(x) != sorted(y):
            return f"block {blk!r} keys differ: {sorted(set(x) ^ set(y))}"
        for k in x:
            if not _same_arr(x[k], y[k]):
                return f"{blk}[{k!r}] not bit-exact after the round trip"
    return None


def check_t5(gm: Any, kit: KitConfig) -> CheckResult:
    t0 = time.monotonic()
    fails = _Fails()
    schema = gm.encoder.schema
    statics = [t.name for t in schema.tensors if t.static]
    views = _views(gm)
    # (1) validate_item, dtypes and static tensors over every seat and view
    games = _random_games(gm, kit, "T5", _small(kit, 10))
    n_items = 0
    for job, rec in games:
        seed = _seed_of(rec)
        first: dict[str, tuple[np.ndarray, str]] = {}
        bad_static: set[str] = set()
        for ply, state in enumerate(_replay_states(gm, job.spec, seed, rec["moves"])):
            where = _where(job.spec, seed, ply)
            for q in range(int(state.num_players)):
                for view in views:
                    n_items += 1
                    try:
                        item = gm.encoder.encode(state, q, view)
                    except Exception as exc:  # noqa: BLE001
                        fails.add(f"T5 schema: encode(state, {q}, {view!r}) raised "
                                  f"{type(exc).__name__}: {exc} {where} [{F01}: encoder]")
                        continue
                    err = _check_item(gm, item, view)
                    if err:
                        fails.add(f"T5 schema: {err} (player {q}, view {view!r}) {where} "
                                  f"[{F01}: TensorSchema]")
                        continue
                    for name in statics:
                        a = np.asarray(item[name])
                        if name not in first:
                            first[name] = (a, f"ply {ply} player {q} view {view!r}")
                        elif name not in bad_static and not _same_arr(first[name][0], a):
                            bad_static.add(name)
                            fails.add(f"T5 static: tensor {name!r} is declared static but "
                                      f"changed (first seen at {first[name][1]}, differs at "
                                      f"ply {ply} player {q} view {view!r}); static means "
                                      f"constant for the whole game AND across players: "
                                      f"drop static=True or move the varying part "
                                      f"{_where(job.spec, seed)} [{F01}: TensorSchema]")
    # (2) wire round trip, bit-exact, and stored encodings == logged ones
    n_wire = n_abandoned = 0
    first_abandon = ""
    h = schema_hash(schema, gm.encoder.actions, gm.encoder.encoder_version)
    path, root = _game_module_path(gm)
    with tempfile.TemporaryDirectory(prefix="bgrl-conf-") as tmp:
        for job, rec, logged in _wire_games(gm, kit):
            if rec["meta"].get("abandoned"):
                n_abandoned += 1
                first_abandon = first_abandon or str(rec["meta"].get("error"))
                continue
            where = _where(job.spec, _seed_of(rec))
            try:
                hdr = make_header(game=path or gm.name,
                                  encoder_version=gm.encoder.encoder_version,
                                  schema_hash=h, data_hash="0" * 64, full_hash="0" * 64,
                                  config_segment=0, generator="conformance",
                                  run_id="conformance", round=job.idx, streams=gm.streams,
                                  phases=gm.phases)
                shard = os.path.join(tmp, f"shard_{job.idx:06d}.bgrl.gz")
                with ShardWriter(shard, hdr) as w:
                    w.append(to_wire(rec))
                back = ShardReader(shard, expect={"schema_hash": h}, schema=schema).read_all()
                got = from_wire(back[0], schema=schema)
            except BgrlError as exc:
                fails.add(f"T5 wire: round trip failed: {exc} {where} [{F01}: records]")
                continue
            n_wire += 1
            d = _records_equal(to_wire(rec), got)
            if d:
                fails.add(f"T5 wire: to_wire -> ShardWriter -> ShardReader -> from_wire is not "
                          f"bit-exact: {d} {where} [{F01}: records]")
                continue
            T = int(got["steps"]["player"].shape[0])
            if T != len(logged):
                fails.add(f"T5 wire: {T} stored steps for {len(logged)} logged decisions "
                          f"{where} [{F01}: records]")
                continue
            for t in range(T):
                v = step_view(got, t)
                enc = logged[t] or {}
                bad = [n for n, a in enc.items()
                       if n in v["enc"] and not np.array_equal(
                           np.asarray(v["enc"][n]).astype(schema.tensor(n).disk_dtype),
                           np.asarray(a).astype(schema.tensor(n).disk_dtype))]
                missing = sorted(set(enc) - set(v["enc"]))
                if bad or missing:
                    fails.add(f"T5 wire: stored step {t} != the logged encoding cast to the "
                              f"store dtype (tensors {bad or missing}); a static or dedup "
                              f"tensor that changes is stored wrong {where} "
                              f"[{F01}: store_dtype / static]")
                    break
    # (3) schema_hash stable across processes
    hash_note = ""
    if path is None:
        hash_note = "schema_hash cross-process check skipped (game not bound to module:attr)"
    else:
        try:
            other = _subprocess_hash(path, root)
            if other != h:
                fails.add(f"T5 schema_hash differs across processes ({h[:16]} here, "
                          f"{other[:16]} in a fresh interpreter): the schema / actions / "
                          f"encoder_version must not depend on runtime state (set order, "
                          f"id(), env) [{F01}: TensorSchema]")
        except Exception as exc:  # noqa: BLE001
            fails.add(f"T5 schema_hash: computing it in a fresh interpreter failed for "
                      f"{path}: {exc}")
    notes = [hash_note] if hash_note else []
    if n_abandoned:
        notes.append(f"wire round trip skipped {n_abandoned} abandoned game(s) (their "
                     f"failure is T1/T4's; first: {first_abandon[:200]})")
    stats = {"games": len(games), "items": n_items, "static_tensors": len(statics),
             "wire_records": n_wire, "wire_abandoned": n_abandoned,
             "schema_hash": h[:16], "seconds": round(time.monotonic() - t0, 2)}
    return fails.result("T5", stats, "; ".join(notes))


# ---------------------------------------------------------------------------
# T8 import layering
# ---------------------------------------------------------------------------
def check_t8(gm: Any, kit: KitConfig) -> CheckResult:
    from bgrl.testing.layering import GAME_FORBIDDEN, check_module
    t0 = time.monotonic()
    path, root = _game_module_path(gm)
    module = path.split(":")[0] if path else getattr(gm.new_state, "__module__", None)
    if module is None:
        return CheckResult("T8", False, "T8: cannot tell which module defines the game")
    if root is None:
        root = _import_root(module)
    try:
        violations = check_module(module, GAME_FORBIDDEN, [root] if root else None)
    except ImportError as exc:
        return CheckResult("T8", False, f"T8: importing {module} in a fresh interpreter "
                                        f"failed: {exc}")
    fails = _Fails()
    for v in violations:
        fails.add(f"T8 layering: importing {module} pulls in {v.imported} at module scope "
                  f"(forbidden: {v.rule}); import it lazily inside the function that needs "
                  f"it [{F01}: layering, docs/contributing/README.md]")
    return fails.result("T8", {"module": module,
                               "seconds": round(time.monotonic() - t0, 2)})


# ---------------------------------------------------------------------------
# helpers shared by T6-T13
# ---------------------------------------------------------------------------
_PLIES = 12                    # decisions examined per game (T6, T7, T9, T12, T13)
_PLAYOUT_CAP = 10_000          # plies of a random playout from a resampled state
_NN_HOOK_MODULES = ("bgrl.nn.testing", "bgrl.testing.conformance_nn")


def _chosen_plies(rng: np.random.Generator, n: int, k: int = _PLIES) -> set[int]:
    if n <= k:
        return set(range(n))
    return {int(x) for x in rng.choice(n, size=k, replace=False)}


class _Point:
    """One decision of a recorded game: `state` is the LIVE replay state
    (read only); fresh() rebuilds an independent copy by replay, so a
    resample_hidden() that mutates its input (e.g. through a clone() that
    shares containers, T3's finding) cannot corrupt the walk."""

    def __init__(self, gm: Any, job: _Job, seed: int, moves: list, ply: int, state: Any):
        self.gm, self.job, self.seed, self.moves, self.ply = gm, job, seed, moves, ply
        self.state = state

    def fresh(self) -> Any:
        return replay_to(self.gm, self.job.spec, self.seed, self.moves, upto=self.ply)

    @property
    def where(self) -> str:
        return _where(self.job.spec, self.seed, self.ply)


def _decision_states(gm: Any, kit: KitConfig, purpose: str, n_gen: int):
    """(_Point, chosen) at every decision of RandomBot games; `chosen`
    marks up to _PLIES sampled decisions per game."""
    rng = _rng(kit, purpose, "plies")
    for job, rec in _random_games(gm, kit, purpose, n_gen) + _fixture_games(gm):
        if rec["meta"].get("abandoned"):
            continue                       # T1's failure, not ours
        seed = _seed_of(rec)
        moves = decode_moves(rec["moves"])
        fx = _is_fixture(rec)              # fixtures: every position, the final one too
        pick = set(range(len(moves) + 1)) if fx else _chosen_plies(rng, len(moves))
        for ply, state in enumerate(_replay_states(gm, job.spec, seed, moves, last=fx)):
            yield _Point(gm, job, seed, moves, ply, state), ply in pick


def _infoset(gm: Any, state: Any, q: int, view: str = "infoset") -> dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in gm.encoder.encode(state, int(q), view).items()}


def _enc_diff(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> str | None:
    if set(a) != set(b):
        return f"tensor names differ: {sorted(set(a) ^ set(b))}"
    for k in a:
        if not _same_arr(a[k], b[k]):
            return f"tensor {k!r} differs"
    return None


def _public(state: Any) -> tuple:
    term = bool(state.is_terminal())
    return (term, int(state.num_players), int(state.turn), str(state.phase),
            None if term else int(state.current_player))


def _playout(gm: Any, state: Any, rng: np.random.Generator) -> str | None:
    """Random moves from `state` (mutated) to a terminal; the problem as
    text, or None. Stops quietly at _PLAYOUT_CAP plies or is_truncated()."""
    try:
        for _ in range(_PLAYOUT_CAP):
            if state.is_terminal():
                check_returns(gm, state.returns(), int(state.num_players))
                return None
            trunc = getattr(state, "is_truncated", None)
            if callable(trunc) and trunc():
                return None
            if state.current_player == CHANCE_PLAYER:
                return "a resampled state stopped at an explicit chance node"
            legal = list(state.legal_moves())
            if not legal:
                return "legal_moves() is empty at a non-terminal state (C-legal)"
            state.apply(legal[int(rng.integers(len(legal)))])
    except Exception as exc:  # noqa: BLE001 -- any engine failure is the finding
        return f"{type(exc).__name__}: {exc}"
    return None


def _sim_phases(gm: Any) -> tuple[str, ...]:
    """GameModule.simultaneous_phases, default ()."""
    return tuple(getattr(gm, "simultaneous_phases", ()) or ())


def _drive(gen: Any, fwd: Callable) -> Any:
    """Run one agent decision generator in-process (uniform NN forward)."""
    done, v = _start(gen)
    while not done:
        done, v = _send(gen, _serve([(0, list(v))], fwd)[0])
    return v


def _nn_hook(name: str) -> tuple[Callable | None, str]:
    """The model-level hook `name` from bgrl.nn (imported lazily: bgrl.nn
    pulls in torch, which this module never imports at module scope).
    (None, why) when no provider is importable."""
    for mod in _NN_HOOK_MODULES:
        try:
            m = importlib.import_module(mod)
        except ModuleNotFoundError as exc:
            if exc.name and (mod == exc.name or mod.startswith(exc.name + ".")):
                continue                   # the provider module does not exist
            if exc.name == "torch":
                return None, "torch is not installed (core-only environment)"
            raise
        fn = getattr(m, name, None)
        if callable(fn):
            return fn, mod
    return None, f"{name} not provided by {' / '.join(_NN_HOOK_MODULES)} yet"


def _run_nn_hook(gm: Any, name: str, check: str, fails: _Fails, stats: dict) -> str:
    """Model part of T7 / T13: runs on the model the game TRAINS (its
    defaults['model.builder'], default the reference trunk)
    whenever the hook is importable. Contract: hook(gm) passes by
    returning None / True / an object with .passed True; fails by raising,
    returning False, a message str, or an object with .passed False
    (.details used)."""
    try:
        fn, where = _nn_hook(name)
    except Exception as exc:  # noqa: BLE001 -- a broken provider is a finding
        fails.add(f"{check} model part: importing the {name} provider failed: "
                  f"{type(exc).__name__}: {exc}")
        stats["model_part"] = "error"
        return ""
    if fn is None:
        stats["model_part"] = "skipped"
        return f"model part skipped ({where})"
    try:
        res = fn(gm)
    except Exception as exc:  # noqa: BLE001
        fails.add(f"{check} model part: {where}.{name}(gm) failed: "
                  f"{type(exc).__name__}: {exc}")
        stats["model_part"] = "failed"
        return ""
    ok, msg = True, ""
    if res is False:
        ok = False
    elif isinstance(res, str):
        ok, msg = False, res
    elif isinstance(res, (list, tuple)):     # bgrl.nn.testing: failure messages
        ok, msg = not res, "; ".join(str(x) for x in res[:_MAX_FAILS])
    elif res is not None and res is not True and hasattr(res, "passed"):
        ok, msg = bool(res.passed), str(getattr(res, "details", "") or "")
    if not ok:
        fails.add(f"{check} model part: {where}.{name}(gm) reported a failure: {msg}")
    stats["model_part"] = "passed" if ok else "failed"
    return ""


def _na(name: str, why: str, t0: float) -> CheckResult:
    return CheckResult(name, True, f"not applicable: {why}",
                       {"applicable": False, "seconds": round(time.monotonic() - t0, 2)})


# ---------------------------------------------------------------------------
# T6 C-info
# ---------------------------------------------------------------------------
def _stream_states(state: Any) -> dict[str, str]:
    return {k: _canon(g.bit_generator.state) for k, g in state._streams.items()}


class _ChanceStreams:
    """T6 sub-check for has_chance games on core.rng.RngStreams: a playout of
    a resampled clone must not draw from a stream that still equals the
    original's, or planners see the real future. Streams the playout never
    draws from (a setup shuffle) may stay. A WARNING: the kit cannot see
    chance that an engine keeps elsewhere, so it proves nothing for those."""

    def __init__(self, gm: Any) -> None:
        self.on = bool(gm.has_chance)
        self.n = 0
        self.kept: dict[str, str] = {}          # purpose -> first place seen

    def playout(self, gm: Any, state: Any, r: Any, rng: np.random.Generator,
                where: str) -> str | None:
        """_playout(gm, r, rng), watching r's streams."""
        if not (self.on and isinstance(state, RngStreams) and isinstance(r, RngStreams)):
            return _playout(gm, r, rng)
        orig, start = _stream_states(state), _stream_states(r)
        same_seed = r._rng_seed == state._rng_seed
        err = _playout(gm, r, rng)
        self.n += 1
        for p, end in _stream_states(r).items():
            # a stream first used in the playout derives from the seed
            same = start[p] == orig.get(p) if p in start else same_seed and p not in orig
            if same and end != start.get(p):
                self.kept.setdefault(p, where)
        return err

    def note(self) -> str:
        if not self.kept:
            return ""
        return (f"WARNING: after resample_hidden, play still draws from the ORIGINAL game's "
                f"rng streams {sorted(self.kept)} (first at {next(iter(self.kept.values()))}), "
                f"so planners see the real future: call reseed(rng) on the clone "
                f"(core.rng.RngStreams) [{F01} C-info]")


def _t6_chance_only(gm: Any, kit: KitConfig, t0: float) -> CheckResult:
    """T6 of a perfect-information has_chance game: only the streams (planners
    search resample_hidden there too, core.game.planning_state)."""
    res = _na("T6", "hidden_info=False", t0)
    streams = _ChanceStreams(gm)
    rng, play_rng = _rng(kit, "T6", "resample"), _rng(kit, "T6", "playout")
    notes = [res.details]
    for pt, chosen in _decision_states(gm, kit, "T6", 2):
        if not chosen:
            continue
        state = pt.fresh()
        if not isinstance(state, RngStreams) or not hasattr(state, "resample_hidden"):
            break
        if state.is_terminal():
            continue
        q = int(state.current_player)
        try:
            r = state.resample_hidden(q, rng)
        except Exception as exc:  # noqa: BLE001 -- T6 is a warning for these games
            notes.append(f"WARNING: resample_hidden({q}, rng) raised {type(exc).__name__}: "
                         f"{exc} {pt.where}")
            break
        streams.playout(gm, state, r, play_rng, pt.where)
    if streams.kept:
        notes.append(streams.note())
    res.details = "; ".join(notes)
    res.stats.update({"stream_playouts": streams.n, "streams_kept": sorted(streams.kept),
                      "seconds": round(time.monotonic() - t0, 2)})
    return res


def check_t6(gm: Any, kit: KitConfig) -> CheckResult:
    """C-info: r = state.resample_hidden(q, rng) keeps q's
    infoset encoding, the public position and (for the mover) the legal
    moves, leaves the original untouched, and plays out to a valid
    terminal. Encodings at decisions in a declared simultaneous phase are
    T10's (pending-choice invariance), so each leak fails one check.
    has_chance games also get the _ChanceStreams warning."""
    t0 = time.monotonic()
    if not gm.hidden_info:
        return _t6_chance_only(gm, kit, t0) if gm.has_chance else \
            _na("T6", "hidden_info=False", t0)
    streams = _ChanceStreams(gm)
    fails = _Fails()
    sim = set(_sim_phases(gm))
    rng = _rng(kit, "T6", "resample")
    play_rng = _rng(kit, "T6", "playout")
    n_points = n_enc = n_sim = n_playouts = 0
    contract = f"[{F01} C-info]"
    for pt, chosen in _decision_states(gm, kit, "T6", _small(kit, 10)):
        if not chosen:
            continue
        where = pt.where
        state = pt.fresh()
        fn = getattr(state, "resample_hidden", None)
        if fn is None:
            fails.add(f"T6 C-info: the game declares hidden_info=True but its state has no "
                      f"resample_hidden(player, rng) {contract}")
            break
        n_points += 1
        n = int(state.num_players)
        before = _snap(gm, state, range(n))
        mover = int(state.current_player)
        legal = [move_key(m) for m in state.legal_moves()]
        for q in range(n):
            try:
                r = fn(q, rng)
            except Exception as exc:  # noqa: BLE001
                fails.add(f"T6 C-info: resample_hidden({q}, rng) raised "
                          f"{type(exc).__name__}: {exc} {where} {contract}")
                continue
            if r is state:
                fails.add(f"T6 C-info: resample_hidden({q}, rng) returned the state itself; "
                          f"it must return a NEW state (resample a clone) {where} {contract}")
                continue
            if _public(r) != _public(state):
                fails.add(f"T6 C-info: resample_hidden({q}, rng) changed the public position "
                          f"(terminal, num_players, turn, phase, current_player): "
                          f"{_public(state)} -> {_public(r)} {where} {contract}")
                continue
            if q == mover and [move_key(m) for m in r.legal_moves()] != legal:
                fails.add(f"T6 C-info: legal moves of the player to move ({q}) differ on "
                          f"resample_hidden({q}, rng): legal moves must follow from the "
                          f"player's own information {where} {contract}")
            if str(state.phase) in sim:
                n_sim += 1                 # T10 compares encodings here
            else:
                n_enc += 1
                d = _enc_diff(_infoset(gm, state, q), _infoset(gm, r, q))
                if d:
                    fails.add(f"T6 C-info: encode(state, {q}, 'infoset') != encode("
                              f"resample_hidden({q}, rng), {q}, 'infoset') ({d}): the "
                              f"infoset view shows something resample_hidden redraws, i.e. "
                              f"hidden information leaks into the encoding {where} {contract}")
            err = streams.playout(gm, state, r, play_rng, where)
            n_playouts += 1
            if err:
                fails.add(f"T6 C-info: playing random moves from resample_hidden({q}, rng) to "
                          f"a terminal failed ({err}): the resampled state breaks the game's "
                          f"invariants {where} {contract}")
        d = _diff(before, _snap(gm, state, range(n)))
        if d:
            fails.add(f"T6 C-info: resample_hidden() changed the ORIGINAL state ({d}); "
                      f"resample a clone, and make clone() copy every mutable container "
                      f"(T3 C-clone) {where} {contract}")
    stats = {"points": n_points, "encodings_compared": n_enc, "sim_phase_deferred": n_sim,
             "playouts": n_playouts, "seconds": round(time.monotonic() - t0, 2)}
    if gm.has_chance:
        stats.update({"stream_playouts": streams.n, "streams_kept": sorted(streams.kept)})
    notes = [f"{n_sim} encoding comparisons in simultaneous phases deferred to T10"
             if n_sim else "", streams.note()]
    return fails.result("T6", stats, "; ".join(x for x in notes if x))


# ---------------------------------------------------------------------------
# T7 padding invariance (core part + model hook)
# ---------------------------------------------------------------------------
def _cast_item(schema: Any, item: dict, view: str) -> dict[str, np.ndarray]:
    return {t.name: np.asarray(item[t.name]).astype(np.dtype(t.dtype), copy=False)
            for t in schema.tensors_for(view)}


def _emptied(schema: Any, item: dict, view: str) -> dict[str, np.ndarray]:
    """`item` with every ragged axis cut to size 0 (a size-0 item)."""
    out = {}
    for t in schema.tensors_for(view):
        a = np.asarray(item[t.name]).astype(np.dtype(t.dtype), copy=False)
        idx = tuple(slice(0, 0) if isinstance(d, str) else slice(None) for d in t.shape)
        out[t.name] = a[idx].copy()
    return out


def _t7_batch(gm: Any, entries: list[tuple], view: str) -> str | None:
    """collate one batch of (item, legal|None, cells|None); the first
    padding-invariance violation as text, or None."""
    schema, actions = gm.encoder.schema, gm.encoder.actions
    items = [e[0] for e in entries]
    with_legal = all(e[1] is not None for e in entries)
    legal = [e[1] for e in entries] if with_legal else None
    batch, sizes = collate(schema, items, view=view, legal=legal,
                           actions=actions if with_legal else None)
    back = unbatch(schema, batch, sizes)
    widths = {a: int(batch[f"{a}_mask"].shape[1]) for a in sizes}
    for a, w in widths.items():
        if w != max([MIN_WIDTH] + list(sizes[a])):
            return f"axis {a!r} padded to width {w}, expected max(sizes, {MIN_WIDTH})"
    for i, (item, leg, cells) in enumerate(entries):
        own = {a: int(v[i]) for a, v in sizes.items()}
        for a, n in own.items():
            m = batch[f"{a}_mask"][i]
            if int(m.sum()) != n or (n and not m[:n].all()):
                return f"item {i}: existence mask {a}_mask does not mark its {n} entries"
        for t in schema.tensors_for(view):
            want = item[t.name]
            got = back[i][t.name]
            if not _same_arr(want, got):
                return (f"item {i}: tensor {t.name!r} after collate -> unbatch differs "
                        f"(shape {np.asarray(want).shape} -> {np.asarray(got).shape})")
            pad = np.array(batch[t.name][i], copy=True)
            pad[tuple(slice(0, n) for n in want.shape)] = 0
            if np.any(pad):
                return f"item {i}: tensor {t.name!r} has non-zero padding"
        if leg is None:
            continue
        flat = {h: np.asarray(batch[f"legal:{h}"]) for h in (x.name for x in actions.heads)}
        sl = slice_back(actions, flat, sizes, i)
        for h, m in leg.items():
            if not np.array_equal(sl[h], np.asarray(m, dtype=bool).reshape(-1)):
                return f"item {i}: slice_back(legal:{h}) != the item's own legal mask"
        pop_item = sum(int(np.count_nonzero(m)) for m in leg.values())
        pop_batch = sum(int(np.count_nonzero(flat[h][i])) for h in flat)
        if pop_item != pop_batch:
            return f"item {i}: padded legal popcount {pop_batch} != the item's {pop_item}"
        for head, fl in cells or ():
            h = actions.heads[head].name
            pf = cell_to_padded_flat((head, fl), own, widths, actions)
            if not flat[h][i].reshape(-1)[pf]:
                return (f"item {i}: cell ({head}, {fl}) maps to padded position {pf} of "
                        f"head {h!r}, which is not legal in the batch")
    return None


def check_t7(gm: Any, kit: KitConfig) -> CheckResult:
    """PADDING INVARIANCE (core): collate([item]) -> unbatch / slice_back
    == item; random mixed-size batches incl. size-0 items and an all-empty
    batch (every ragged axis at width MIN_WIDTH). Model part: hook."""
    t0 = time.monotonic()
    fails = _Fails()
    schema = gm.encoder.schema
    ragged = bool(schema.axis_names)
    rng = _rng(kit, "T7", "batches")
    pools: dict[str, list[tuple]] = {v: [] for v in _views(gm)}
    n_unobservable = 0
    for pt, chosen in _decision_states(gm, kit, "T7", _small(kit, 6)):
        if not chosen:
            continue
        state = pt.state
        p = int(state.current_player)
        for view in pools:
            try:
                obs = observe(gm, state, p, view)
            except BgrlError:
                n_unobservable += 1        # T4 / T5 report why
                continue
            cells = [obs.cell(i) for i in range(len(obs.moves))]
            item = _cast_item(schema, obs.enc, view)
            pools[view].append((item, obs.legal if view == "infoset" else None,
                                cells if view == "infoset" else None))
            if ragged:
                empty = _emptied(schema, item, view)
                sz = {a: 0 for a in obs.sizes}
                leg = legal_masks(gm.encoder.actions, sz, np.zeros(0, np.int8),
                                  np.zeros(0, np.int32)) if view == "infoset" else None
                pools[view].append((empty, leg, [] if leg is not None else None))
    n_batches = n_items = 0
    for view, pool in pools.items():
        if not pool:
            continue
        batches = [[e] for e in pool]                       # each item alone
        order = [int(i) for i in rng.permutation(len(pool))]
        while order:                                        # random mixed batches
            k = int(rng.integers(2, 9))
            batches.append([pool[i] for i in order[:k]])
            order = order[k:]
        if ragged:                                          # all-empty batch
            empties = [e for e in pool if all(
                np.asarray(e[0][t.name]).shape[pos] == 0
                for t in schema.tensors_for(view)
                for pos, d in enumerate(t.shape) if isinstance(d, str))]
            if empties:
                batches.append(empties[:3])
        for b in batches:
            n_batches += 1
            n_items += len(b)
            try:
                err = _t7_batch(gm, b, view)
            except BgrlError as exc:
                err = f"{type(exc).__name__}: {exc}"
            if err:
                fails.add(f"T7 padding invariance (view {view!r}, batch of {len(b)}): {err} "
                          f"[{F01}: batching]")
    stats = {"batches": n_batches, "items": n_items, "ragged": ragged,
             "unobservable": n_unobservable}
    notes = [_run_nn_hook(gm, "check_padding_model", "T7", fails, stats)]
    if n_unobservable:
        notes.append(f"{n_unobservable} decision(s) skipped: observe() failed there (T4 / T5 "
                     f"report why)")
    stats["seconds"] = round(time.monotonic() - t0, 2)
    return fails.result("T7", stats, "; ".join(n for n in notes if n))


# ---------------------------------------------------------------------------
# T9 C-plan
# ---------------------------------------------------------------------------
def _planning_agents(gm: Any, kit: KitConfig, specs: Sequence[tuple[str, dict]]) -> list[Any]:
    """greedy1 / minimax (when the game supports them) and every registered
    bot flagged planning=True (on the agent or on its move function)."""
    out = [make_agent(gm, a) for a in _free_planners(gm, kit, specs)]
    for name in gm.bots:
        a = make_agent(gm, "bot:" + name)
        if getattr(a, "planning", False) or getattr(getattr(a, "fn", None), "planning", False):
            out.append(a)
    return out


def check_t9(gm: Any, kit: KitConfig) -> CheckResult:
    """C-plan: a planning bot returns the same move on the state and on
    state.resample_hidden(p, rng), given the same agent rng seed."""
    t0 = time.monotonic()
    if not gm.hidden_info:
        return _na("T9", "hidden_info=False", t0)
    specs = _specs(gm, kit, "T9", 1, 0) or _specs(gm, kit, "T9", 0, 1)
    agents = _planning_agents(gm, kit, specs)
    skip = kit.planning_bots == "skip"
    if not agents:
        return _na("T9", _SKIP_NOTE if skip else
                   "no planning bots (greedy1 needs heuristic_value)", t0)
    fails = _Fails()
    fwd = uniform_forward_for(gm)
    rng = _rng(kit, "T9", "resample")
    n_points = n_cmp = 0
    bad_agents: set[str] = set()
    for pt, chosen in _decision_states(gm, kit, "T9", _small(kit, 10)):
        if not chosen:
            continue
        if getattr(pt.state, "resample_hidden", None) is None:
            fails.add(f"T9 C-plan: hidden_info=True but the state has no resample_hidden(); "
                      f"planners cannot respect the infoset [{F01} C-plan]")
            break
        n_points += 1
        p = int(pt.state.current_player)
        where = pt.where
        state = pt.fresh()
        try:
            r = state.resample_hidden(p, rng)
        except Exception as exc:  # noqa: BLE001
            fails.add(f"T9 C-plan: resample_hidden({p}, rng) raised {exc!r} {where} (see T6)")
            continue
        for agent in agents:
            if agent.id in bad_agents:
                continue
            k = int(rng.integers(2 ** 31))
            try:
                ma, _ = _drive(decide(agent, state, p, np.random.Generator(np.random.PCG64(k))),
                               fwd)
                mb, _ = _drive(decide(agent, r, p, np.random.Generator(np.random.PCG64(k))),
                               fwd)
            except BgrlError as exc:
                fails.add(f"T9 C-plan: {agent.id} failed: {exc} {where}")
                bad_agents.add(agent.id)
                continue
            n_cmp += 1
            if move_key(ma) != move_key(mb):
                fails.add(f"T9 C-plan: {agent.id} chose {move_to_json(ma)!r} on the state "
                          f"but {move_to_json(mb)!r} on resample_hidden({p}, rng) with the same "
                          f"agent seed: the planner reads hidden state; search "
                          f"core.game.planning_state(gm, state, p, rng) (resample_hidden), never "
                          f"the raw state or a clone {where} [{F01} C-plan]")
    stats = {"planners": [a.id for a in agents], "points": n_points, "comparisons": n_cmp,
             "seconds": round(time.monotonic() - t0, 2)}
    if skip:
        stats["planning_bots"] = "skip"
    return fails.result("T9", stats, _SKIP_NOTE if skip else "")


# ---------------------------------------------------------------------------
# T10 C-sim
# ---------------------------------------------------------------------------
def check_t10(gm: Any, kit: KitConfig) -> CheckResult:
    """C-sim: at decisions in GameModule.simultaneous_phases every
    seat's infoset encoding is invariant under resample_hidden (pending
    choices hidden), and the encoder shows how many seats have committed:
    two consecutive decisions of one simultaneous round must encode
    differently for every seat that did not just move."""
    t0 = time.monotonic()
    sim = set(_sim_phases(gm))
    if not sim:
        return _na("T10", "no simultaneous_phases declared", t0)
    fails = _Fails()
    rng = _rng(kit, "T10", "resample")
    contract = f"[{F01} C-sim]"
    n_points = n_pairs = n_cmp = 0
    prev: tuple | None = None
    last_game = None
    for pt, chosen in _decision_states(gm, kit, "T10", _small(kit, 10)):
        state = pt.state
        if pt.job.idx != last_game:
            prev, last_game = None, pt.job.idx
        where = pt.where
        if str(state.phase) not in sim:
            prev = None
            continue
        n = int(state.num_players)
        encs = [_infoset(gm, state, q) for q in range(n)]
        mover = int(state.current_player)
        if chosen:
            if getattr(state, "resample_hidden", None) is None:
                fails.add(f"T10 C-sim: phase {state.phase!r} is simultaneous but the state "
                          f"has no resample_hidden(player, rng) {contract}")
                break
            n_points += 1
            for q in range(n):
                f = pt.fresh()             # own copy: a mutating resample cannot spread
                want = _infoset(gm, f, q)
                try:
                    r = f.resample_hidden(q, rng)
                except Exception as exc:  # noqa: BLE001
                    fails.add(f"T10 C-sim: resample_hidden({q}, rng) raised {exc!r} {where}")
                    continue
                n_cmp += 1
                d = _enc_diff(want, _infoset(gm, r, q))
                if d:
                    fails.add(f"T10 C-sim: in simultaneous phase {state.phase!r}, encode(state, "
                              f"{q}) != encode(resample_hidden({q}, rng), {q}) ({d}): another "
                              f"seat's pending choice shows in the encoding; encode committed "
                              f"choices only as 'committed', reveal them at resolution "
                              f"{where} {contract}")
        cur = (int(state.turn), str(state.phase), mover, encs)
        if prev is not None and prev[0] == cur[0] and prev[1] == cur[1] and prev[2] != mover:
            n_pairs += 1
            for q in range(n):
                if q == prev[2]:
                    continue
                if _enc_diff(prev[3][q], encs[q]) is None:
                    fails.add(f"T10 C-sim: seat {prev[2]} committed its choice in phase "
                              f"{state.phase!r} but encode(., {q}) is unchanged: the encoder "
                              f"must expose how many seats have committed {where} {contract}")
                    break
        prev = cur
    stats = {"points": n_points, "comparisons": n_cmp, "commit_pairs": n_pairs,
             "seconds": round(time.monotonic() - t0, 2)}
    note = ("no two consecutive decisions of one simultaneous round were seen; the "
            "committed-count check did not run" if not n_pairs else "")
    return fails.result("T10", stats, note)


# ---------------------------------------------------------------------------
# T11 constant-sum / ties / seat swap
# ---------------------------------------------------------------------------
TIE_CASE_GENERATOR = "tie_case"


def _raw_outcome(state: Any) -> dict[str, np.ndarray]:
    fn = getattr(state, "raw_outcome", None)
    raw = fn() if callable(fn) else None
    return {k: np.asarray(v, dtype=np.float64) for k, v in (raw or {}).items()}


def _inverse(perm: Sequence[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[int(p)] = i
    return inv


def _role_perm(rng: np.random.Generator, n: int, roles: Sequence[str] | None) -> list[int]:
    """A random seat permutation; with game roles, seats move only among
    seats of the SAME role (a swap across roles changes the game)."""
    if roles is None:
        return [int(x) for x in rng.permutation(n)]
    perm = list(range(n))
    for r in dict.fromkeys(roles):
        seats = [s for s in range(n) if roles[s] == r]
        for s, t in zip(seats, rng.permutation(seats)):
            perm[s] = int(t)
    return perm


def _t11_seat_swap(gm: Any, kit: KitConfig, hook: Callable, fails: _Fails,
                   stats: dict) -> None:
    """hooks.permute_seats(spec, perm) -> spec: keeps
    the player count, yields a playable spec, the inverse permutation
    restores the spec exactly, identity is a no-op."""
    rng = _rng(kit, "T11", "perm")
    cfg = gm.config_cls()
    jobs = []
    for i, (fam, spec) in enumerate(_specs(gm, kit, "T11p", _small(kit, 4), 1)):
        n = gm.num_players(spec)
        roles = gm.roles(spec) if getattr(gm, "role_of", None) is not None else None
        perm = _role_perm(rng, n, roles)
        where = f"spec={_canon(spec)} perm={perm}"
        try:
            s2 = hook(dict(spec), tuple(perm))
            same = hook(dict(spec), tuple(range(n)))
            back = hook(dict(s2), tuple(_inverse(perm)))
            if not isinstance(s2, dict):
                raise TypeError(f"returned a {type(s2).__name__}, not a spec dict")
            if gm.num_players(s2) != n:
                raise ValueError(f"num_players {n} -> {gm.num_players(s2)}")
            if roles is not None and gm.roles(s2) != roles:
                raise ValueError(f"a same-role swap changed the seat roles {roles} -> "
                                 f"{gm.roles(s2)}")
            gm.new_state(dict(s2), 0, cfg)
        except Exception as exc:  # noqa: BLE001
            fails.add(f"T11 seat swap: hooks.permute_seats failed: {type(exc).__name__}: "
                      f"{exc}; {where} [{F01}: permute_seats]")
            continue
        if _canon(same) != _canon(spec):
            fails.add(f"T11 seat swap: the identity permutation changed the spec to "
                      f"{_canon(same)}; {where} [{F01}: permute_seats]")
        if _canon(back) != _canon(spec):
            fails.add(f"T11 seat swap: permuting back with the inverse gave {_canon(back)}, "
                      f"not the original spec (not canonical); {where} "
                      f"[{F01}: permute_seats]")
        jobs.append(_Job("permuted:" + fam, dict(s2), _seeds(kit, "T11p", i),
                         _random_seats(n), i))
    played, _ = _play(gm, jobs)
    for job, rec in played:
        if rec["meta"].get("abandoned"):
            err = rec["meta"].get("error") or {}
            fails.add(f"T11 seat swap: a game on the permuted spec {_canon(job.spec)} was "
                      f"abandoned: {err.get('type')}: {err.get('message')} "
                      f"[{F01}: permute_seats]")
    stats["permuted_specs"] = len(jobs)
    stats["permuted_games"] = len(played)


def _t11_coop(gm: Any, kit: KitConfig, fails: _Fails, t0: float) -> CheckResult:
    """T11 for outcome='coop': every seat gets the same value on every
    stream at every terminal (no constant-sum, no tie split)."""
    n_term = 0
    for job, rec in _random_games(gm, kit, "T11", _small(kit, 20)):
        m = rec["meta"]
        if m.get("abandoned") or not m.get("finished"):
            continue
        state = replay_to(gm, job.spec, _seed_of(rec), rec["moves"])
        if not state.is_terminal():
            continue
        n_term += 1
        rets = state.returns() or {}
        for s in gm.streams:
            v = np.asarray(rets.get(s.name, []), dtype=np.float64)
            if v.shape != (int(state.num_players),) or \
                    (v.size > 1 and float(np.ptp(v)) > RETURNS_ATOL):
                fails.add(f"T11 coop: stream {s.name!r} = {v.tolist()} at a terminal: every "
                          f"seat of a coop game shares one result "
                          f"{_where(job.spec, _seed_of(rec))} [{F01} C-returns]")
                break
    hook = getattr(gm.hooks, "permute_seats", None)
    stats: dict[str, Any] = {"terminals": n_term, "outcome": "coop"}
    if callable(hook):
        _t11_seat_swap(gm, kit, hook, fails, stats)
    stats["seconds"] = round(time.monotonic() - t0, 2)
    return fails.result("T11", stats, "coop: shared-return check (no constant-sum / ties)")


def check_t11(gm: Any, kit: KitConfig) -> CheckResult:
    """CONSTANT-SUM / TIES: the primary stream sums to 1 on every
    terminal; seats TIED on everything raw_outcome() reports (and on
    hooks.rank_key, if given) get equal primary shares; a 'tie_case' spec
    generator must produce at least one tie; seat-swap canonicalisation
    when hooks.permute_seats exists."""
    t0 = time.monotonic()
    fails = _Fails()
    prim = gm.primary_stream
    if getattr(gm, "outcome", "ffa") == "coop":
        return _t11_coop(gm, kit, fails, t0)
    rank_key = getattr(gm.hooks, "rank_key", None)
    n_term = n_tied_pairs = n_tie_case = n_no_evidence = 0
    for job, rec in _random_games(gm, kit, "T11", _small(kit, 20)):
        m = rec["meta"]
        if m.get("abandoned") or not m.get("finished"):
            continue
        seed = _seed_of(rec)
        state = replay_to(gm, job.spec, seed, rec["moves"])
        if not state.is_terminal():
            continue                       # replay determinism is T2's
        n_term += 1
        where = _where(job.spec, seed)
        v = np.asarray((state.returns() or {}).get(prim, []), dtype=np.float64)
        n = int(state.num_players)
        if v.shape != (n,) or abs(float(v.sum()) - 1.0) > RETURNS_ATOL \
                or v.min() < -RETURNS_ATOL or v.max() > 1 + RETURNS_ATOL:
            fails.add(f"T11 constant-sum: primary stream {prim!r} = {v.tolist()} at a "
                      f"terminal (must be in [0, 1] and sum to 1) {where} [{F01} "
                      f"C-returns]")
            continue
        evidence = list(_raw_outcome(state).values())
        rk = rank_key(state) if callable(rank_key) else None
        if not evidence and rk is None:
            n_no_evidence += 1
            continue
        for i, j in itertools.combinations(range(n), 2):
            tied = all(e.shape == (n,) and e[i] == e[j] for e in evidence) and \
                (rk is None or rk[i] == rk[j])
            if not tied:
                continue
            n_tied_pairs += 1
            if job.family == TIE_CASE_GENERATOR:
                n_tie_case += 1
            if abs(v[i] - v[j]) > RETURNS_ATOL:
                fails.add(f"T11 ties: seats {i} and {j} are tied (raw_outcome "
                          f"{ {k: a.tolist() for k, a in _raw_outcome(state).items()} }"
                          f"{'' if rk is None else f', rank_key {list(rk)}'}) but the primary "
                          f"stream gives {v[i]:.6g} vs {v[j]:.6g}: tied seats split equally "
                          f"(core.game.tie_split; never argmax) {where} "
                          f"[{F01} C-returns]")
                break
    if TIE_CASE_GENERATOR in gm.spec_generators and n_tie_case == 0:
        fails.add(f"T11 ties: the {TIE_CASE_GENERATOR!r} spec generator produced no tied "
                  f"game (seats equal on raw_outcome / rank_key), so the tie path is never "
                  f"exercised [{F01} C-returns]")
    stats: dict[str, Any] = {"terminals": n_term, "tied_pairs": n_tied_pairs,
                             "no_tie_evidence": n_no_evidence}
    hook = getattr(gm.hooks, "permute_seats", None)
    if callable(hook):
        _t11_seat_swap(gm, kit, hook, fails, stats)
    stats["seconds"] = round(time.monotonic() - t0, 2)
    notes = []
    if n_no_evidence:
        notes.append(f"{n_no_evidence} terminal(s) without raw_outcome / rank_key: ties "
                     f"not detectable there")
    if not callable(hook):
        notes.append("seat-swap canonicalisation skipped (no hooks.permute_seats)")
    return fails.result("T11", stats, "; ".join(notes))


# ---------------------------------------------------------------------------
# T12 symmetry
# ---------------------------------------------------------------------------
def _sym_parts(sym: Any) -> tuple[Callable, Callable, Callable, Callable | None]:
    """(enc_fn, cell_fn, inv_cell_fn, state_fn|None) of a Symmetry: an
    object with those attributes, or a 3- / 4-tuple in that order."""
    if all(hasattr(sym, a) for a in ("enc_fn", "cell_fn", "inv_cell_fn")):
        return sym.enc_fn, sym.cell_fn, sym.inv_cell_fn, getattr(sym, "state_fn", None)
    t = tuple(sym)
    if len(t) not in (3, 4):
        raise TypeError(f"a Symmetry is (enc_fn, cell_fn, inv_cell_fn[, state_fn]), got {sym!r}")
    return t[0], t[1], t[2], (t[3] if len(t) == 4 else None)


def _as_cell(c: Any) -> tuple[int, int]:
    h, f = c
    return int(h), int(f)


def _t12_point(gm: Any, state: Any, fresh: Callable[[], Any], syms: list, where: str,
               fails: _Fails) -> int:
    enc = gm.encoder
    p = int(state.current_player)
    obs = observe(gm, state, p)
    cells = [obs.cell(i) for i in range(len(obs.moves))]
    L = len(cells)
    tag = f"[{F01}: symmetries]"
    n = 0
    for k, sym in enumerate(syms):
        n += 1
        enc_fn, cell_fn, inv_fn, state_fn = _sym_parts(sym)
        mapped = [_as_cell(cell_fn(c)) for c in cells]
        bad = [(c, m, _as_cell(inv_fn(m))) for c, m in zip(cells, mapped)
               if _as_cell(inv_fn(m)) != c]
        if bad:
            c, m, b = bad[0]
            fails.add(f"T12 symmetry {k}: inv_cell_fn(cell_fn({c})) = inv_cell_fn({m}) = {b} "
                      f"!= {c} {where} {tag}")
            continue
        te = enc_fn({name: np.array(a, copy=True) for name, a in obs.enc.items()})
        try:
            sizes = validate_item(enc.schema, te)
            sizes = {**obs.sizes, **sizes}
            th = np.asarray([c[0] for c in mapped], dtype=np.int8)
            tf = np.asarray([c[1] for c in mapped], dtype=np.int32)
            check_injective(th, tf, obs.moves)
            masks = legal_masks(enc.actions, sizes, th, tf)
        except BgrlError as exc:
            fails.add(f"T12 symmetry {k}: the transformed encoding / cells are invalid: {exc} "
                      f"{where} {tag}")
            continue
        pop = sum(int(np.count_nonzero(m)) for m in masks.values())
        if pop != L:
            fails.add(f"T12 symmetry {k}: transformed legal masks have popcount {pop}, the "
                      f"original {L} {where} {tag}")
            continue
        if state_fn is None:
            continue
        s2 = state_fn(fresh())             # an independent copy, never the live state
        obs2 = observe(gm, s2, p)
        d = _enc_diff({a: np.asarray(v) for a, v in te.items()},
                      {a: np.asarray(v) for a, v in obs2.enc.items()})
        if d:
            fails.add(f"T12 symmetry {k}: encode(state_fn(s)) != enc_fn(encode(s)) ({d}): "
                      f"enc_fn is not equivariant with the state transform {where} {tag}")
            continue
        got = sorted(obs2.cell(i) for i in range(len(obs2.moves)))
        if got != sorted(mapped):
            fails.add(f"T12 symmetry {k}: the legal cells of state_fn(s) are not cell_fn of "
                      f"the legal cells of s {where} {tag}")
    return n


def check_t12(gm: Any, kit: KitConfig) -> CheckResult:
    """SYMMETRY, if encoder.symmetries exists: inv_cell_fn inverts cell_fn on
    every legal cell; transformed encodings validate and transformed legal
    masks keep the popcount; with Symmetry.state_fn (used only here)
    encode(state_fn(s)) == enc_fn(encode(s)) and the legal cells map
    consistently."""
    t0 = time.monotonic()
    src = getattr(gm.encoder, "symmetries", None)
    if src is None:
        return _na("T12", "the encoder declares no symmetries", t0)
    fails = _Fails()
    cache: dict[str, list] = {}
    n_points = n_checks = 0
    for pt, chosen in _decision_states(gm, kit, "T12", _small(kit, 6)):
        if not chosen:
            continue
        key = _canon(pt.job.spec)
        if key not in cache:
            cache[key] = list(src(dict(pt.job.spec)) if callable(src) else src)
        if not cache[key]:
            continue
        n_points += 1
        where = pt.where
        try:
            n_checks += _t12_point(gm, pt.state, pt.fresh, cache[key], where, fails)
        except Exception as exc:  # noqa: BLE001
            fails.add(f"T12 symmetry: a transform raised {type(exc).__name__}: {exc} {where} "
                      f"[{F01}: symmetries]")
    stats = {"points": n_points, "transforms_checked": n_checks,
             "seconds": round(time.monotonic() - t0, 2)}
    return fails.result("T12", stats)


# ---------------------------------------------------------------------------
# T13 privileged
# ---------------------------------------------------------------------------
def check_t13(gm: Any, kit: KitConfig) -> CheckResult:
    """PRIVILEGED, core part: role='privileged' tensors never appear
    in the infoset view, appear and validate in the privileged view, and
    the privileged view only ADDS tensors (the shared ones are identical).
    Model part: hook check_privileged_model (permutes privileged inputs,
    policy outputs unchanged)."""
    t0 = time.monotonic()
    fails = _Fails()
    schema = gm.encoder.schema
    priv = [t.name for t in schema.tensors if t.role == "privileged"]
    tag = f"[{F01}: role 'privileged']"
    n_items = 0
    if priv:
        for pt, chosen in _decision_states(gm, kit, "T13", _small(kit, 6)):
            if not chosen:
                continue
            state, where = pt.state, pt.where
            for q in range(int(state.num_players)):
                n_items += 1
                inf = _infoset(gm, state, q)
                leaked = [t for t in priv if t in inf]
                if leaked:
                    fails.add(f"T13 privileged: the INFOSET view of player {q} carries "
                              f"privileged tensors {leaked}; encode(..., 'infoset') must omit "
                              f"them {where} {tag}")
                    continue
                pv = _infoset(gm, state, q, "privileged")
                try:
                    validate_item(schema, pv, view="privileged")
                except BgrlError as exc:
                    fails.add(f"T13 privileged: the privileged view of player {q} is "
                              f"invalid: {exc} {where} {tag}")
                    continue
                changed = [k for k in inf if k in pv and not _same_arr(inf[k], pv[k])]
                if changed:
                    fails.add(f"T13 privileged: the privileged view of player {q} changes "
                              f"the shared tensors {changed}; view='privileged' may only ADD "
                              f"role='privileged' tensors {where} {tag}")
    stats: dict[str, Any] = {"privileged_tensors": priv, "items": n_items}
    note = _run_nn_hook(gm, "check_privileged_model", "T13", fails, stats)
    stats["seconds"] = round(time.monotonic() - t0, 2)
    notes = [] if priv else ["no privileged tensors declared"]
    if note:
        notes.append(note)
    return fails.result("T13", stats, "; ".join(notes))


# ---------------------------------------------------------------------------
# registry of checks, runner, pytest helpers
# ---------------------------------------------------------------------------
def check_t23(gm: Any, kit: KitConfig) -> CheckResult:
    """Distinct legal cells, distinct logits (model hook
    check_distinct_cells_model): reports decisions where a freshly
    initialised model gives two distinct legal cells of one head the very
    same logit, i.e. the model cannot tell them apart. A WARNING, never a
    failure: identical copies of a piece legitimately tie."""
    t0 = time.monotonic()
    try:
        fn, where = _nn_hook("check_distinct_cells_model")
    except Exception as exc:  # noqa: BLE001
        return CheckResult("T23", False, f"T23: importing the model hook failed: "
                                         f"{type(exc).__name__}: {exc}")
    if fn is None:
        return _na("T23", where, t0)
    try:
        r = fn(gm)
    except Exception as exc:  # noqa: BLE001
        return CheckResult("T23", False, f"T23: {where}.check_distinct_cells_model(gm) failed: "
                                         f"{type(exc).__name__}: {exc}")
    stats = {k: r[k] for k in ("decisions", "tied_decisions", "tied_pairs")}
    stats["seconds"] = round(time.monotonic() - t0, 2)
    note = ""
    if r["tied_decisions"]:
        note = (f"WARNING: {r['tied_decisions']}/{r['decisions']} decisions have distinct legal "
                f"cells with identical logits on a fresh model (the model cannot tell them "
                f"apart; fine only for truly identical options): "
                + "; ".join(r["examples"]))
    return CheckResult("T23", True, note, stats)


class _SlotColumns:
    """T24 hint: the columns (last feature dim) of one seat tensor that broke
    the rotation, and those that never varied in slot 0. A column in both may
    describe the seat RELATIVE to the viewer (ally, target of): slot 0 is the
    viewer itself, so it can never match the other viewers' slot j."""

    def __init__(self, shape: tuple, axis: int) -> None:
        rest = [d for i, d in enumerate(shape) if i != axis % len(shape)]
        self.width = rest[-1] if rest and isinstance(rest[-1], int) and rest[-1] else 1
        self.bad = np.zeros(self.width, dtype=bool)
        self.lo = np.full(self.width, np.inf)
        self.hi = np.full(self.width, -np.inf)

    def _rows(self, slot: np.ndarray) -> np.ndarray:
        return np.asarray(slot, dtype=np.float64).reshape(-1, self.width)

    def see(self, slot0: np.ndarray) -> None:
        x = self._rows(slot0)
        if len(x):
            self.lo = np.minimum(self.lo, x.min(axis=0))
            self.hi = np.maximum(self.hi, x.max(axis=0))

    def differ(self, a: np.ndarray, b: np.ndarray) -> None:
        if a.shape == b.shape:
            self.bad |= (self._rows(a) != self._rows(b)).any(axis=0)

    def hint(self, name: str) -> str:
        cols = np.flatnonzero(self.bad & (self.lo == self.hi)).tolist()
        if not cols:
            return ""
        return (f"\nHINT: {name!r} column(s) {cols} of the last dim fail and never vary in "
                f"slot 0. If they describe the seat relative to the viewer (ally, target "
                f"of), move them to a separate tensor that is not in seat_tensors: declared "
                f"tensors hold only facts that are the same for every viewer "
                f"(docs/topics/players_seats_roles.md, Declaring seat tensors)")


def check_t24(gm: Any, kit: KitConfig) -> CheckResult:
    """RELATIVE SEATS. encoder.seat_tensors = {tensor: axis}
    declares tensors whose `axis` (an int dim of size max_seats) is indexed
    by RELATIVE slot (slot 0 = the encoded player, slot j = j seats later)
    and holds PUBLIC per-seat content. Checked on random states: slot j of
    seat p's encoding equals slot 0 of seat (p + j) % n's encoding, and
    slots >= n (absent seats) are identical for every viewer. An encoder
    that wrote per-seat blocks in ABSOLUTE order would train seat_vector
    value targets silently wrong. Skipped (with a note) when the encoder
    declares nothing; a single-seat game has nothing to rotate. A failure
    also names columns that look viewer-relative (_SlotColumns)."""
    t0 = time.monotonic()
    fails = _Fails()
    decl = dict(getattr(gm.encoder, "seat_tensors", None) or {})
    if gm.max_seats == 1:
        return CheckResult("T24", True, "single-seat game: nothing to rotate",
                           {"seconds": 0.0})
    if not decl:
        return CheckResult("T24", True, "skipped: the encoder declares no seat_tensors "
                           "({tensor: axis} of relative-seat blocks); declare them to have "
                           "the rotation checked", {"seconds": 0.0})
    specs = {t.name: t for t in gm.encoder.schema.tensors}
    for name, ax in decl.items():
        t = specs.get(name)
        if t is None or not isinstance(ax, int) or not -len(t.shape) <= ax < len(t.shape) \
                or t.shape[ax] != gm.max_seats:
            return CheckResult("T24", False,
                               f"T24: seat_tensors[{name!r}] = {ax!r}: needs a tensor of the "
                               f"schema whose dim {ax!r} is the int max_seats="
                               f"{gm.max_seats} (got {None if t is None else t.shape})")
    cols = {name: _SlotColumns(specs[name].shape, ax) for name, ax in decl.items()}
    rng = _rng(kit, "T24", "plies")
    n_points = n_compared = 0
    for job, rec in _random_games(gm, kit, "T24", _small(kit, 10)):
        moves = decode_moves(rec["moves"])
        if not moves:
            continue
        seed = _seed_of(rec)
        for k in sorted(int(x) for x in rng.choice(len(moves), size=min(2, len(moves)),
                                                   replace=False)):
            state = replay_to(gm, job.spec, seed, moves, upto=k)
            if state.is_terminal():
                continue
            n = int(state.num_players)
            n_points += 1
            enc = {p: gm.encoder.encode(state, p, "infoset") for p in range(n)}
            where = _where(job.spec, seed, k)
            for name, ax in decl.items():
                for p in range(n):
                    a_full = np.asarray(enc[p][name])
                    cols[name].see(np.take(a_full, 0, axis=ax))
                    for j in range(n):
                        q = (p + j) % n
                        a = np.take(a_full, j, axis=ax)
                        b = np.take(np.asarray(enc[q][name]), 0, axis=ax)
                        n_compared += 1
                        if not np.array_equal(a, b):
                            cols[name].differ(a, b)
                            fails.add(f"T24 relative seats: {name!r} slot {j} of seat {p}'s "
                                      f"encoding differs from slot 0 of seat {q}'s (slot j "
                                      f"must describe the seat j places after the encoded "
                                      f"player; absolute seat order?) {where}")
                    if n < gm.max_seats:
                        absent = np.take(a_full, range(n, gm.max_seats), axis=ax)
                        ref = np.take(np.asarray(enc[0][name]), range(n, gm.max_seats), axis=ax)
                        if not np.array_equal(absent, ref):
                            fails.add(f"T24 relative seats: {name!r} absent slots {n}.."
                                      f"{gm.max_seats - 1} differ between viewers {where}")
    stats = {"points": n_points, "compared": n_compared, "tensors": len(decl),
             "seconds": round(time.monotonic() - t0, 2)}
    res = fails.result("T24", stats, "")
    res.details += "".join(c.hint(name) for name, c in cols.items())
    return res


# ---------------------------------------------------------------------------
# T25 dashboard declarations
# ---------------------------------------------------------------------------
def check_t25(gm: Any, kit: KitConfig) -> CheckResult:
    """GameHooks.dash, when set, is valid plain data (core.dashdecl): known
    fields, panel / label kinds, key globs, 'module:attr' strings. Cheap: it
    never imports the referenced functions."""
    t0 = time.monotonic()
    decl = getattr(gm.hooks, "dash", None)
    if decl is None:
        return _na("T25", "the game declares no GameHooks.dash", t0)
    try:
        d = validate_dash(decl)
    except ConfigError as exc:
        return CheckResult("T25", False, f"T25 dashboard declarations: {exc} "
                           f"[docs/topics/dashboard_declarations.md]",
                           {"seconds": round(time.monotonic() - t0, 2)})
    return CheckResult("T25", True, "", {
        "panels": len(d.panels), "labels": len(d.labels), "passive": len(d.passive),
        "rules": d.rules is not None, "seconds": round(time.monotonic() - t0, 2)})


# ---------------------------------------------------------------------------
# T26 summary splits
# ---------------------------------------------------------------------------
def check_t26(gm: Any, kit: KitConfig) -> CheckResult:
    """Every GameHooks.summary_splits key occurs in the specs of every spec
    generator, drawn with each of the kit's params. A round's game_diag is
    split by spec.get(key): a misspelled key is silent there and gives one
    'None' split."""
    t0 = time.monotonic()
    splits = getattr(gm.hooks, "summary_splits", None) or []
    splits = list(splits() if callable(splits) else splits)
    if not splits:
        return _na("T26", "the game declares no GameHooks.summary_splits", t0)
    fails = _Fails()
    n = 0
    for name, params in _generator_params(gm, kit).items():
        seen: set[str] = set()                  # one line per generator and key
        for p, spec in _draw(gm, kit, "T26", name, params, max(_small(kit, 10), len(params))):
            n += 1
            for key in splits:
                if key not in spec and key not in seen:
                    seen.add(key)
                    fails.add(f"T26 summary_splits: {key!r} is not a key of the spec that "
                              f"generator {name!r} returned for params {_canon(p)} (spec keys: "
                              f"{sorted(spec)}); those games are summarised under 'None'. Name "
                              f"a spec key in GameHooks.summary_splits, or have the generator "
                              f"always write it [docs/guide/06_reading_a_run.md]")
    return fails.result("T26", {"splits": len(splits), "generators": len(gm.spec_generators),
                                "specs": n, "seconds": round(time.monotonic() - t0, 2)})


CHECKS: list[tuple[str, Callable[[Any, KitConfig], CheckResult]]] = [
    ("T1", check_t1),
    ("T1b", check_t1b),
    ("T2", check_t2),
    ("T3", check_t3),
    ("T4", check_t4),
    ("T5", check_t5),
    ("T6", check_t6),
    ("T7", check_t7),
    ("T8", check_t8),
    ("T9", check_t9),
    ("T10", check_t10),
    ("T11", check_t11),
    ("T12", check_t12),
    ("T13", check_t13),
    ("T23", check_t23),
    ("T24", check_t24),
    ("T25", check_t25),
    ("T26", check_t26),
]
"""Ordered T1..T13, then T23 (model: distinct cells, distinct logits), T24
(relative seats), T25 (dashboard declarations) and T26 (summary splits).
T14-T22 are appended when bgrl.testing.interactive is imported
(_load_interactive): read check_names(), not this list, for every check."""

TITLES: dict[str, str] = {
    "T1": "fuzz: C-legal, C-settle, C-returns, caps, decisions/turn",
    "T1b": "data-hash rule (GameConfig fields read by new_state are 'data')",
    "T2": "replay determinism, C-rng, C-moves",
    "T3": "clone independence and exactness (C-clone)",
    "T4": "cells injective, masks == cells, infoset_policy, decode",
    "T5": "schema, dtypes, static tensors, wire round trip, schema_hash",
    "T6": "C-info: resample_hidden keeps encoding, legal moves, invariants",
    "T7": "padding invariance (collate / unbatch / slice_back; model hook)",
    "T8": "import layering (no torch/scipy/sklearn at module scope)",
    "T9": "C-plan: planning bots invariant to resample_hidden",
    "T10": "C-sim: pending choices hidden, committed count shown",
    "T11": "constant-sum primary (ffa) / shared returns (coop), tie symmetry, "
           "same-role seat-swap canonicalisation",
    "T12": "symmetry: inverse cells, masks, state equivariance",
    "T13": "privileged tensors only in the privileged view (model hook)",
    "T23": "distinct legal cells get distinct logits on a fresh model (warning)",
    "T24": "relative seats: encoder.seat_tensors rotate with the encoded player",
    "T25": "dashboard declarations (GameHooks.dash) are valid plain data",
    "T26": "summary_splits keys occur in the specs of every generator",
}


def _load_interactive() -> None:
    """Register T14-T22 (a no-op after the first import). Not at module
    scope: bgrl.testing.interactive imports this module."""
    importlib.import_module("bgrl.testing.interactive")


def check_names() -> list[str]:
    """Every check, the interactive group (T14-T22) included."""
    _load_interactive()
    return [n for n, _ in CHECKS]


def register_check(name: str, fn: Callable[[Any, KitConfig], CheckResult],
                   title: str = "") -> None:
    """Append a check (T14-T22 come from bgrl.testing.interactive).
    Idempotent: re-registering a name replaces its function in place."""
    for i, (n, _) in enumerate(CHECKS):
        if n == name:
            CHECKS[i] = (name, fn)
            break
    else:
        CHECKS.append((name, fn))
    if title:
        TITLES[name] = title


def _resolve(gm: Any) -> Any:
    if isinstance(gm, str):
        from bgrl.core.game import load_game
        return load_game(gm)
    return gm


def run_check(gm: Any, name: str, kit_cfg: KitConfig | None = None) -> CheckResult:
    """One check by name; a crash inside the check is a failed result. A kit
    that does not fit the game (generator_params) raises ConfigError."""
    gm = _resolve(gm)
    kit = kit_cfg or KitConfig()
    _generator_params(gm, kit)
    known = check_names()
    fns = dict(CHECKS)
    if name not in fns:
        raise KeyError(f"unknown check {name!r}; known: {known}")
    try:
        return fns[name](gm, kit)
    except Exception as exc:  # noqa: BLE001 -- report, do not abort the kit
        return CheckResult(name, False, f"{name}: the check crashed with "
                                        f"{type(exc).__name__}: {exc}")


def run_conformance(gm: Any, kit_cfg: KitConfig | None = None,
                    only: Sequence[str] | None = None) -> list[CheckResult]:
    """Run CHECKS (or the subset `only`, in CHECKS order) on gm (a
    GameModule or 'module:attr')."""
    gm = _resolve(gm)
    names = check_names()
    if only is not None:
        unknown = [n for n in only if n not in names]
        if unknown:
            raise KeyError(f"unknown checks {unknown}; known: {names}")
    return [run_check(gm, n, kit_cfg) for n in names if only is None or n in only]


def pytest_cases(game_path: str, only: Sequence[str] | None = None
                 ) -> list[tuple[str, str]]:
    """[(game_path, check name)] for @pytest.mark.parametrize; pair with
    run_check(game_path, name, KitConfig(...))."""
    return [(game_path, n) for n in check_names() if only is None or n in only]


__all__ = ["CheckResult", "KitConfig", "CHECKS", "TITLES", "check_names", "run_check",
           "run_conformance", "pytest_cases", "register_check", "TIE_CASE_GENERATOR",
           "check_t1", "check_t1b", "check_t2", "check_t3", "check_t4", "check_t5",
           "check_t6", "check_t7", "check_t8", "check_t9", "check_t10", "check_t11",
           "check_t12", "check_t13"]

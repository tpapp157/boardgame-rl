"""The Session: one game, one writer, many principals.

CONCURRENCY. One RLock guards the history (head state, plies,
events), version, history_epoch, settings and the in-flight decisions; a
Condition on it serves long-poll observe(since_version=N).
  * version +1 on every committed ply and every settings / epoch change;
    history_epoch +1 on undo, branch, load, restart.
  * EVERY mutator takes `version` and checks it under the lock before any
    effect (exactly-once; a duplicate gets stale_version with the current
    snapshot in details).
  * Agent decisions are compare-and-swap: under the lock capture (version,
    clone, seat); decide OUTSIDE the lock; re-take it and commit only if
    the version is unchanged, else discard (logged at DEBUG).
  * playback 'auto': a runner thread decides + commits agent plies, then
    sleeps delay_ms (+ pause_ms of the new events), until an external seat
    is awaited, the game ends, the mode changes or close(). playback
    'manual': step_agent(p, version, n | until='external') decides in the
    caller's thread.
External seats have no generator: submit() validates and commits directly.
Read paths never mutate (views.py is pure).

SIMULTANEOUS PHASES. When the head's phase is in
GameModule.simultaneous_phases and the game provides legal_for, the seats
with a non-empty legal_for form the open ROUND. Its external seats (when
there are two or more) are awaited as a SET (Awaiting.simultaneous /
.submitted): submit() buffers each seat's move (replaceable, withdraw()able)
and, once every one has submitted, the round commits in the engine's
canonical order through the normal commit path (agents decide when their
turn comes). The engine and training are unchanged; GameLogs do not depend
on submission order. Version rule: any version since the round's last
commit is accepted, except for a principal holding several open seats
(exact version). Session(simultaneous=False) plays everything serially.

FAILURE POLICY. An EngineError in a commit puts the session in
'crashed', writes a crash GameLog (error {kind, message, ply}) to
runs_root/sessions/<id>/crash_<ply>.json and raises engine_error. An agent
failure follows settings.on_failure for its slot: 'forfeit' (default; the
slot is scored as a loss, over.reason 'forfeit:<slot>'), 'random_move' (a
uniform legal move, with a warning) or 'abandon' (-> 'crashed').
Per-decision timeouts apply to external programs; in-process agents are
not interrupted.

UNDO / BRANCH / LOAD / RESTART: see the methods. Each bumps history_epoch,
closes in-flight decisions (their commit fails the version check) and
rebuilds stateful agents: on_game_start + observe() replayed to the head;
agents with stateless=True are skipped.
"""

from __future__ import annotations

import json
import logging
import math
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from bgrl.core.agents import ActInfo, validate_move
from bgrl.core.errors import AgentError, BgrlError, EngineError
from bgrl.core.game import CHANCE_PLAYER, GameModule
from bgrl.core.io import ensure_dir
from bgrl.core.gamelog import (GameLog, LoadReport, move_to_json_lossy, to_jsonable,
                               verify_replay)
from bgrl.core.play import decide, game_path
from bgrl.core.records import move_from_json, move_key
from bgrl.core.resolve import runs_root as resolve_runs_root
from bgrl.play import gamelog as play_gamelog
from bgrl.play import queries as qry
from bgrl.play.analyzer import Analyzer, mass_overlay, saliency_overlay
from bgrl.play.controllers import ControllerSpec, build_agent, parse_controller
from bgrl.play.events import default_seat_label, hook_viewer, move_view, move_visible
from bgrl.play.history import KEYFRAME_API, KEYFRAME_INTERACTIVE, History
from bgrl.play.hooks import Hooks, check_capabilities, legal_index
from bgrl.play.macros import DEFAULT_DEPTH, expand_selection, macros_for
from bgrl.play.textview import render_text, text_delta
from bgrl.play.types import (Awaiting, Capabilities, Observation, Over, Playback, PlayError,
                             Principal, SessionSettings, SlotView, Snapshot)
from bgrl.play.overlays import check_names as overlay_names
from bgrl.play.overlays import derived as derived_overlay
from bgrl.play.views import (SessionView, acting_seat, board_text, build_snapshot,
                             curtain_state, events_for, over_of, ranking, revealing,
                             sim_seat, tensor_form, undo_depth_for)
from bgrl.render.cache import RenderCache
from bgrl.render.output import RenderOutput, ViewSpec
from bgrl.render.overlay import draw_overlay
from bgrl.render.raster import rasterize
from bgrl.render.svg import Svg, compose, svg_body
from bgrl.render.theme import heat_style

log = logging.getLogger(__name__)

FORMS = ("json", "text", "text_delta", "tensor")
LATER_FORMS: dict[str, str] = {}
LONG_POLL_S = 25.0
ON_FAILURE = ("forfeit", "random_move", "abandon")
DEFAULT_MAX_DECISIONS = 100_000


def cli_safe_token(nbytes: int) -> str:
    """secrets.token_urlsafe that never starts with '-' (an id or token is
    passed on command lines, where argparse would read it as an option)."""
    while True:
        t = secrets.token_urlsafe(nbytes)
        if not t.startswith("-"):
            return t


def _check_render(out: Any, hook: str) -> None:
    if not isinstance(out, RenderOutput) or out.format != "svg":
        raise EngineError(f"{hook} must return an svg RenderOutput, got {type(out).__name__}"
                          f"{'' if not isinstance(out, RenderOutput) else ' ' + out.format}")


@dataclass(frozen=True)
class StepResult:
    """step_agent result: decisions committed and why stepping stopped
    ('n' after n decisions, 'external', 'over', 'crashed', 'stale')."""
    snapshot: Snapshot
    decisions: int
    stopped: str

    def to_json(self) -> dict[str, Any]:
        return {"snapshot": self.snapshot.to_json(), "decisions": self.decisions,
                "stopped": self.stopped}


@dataclass
class _Slot:
    index: int
    seats: tuple[int, ...]
    spec: ControllerSpec
    agent: Any                        # None for external slots
    on_failure: str
    temperature: float | None
    forfeited: bool = False

    @property
    def kind(self) -> str:
        return self.spec.kind

    @property
    def label(self) -> str:
        return self.spec.text


@dataclass
class _Job:
    version: int
    epoch: int
    state: Any
    seat: int
    slot: _Slot


def _agent_info(info: ActInfo | None) -> dict[str, Any] | None:
    if info is None:
        return None
    d = {"behavior_prob": None if math.isnan(info.behavior_prob) else float(info.behavior_prob),
         "sampled": bool(info.sampled), "temperature": float(info.temperature)}
    if info.values:
        d["values"] = to_jsonable({k: np.asarray(v, dtype=np.float64)
                                   for k, v in info.values.items()})
    return d


class Session:
    """One interactive game. Principals: 'host' (may reveal; holds every external seat), 'slot<i>' per slot ('seat' kind for
    external slots, read-only 'spectator_seat' for agent slots) and
    'spectator'. In-process callers are trusted to construct Principals."""

    def __init__(self, gm: GameModule, settings: SessionSettings | None = None, *,
                 session_id: str | None = None, runs_root: str | Path | None = None,
                 game: str | None = None, game_cfg: Any = None,
                 py_controllers: Mapping[str, Any] | None = None,
                 allow_py_import: bool = False,
                 agent_factory: Callable[[str], Any] | None = None,
                 forward: Callable[[str, list], list] | None = None,
                 seating: Sequence[int] | str | None = None,
                 capabilities: Capabilities | None = None, device: str = "cpu",
                 max_decisions: int = DEFAULT_MAX_DECISIONS,
                 analysis_models: Sequence[str] = (),
                 programs: Any = None, simultaneous: bool = True):
        self.gm = gm
        # False plays every phase serially (one ply per submit), as
        # ply-by-ply tools need (bgrl-fixture snapshots)
        self.simultaneous = bool(simultaneous)
        self.hooks = Hooks(gm)
        self.settings = settings if settings is not None else SessionSettings()
        self.id = session_id or cli_safe_token(12)
        self._runs_root = runs_root
        self.game = game or game_path(gm)
        self.game_cfg = gm.config_cls() if game_cfg is None else game_cfg
        self.device = str(device)
        self.max_decisions = int(max_decisions)
        self._py = dict(py_controllers or {})
        self._allow_import = bool(allow_py_import)
        self._agent_factory = agent_factory
        self._forward = forward
        self._programs = programs        # play.external.ExternalDispatcher
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._closed = False
        self._closed_evt = threading.Event()
        self._runner: threading.Thread | None = None
        self.listeners: list[Callable[[Session, str], None]] = []
        self.created = time.time()

        s = self.settings
        self.spec = self._resolve_spec(s)
        self.n = gm.num_players(self.spec)
        self.seed = int(s.seed) if s.seed is not None else secrets.randbits(62)
        self.seat_of_slot = self._resolve_seating(seating, self.n)
        self._slots = self._build_slots(s)
        self.principals = self._build_principals()
        self.capabilities = capabilities if capabilities is not None else \
            check_capabilities(gm, self.spec, cfg=self.game_cfg, budget_s=1.0)
        self.version = 0
        self.history_epoch = 0
        self.play_mode = s.play_mode
        self.playback = s.playback
        self.spoiled_by: set[str] = set()
        self.curtain_seat: int | None = None
        self.warnings: list[str] = list(self.capabilities.reasons)
        self._inflight = 0
        self._render_cache = RenderCache(64)
        self._macro_mem: dict[tuple[int, str], dict[str, Any]] = {}
        self._static: dict[Any, RenderOutput] = {}
        self._sizes: dict[str, tuple[int, int]] = {}
        # Analyzer: default models when no slot names one; caches keyed by the
        # information-set owner
        self.analysis_models = tuple(str(m) for m in analysis_models)
        self._analyzer: Analyzer | None = None
        self._ana_cache: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        self._vhist: OrderedDict[tuple, dict[int, Any]] = OrderedDict()
        self._ana_lock = threading.Lock()
        # simultaneous phases: {seat: (engine move, LegalMoveView)} in
        # submission order; _sim_base = the version of the last commit / epoch
        # (buffer-only changes since then do not make a submission stale)
        self._sim_buf: dict[int, tuple[Any, Any]] = {}
        self._sim_base = 0
        self._sim_cache: tuple[Any, tuple[int, ...] | None] = (None, None)
        self._query_reg: dict[str, Any] | None = None
        self._query_cache: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        self._reset_history(self.seed)
        self._resolve_chance()
        self._start_agents()
        self._ensure_runner()

    # ------------------------------------------------------------ setup
    def _resolve_spec(self, s: SessionSettings) -> dict[str, Any]:
        if s.spec is not None and s.preset is not None:
            raise PlayError("bad_request", "give spec or preset, not both", {"field": "preset"})
        if s.preset is not None:
            presets = self.hooks.spec_options().get("presets", {})
            if s.preset not in presets:
                raise PlayError("not_found", f"unknown preset {s.preset!r}; have "
                                f"{sorted(presets)}", {"what": "preset"})
            return dict(presets[s.preset])
        return dict(s.spec or {})

    def _resolve_seating(self, seating: Sequence[int] | str | None, n: int) -> tuple[int, ...]:
        """slot -> seat (ffa: one seat per slot); 'random' is drawn from the
        session seed and recorded in the GameLog slots."""
        if seating is None:
            return tuple(range(n))
        if seating == "random":
            perm = np.random.default_rng([self.seed, 0x5EA7]).permutation(n)
            return tuple(int(x) for x in perm)
        seats = tuple(int(x) for x in seating)
        if sorted(seats) != list(range(n)):
            raise PlayError("bad_request", f"seating {list(seats)} is not a permutation of "
                            f"0..{n - 1}", {"field": "seating"})
        return seats

    def _build_slots(self, s: SessionSettings) -> list[_Slot]:
        texts = list(s.slots) or ["external:human"] * self.n
        if len(texts) != self.n:
            raise PlayError("bad_request", f"{len(texts)} slots for {self.n} players",
                            {"field": "slots"})
        for name, seq in (("on_failure", s.on_failure), ("temperatures", s.temperatures)):
            if seq and len(seq) != self.n:
                raise PlayError("bad_request", f"{name} has {len(seq)} entries for "
                                f"{self.n} slots", {"field": name})
        out = []
        for i, t in enumerate(texts):
            spec = parse_controller(t)
            agent = build_agent(self.gm, spec, py_controllers=self._py,
                                allow_py_import=self._allow_import,
                                agent_factory=self._agent_factory,
                                temperature=s.temperatures[i] if s.temperatures else None,
                                programs=self._programs, decide_s=s.timeouts.decide_s)
            pol = s.on_failure[i] if s.on_failure else "forfeit"
            if pol not in ON_FAILURE:
                raise PlayError("bad_request", f"on_failure {pol!r}", {"field": "on_failure"})
            temp = s.temperatures[i] if s.temperatures else None
            out.append(_Slot(i, (self.seat_of_slot[i],), spec, agent, pol, temp))
        return out

    def _build_principals(self) -> dict[str, Principal]:
        ps = {}
        # a program-backed external slot is driven like an agent
        ext = frozenset(s for sl in self._slots if sl.agent is None for s in sl.seats)
        ps["host"] = Principal("host", "host", ext, may_reveal=True)
        ps["spectator"] = Principal("spectator", "spectator")
        for sl in self._slots:
            kind = "seat" if sl.agent is None else "spectator_seat"
            ps[f"slot{sl.index}"] = Principal(f"slot{sl.index}", kind, frozenset(sl.seats))
        return ps

    @property
    def host(self) -> Principal:
        return self.principals["host"]

    @property
    def spectator(self) -> Principal:
        return self.principals["spectator"]

    def principal_for_slot(self, slot: int) -> Principal:
        return self.principals[f"slot{int(slot)}"]

    def principal_for_seat(self, seat: int) -> Principal:
        return self.principal_for_slot(self._slot_of_seat(seat).index)

    def _slot_of_seat(self, seat: int) -> _Slot:
        for sl in self._slots:
            if int(seat) in sl.seats:
                return sl
        raise PlayError("not_found", f"no slot plays seat {seat}", {"what": "seat"})

    @property
    def keyframe_every(self) -> int:
        k = self.settings.keyframe_every
        if k is not None:
            return int(k)
        return KEYFRAME_INTERACTIVE if self.settings.history == "on" else KEYFRAME_API

    def _reset_history(self, seed: int) -> None:
        """A fresh history for (self.spec, seed); clears over / crash state.
        Agents are (re)started by the caller."""
        self.seed = int(seed)
        self.history = History(self.hooks, self.spec, self.seed, game_cfg=self.game_cfg,
                               keyframe_every=self.keyframe_every)
        self._rngs = {sl.index: np.random.default_rng([self.seed, 1000 + sl.index])
                      for sl in self._slots}
        self._chance_rng = np.random.default_rng([self.seed, 999])
        self._clear_outcome()
        self.crash_log: Path | None = None
        self._last_pause_ms = 0

    def _clear_outcome(self) -> None:
        for sl in self._slots:
            sl.forfeited = False
        self._forced_over: Over | None = None
        self._crashed: dict[str, Any] | None = None
        self._sim_buf = {}

    def _start_agents(self) -> None:
        for sl in self._slots:
            if sl.agent is not None:
                for seat in sl.seats:
                    self._call_agent(sl, "on_game_start", dict(self.spec), seat)

    def _rebuild_agents(self) -> None:
        """After an epoch change: stateful agents get on_game_start and
        observe() replayed to the head, exactly as they saw each ply; agents
        declaring stateless=True are left alone."""
        for sl in self._slots:
            if sl.agent is None or getattr(sl.agent, "stateless", False) is True:
                continue
            for seat in sl.seats:
                self._call_agent(sl, "on_game_start", dict(self.spec), seat)
            for ply in range(self.history.head_ply):
                for seat in sl.seats:
                    self._call_agent(sl, "observe", self._agent_move(seat, ply))

    def _new_epoch(self, kind: str) -> None:
        """undo / branch / load / restart: new epoch + version (closes any
        in-flight decision), the curtain is re-raised, agents rebuilt."""
        self.history_epoch += 1
        self.version += 1
        self._sim_buf = {}
        self._sim_base = self.version
        self.curtain_seat = None
        self._rebuild_agents()
        self._changed(kind)

    # ------------------------------------------------------------ state machine
    def _over(self) -> Over | None:
        if self._forced_over is not None:
            return self._forced_over
        st = self.history.state
        if st.is_terminal():
            return over_of(self.gm, st)
        trunc = getattr(st, "is_truncated", None)
        why = None
        if callable(trunc) and trunc():
            why = "game"
        else:
            cap = self.gm.turn_cap(self.spec)
            if cap is not None and int(st.turn) >= int(cap):
                why = "turn_cap"
            elif self.history.head_ply >= self.max_decisions:
                why = "decision_cap"
        return None if why is None else Over(returns={}, reason=f"truncated:{why}")

    def _awaiting(self) -> Awaiting:
        if self._crashed is not None:
            return Awaiting("crashed")
        if self._over() is not None:
            return Awaiting("over")
        cp = int(self.history.state.current_player)
        sl = self._slot_of_seat(cp)
        open_ = self._sim_open()
        sub = tuple(s for s in open_ if s in self._sim_buf)
        if sl.agent is not None:
            return Awaiting("agent", (cp,), thinking=self._inflight > 0, simultaneous=open_,
                            submitted=sub)
        if open_:
            return Awaiting("external", tuple(s for s in open_ if s not in sub),
                            simultaneous=open_, submitted=sub)
        return Awaiting("external", (cp,))

    # ------------------------------------------------------------ simultaneous
    def _sim_round(self) -> tuple[int, ...]:
        """Seats deciding in the open simultaneous round (each has a non-empty
        legal_for), or () when the phase is serial: the game must declare the
        phase in simultaneous_phases AND provide legal_for, and the
        current player must be one of them. Cached per head position."""
        st = self.history.state
        key = (id(self.history), self.history_epoch, self.history.head_ply)
        if self._sim_cache[0] == key:
            return self._sim_cache[1] or ()
        rnd: tuple[int, ...] = ()
        if (self.simultaneous and self.hooks.raw.legal_for is not None and not st.is_terminal()
                and str(getattr(st, "phase", "")) in self.gm.simultaneous_phases):
            rnd = tuple(s for s in range(self.n) if self.hooks.legal_for(st, s))
            if int(st.current_player) not in rnd:
                rnd = ()
        self._sim_cache = (key, rnd)
        return rnd

    def _sim_ext(self) -> tuple[int, ...]:
        """External seats of the open round (agents and programs decide in
        canonical order when their turn comes, as in serial play)."""
        return tuple(s for s in self._sim_round() if self._slot_of_seat(s).agent is None)

    def _sim_open(self) -> tuple[int, ...]:
        """_sim_ext when the round is played simultaneously: at least two
        external seats, or a submission already buffered. A lone external
        seat (human vs bots) keeps serial play, so macros / selections and
        the strict version rule stay as they are."""
        ext = self._sim_ext()
        if len(ext) >= 2 or any(s in self._sim_buf for s in ext):
            return ext
        return ()

    def _check_sim_version(self, p: Principal, version: Any) -> None:
        """A submission is stale only if a ply was committed (or the epoch
        changed) after `version`: other seats' buffer changes in between do
        not count, so clients may bid in either order. A principal holding
        SEVERAL open seats (host, hotseat) needs the exact version: its
        retried request must not land on its next seat (exactly-once)."""
        several = len(set(self._sim_ext()) & set(p.seats)) > 1
        lo = self.version if several else self._sim_base
        if (version is None or isinstance(version, bool)
                or not lo <= int(version) <= self.version):
            raise PlayError("stale_version", f"version {version} is stale; current is "
                            f"{self.version} (round opened at {self._sim_base})",
                            {"snapshot": self._snapshot(p).to_json()})

    def _sim_seat(self, p: Principal) -> int | None:
        """The open seat a submit by `p` is for (views.sim_seat), None when no
        simultaneous round is open or p holds none of its seats."""
        aw = self._awaiting()
        if not aw.simultaneous or p.read_only or not set(aw.simultaneous) & set(p.seats):
            return None
        curtain, eff = curtain_state(self._session_view(), p)
        if curtain:
            raise PlayError("not_awaited", "confirm the curtain first (set curtain_confirm)",
                            {"awaiting": aw.to_json()})
        return sim_seat(aw, eff.seats)

    def _sim_flush(self) -> None:
        """Commit the round in canonical order once every open external seat
        has submitted (lock held). Stops at an agent's turn (the runner /
        step_agent decides it, then calls this again) and when the round
        closes. A buffered move the engine no longer lists is dropped with a
        warning instead of crashing the session."""
        while True:
            if self._crashed is not None or self._over() is not None:
                self._sim_buf = {}
                return
            open_ = self._sim_ext()
            for s in [s for s in self._sim_buf if s not in open_]:
                del self._sim_buf[s]
            if not open_ or any(s not in self._sim_buf for s in open_):
                return
            st = self.history.state
            cp = int(st.current_player)
            if cp not in self._sim_buf:
                return
            move, view = self._sim_buf.pop(cp)
            if move_key(move) not in {move_key(m) for m in st.legal_moves()}:
                self.warnings.append(f"P{cp}'s submission {view.label!r} is no longer legal; "
                                     f"withdrawn")
                self.version += 1
                self._changed("submit")
                return
            self._commit(move, cp, self._slot_of_seat(cp))

    def _session_view(self) -> SessionView:
        over = None if self._crashed is not None else self._over()
        slots = tuple(SlotView(sl.index, sl.seats, sl.kind, sl.label,
                               thinking=self._inflight > 0 and
                               int(self.history.state.current_player) in sl.seats,
                               forfeited=sl.forfeited) for sl in self._slots)
        return SessionView(game=self.game, spec=self.spec, seed=self.seed,
                           version=self.version, history_epoch=self.history_epoch,
                           play_mode=self.play_mode, playback=self.playback,
                           device=self.device, slots=slots, awaiting=self._awaiting(),
                           over=over, spoiled_by=frozenset(self.spoiled_by),
                           handoff=self.settings.handoff, curtain_seat=self.curtain_seat,
                           capabilities=self.capabilities, warnings=tuple(self.warnings),
                           submissions={s: v for s, (_, v) in self._sim_buf.items()})

    def _snapshot(self, p: Principal, at_ply: int | None = None) -> Snapshot:
        return build_snapshot(self.hooks, self.history, self._session_view(), p, at_ply)

    # ------------------------------------------------------------ guards
    def _check_open(self) -> None:
        if self._closed:
            raise PlayError("not_found", f"session {self.id} is closed", {"what": "session"})

    def _check_mutator(self, p: Principal) -> None:
        self._check_open()
        if p.read_only:
            raise PlayError("unauthorized", f"principal {p.id!r} is read-only", {})

    def _check_version(self, p: Principal, version: Any) -> None:
        if version is None or isinstance(version, bool) or int(version) != self.version:
            raise PlayError("stale_version", f"version {version} is stale; current is "
                            f"{self.version}",
                            {"snapshot": self._snapshot(p).to_json()})

    def _check_host(self, p: Principal, what: str) -> None:
        if p.kind != "host":
            raise PlayError("unauthorized", f"{what} is host-only", {})

    def _changed(self, kind: str) -> None:
        """Wake long-polls and the runner; tell listeners (autosave)."""
        self._cond.notify_all()
        if kind in ("commit", "over", "crash"):
            self._tell_programs_over()
        for fn in list(self.listeners):
            try:
                fn(self, kind)
            except Exception:  # noqa: BLE001 -- a listener never breaks the session
                log.exception("session %s: listener failed on %s", self.id, kind)

    def _tell_programs_over(self) -> None:
        """Program controllers get 'end' once the game is over / crashed."""
        aw = self._awaiting().kind
        if aw not in ("over", "crashed"):
            return
        over = self._over() if aw == "over" else None
        result = {"returns": {k: list(v) for k, v in over.returns.items()},
                  "raw_outcome": over.raw_outcome, "reason": over.reason} if over else \
            {"returns": {}, "raw_outcome": None, "reason": "crashed"}
        for sl in self._slots:
            fn = getattr(sl.agent, "game_over", None)
            if callable(fn):
                try:
                    fn(result)
                except Exception as exc:  # noqa: BLE001 -- agent code is untrusted
                    log.warning("session %s: slot %d game_over failed: %s", self.id,
                                sl.index, exc)

    # ------------------------------------------------------------ commits
    def _commit(self, move: Any, seat: int, slot: _Slot, agent_info: Mapping | None = None
                ) -> None:
        """Apply one ply at the head (lock held)."""
        try:
            kind = "external" if slot.agent is None else \
                ("program" if slot.kind == "external" else slot.kind)
            rec = self.history.apply(move, seat=seat, slot=slot.index,
                                     controller_kind=kind, agent_info=agent_info)
        except EngineError as exc:
            self._crash(exc, seat, move, "engine")
            raise PlayError("engine_error", f"engine error at ply {self.history.head_ply}: "
                            f"{exc}", {"crash_log": str(self.crash_log)}) from exc
        self.version += 1
        self._sim_base = self.version
        self._last_pause_ms = sum(int(e.pause_ms or 0) for e in rec.events)
        self._notify_agents(rec.ply)
        try:
            self._resolve_chance()
        except EngineError as exc:
            raise PlayError("engine_error", f"engine error resolving chance: {exc}",
                            {"crash_log": str(self.crash_log)}) from exc
        self._changed("commit")

    def _resolve_chance(self) -> None:
        """Explicit chance nodes (tree-walk specs) are sampled by the session
        from chance_outcomes() with its chance rng."""
        st = self.history.state
        while not st.is_terminal() and int(st.current_player) == CHANCE_PLAYER:
            outs = list(st.chance_outcomes())
            p = np.asarray([pr for _, pr in outs], dtype=np.float64)
            o = outs[int(self._chance_rng.choice(len(outs), p=p / p.sum()))][0]
            try:
                self.history.apply(o, seat=CHANCE_PLAYER, controller_kind="chance")
            except EngineError as exc:
                self._crash(exc, CHANCE_PLAYER, o, "engine")
                raise
            st = self.history.state

    def _agent_move(self, seat: int, ply: int) -> Any:
        """Ply `ply` as the agent at `seat` may see it right after the ply
        (the engine move, or the redacted stub dict)."""
        rec = self.history.plies[ply]
        ev = self.history.events
        mover = None if rec.seat == CHANCE_PLAYER else rec.seat
        p = Principal(f"agent:{seat}", "seat", frozenset({seat}))
        if move_visible(ev.move_vis[ply], mover, p,
                        revealed=ev.move_revealed(ply, at_ply=ply + 1)):
            return self.history.engine_move(ply)
        return {"kind": "move", "redacted": True,
                "label": f"{default_seat_label(mover)} acts in {rec.phase}"}

    def _notify_agents(self, ply: int) -> None:
        for sl in self._slots:
            if sl.agent is None:
                continue
            for seat in sl.seats:
                self._call_agent(sl, "observe", self._agent_move(seat, ply))

    def _call_agent(self, sl: _Slot, method: str, *args: Any) -> None:
        try:
            getattr(sl.agent, method)(*args)
        except Exception as exc:  # noqa: BLE001 -- agent code is untrusted
            log.warning("session %s: slot %d agent %s() raised %s: %s", self.id, sl.index,
                        method, type(exc).__name__, exc)
            self.warnings.append(f"slot {sl.index}: agent {method}() raised "
                                 f"{type(exc).__name__}")

    def _crash(self, exc: BaseException, seat: int, move: Any, kind: str) -> None:
        """Enter 'crashed' and write the crash GameLog."""
        ply = self.history.head_ply
        self._crashed = {"kind": kind, "message": f"{type(exc).__name__}: {exc}", "ply": ply}
        glog = self._gamelog_locked()
        if move is not None:
            glog.plies.append({"ply": ply, "seat": int(seat), "move": move_to_json_lossy(move),
                               "controller_kind": None, "notation": None, "label": None})
        glog.error = dict(self._crashed)
        try:
            d = ensure_dir(self.session_dir)
            self.crash_log = glog.write(d / f"crash_{ply}.json")
        except OSError as e:
            log.error("session %s: cannot write the crash GameLog: %s", self.id, e)
            self.crash_log = None
        log.error("session %s crashed at ply %d: %s", self.id, ply, self._crashed["message"])
        self.version += 1
        self._changed("crash")

    # ------------------------------------------------------------ agents
    def _capture(self) -> _Job:
        st = self.history.state
        seat = int(st.current_player)
        self._inflight += 1
        self._cond.notify_all()
        return _Job(self.version, self.history_epoch, st.clone(), seat, self._slot_of_seat(seat))

    def _run_job(self, job: _Job) -> tuple[Any, ActInfo] | BaseException:
        """decide() outside the lock; returns (move, info) or the error."""
        sl = job.slot
        try:
            gen = decide(sl.agent, job.state, job.seat, self._rngs[sl.index], spec=self.spec)
            try:
                reqs = next(gen)
                while True:
                    if self._forward is None:
                        raise AgentError(f"agent {getattr(sl.agent, 'id', '?')} needs model "
                                         f"inference; this session has no forward")
                    reqs = gen.send(self._serve(reqs))
            except StopIteration as stop:
                return stop.value
        except BaseException as exc:  # noqa: BLE001 -- reported to the failure policy
            return exc

    def _serve(self, reqs: list) -> list:
        out: list = [None] * len(reqs)
        by_model: dict[str, list[int]] = {}
        for i, r in enumerate(reqs):
            by_model.setdefault(r.model_id, []).append(i)
        for mid, idx in by_model.items():
            reps = self._forward(mid, [reqs[i] for i in idx])
            for i, rep in zip(idx, reps):
                out[i] = rep
        return out

    def _finish_job(self, job: _Job, result: Any) -> bool:
        """CAS commit (lock held). False if the decision is stale."""
        self._inflight = max(0, self._inflight - 1)
        if self._closed or self.version != job.version or self.history_epoch != job.epoch:
            log.debug("session %s: discarding a stale decision of seat %d (v%d, now v%d)",
                      self.id, job.seat, job.version, self.version)
            self._cond.notify_all()
            return False
        if isinstance(result, BaseException):
            if not isinstance(result, (AgentError, BgrlError, Exception)):
                raise result                     # KeyboardInterrupt and friends
            self._agent_failed(job.slot, job.seat, result)
            self._sim_flush()
            return True
        move, info = result
        try:
            move = validate_move(self.history.state, move,
                                 agent_id=getattr(job.slot.agent, "id", "?"))
        except AgentError as exc:
            self._agent_failed(job.slot, job.seat, exc)
            self._sim_flush()
            return True
        self._commit(move, job.seat, job.slot, _agent_info(info))
        self._sim_flush()             # external submissions waiting behind this agent
        return True

    def _agent_failed(self, sl: _Slot, seat: int, exc: BaseException) -> None:
        msg = f"slot {sl.index} ({sl.label}) failed: {type(exc).__name__}: {exc}"
        if getattr(exc, "resigned", False) is True:         # a program resigned
            log.info("session %s: slot %d resigned", self.id, sl.index)
            self._forced_over = self._loss_over({seat}, f"resign:{sl.index}")
            self.version += 1
            self._changed("over")
            return
        log.warning("session %s: %s -> %s", self.id, msg, sl.on_failure)
        if sl.on_failure == "random_move":
            self.warnings.append(msg + "; played a random move")
            legal = list(self.history.state.legal_moves())
            move = legal[int(self._rngs[sl.index].integers(len(legal)))]
            self._commit(move, seat, sl, {"fallback": "random_move", "error": str(exc)})
        elif sl.on_failure == "abandon":
            self._crash(exc, seat, None, "agent")
        else:
            sl.forfeited = True
            self._forced_over = self._loss_over({seat}, f"forfeit:{sl.index}")
            self.version += 1
            self._changed("over")

    def _loss_over(self, losers: Iterable[int], reason: str) -> Over:
        """Resign / forfeit scoring (ffa only): the primary stream is 0
        for the losing seats and split equally among the others; other
        streams are not defined for an unfinished game and are omitted."""
        losers = set(losers)
        rest = self.n - len(losers)
        prim = tuple(0.0 if s in losers else 1.0 / rest for s in range(self.n)) \
            if rest > 0 else tuple(1.0 / self.n for _ in range(self.n))
        return Over(returns={self.gm.primary_stream: prim}, raw_outcome=None,
                    ranking=ranking(prim), reason=reason)

    def _auto_ready(self) -> bool:
        return (self.playback.mode == "auto" and self._inflight == 0
                and self._awaiting().kind == "agent")

    def _ensure_runner(self) -> None:
        if self.playback.mode != "auto" or self._closed:
            return
        if self._runner is not None and self._runner.is_alive():
            return
        self._runner = threading.Thread(target=self._run_auto, name=f"session-{self.id}",
                                        daemon=True)
        self._runner.start()

    def _run_auto(self) -> None:
        while True:
            with self._cond:
                while not self._closed and not self._auto_ready():
                    if self.playback.mode != "auto":
                        self._runner = None
                        return
                    self._cond.wait()
                if self._closed:
                    return
                job = self._capture()
            result = self._run_job(job)
            with self._cond:
                try:
                    committed = self._finish_job(job, result)
                except PlayError as exc:       # engine crash: recorded, session crashed
                    log.debug("session %s runner: %s", self.id, exc)
                    committed = False
                delay = (self.playback.delay_ms + self._last_pause_ms) if committed else 0
            if delay > 0 and self._closed_evt.wait(delay / 1000.0):
                return

    # ============================================================ PUBLIC API
    def observe(self, p: Principal, forms: Sequence[str] = ("json",), at_ply: int | None = None,
                since_version: int | None = None, timeout_s: float = LONG_POLL_S
                ) -> Observation | None:
        """Snapshot (+ forms) for `p`; with since_version, wait up to
        timeout_s for version > since_version (None on timeout)."""
        forms = tuple(forms)
        for f in forms:
            if f not in FORMS:
                raise PlayError("bad_request", f"unknown form {f!r}", {"field": "forms"})
        with self._cond:
            if since_version is not None:
                deadline = time.monotonic() + float(timeout_s)
                while self.version <= int(since_version) and not self._closed:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return None
                    self._cond.wait(rem)
            snap = self._snapshot(p, at_ply)
            out: dict[str, Any] = {}
            if "text" in forms:
                sv = self._session_view()
                out["text"] = render_text(
                    snap, events_for(self.history, sv, p, at_ply),
                    board=board_text(self.hooks, self.history, sv, p, at_ply),
                    branched=bool(self.history.list_variations()))
            if "text_delta" in forms:
                out["text_delta"] = self._text_delta(p, snap, at_ply)
            if "tensor" in forms:
                # only for a principal holding the awaited seat (snapshot legal
                # is non-empty exactly then); never for spectators.
                # A simultaneous seat that is not the engine's current player
                # gets None: the encoder's legal cells follow legal_moves()
                st = self.history.state
                ls = snap.legal_seat
                out["tensor"] = None if not snap.legal or ls is None \
                    or ls != acting_seat(st) else tensor_form(self.gm, st, int(ls))
            return Observation(snapshot=snap, forms=out)

    def _text_delta(self, p: Principal, snap: Snapshot, at_ply: int | None) -> dict[str, Any]:
        """text_delta: snap.since_my_turn (already filtered), the
        diff of view.private since the principal's last decision (the view
        right after its last ply, for the same viewer rule), compact legal."""
        sv = self._session_view()
        curtain, eff = curtain_state(sv, p)
        ply = snap.ply
        prev = None
        if not curtain and eff.seats:
            mine = [r.ply for r in self.history.plies[:ply] if r.seat in eff.seats]
            if mine:
                base = self.history.state_at(mine[-1] + 1)
                prev = self.hooks.view_json(base, hook_viewer(eff, acting_seat(base))) \
                    .get("private")
        cur = None if curtain else snap.view.get("private")
        st = self.history.state if ply == self.history.head_ply else self.history.state_at(ply)
        viewer = hook_viewer(eff, acting_seat(st))
        compact = self.hooks.compact_legal(st, viewer, snap.legal) if snap.legal else ""
        return text_delta(snap.since_my_turn, prev, cur, compact, ply=ply, prompt=snap.prompt)

    def log(self, p: Principal, after_seq: int | None = None) -> dict[str, Any]:
        """{history_epoch, events} -- the principal's filtered log after
        seq `after_seq` (a new epoch tells clients to refetch)."""
        with self._lock:
            evs = events_for(self.history, self._session_view(), p)
            if after_seq is not None:
                evs = [e for e in evs if e.seq > int(after_seq)]
            return {"history_epoch": self.history_epoch, "events": evs}

    def history_view(self, p: Principal) -> dict[str, Any]:
        """{head_ply, plies: [{ply, seat, label | stub, blocks_undo}],
        variations: [{at_ply, length, path}]} for the principal (path ->
        switch_variation; variation plies carry no labels here: their
        per-principal redaction would need the event log of that line)."""
        with self._lock:
            sv = self._session_view()
            curtain, eff = curtain_state(sv, p)
            reveal = revealing(sv, p)
            ev = self.history.events
            plies = []
            for rec in self.history.plies:
                mover = None if rec.seat == CHANCE_PLAYER else rec.seat
                mv = move_view(self.hooks, self.history.state_at(rec.ply),
                               self.history.engine_move(rec.ply), eff, mover=rec.seat,
                               visibility=ev.move_vis[rec.ply],
                               revealed=ev.move_revealed(rec.ply), reveal=reveal)
                plies.append({"ply": rec.ply, "seat": mover, "label": mv["label"],
                              "redacted": bool(mv.get("redacted", False)),
                              "blocks_undo": rec.blocks_undo})
            return {"head_ply": self.history.head_ply, "plies": plies,
                    "variations": [{"at_ply": v["at_ply"], "length": v["length"],
                                    "path": [list(x) for x in v["path"]]}
                                   for v in self.history.list_variations()]}

    # ------------------------------------------------------------ render
    def view_spec(self, p: Principal, view: Mapping[str, Any] | ViewSpec | None = None,
                  ) -> ViewSpec:
        """The principal's ViewSpec: viewer seats and reveal are ALWAYS set
        here from the principal (curtain-limited), never taken from the
        request; orientation / box / chrome / options come from the request
        over default_view(spec, viewer)."""
        with self._lock:
            sv = self._session_view()
            curtain, eff = curtain_state(sv, p)
            reveal = revealing(sv, p) and not curtain
            req = view.to_json() if isinstance(view, ViewSpec) else dict(view or {})
            dv = self.hooks.default_view(self.spec, hook_viewer(eff))
            opts = {**dict(dv.get("options") or {}), **dict(req.get("options") or {})}
            box = req.get("box")
            viewer: dict[str, Any] = {"kind": p.kind, "seats": sorted(eff.seats)}
            aw = sv.awaiting
            if aw.simultaneous and not curtain and not p.read_only:
                acting = sim_seat(aw, eff.seats)            # = snapshot.legal_seat
                if acting is not None:
                    viewer["acting"] = acting
            try:
                return ViewSpec(viewer=viewer,
                                reveal=reveal,
                                orientation=req.get("orientation") or dv.get("orientation"),
                                box=tuple(int(v) for v in box) if box else None,
                                chrome=req.get("chrome") or "board", options=opts)
            except (TypeError, ValueError) as e:
                raise PlayError("bad_request", f"bad view: {e}", {"field": "view"}) from None

    def render(self, p: Principal, view: Mapping[str, Any] | ViewSpec | None = None, *,
               layer: str = "full", at_ply: int | None = None,
               overlays: Sequence[str] = ("last_move",), prefix: Sequence[str] = (),
               format: str = "svg", scale: float = 1.0,
               seat: int | None = None) -> RenderOutput:
        """The board for `p`. layer 'static' (the
        cached render_static layer, or an empty layer), 'dynamic' (the
        game's render + derived overlays; anchors of both layers) or
        'full' (all composed). format 'png' rasterizes the full / static
        composition. Size is constant per (spec, ViewSpec): a change is an
        engine_error (T16).

        seat: whose analysis the 'mass' / 'saliency' heat shows (layers
        other than 'static'). Session.diagnostics(p, seat) decides, so the
        rules are those of GET /diagnostics: a held seat is free, another
        seat is refused unless p may reveal, and then marks p spoiled; its
        errors are raised. Without seat the heat is the default analysis,
        never spoils and is left out when p may not have it. The board
        stays p's own view either way."""
        if not self.hooks.has_render:
            raise PlayError("bad_request", f"game {self.gm.name!r} has no render hook "
                            f"(text only)", {"field": "render"})
        if layer not in ("static", "dynamic", "full"):
            raise PlayError("bad_request", f"layer must be static | dynamic | full, got "
                            f"{layer!r}", {"field": "layer"})
        if format not in ("svg", "png"):
            raise PlayError("bad_request", f"format must be svg | png, got {format!r}",
                            {"field": "format"})
        if format == "png" and layer == "dynamic":
            raise PlayError("bad_request", "png is drawn for layer full or static",
                            {"field": "format"})
        names = overlay_names(overlays)
        scale = float(scale)
        if not 0.25 <= scale <= 4.0:
            raise PlayError("bad_request", "scale must be in [0.25, 4]", {"field": "scale"})
        # heat (mass, saliency over it): computed, and access
        # checked, on every call outside the lock, before the render cache
        mass, heat_seat = None, None
        for kind in ("mass", "saliency"):
            got = self._heat(p, kind, at_ply, seat) if kind in names and layer != "static" \
                else None
            if got is not None:
                mass = got[0] if mass is None else mass.merged(got[0])
                heat_seat = got[1]
        with self._lock:
            vs = self.view_spec(p, view)
            ply = self.history.head_ply if at_ply is None else self._check_ply(at_ply)
            key = (self.version, self.history_epoch, p.id, vs.key(), layer, ply, names,
                   tuple(prefix), format, scale, heat_seat, heat_style())
            return self._render_cache.get(key, lambda: self._render_locked(
                p, vs, layer, ply, names, tuple(prefix), format, scale, mass, heat_seat))

    def _heat(self, p: Principal, kind: str, at_ply: int | None, seat: int | None
              ) -> tuple[Any, int] | None:
        """(overlay, analysed seat) of kind 'mass' | 'saliency'. Access is
        decided by diagnostics() alone; see render() for `seat`."""
        sal = kind == "saliency"
        try:
            d = self.diagnostics(p, seat=seat, at_ply=at_ply, saliency=sal,
                                 _allow_spoil=seat is not None)
        except PlayError as e:
            if seat is not None:
                raise
            log.debug("session %s: no %s overlay for %s: %s", self.id, kind, p.id, e)
            return None
        return (saliency_overlay(d.get("saliency")) if sal else mass_overlay(d)), d["for_seat"]

    def _own_zone(self, state: Any, vs: ViewSpec) -> set[str]:
        """Anchors only the viewer's own unrevealed board has (its hand). In
        another seat's analysis such an id can mean THAT seat's zone (a
        'my card 3' anchor), so its heat must not land here."""
        own = self.hooks.render(state, replace(vs, reveal=False))
        public = self.hooks.render(state, replace(
            vs, reveal=False, viewer={"kind": "spectator", "seats": []}))
        return set(own.anchors) - set(public.anchors)

    def _check_ply(self, at_ply: Any) -> int:
        try:
            return self.history.check_ply(int(at_ply))
        except (TypeError, ValueError):
            raise PlayError("bad_request", f"bad ply {at_ply!r}", {"field": "at_ply"}) from None

    def _static_locked(self, vs: ViewSpec) -> RenderOutput | None:
        if self.hooks.render_static is None:
            return None
        k = ("static", vs.key())
        out = self._static.get(k)
        if out is None:
            out = self.hooks.render_static(dict(self.spec), vs)
            _check_render(out, "render_static")
            self._static[k] = out
        return out

    def _render_locked(self, p: Principal, vs: ViewSpec, layer: str, ply: int,
                       names: tuple[str, ...], prefix: tuple[str, ...], fmt: str,
                       scale: float, mass: Any = None, heat_seat: int | None = None
                       ) -> RenderOutput:
        head = ply == self.history.head_ply
        state = self.history.state if head else self.history.state_at(ply)
        static = self._static_locked(vs)
        dyn = self.hooks.render(state, vs)
        _check_render(dyn, "render")
        size = (int(dyn.width), int(dyn.height))
        if static is not None and (static.width, static.height) != size:
            raise EngineError(f"render size {size} != render_static size "
                              f"{(static.width, static.height)} (T16)")
        first = self._sizes.setdefault(vs.key(), size)
        want = self.hooks.render_size(self.spec, vs) or first
        if size != tuple(want):
            raise EngineError(f"render size changed from {tuple(want)} to {size} for one "
                              f"(spec, ViewSpec) (T16)")
        w, h = size
        st_body = svg_body(static.data) if static is not None else '<g id="bgrl-static"></g>'
        st_anchors = dict(static.anchors) if static is not None else {}
        if layer == "static":
            data = compose(w, h, st_body)
            if fmt == "png":
                return RenderOutput("png", rasterize(data, scale), round(w * scale),
                                    round(h * scale), st_anchors)
            return RenderOutput("svg", data, w, h, st_anchors)
        anchors = {**st_anchors, **dict(dyn.anchors)}
        legal: tuple = ()
        if head and ("legal" in names or "selected" in names):
            legal = self._snapshot(p).legal
        sv = self._session_view()
        _, eff = curtain_state(sv, p)
        ov = derived_overlay(names, hooks=self.hooks, history=self.history, principal=eff,
                             legal=legal, upto=ply, prefix=prefix)
        if mass is not None:
            if eff.seats and heat_seat not in eff.seats:
                zone = self._own_zone(state, vs)
                mass = replace(mass, heat={a: v for a, v in mass.heat.items() if a not in zone})
            ov = mass.merged(ov)              # heat under the highlights
        osvg = Svg(w, h)
        with osvg.layer("overlay"):
            draw_overlay(osvg, anchors, ov, skip=dyn.native_overlays)
        ov_body = svg_body(osvg.tostring())
        dyn_body = svg_body(dyn.data)
        if layer == "dynamic":
            return RenderOutput("svg", compose(w, h, dyn_body, ov_body), w, h, anchors,
                                tuple(dyn.native_overlays))
        data = compose(w, h, st_body, dyn_body, ov_body)
        if fmt == "png":
            return RenderOutput("png", rasterize(data, scale), round(w * scale),
                                round(h * scale), anchors, tuple(dyn.native_overlays))
        return RenderOutput("svg", data, w, h, anchors, tuple(dyn.native_overlays))

    def describe_anchor(self, p: Principal, anchor: str, at_ply: int | None = None) -> str:
        """Tooltip text for `anchor` in the principal's information set
        ('' when the game has none)."""
        if not isinstance(anchor, str) or not anchor or len(anchor) > 200:
            raise PlayError("bad_request", "anchor must be a non-empty str (<= 200 chars)",
                            {"field": "anchor"})
        with self._lock:
            ply = self.history.head_ply if at_ply is None else self._check_ply(at_ply)
            state = self.history.state if ply == self.history.head_ply \
                else self.history.state_at(ply)
            _, eff = curtain_state(self._session_view(), p)
            text = self.hooks.describe_anchor(state, anchor, hook_viewer(eff, acting_seat(state)))
            return text or ""

    # ------------------------------------------------------------ queries
    def query(self, p: Principal, name: str, anchor: str, ctx: Any = None,
              at_ply: int | None = None) -> dict[str, Any]:
        """Run the game's query `name` on `anchor` for `p`:
        {name, anchor, ply, text, overlay}. The state is the cursor state
        (head, or main-line ply at_ply), resampled to p's information set
        for a hidden-information game unless p revealed
        (queries.resample_state, generator seeded from public data). Pure:
        no session state or game randomness is touched. Cached per version."""
        self._check_open()
        if not isinstance(anchor, str) or not anchor or len(anchor) > 200:
            raise PlayError("bad_request", "anchor must be a non-empty str (<= 200 chars)",
                            {"field": "anchor"})
        reg = self._queries()
        q = reg.get(str(name))
        if q is None:
            raise PlayError("not_found", f"unknown query {name!r}; have {sorted(reg)}",
                            {"what": "query"})
        if not q.matches(anchor):
            raise PlayError("bad_request", f"query {q.name!r} applies to anchors "
                            f"{q.anchor_prefix!r}*, not {anchor!r}", {"field": "anchor"})
        cl = qry.check_ctx(ctx)
        with self._lock:
            ply = self.history.head_ply if at_ply is None else self._check_ply(at_ply)
            sv = self._session_view()
            curtain, eff = curtain_state(sv, p)
            reveal = revealing(sv, p) and not curtain
            key = ("query", self.version, self.history_epoch, p.id, q.name, anchor,
                   json.dumps(cl, sort_keys=True), ply)
            hit = self._query_cache.get(key)
            if hit is not None:
                return dict(hit)
            state = self.history.state_at(ply)                  # a fresh clone
            viewer = hook_viewer(eff, acting_seat(state))
            seats = frozenset() if curtain else frozenset(eff.seats)
        if not reveal:
            rng = qry.public_rng(self.gm.name, ply, sorted(seats), q.name, anchor, cl)
            state = qry.resample_state(self.gm, state, seats, rng)
        ctx_full = {**cl, "phase": None if state.is_terminal() else str(state.phase)}
        out = {**qry.run(q, state, viewer, anchor, ctx_full), "ply": ply}
        with self._lock:
            self._query_cache[key] = out
            while len(self._query_cache) > 64:
                self._query_cache.popitem(last=False)
        return dict(out)

    def _queries(self) -> dict[str, Any]:
        if self._query_reg is None:
            try:
                self._query_reg = self.hooks.query_registry
            except (EngineError, ValueError) as e:
                raise PlayError("bad_request", f"the game's queries are malformed: {e}",
                                {"field": "query"}) from None
        return self._query_reg

    def query_list(self) -> list[dict[str, Any]]:
        """[{name, on, anchor_prefix, label}] of the game's queries."""
        return [q.to_json() for _, q in sorted(self._queries().items())]

    # ------------------------------------------------------------ analyzer
    def _analysis_model(self, name: str) -> str:
        """Forward id for a model name ('agent:<id>' or a bare id). An
        agent_factory with analysis_model() loads it (LRU of 2, unpinned)."""
        name = str(name)
        bare = name[len("agent:"):] if name.startswith("agent:") else name
        if not bare or len(bare) > 200:
            raise PlayError("bad_request", f"bad model {name!r}", {"field": "models"})
        loader = getattr(self._agent_factory, "analysis_model", None)
        return loader(bare) if callable(loader) else bare

    def _default_models(self, seat: int) -> list[str]:
        """The model of the slot playing `seat`, else the first agent slot's,
        else analysis_models."""
        order = [self._slot_of_seat(seat)] + [sl for sl in self._slots]
        for sl in order:
            mid = getattr(sl.agent, "model_id", None)
            if isinstance(mid, str) and mid:
                return [mid]
        if self.analysis_models:
            return [self._analysis_model(m) for m in self.analysis_models]
        raise PlayError("bad_request", "no model to analyse with: no agent slot and no "
                        "analysis_models; pass models", {"field": "models"})

    def diagnostics(self, p: Principal, seat: int | None = None,
                    models: Sequence[str] | None = None, at_ply: int | None = None, *,
                    saliency: bool = False, _allow_spoil: bool = True) -> dict[str, Any]:
        """The Analyzer payload for `seat`'s decision at `at_ply`:
        seat defaults to the acting seat if p holds it, else p's lowest
        seat. ANOTHER seat's analysis uses that seat's information
        set, so it needs a principal that may reveal and marks it spoiled.
        Cached per (epoch, ply, seat = information-set owner, reveal,
        models); the principal filter (is_hint, chosen) runs after the
        cache. value_history: the seat's values (viewer terms) per ply up to
        the cursor. saliency=True adds 'saliency' (Analyzer.saliency with the
        primary model, same information set and rights; cached like the
        analysis)."""
        self._check_open()
        if self._forward is None:
            raise PlayError("bad_request", "diagnostics need model inference; this session "
                            "has no forward (start bgrl-serve with agents)",
                            {"field": "diagnostics"})
        if models is not None and (isinstance(models, str) or len(models) > 4):
            raise PlayError("bad_request", "models must be a list of at most 4 ids",
                            {"field": "models"})
        with self._lock:
            ply = self.history.head_ply if at_ply is None else self._check_ply(at_ply)
            state = self.history.state_at(ply)               # a fresh state (clone)
            sv = self._session_view()
            _, eff = curtain_state(sv, p)
            acting = acting_seat(state)
            if seat is None:
                if acting is not None and acting in eff.seats:
                    seat = acting
                elif eff.seats:
                    seat = min(eff.seats)
                elif acting is not None:
                    seat = acting
                else:
                    raise PlayError("bad_request", "no seat to analyse; pass seat",
                                    {"field": "seat"})
            try:
                seat = int(seat)
            except (TypeError, ValueError):
                raise PlayError("bad_request", f"bad seat {seat!r}", {"field": "seat"}) from None
            if not 0 <= seat < self.n:
                raise PlayError("bad_request", f"seat {seat} not in 0..{self.n - 1}",
                                {"field": "seat"})
            if seat not in eff.seats:
                # another seat's information set: reveal-only, spoils
                if not p.may_reveal:
                    raise PlayError("unauthorized", f"analysing P{seat} needs a revealing "
                                    f"principal ({p.id!r} holds {sorted(eff.seats)})", {})
                if p.id not in self.spoiled_by:
                    if not _allow_spoil:
                        raise PlayError("unauthorized", "would spoil", {})
                    self.spoiled_by.add(p.id)
                    self.version += 1
                    self._changed("settings")
                    sv = self._session_view()
            reveal = revealing(sv, p)
            mids = [self._analysis_model(m) for m in models] if models else \
                self._default_models(seat)
            epoch = self.history_epoch
            chosen = None
            if ply < self.history.head_ply and self.history.plies[ply].seat == seat:
                chosen = self.history.engine_move(ply)
            # (epoch, ply) names the state; seat is the information-set owner;
            # 'committed' because a head ply gains its chosen move later
            key = (epoch, ply, seat, seat, reveal, tuple(mids), chosen is not None)
            vkey = (epoch, seat, mids[0])
            with self._ana_lock:
                have = dict(self._vhist.get(vkey, {}))
            missing = [k for k in range(ply + 1) if k not in have]
            past = {k: (state if k == ply else self.history.state_at(k)) for k in missing}
            ev = self.history.events
            vis = None
            if ply < self.history.head_ply:
                rec = self.history.plies[ply]
                mover = None if rec.seat == CHANCE_PLAYER else rec.seat
                vis = move_visible(ev.move_vis[ply], mover, eff, revealed=ev.move_revealed(ply),
                                   reveal=reveal)
            is_hint = seat in eff.seats and self._slot_of_seat(seat).agent is None
        if self._analyzer is None:
            self._analyzer = Analyzer(self.gm, self._forward_checked, hooks=self.hooks)
        skey = ("saliency", epoch, ply, seat, mids[0])
        with self._ana_lock:
            ana = self._ana_cache.get(key)
            sal = self._ana_cache.get(skey) if saliency else None
        try:
            if ana is None:
                ana = self._analyzer.position(state, seat, mids, chosen_move=chosen, ply=ply,
                                              n=self.n)
            if saliency and sal is None:
                sal = self._analyzer.saliency(state, seat, mids[0], n=self.n)
            if missing:
                ks = sorted(past)
                vals = self._analyzer.value_series([past[k] for k in ks], seat, mids[0],
                                                   n=self.n)
                have = {**have, **dict(zip(ks, vals))}
        except PlayError:
            raise
        except BgrlError as e:
            raise PlayError("bad_request", f"analysis failed: {e}", {"field": "models"}) \
                from None
        with self._ana_lock:
            self._ana_cache[key] = ana
            if sal is not None:
                self._ana_cache[skey] = sal
            self._vhist[vkey] = have
            while len(self._ana_cache) > 128:
                self._ana_cache.popitem(last=False)
            while len(self._vhist) > 16:
                self._vhist.popitem(last=False)
        out = dict(ana)
        out["is_hint"] = bool(is_hint)
        if vis is False:
            out["chosen"] = None
        out["value_history"] = [{"ply": k, "values": have[k]} for k in range(ply + 1)]
        if sal is not None:
            out["saliency"] = sal
        return out

    analyze = diagnostics

    def _forward_checked(self, model_id: str, requests: list) -> list:
        try:
            return self._forward(model_id, requests)
        except PlayError:
            raise
        except BgrlError as e:
            raise PlayError("bad_request", f"model {model_id!r}: {e}", {"field": "models"}) \
                from None

    # ------------------------------------------------------------ macros
    def macros(self, p: Principal, anchor: str, depth: int = DEFAULT_DEPTH
               ) -> list[dict[str, Any]]:
        """Macros ending on `anchor` for the awaited seat `p` holds (lazy;
        [] when p is not awaited). Remembered for submit_macro until the
        next version."""
        if not isinstance(anchor, str) or not anchor or len(anchor) > 200:
            raise PlayError("bad_request", "anchor must be a non-empty str (<= 200 chars)",
                            {"field": "anchor"})
        depth = max(1, min(int(depth), 6))
        with self._lock:
            seat = self._held_awaited(p, raise_=False)
            if seat is None:
                return []
            ms = macros_for(self.hooks, self.history.state, seat, anchor, depth)
            mem = self._macro_mem.setdefault((self.version, p.id), {})
            if len(self._macro_mem) > 8:
                for k in [k for k in self._macro_mem if k[0] != self.version]:
                    del self._macro_mem[k]
            for m in ms:
                mem[m["id"]] = m
            return ms

    def submit_macro(self, p: Principal, macro_id: str, version: int) -> dict[str, Any]:
        """Apply a macro listed by macros() at this version, ply by ply. It
        stops at the first engine-flagged ply, chance outcome, illegal step,
        end of game or change of turn, and reports {snapshot, applied,
        total, stopped} (STOP_REASONS)."""
        self._check_mutator(p)
        with self._cond:
            self._check_version(p, version)
            seat = self._held_awaited(p)
            m = self._macro_mem.get((self.version, p.id), {}).get(macro_id)
            if m is None:
                raise PlayError("not_found", f"unknown macro {macro_id!r} at version "
                                f"{self.version} (request macros first)", {"what": "macro"})
            steps = list(m["steps"])
            applied, stopped = 0, "complete"
            for i, stp in enumerate(steps):
                st = self.history.state
                if st.is_terminal():
                    stopped = "over"
                    break
                if self._held_awaited(p, raise_=False) != seat:
                    stopped = "not_awaited"
                    break
                want = move_key(move_from_json(stp["move"]))
                legal = [mv for mv in st.legal_moves() if move_key(mv) == want]
                if not legal:
                    stopped = "illegal"
                    break
                n_before = self.history.head_ply
                self._commit(legal[0], seat, self._slot_of_seat(seat))
                applied += 1
                if i == len(steps) - 1:
                    break
                if self.history.state.is_terminal():
                    stopped = "over"
                    break
                if any(r.seat == CHANCE_PLAYER for r in self.history.plies[n_before:]):
                    stopped = "chance"
                    break
                if self.history.plies[n_before].blocks_undo:
                    stopped = "blocks_undo"
                    break
            return {"snapshot": self._snapshot(p), "applied": applied, "total": len(steps),
                    "stopped": stopped}

    def submit_selection(self, p: Principal, group: str, members: Sequence[Any],
                         version: int) -> Snapshot:
        """Commit a set selection as its canonical ply sequence: one ply per
        member in ascending key order, then the DONE move. Validated on a
        clone first: nothing commits on error."""
        self._check_mutator(p)
        with self._cond:
            self._check_version(p, version)
            seat = self._held_awaited(p)
            moves = expand_selection(self.hooks, self.history.state, seat, group,
                                     [move_from_json(m) for m in members]
                                     if isinstance(members, (list, tuple)) else members)
            for mv in moves:
                self._commit(mv, seat, self._slot_of_seat(seat))
            return self._snapshot(p)

    def _held_awaited(self, p: Principal, raise_: bool = True) -> int | None:
        """The awaited external seat `p` holds (lock held), else not_awaited
        (or None with raise_=False). The curtain must be confirmed. Not in
        a simultaneous round: selections and macros there would commit
        out of canonical order, so only submit() is accepted."""
        aw = self._awaiting()
        if aw.simultaneous:
            if not raise_:
                return None
            if p.read_only or not set(aw.simultaneous) & set(p.seats):
                raise PlayError("not_awaited", f"{p.id!r} is not awaited",
                                {"awaiting": aw.to_json()})
            raise PlayError("bad_request", "a simultaneous round is open: submit one move per "
                            "seat (selections and macros are serial-only)",
                            {"field": "move_ref", "awaiting": aw.to_json()})
        held = [s for s in aw.seats if s in p.seats]
        if aw.kind != "external" or not held or p.read_only:
            if not raise_:
                return None
            raise PlayError("not_awaited", f"{p.id!r} is not awaited",
                            {"awaiting": aw.to_json()})
        curtain, _ = curtain_state(self._session_view(), p)
        if curtain:
            if not raise_:
                return None
            raise PlayError("not_awaited", "confirm the curtain for "
                            f"P{held[0]} first (set curtain_confirm)",
                            {"awaiting": aw.to_json()})
        return held[0]

    def submit(self, p: Principal, move_ref: Any, version: int) -> Snapshot:
        """Commit a move for the awaited seat `p` holds (move_ref resolution:
        id, notation, JSON move, unique label prefix).

        SIMULTANEOUS ROUND: the move is resolved against
        legal_for(state, seat) and BUFFERED for p's open seat (views.sim_seat;
        a second submit replaces it, withdraw() takes it back); once every
        open external seat has submitted, the round commits in canonical
        (engine) order, so the GameLog does not depend on who submitted
        first. The version check accepts any version since the round's last
        commit."""
        self._check_mutator(p)
        with self._cond:
            seat = self._sim_seat(p)
            if seat is not None:
                self._check_sim_version(p, version)
                st = self.history.state
                moves = self.hooks.legal_for(st, seat)
                views, _ = self.hooks.legal_views(st, seat, moves=moves)
                v = self.hooks.resolve_move_ref(st, views, move_ref)
                self._sim_buf.pop(seat, None)            # re-insert: newest last
                self._sim_buf[seat] = (moves[legal_index(v)], v)
                self.version += 1
                self._changed("submit")
                self._sim_flush()
                return self._snapshot(p)
            self._check_version(p, version)
            seat = self._held_awaited(p)
            st = self.history.state
            views, _ = self.hooks.legal_views(st, seat)
            v = self.hooks.resolve_move_ref(st, views, move_ref)
            move = list(st.legal_moves())[legal_index(v)]
            self._commit(move, seat, self._slot_of_seat(seat))
            return self._snapshot(p)

    def withdraw(self, p: Principal, version: int, seat: int | None = None) -> Snapshot:
        """Take back a buffered simultaneous-phase submission before its round
        commits: `seat`, or p's most recent one. Same version rule
        as a simultaneous submit."""
        self._check_mutator(p)
        with self._cond:
            aw = self._awaiting()
            if not aw.simultaneous:
                raise PlayError("bad_request", "no simultaneous round is open",
                                {"field": "withdraw"})
            self._check_sim_version(p, version)
            curtain, eff = curtain_state(self._session_view(), p)
            mine = [s for s in self._sim_buf if s in eff.seats and not curtain]
            if seat is not None:
                try:
                    seat = int(seat)
                except (TypeError, ValueError):
                    raise PlayError("bad_request", f"bad seat {seat!r}",
                                    {"field": "seat"}) from None
                if seat not in mine:
                    raise PlayError("not_found", f"no submission of P{seat} for {p.id!r}",
                                    {"what": "submission"})
            elif not mine:
                raise PlayError("not_found", f"{p.id!r} has no submission to withdraw",
                                {"what": "submission"})
            else:
                seat = mine[-1]
            del self._sim_buf[seat]
            self.version += 1
            self._changed("submit")
            return self._snapshot(p)

    def step_agent(self, p: Principal, version: int, n: int = 1,
                   until: str | None = None) -> StepResult:
        """Manual playback: run agent decisions in the caller's thread. The
        version is REQUIRED: a concurrent duplicate step gets stale_version
        (its decision is discarded by the CAS commit)."""
        self._check_mutator(p)
        if until not in (None, "external"):
            raise PlayError("bad_request", f"until must be 'external' or None, got {until!r}",
                            {"field": "until"})
        if until is None and (isinstance(n, bool) or int(n) < 1):
            raise PlayError("bad_request", f"n must be >= 1, got {n!r}", {"field": "n"})
        with self._cond:
            self._check_version(p, version)
            if self.playback.mode != "manual":
                raise PlayError("bad_request", "step_agent needs playback 'manual' (the auto "
                                "runner owns the clock)", {"field": "playback"})
            v = self.version
        limit = math.inf if until == "external" else int(n)
        decisions, stopped = 0, "n"
        while decisions < limit:
            with self._cond:
                if self.version != v:
                    if decisions == 0:
                        self._check_version(p, version)
                    stopped = "stale"
                    break
                aw = self._awaiting()
                if aw.kind != "agent":
                    stopped = aw.kind
                    break
                job = self._capture()
            result = self._run_job(job)
            with self._cond:
                ok = self._finish_job(job, result)
                if not ok:
                    if decisions == 0:
                        raise PlayError("stale_version", "another client stepped first",
                                        {"snapshot": self._snapshot(p).to_json()})
                    stopped = "stale"
                    break
                decisions += 1
                v = self.version
        with self._lock:
            return StepResult(self._snapshot(p), decisions, stopped)

    def set(self, p: Principal, version: int, *, playback: Playback | Mapping | str | None = None,
            play_mode: str | None = None, reveal: bool | None = None,
            curtain_confirm: int | None = None) -> Snapshot:
        """Change session settings: playback (anyone not read-only),
        play_mode (host), reveal (a host: adds it to spoiled_by),
        curtain_confirm (a seat the principal holds)."""
        self._check_mutator(p)
        with self._cond:
            self._check_version(p, version)
            changed = False
            if playback is not None:
                if isinstance(playback, str):
                    pb = replace(self.playback, mode=playback)
                elif isinstance(playback, Mapping):
                    pb = Playback.from_json({**self.playback.to_json(), **dict(playback)})
                else:
                    pb = playback
                if pb.mode not in ("manual", "auto") or int(pb.delay_ms) < 0:
                    raise PlayError("bad_request", f"bad playback {pb!r}", {"field": "playback"})
                self.playback = pb
                changed = True
            if play_mode is not None:
                self._check_host(p, "changing play_mode")
                if play_mode not in ("normal", "diagnostic"):
                    raise PlayError("bad_request", f"play_mode {play_mode!r}",
                                    {"field": "play_mode"})
                self.play_mode = play_mode
                changed = True
            if reveal is not None:
                if not reveal:
                    raise PlayError("bad_request", "a reveal cannot be taken back",
                                    {"field": "reveal"})
                if not p.may_reveal:
                    raise PlayError("unauthorized", f"principal {p.id!r} may not reveal", {})
                self.spoiled_by.add(p.id)
                changed = True
            if curtain_confirm is not None:
                if int(curtain_confirm) not in p.seats:
                    raise PlayError("unauthorized", f"{p.id!r} does not hold seat "
                                    f"{curtain_confirm}", {})
                self.curtain_seat = int(curtain_confirm)
                changed = True
            if changed:
                self.version += 1
                self._changed("settings")
            self._ensure_runner()
            return self._snapshot(p)

    # ------------------------------------------------------------ undo, branch, load, restart
    def undo_depth(self, p: Principal) -> int:
        with self._lock:
            return undo_depth_for(self.history, self._session_view(), p)

    def undo(self, p: Principal, version: int) -> Snapshot:
        """Remove ONE ply (not kept as a variation) and restore
        state_at(ply - 1) exactly. Normal mode: only the
        principal's own trailing external plies, never across an
        engine-flagged ply or another controller's ply, and not once the
        game is over. Diagnostic mode: anything (also leaves 'over' /
        'crashed'). Explicit chance plies are undone with the decision
        before them."""
        self._check_mutator(p)
        with self._cond:
            self._check_version(p, version)
            depth = undo_depth_for(self.history, self._session_view(), p)
            if depth < 1:
                why = "; ".join(r for r in self.capabilities.reasons if "undo" in r)
                raise PlayError("bad_request", "nothing this principal may undo"
                                + (f" ({why})" if why else ""), {"field": "undo_depth"})
            h = self.history
            k = h.head_ply - 1
            while k > 0 and h.plies[k].seat == CHANCE_PLAYER:
                k -= 1
            h.truncate(k)
            self._clear_outcome()
            self._new_epoch("undo")
            return self._snapshot(p)

    def branch(self, p: Principal, ply: int, version: int) -> Snapshot:
        """Continue from main-line ply `ply`, keeping the plies after it as
        a variation. Needs the 'branch' capability. Normal mode
        allows only as far back as undo would; diagnostic mode anywhere."""
        self._check_mutator(p)
        with self._cond:
            self._check_version(p, version)
            if not self.capabilities.branch:
                raise PlayError("bad_request", "branching is disabled: "
                                + "; ".join(self.capabilities.reasons), {"field": "branch"})
            h = self.history
            ply = h.check_ply(ply)
            if ply == h.head_ply:
                raise PlayError("bad_request", f"nothing after ply {ply} to branch from",
                                {"field": "ply"})
            depth = undo_depth_for(h, self._session_view(), p)
            if h.head_ply - ply > depth:
                raise PlayError("bad_request", f"branching back {h.head_ply - ply} plies needs "
                                f"diagnostic mode (undo depth {depth})", {"field": "ply"})
            h.branch(ply)
            self._clear_outcome()
            self._new_epoch("branch")
            return self._snapshot(p)

    def switch_variation(self, p: Principal, path: Sequence[Sequence[int]], version: int
                         ) -> Snapshot:
        """Make the variation at `path` ([[at_ply, index], ...] from
        history_view) the main line; the replaced line is kept as a
        variation. Same rights as branch: the
        'branch' capability, and in normal mode only as far back as undo
        would reach."""
        self._check_mutator(p)
        try:
            steps = [(int(k), int(i)) for k, i in path]
        except (TypeError, ValueError):
            raise PlayError("bad_request", "path must be [[at_ply, index], ...]",
                            {"field": "path"}) from None
        if not steps:
            raise PlayError("bad_request", "empty variation path", {"field": "path"})
        with self._cond:
            self._check_version(p, version)
            if not self.capabilities.branch:
                raise PlayError("bad_request", "variations are disabled: "
                                + "; ".join(self.capabilities.reasons), {"field": "branch"})
            h = self.history
            h.variation(steps)
            depth = undo_depth_for(h, self._session_view(), p)
            if h.head_ply - steps[0][0] > depth:
                raise PlayError("bad_request", f"switching {h.head_ply - steps[0][0]} plies "
                                f"back needs diagnostic mode (undo depth {depth})",
                                {"field": "path"})
            h.switch_variation(steps)
            self._clear_outcome()
            self._resolve_chance()
            self._new_epoch("variation")
            return self._snapshot(p)

    def resign(self, p: Principal, version: int) -> Snapshot:
        """The principal's slot (its awaited seat, else its lowest seat)
        resigns: scored as a loss (ffa), over.reason 'resign:<slot>'."""
        self._check_mutator(p)
        with self._cond:
            self._check_version(p, version)
            if not p.seats:
                raise PlayError("unauthorized", f"{p.id!r} holds no seat", {})
            aw = self._awaiting()
            if aw.kind in ("over", "crashed"):
                raise PlayError("bad_request", f"the game is {aw.kind}", {"field": "resign"})
            held = [s for s in aw.seats if s in p.seats]
            seat = held[0] if held else min(p.seats)
            sl = self._slot_of_seat(seat)
            self._forced_over = self._loss_over({seat}, f"resign:{sl.index}")
            self._sim_buf = {}
            self.version += 1
            self._changed("over")
            return self._snapshot(p)

    def save(self, p: Principal) -> GameLog | dict[str, Any]:
        """The FULL GameLog for the host or once the game is over;
        otherwise the principal's redacted viewer log (not loadable). A host
        taking the full log of an unfinished hidden-information game is
        marked spoiled (the log holds the seed and every hidden move)."""
        self._check_open()
        with self._cond:
            over = self._awaiting().kind in ("over", "crashed")
            glog = self._gamelog_locked()
            if p.kind == "host" or over:
                if p.kind == "host" and not over and self.gm.hidden_info \
                        and p.id not in self.spoiled_by:
                    self.spoiled_by.add(p.id)
                    glog.spoiled_by = sorted(self.spoiled_by)
                    self.version += 1
                    self._changed("settings")
                return glog
            sv = self._session_view()
            _, eff = curtain_state(sv, p)
            return play_gamelog.viewer_log(self.hooks, glog, eff, reveal=revealing(sv, p),
                                           game_cfg=self.game_cfg)

    def load(self, p: Principal, gamelog: Any, ply: int | None = None,
             expect_error: bool = False, version: int | None = None
             ) -> Snapshot | LoadReport:
        """Replace the game by a GameLog (host only; needs 'save_load'):
        verify_replay, then rebuild the history (plies[:ply] when ply is
        given), variations, play_mode, spoiled_by and the agents. A log that
        does not replay -> bad_request with the LoadReport in details.
        expect_error=True (crash fixtures) returns the LoadReport; on success
        the session holds the position BEFORE the recorded error ply."""
        self._check_mutator(p)
        self._check_host(p, "load")
        glog = play_gamelog.load(gamelog)
        with self._cond:
            if version is not None:
                self._check_version(p, version)
            if not self.capabilities.save_load:
                raise PlayError("bad_request", "save/load is disabled: "
                                + "; ".join(self.capabilities.reasons), {"field": "load"})
            if glog.game and glog.game != self.game:
                raise PlayError("bad_request", f"GameLog is for {glog.game!r}, this session "
                                f"plays {self.game!r}", {"field": "game"})
            try:
                n = self.gm.num_players(glog.spec)
            except BgrlError as e:
                raise PlayError("bad_request", f"GameLog spec: {e}", {"field": "spec"}) from None
            if n != self.n:
                raise PlayError("bad_request", f"GameLog has {n} players, this session "
                                f"{self.n}", {"field": "spec"})
            plies = list(glog.plies)
            upto = None if ply is None else int(ply)
            if upto is not None and not 0 <= upto <= len(plies):
                raise PlayError("bad_request", f"ply {upto} out of [0, {len(plies)}]",
                                {"field": "ply"})
            res = glog.result or {}
            if expect_error:
                rep = verify_replay(self.gm, glog, expect_error=True, game_cfg=self.game_cfg)
                if not rep.ok:
                    return rep
                upto = int(glog.error["ply"])
            else:
                rep = verify_replay(self.gm, glog, upto, game_cfg=self.game_cfg,
                                    check_result=res.get("reason") in (None, "terminal"))
                if not rep.ok:
                    raise PlayError("bad_request", f"GameLog does not replay: {rep.error} at "
                                    f"ply {rep.ply}: {rep.message}",
                                    {"field": "gamelog", "report": rep.to_json()})
            keep = plies if upto is None else plies[:upto]
            self.spec = dict(glog.spec)
            self._reset_history(int(glog.seed))
            for d in keep:
                self.history.apply_logged(d)
            self.history.attach_variations(keep, glog.extra.get("head_variations")
                                           if upto is None else None)
            self.play_mode = glog.play_mode
            self.spoiled_by = set(glog.spoiled_by)
            reason = str(res.get("reason") or "")
            if upto is None and reason.startswith(("resign:", "forfeit:")):
                self._restore_loss(res, reason)
            self._resolve_chance()
            self._new_epoch("load")
            return rep if expect_error else self._snapshot(p)

    def _restore_loss(self, res: Mapping[str, Any], reason: str) -> None:
        returns = {k: tuple(float(x) for x in v) for k, v in (res.get("returns") or {}).items()}
        prim = returns.get(self.gm.primary_stream, ())
        self._forced_over = Over(returns=returns, raw_outcome=res.get("raw_outcome"),
                                 ranking=ranking(prim) if prim else (), reason=reason)
        if reason.startswith("forfeit:"):
            try:
                self._slots[int(reason.split(":", 1)[1])].forfeited = True
            except (ValueError, IndexError):
                pass

    def restart(self, p: Principal, same_seed: bool, version: int) -> Snapshot:
        """A new game with the same controllers: a fresh seed, or the same
        seed (omniscient -> host only). A new seed clears spoiled_by."""
        self._check_mutator(p)
        with self._cond:
            self._check_version(p, version)
            if same_seed:
                self._check_host(p, "same-seed restart")
                seed = self.seed
            else:
                seed = secrets.randbits(62)
                self.spoiled_by = set()
            self._reset_history(seed)
            self._resolve_chance()
            self._new_epoch("restart")
            return self._snapshot(p)

    def restore_counters(self, version: int, history_epoch: int, *,
                         playback: Playback | None = None,
                         curtain_seat: int | None = None) -> None:
        """Trusted (SessionManager resume): reinstate the counters and
        playback of a resumed session so its clients continue seamlessly."""
        with self._cond:
            self.version = int(version)
            self.history_epoch = int(history_epoch)
            if playback is not None:
                self.playback = playback
            self.curtain_seat = None if curtain_seat is None else int(curtain_seat)
            self._cond.notify_all()
            self._ensure_runner()

    def close(self) -> None:
        """Stop the runner and notify listeners (final autosave)."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._closed_evt.set()
            self._changed("close")
        r = self._runner
        if r is not None and r is not threading.current_thread():
            r.join(timeout=5.0)
        for sl in self._slots:                 # program controllers: 'end'
            fn = getattr(sl.agent, "close", None) if sl.kind == "external" else None
            if callable(fn):
                try:
                    fn()
                except Exception as exc:  # noqa: BLE001 -- agent code is untrusted
                    log.warning("session %s: slot %d close failed: %s", self.id, sl.index, exc)

    @property
    def closed(self) -> bool:
        return self._closed

    # ------------------------------------------------------------ GameLog
    @property
    def session_dir(self) -> Path:
        """runs_root/sessions/<id> (crash logs, autosave)."""
        return resolve_runs_root(self._runs_root) / "sessions" / self.id

    def gamelog(self) -> GameLog:
        """The FULL (omniscient) GameLog -- trusted callers only (autosave,
        server-side saves); principals use save()."""
        with self._lock:
            return self._gamelog_locked()

    def _gamelog_locked(self) -> GameLog:
        h = self.history
        slots = []
        for sl in self._slots:
            slots.append({"slot": sl.index, "controller": sl.label,
                          "agent_id": None if sl.agent is None else getattr(sl.agent, "id", None),
                          "settings": {"seats": list(sl.seats), "temperature": sl.temperature,
                                       "on_failure": sl.on_failure}})
        over = self._over() if self._crashed is None else None
        result = None
        if over is not None:
            result = {"returns": {k: list(v) for k, v in over.returns.items()},
                      "raw_outcome": over.raw_outcome,
                      "truncated": over.reason != "terminal", "reason": over.reason}
        extra: dict[str, Any] = {}
        hv = h.head_variations_json()
        if hv:
            extra["head_variations"] = hv
        chance = play_gamelog.chance_log_of(h.events.records)
        return GameLog(game=self.game, spec=dict(self.spec), seed=self.seed,
                       plies=h.to_gamelog_plies(),
                       game_module_version=getattr(self.gm, "version", None),
                       encoder_version=getattr(self.gm.encoder, "encoder_version", None),
                       slots=slots, play_mode=self.play_mode,
                       spoiled_by=sorted(self.spoiled_by), digest_kind=h.digest_kind,
                       digest_version=h.digest_version, result=result,
                       chance_log=chance or None,
                       error=dict(self._crashed) if self._crashed else None, extra=extra)


__all__ = ["Session", "StepResult", "cli_safe_token", "FORMS", "LONG_POLL_S", "ON_FAILURE"]

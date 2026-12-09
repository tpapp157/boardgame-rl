"""SessionManager: many sessions, tokens, autosave and resume.

  * create / get / list / close; at most max_sessions (default 64); sessions
    idle longer than idle_ttl_s (default 2 h) are closed by a reaper thread
    (reap() is public; the clock is injectable for tests).
  * Tokens (secrets.token_urlsafe(24)): one host token and one per slot.
    principal_for(sid, token) maps them to the session's Principals: the
    host, 'slot<i>' (a 'seat' principal for external slots, read-only
    'spectator_seat' for agent slots); no token -> the spectator when
    allow_spectators, else unauthorized; an unknown token -> unauthorized.
  * Capability check (hooks.check_capabilities) once per (game, spec), cached.
  * Autosave: after every ply / epoch / settings change the FULL GameLog is
    written atomically to runs_root/sessions/<sid>/autosave.json (with the
    session counters under 'session_state'), and session.json holds the
    settings, seating and tokens. resume_all() (run at start by default)
    rebuilds every session that was not closed via Session.load, restoring
    version and history_epoch so clients continue where they were.
    session.json holds bearer tokens: runs_root must be local and
    single-user.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from bgrl.core.gamelog import canonical_json
from bgrl.core.io import atomic_write_json, ensure_dir, read_json
from bgrl.core.play import game_path
from bgrl.core.resolve import runs_root as resolve_runs_root
from bgrl.play.hooks import Hooks, check_capabilities
from bgrl.play.session import Session, cli_safe_token
from bgrl.play.types import Capabilities, Playback, PlayError, Principal, SessionSettings

log = logging.getLogger(__name__)

MAX_SESSIONS = 64
IDLE_TTL_S = 2 * 3600.0
REAPER_INTERVAL_S = 60.0
AUTOSAVE = "autosave.json"
SESSION_FILE = "session.json"


@dataclass
class _Entry:
    session: Session
    host_token: str
    slot_tokens: dict[int, str]
    last_access: float
    seating: tuple[int, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def tokens_json(self) -> dict[str, Any]:
        return {"host": self.host_token,
                "slots": {str(k): v for k, v in sorted(self.slot_tokens.items())}}


@dataclass(frozen=True)
class Created:
    """create() result: the session id, its tokens and the session."""
    sid: str
    tokens: dict[str, Any]
    session: Session


class SessionManager:
    """Sessions of ONE game module (a server serves one game)."""

    def __init__(self, gm: Any, *, game: str | None = None,
                 runs_root: str | Path | None = None, max_sessions: int = MAX_SESSIONS,
                 idle_ttl_s: float = IDLE_TTL_S, clock: Callable[[], float] = time.monotonic,
                 reaper_interval_s: float | None = REAPER_INTERVAL_S, autosave: bool = True,
                 resume: bool = True, allow_spectators: bool = True,
                 py_controllers: Mapping[str, Any] | None = None, allow_py_import: bool = False,
                 agent_factory: Callable[[str], Any] | None = None,
                 forward: Callable[[str, list], list] | None = None, device: str = "cpu",
                 capability_budget_s: float = 1.0, programs: Any = None):
        self.gm = gm
        self.hooks = Hooks(gm)
        self.game = game or game_path(gm)
        self._runs_root = runs_root
        self.max_sessions = int(max_sessions)
        self.idle_ttl_s = float(idle_ttl_s)
        self.clock = clock
        self.autosave = bool(autosave)
        self.allow_spectators = bool(allow_spectators)
        self._session_kw = dict(py_controllers=py_controllers, allow_py_import=allow_py_import,
                                agent_factory=agent_factory, forward=forward, device=device,
                                programs=programs)     # ExternalDispatcher
        self.programs = programs
        self.capability_budget_s = float(capability_budget_s)
        self._lock = threading.RLock()
        self._entries: dict[str, _Entry] = {}
        self._caps: dict[str, Capabilities] = {}
        self._stop = threading.Event()
        self._reaper: threading.Thread | None = None
        if resume:
            self.resume_all()
        if reaper_interval_s is not None and reaper_interval_s > 0:
            self._reaper = threading.Thread(target=self._reap_loop, args=(float(reaper_interval_s),),
                                            name="session-reaper", daemon=True)
            self._reaper.start()

    # ------------------------------------------------------------ paths
    @property
    def runs_root(self) -> Path:
        return resolve_runs_root(self._runs_root)

    def session_dir(self, sid: str) -> Path:
        return self.runs_root / "sessions" / sid

    # ------------------------------------------------------------ capabilities
    def resolve_spec(self, settings: SessionSettings) -> dict[str, Any]:
        if settings.preset is not None and settings.spec is None:
            presets = self.hooks.spec_options().get("presets", {})
            if settings.preset not in presets:
                raise PlayError("not_found", f"unknown preset {settings.preset!r}",
                                {"what": "preset"})
            return dict(presets[settings.preset])
        return dict(settings.spec or {})

    def capabilities_for(self, spec: Mapping[str, Any]) -> Capabilities:
        """check_capabilities once per (game, spec), cached."""
        key = canonical_json(dict(spec))
        with self._lock:
            caps = self._caps.get(key)
            if caps is None:
                caps = self._caps[key] = check_capabilities(
                    self.gm, dict(spec), budget_s=self.capability_budget_s)
            return caps

    # ------------------------------------------------------------ lifecycle
    def create(self, settings: SessionSettings | None = None, *,
               seating: Sequence[int] | str | None = None) -> Created:
        settings = settings if settings is not None else SessionSettings()
        with self._lock:
            if len(self._entries) >= self.max_sessions:
                self.reap()
            if len(self._entries) >= self.max_sessions:
                raise PlayError("bad_request", f"too many sessions (max_sessions="
                                f"{self.max_sessions}); close one first",
                                {"field": "max_sessions"})
            sid = self._new_sid()
            caps = self.capabilities_for(self.resolve_spec(settings))
            s = Session(self.gm, settings, session_id=sid, runs_root=self._runs_root,
                        game=self.game, seating=seating, capabilities=caps, **self._session_kw)
            n_slots = len(s.seat_of_slot)
            e = _Entry(s, cli_safe_token(24),
                       {i: cli_safe_token(24) for i in range(n_slots)},
                       self.clock(), tuple(s.seat_of_slot))
            self._entries[sid] = e
            self._attach(e)
            self._write_session_file(e)
            self._autosave(s)
            return Created(sid, e.tokens_json(), s)

    def _new_sid(self) -> str:
        while True:
            # never a leading '-': argparse would read `--session -xyz` as an
            # option
            sid = cli_safe_token(12)
            if sid not in self._entries and not self.session_dir(sid).exists():
                return sid

    def _attach(self, e: _Entry) -> None:
        def on_change(session: Session, kind: str) -> None:
            if kind == "submit":
                # a buffered simultaneous submission is not in the GameLog; it is not autosaved and does not survive a resume
                return
            if kind == "settings":
                self._write_session_file(e)
            if kind == "close":
                self._write_session_file(e, closed=True)
            self._autosave(session)
        e.session.listeners.append(on_change)

    def get(self, sid: str) -> Session:
        with self._lock:
            e = self._entries.get(sid)
            if e is None:
                raise PlayError("not_found", f"no session {sid!r}", {"what": "session"})
            e.last_access = self.clock()
            return e.session

    def tokens(self, sid: str) -> dict[str, Any]:
        with self._lock:
            self.get(sid)
            return self._entries[sid].tokens_json()

    def principal_for(self, sid: str, token: str | None) -> Principal:
        """The Principal a bearer token stands for in session `sid`."""
        s = self.get(sid)
        e = self._entries[sid]
        if not token:
            if self.allow_spectators:
                return s.spectator
            raise PlayError("unauthorized", "a token is required", {})
        if secrets.compare_digest(str(token), e.host_token):
            return s.host
        for slot, t in e.slot_tokens.items():
            if secrets.compare_digest(str(token), t):
                return s.principal_for_slot(slot)
        raise PlayError("unauthorized", "unknown token", {})

    def list(self) -> list[dict[str, Any]]:
        now = self.clock()
        with self._lock:
            out = []
            for sid, e in self._entries.items():
                s = e.session
                with s._lock:
                    out.append({"sid": sid, "game": s.game, "created": s.created,
                                "head_ply": s.history.head_ply,
                                "awaiting": s._awaiting().to_json(),
                                "idle_s": max(0.0, now - e.last_access)})
            return out

    def __len__(self) -> int:
        return len(self._entries)

    def close(self, sid: str) -> None:
        """Close a session (final autosave, marked closed: not resumed)."""
        with self._lock:
            e = self._entries.pop(sid, None)
        if e is None:
            raise PlayError("not_found", f"no session {sid!r}", {"what": "session"})
        e.session.close()

    def reap(self) -> list[str]:
        """Close sessions idle longer than idle_ttl_s; returns their ids."""
        now = self.clock()
        with self._lock:
            idle = [sid for sid, e in self._entries.items()
                    if now - e.last_access > self.idle_ttl_s]
        for sid in idle:
            log.info("session %s idle > %.0f s: closing", sid, self.idle_ttl_s)
            try:
                self.close(sid)
            except PlayError:
                pass
        return idle

    def _reap_loop(self, interval: float) -> None:
        while not self._stop.wait(interval):
            try:
                self.reap()
            except Exception:  # noqa: BLE001 -- the reaper must survive
                log.exception("session reaper failed")

    def shutdown(self) -> None:
        """Stop the reaper and every session WITHOUT marking them closed
        (a final autosave each), so the next start resumes them."""
        self._stop.set()
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
        for e in entries:
            e.session.listeners.clear()
            self._autosave(e.session)
            e.session.close()
        if self._reaper is not None and self._reaper is not threading.current_thread():
            self._reaper.join(timeout=5.0)
        if self.programs is not None:          # kill every agent process
            self.programs.close()

    # ------------------------------------------------------------ autosave
    def _write_session_file(self, e: _Entry, closed: bool = False) -> None:
        if not self.autosave:
            return
        s = e.session
        d = {"sid": s.id, "game": s.game, "created": s.created, "closed": bool(closed),
             "settings": s.settings.to_json(), "seating": list(e.seating),
             "tokens": e.tokens_json()}
        try:
            atomic_write_json(ensure_dir(self.session_dir(s.id)) / SESSION_FILE, d)
        except OSError as exc:
            log.error("session %s: cannot write %s: %s", s.id, SESSION_FILE, exc)

    def _autosave(self, s: Session) -> None:
        if not self.autosave:
            return
        try:
            with s._lock:
                glog = s.gamelog()
                glog.extra["session_state"] = {
                    "version": s.version, "history_epoch": s.history_epoch,
                    "playback": s.playback.to_json(), "curtain_seat": s.curtain_seat}
            glog.write(ensure_dir(self.session_dir(s.id)) / AUTOSAVE)
        except Exception:  # noqa: BLE001 -- autosave never breaks a session
            log.exception("session %s: autosave failed", s.id)

    def resume_all(self) -> list[str]:
        """Rebuild every saved, not-closed session of this game under
        runs_root/sessions; returns the resumed ids. A session that cannot
        be rebuilt (other game, verify failure, crashed log) is skipped
        with a warning and left on disk."""
        root = self.runs_root / "sessions"
        if not root.is_dir():
            return []
        out = []
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            if d.name in self._entries:
                continue
            try:
                sid = self._resume(d)
            except Exception as exc:  # noqa: BLE001
                log.warning("session %s not resumed: %s: %s", d.name, type(exc).__name__, exc)
                continue
            if sid:
                out.append(sid)
        return out

    def _resume(self, d: Path) -> str | None:
        sf, af = d / SESSION_FILE, d / AUTOSAVE
        if not sf.exists() or not af.exists():
            return None
        meta = read_json(sf)
        if meta.get("closed") or meta.get("game") != self.game:
            return None
        if len(self._entries) >= self.max_sessions:
            log.warning("session %s not resumed: max_sessions reached", d.name)
            return None
        settings = SessionSettings.from_json(meta["settings"])
        glog = read_json(af)
        state = dict(glog.get("session_state") or {})
        if glog.get("error"):
            log.warning("session %s not resumed: its game crashed (%s)", d.name,
                        glog["error"].get("message"))
            return None
        caps = self.capabilities_for(glog.get("spec") or self.resolve_spec(settings))
        # built in manual playback so no runner moves before the load
        manual = replace(settings, playback=Playback("manual", settings.playback.delay_ms))
        s = Session(self.gm, manual, session_id=meta["sid"], runs_root=self._runs_root,
                    game=self.game, seating=meta.get("seating") or None, capabilities=caps,
                    **self._session_kw)
        s.settings = settings
        s.load(s.host, glog)
        s.restore_counters(int(state.get("version", s.version)),
                           int(state.get("history_epoch", s.history_epoch)),
                           playback=Playback.from_json(state["playback"])
                           if state.get("playback") else settings.playback,
                           curtain_seat=state.get("curtain_seat"))
        toks = meta.get("tokens") or {}
        e = _Entry(s, toks["host"], {int(k): v for k, v in toks.get("slots", {}).items()},
                   self.clock(), tuple(s.seat_of_slot))
        s.created = float(meta.get("created", s.created))
        with self._lock:
            self._entries[s.id] = e
        self._attach(e)
        log.info("session %s resumed at ply %d", s.id, s.history.head_ply)
        return s.id


__all__ = ["SessionManager", "Created", "MAX_SESSIONS", "IDLE_TTL_S", "AUTOSAVE",
           "SESSION_FILE"]

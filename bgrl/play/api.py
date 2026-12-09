"""The public Python API of bgrl.play.

    from bgrl.play.api import new_local_session
    s, me = new_local_session("mypkg.mygame:GAME", vs=["bot:random"])
    obs = s.observe(me)
    s.submit(me, obs.snapshot.legal[0].id, obs.snapshot.version)

Everything here is a re-export except new_local_session(). In-process
callers are trusted: they hold the Session and construct Principals.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bgrl.core.game import GameModule, load_game
from bgrl.core.gamelog import GameLog, LoadReport
from bgrl.play.hooks import Hooks
from bgrl.play.manager import Created, SessionManager
from bgrl.play.session import Session, StepResult
from bgrl.play.types import (Awaiting, Event, LegalMoveView, Observation, Over, Playback,
                             PlayError, Principal, SessionSettings, Snapshot, Timeouts)


def new_local_session(gm: GameModule | str, *, vs: Sequence[str] = ("bot:random",),
                      seat: int = 0, spec: Mapping[str, Any] | None = None,
                      preset: str | None = None, seed: int | None = None,
                      play_mode: str = "normal", playback: str = "manual",
                      delay_ms: int = 0, handoff: str = "none",
                      runs_root: str | Path | None = None, game: str | None = None,
                      **session_kw: Any) -> tuple[Session, Principal]:
    """A one-human session: `seat` is 'external:human', the other seats take
    the `vs` controllers in seat order (the last one repeats). Returns
    (session, the human's Principal); session.host is the omniscient host."""
    if isinstance(gm, str):
        game = game or gm
        gm = load_game(gm)
    if spec is None and preset is None:
        spec = {}
    if preset is not None:
        presets = Hooks(gm).spec_options().get("presets", {})
        if preset not in presets:
            raise PlayError("not_found", f"unknown preset {preset!r}", {"what": "preset"})
        n = gm.num_players(dict(presets[preset]))
    else:
        n = gm.num_players(dict(spec))
    if not 0 <= int(seat) < n:
        raise PlayError("bad_request", f"seat {seat} out of [0, {n})", {"field": "seat"})
    others = list(vs) or ["bot:random"]
    slots, k = [], 0
    for s in range(n):
        if s == int(seat):
            slots.append("external:human")
        else:
            slots.append(others[min(k, len(others) - 1)])
            k += 1
    settings = SessionSettings(spec=None if preset is not None else dict(spec), preset=preset,
                               seed=seed, slots=tuple(slots), play_mode=play_mode,
                               playback=Playback(playback, int(delay_ms)), handoff=handoff)
    sess = Session(gm, settings, runs_root=runs_root, game=game, **session_kw)
    return sess, sess.principal_for_slot(int(seat))


__all__ = ["Session", "StepResult", "SessionSettings", "Principal", "SessionManager", "Created",
           "GameLog", "LoadReport", "Snapshot", "Observation", "LegalMoveView", "Event",
           "Awaiting", "Over", "Playback", "Timeouts", "PlayError", "new_local_session"]

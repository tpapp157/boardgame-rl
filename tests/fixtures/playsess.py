"""Session test helpers: Goofspiel sessions and scripted agents."""

from __future__ import annotations

import dataclasses
import threading
import time

from bgrl.core.agents import ActInfo, AgentBase
from bgrl.play.session import Session
from bgrl.play.types import Capabilities, Playback, SessionSettings
from fixtures import crashgoof
from fixtures import goofplay as GP

SEED = 777
CRASH_GM = dataclasses.replace(crashgoof.CRASHGOOF, hooks=GP.HOOKS)


def settings(*slots, playback="manual", delay_ms=0, spec=None, **kw):
    return SessionSettings(spec=dict(spec or GP.SPEC), seed=kw.pop("seed", SEED),
                           slots=tuple(slots), playback=Playback(playback, delay_ms), **kw)


def session(*slots, gm=None, runs_root=None, py=None, **kw):
    return Session(gm or GP.GM, settings(*slots, **kw), runs_root=runs_root,
                   game=GP.GAME_PATH, py_controllers=py, capabilities=Capabilities())


class FirstMove(AgentBase):
    """Plays the first legal move; records its lifecycle calls."""

    def __init__(self, delay_s=0.0, barrier=None, gate=None):
        self.id = "py:first"
        self.delay_s = delay_s
        self.barrier = barrier
        self.gate = gate
        self.started = threading.Event()
        self.starts = []
        self.seen = []

    def on_game_start(self, spec, seat):
        self.starts.append(seat)
        self.seen = []

    def observe(self, move):
        self.seen.append(move)

    def act(self, state, player, rng):
        if False:
            yield []
        self.started.set()
        if self.barrier is not None:
            self.barrier.wait(5)
        if self.gate is not None:
            self.gate.wait(5)
        if self.delay_s:
            time.sleep(self.delay_s)
        return state.legal_moves()[0], ActInfo()


class Raiser(AgentBase):
    id = "py:raiser"

    def act(self, state, player, rng):
        if False:
            yield []
        raise RuntimeError("agent bug")


def wait_until(sess, p, cond, timeout=10.0):
    """Long-poll observe until cond(snapshot) holds; returns the snapshot."""
    deadline = time.monotonic() + timeout
    snap = sess.observe(p).snapshot
    while not cond(snap):
        rem = deadline - time.monotonic()
        assert rem > 0, f"timed out; awaiting {snap.awaiting}"
        obs = sess.observe(p, since_version=snap.version, timeout_s=min(rem, 1.0))
        if obs is not None:
            snap = obs.snapshot
    return snap

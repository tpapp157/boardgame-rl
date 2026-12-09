"""Goofspiel whose engine raises EngineError at decision `crash_at`, or kills
its process at the start of a game (`exit_at_start`), when the spec carries
that key."""

import dataclasses
import os

from bgrl.core.errors import EngineError
from bgrl.games import goofspiel as g


def new_state(spec, seed, cfg):
    spec = dict(spec)
    crash_at = spec.pop("crash_at", None)
    if spec.pop("exit_at_start", None):
        os._exit(9)                                  # simulated actor segfault
    s = g.new_state(spec, seed, cfg)
    if crash_at is not None:
        real = s.apply
        n = {"i": 0}

        def apply(move):
            if n["i"] >= crash_at:
                raise EngineError("planted engine failure", context={"crash_at": crash_at})
            n["i"] += 1
            return real(move)

        s.apply = apply
    return s


CRASHGOOF = dataclasses.replace(g.GOOFSPIEL, name="crashgoof", new_state=new_state)

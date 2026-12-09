"""The framework's error taxonomy.

The supervisor's policy keys on these types:
  EngineError / AgentError   abandon the game, write a crash dump, continue
  InfraError                 abort the round (shard left .partial)
  SchemaError / ConfigError  refuse before anything is spawned
  Killed                     orderly shutdown -- never logged as a failure

Killed is its own type, not an InfraError, so an operator-requested stop
never inflates the failure / crash counts.
"""

from __future__ import annotations

from typing import Any


class BgrlError(Exception):
    """Base class. `context` is a JSON-able dict copied into crash dumps
    and metrics events."""

    def __init__(self, message: str = "", *, context: dict[str, Any] | None = None):
        super().__init__(message)
        self.context: dict[str, Any] = dict(context or {})

    def __str__(self) -> str:
        base = super().__str__()
        if not self.context:
            return base
        ctx = ", ".join(f"{k}={v!r}" for k, v in sorted(self.context.items()))
        return f"{base} [{ctx}]"


class EngineError(BgrlError):
    """The rules engine failed (illegal state, assertion in apply, ...)."""


class NoLegalMovesError(EngineError):
    """An unfinished game has no legal move at a decision (a dead end).
    context['phase'] names its phase."""


class AgentError(BgrlError):
    """An agent failed to produce a legal move."""


class InfraError(BgrlError):
    """IPC, IO or process failure."""


class SchemaError(BgrlError):
    """Data does not match the declared schema, or hashes mismatch."""


class OutdatedSetError(SchemaError):
    """A frozen state set on disk was written by an older build and lacks
    something this one needs: rebuild it."""


class ConfigError(BgrlError):
    """A config value is invalid or incompatible."""


class Killed(BgrlError):
    """Orderly shutdown in progress."""


__all__ = ["BgrlError", "EngineError", "NoLegalMovesError", "AgentError", "InfraError",
           "SchemaError", "OutdatedSetError", "ConfigError", "Killed"]

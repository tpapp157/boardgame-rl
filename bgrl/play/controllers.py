"""Controller strings -> slot controllers.

  'external:<name>'   a human or script: awaited until submit() by a
                      principal holding the slot; a registered program
                      (server-side registry) is driven by a
                      ProgramController instead
  'agent:<ckpt id>'   NN agent; needs an agent_factory (bgrl-serve wires
                      LocalInference); refused otherwise
  'bot:<name>'        GameModule.bots or the free bots (random, greedy1,
                      minimax_<k>) via core.agents.make_agent
  'py:<name>'         a move function fn(state, rng) -> move, an Agent, or
                      an Agent factory (no args or (gm)); looked up in the
                      trusted py_controllers registry (the server-side
                      config file), or imported as 'module:attr' only when
                      the caller allows imports (in-process Python API).
                      Never accepted from untrusted input (HTTP).
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from bgrl.core.agents import BotAgent, make_agent
from bgrl.core.errors import BgrlError, ConfigError
from bgrl.play.types import PlayError

CONTROLLER_KINDS = ("external", "agent", "bot", "py")
AGENT_KINDS = ("agent", "bot", "py")
"""Kinds the session drives itself (awaiting 'agent')."""


@dataclass(frozen=True)
class ControllerSpec:
    """A parsed controller string."""
    kind: str
    name: str

    @property
    def text(self) -> str:
        return f"{self.kind}:{self.name}"

    @property
    def is_agent(self) -> bool:
        return self.kind in AGENT_KINDS


def parse_controller(text: str) -> ControllerSpec:
    """'kind:name' -> ControllerSpec; a bare 'external' / 'human' means
    'external:human'. PlayError bad_request for anything else."""
    if not isinstance(text, str) or not text.strip():
        raise PlayError("bad_request", f"controller must be a non-empty string, got {text!r}",
                        {"field": "slots"})
    t = text.strip()
    if t in ("external", "human"):
        return ControllerSpec("external", "human")
    kind, sep, name = t.partition(":")
    if not sep or kind not in CONTROLLER_KINDS or not name:
        raise PlayError("bad_request", f"controller {text!r}: expected one of "
                        f"{', '.join(k + ':<name>' for k in CONTROLLER_KINDS)}",
                        {"field": "slots"})
    return ControllerSpec(kind, name)


def _required_params(fn: Callable) -> int | None:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    return sum(1 for p in sig.parameters.values()
               if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD))


def as_agent(obj: Any, gm: Any, name: str) -> Any:
    """An Agent from a py: object: an Agent (has act) as is; a class or a
    factory with 0 / 1 required args is called (with gm for 1); a
    callable with >= 2 required args is a move function fn(state, rng)."""
    for _ in range(3):
        if hasattr(obj, "act") and not isinstance(obj, type):
            return obj
        if not callable(obj):
            break
        n = _required_params(obj)
        if n is not None and n >= 2 and not isinstance(obj, type):
            return BotAgent(obj, name=name)
        obj = obj(gm) if n == 1 else obj()
    raise PlayError("bad_request", f"py controller {name!r} is not an Agent, an Agent "
                    f"factory or a move function", {"field": "slots"})


def build_agent(gm: Any, spec: ControllerSpec, *,
                py_controllers: Mapping[str, Any] | None = None,
                allow_py_import: bool = False,
                agent_factory: Callable[..., Any] | None = None,
                temperature: float | None = None,
                programs: Any = None, decide_s: float | None = None) -> Any | None:
    """The Agent driving a slot, or None for an external slot. An
    'external:<name>' naming a REGISTERED PROGRAM of `programs` (a
    play.external.ExternalDispatcher, server side) gets its
    ProgramController."""
    if spec.kind == "external":
        if programs is not None and programs.has(spec.name):
            return programs.controller(spec.name, decide_s=decide_s)
        return None
    if spec.kind == "bot":
        try:
            return make_agent(gm, spec.text)
        except (ConfigError, BgrlError) as e:
            raise PlayError("bad_request", f"controller {spec.text!r}: {e}",
                            {"field": "slots"}) from None
    if spec.kind == "agent":
        if agent_factory is None:
            raise PlayError("bad_request", f"controller {spec.text!r}: NN agents need an "
                            f"inference backend (bgrl-serve / AgentBackend)", {"field": "slots"})
        if temperature is None:
            return agent_factory(spec.name)
        return agent_factory(spec.name, temperature=temperature)   # 0 = greedy
    # py:
    reg = dict(py_controllers or {})
    if spec.name in reg:
        obj = reg[spec.name]
    elif allow_py_import and spec.name.count(":") == 1:
        mod, attr = spec.name.split(":")
        try:
            obj = importlib.import_module(mod)
            for part in attr.split("."):
                obj = getattr(obj, part)
        except (ImportError, AttributeError) as e:
            raise PlayError("bad_request", f"controller {spec.text!r}: {e}",
                            {"field": "slots"}) from None
    else:
        raise PlayError("bad_request", f"controller {spec.text!r}: not a registered py "
                        f"controller", {"field": "slots"})
    return as_agent(obj, gm, spec.text)


__all__ = ["CONTROLLER_KINDS", "AGENT_KINDS", "ControllerSpec", "parse_controller",
           "as_agent", "build_agent"]

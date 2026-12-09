"""Queries: hover / modifier-click previews.

A game registers GameHooks.queries = {name: spec}, spec a Query or a plain
dict {on: 'hover' | 'modifier-click', anchor_prefix: str, fn, label?}:

    fn(state, viewer, anchor, ctx) -> {'overlays': Overlay | overlay dict,
                                       'text': str}

viewer is a seat (int) or None (spectator), as for every view hook; ctx =
{phase, selection, piece, modifiers} (the client's gesture state; phase is
always the server's). The Session runs fn on the CURSOR state (head, or
main-line ply at_ply) and, for a hidden-information game and a principal
that has not revealed, on a RESAMPLED state consistent with the viewer's
information set (resample_state below), with a generator seeded from public
data only -- so a query can neither leak hidden information nor consume the
game's randomness (conformance T20). Overlays use the closed style set of
bgrl.render.overlay.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from bgrl.core.errors import EngineError
from bgrl.play.types import PlayError
from bgrl.render.overlay import Overlay

ON = ("hover", "modifier-click")
CTX_KEYS = ("phase", "selection", "piece", "modifiers")
MAX_CTX_BYTES = 4096


@dataclass(frozen=True)
class Query:
    """One registered query."""
    name: str
    on: str
    anchor_prefix: str
    fn: Callable[..., Any]
    label: str = ""

    def __post_init__(self) -> None:
        if self.on not in ON:
            raise ValueError(f"query {self.name!r}: on must be one of {ON}, got {self.on!r}")
        if not callable(self.fn):
            raise ValueError(f"query {self.name!r}: fn is not callable")

    def matches(self, anchor: str) -> bool:
        return str(anchor).startswith(self.anchor_prefix)

    def to_json(self) -> dict[str, Any]:
        """The client-facing description (GET /meta 'queries')."""
        return {"name": self.name, "on": self.on, "anchor_prefix": self.anchor_prefix,
                "label": self.label or self.name}


def registry(raw: Any) -> dict[str, Query]:
    """{name: Query} from GameHooks.queries (Query objects or dicts)."""
    out: dict[str, Query] = {}
    for name, spec in dict(raw or {}).items():
        if isinstance(spec, Query):
            q = spec if spec.name == name else Query(name, spec.on, spec.anchor_prefix,
                                                      spec.fn, spec.label)
        elif isinstance(spec, Mapping):
            q = Query(str(name), str(spec.get("on", "hover")),
                      str(spec.get("anchor_prefix", "")), spec.get("fn"),
                      str(spec.get("label", "")))
        else:
            raise EngineError(f"hooks.queries[{name!r}] must be a Query or a dict, got "
                              f"{type(spec).__name__}")
        out[str(name)] = q
    return out


def check_ctx(ctx: Any) -> dict[str, Any]:
    """The client part of ctx: a JSON object with keys from CTX_KEYS (phase
    is set by the server), at most MAX_CTX_BYTES."""
    if ctx is None:
        return {}
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx) if ctx else {}
        except ValueError:
            raise PlayError("bad_request", "ctx must be a JSON object", {"field": "ctx"}) \
                from None
    if not isinstance(ctx, Mapping):
        raise PlayError("bad_request", "ctx must be a JSON object", {"field": "ctx"})
    bad = sorted(k for k in ctx if k not in CTX_KEYS)
    if bad:
        raise PlayError("bad_request", f"unknown ctx keys {bad}; have {list(CTX_KEYS)}",
                        {"field": "ctx"})
    try:
        blob = json.dumps(ctx, sort_keys=True)
    except (TypeError, ValueError):
        raise PlayError("bad_request", "ctx must be JSON", {"field": "ctx"}) from None
    if len(blob) > MAX_CTX_BYTES:
        raise PlayError("bad_request", "ctx too large", {"field": "ctx"})
    return json.loads(blob)


def public_rng(*parts: Any) -> np.random.Generator:
    """A generator seeded from public data only (ply, viewer, query, anchor,
    ctx): the same information set gives the same resample."""
    h = hashlib.sha256(json.dumps([str(p) for p in parts]).encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def resample_state(gm: Any, state: Any, seats: frozenset[int], rng: np.random.Generator
                   ) -> Any:
    """A state consistent with the information of `seats` (one seat: its
    information set; none: public information only), via
    GameState.resample_hidden. For a spectator every seat is resampled in
    turn, so nobody's private information survives. Perfect-information
    games and terminal states return a clone."""
    st = state.clone()
    if not gm.hidden_info or st.is_terminal():
        return st
    fn = getattr(st, "resample_hidden", None)
    if not callable(fn):
        raise PlayError("bad_request", f"game {gm.name!r} has hidden information but no "
                        f"resample_hidden: queries are disabled", {"field": "query"})
    n = int(getattr(st, "num_players", 0) or gm.num_players(getattr(st, "spec", {}) or {}))
    order = [min(seats)] if seats else list(range(n))
    for s in order:
        st = st.resample_hidden(int(s), rng)
    return st


def run(q: Query, state: Any, viewer: Any, anchor: str, ctx: Mapping[str, Any]
        ) -> dict[str, Any]:
    """{name, anchor, text, overlay} from the game's fn, validated (the
    overlay through render.Overlay: closed styles, finite heat)."""
    try:
        res = q.fn(state, viewer, anchor, dict(ctx))
    except (PlayError, EngineError):
        raise
    except Exception as exc:  # noqa: BLE001 -- a broken query must not crash the session
        raise PlayError("bad_request", f"query {q.name!r} failed: {type(exc).__name__}: "
                        f"{exc}", {"field": "query"}) from None
    res = dict(res or {})
    ov = res.get("overlays") or {}
    try:
        ov = ov if isinstance(ov, Overlay) else Overlay.from_json(dict(ov))
    except (TypeError, ValueError) as exc:
        raise EngineError(f"query {q.name!r} returned a bad overlay: {exc}") from None
    return {"name": q.name, "anchor": anchor, "text": str(res.get("text") or ""),
            "overlay": ov.to_json()}


__all__ = ["Query", "ON", "CTX_KEYS", "registry", "check_ctx", "public_rng", "resample_state",
           "run"]

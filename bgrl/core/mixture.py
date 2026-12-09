"""Spec and seating mixtures.

A game's spec is drawn FIRST from the spec mixture (`selfplay.specs`), then
who sits where from the seating mixture (`selfplay.seating`), whose entries
may filter on the drawn family / player count. Both are config, so their
weights can be scheduled, logged and split in the stats.

Both draws are pure functions of (config, clocks, the rng passed): they
consume no other randomness, so a game's spec and seating replay from its
'spec' / 'seating' streams (core.rng.PURPOSES).

Entries whose `others` is empty are MIRROR entries (every seat is the
learner); with no applicable entry the implicit mirror entry is used.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from bgrl.core.config import RunClocks, Schedule, config_section, knob, resolve
from bgrl.core.errors import ConfigError, EngineError

DEFAULT_FAMILY = "default"
MIRROR = "mirror"                 # name of the implicit mirror seating entry
FILLS = ("independent", "shared")
SLOT_WORDS = ("all", "all_but_one")

Clocks = RunClocks | Mapping[str, float]
PoolResolver = Callable[[dict, Clocks], Sequence[tuple[str, float]]]


def _check_weight(where: str, weight: float, schedule: Schedule | None) -> None:
    vals = (weight,) + (schedule.value if schedule is not None else ())
    if not all(math.isfinite(v) and v >= 0.0 for v in vals):
        raise ConfigError(f"{where}: weights must be finite and >= 0, got "
                          f"weight={weight!r}, weight_schedule={schedule!r}")


# ----------------------------------------------------------------------------
# config sections
# ----------------------------------------------------------------------------
@config_section
class SpecEntry:
    """One family of the spec mixture. `gen` names a GameModule.spec_generators
    entry, called as gen(rng_spec, params, game_cfg)."""
    family: str = knob(cls="data", doc="family label stored as meta.spec_family; "
                                       "the default summary / ledger split")
    gen: str = knob("default", cls="data", doc="key into GameModule.spec_generators")
    weight: float = knob(1.0, cls="data", doc="relative weight (normalised over entries)")
    weight_schedule: Schedule | None = knob(
        None, cls="data", doc="if set, replaces `weight` (evaluated at the run clocks)")
    params: dict = knob({}, cls="data", doc="passed to the generator unchanged")
    param_schedules: dict[str, Schedule] = knob(
        {}, cls="data", doc="params whose value follows a run-clock schedule (a float "
                            "at the draw's clocks, merged into params; curricula such "
                            "as a ramped rule cost)")

    def __post_init__(self) -> None:
        if not self.family:
            raise ConfigError("SpecEntry.family must be a non-empty str")
        if not self.gen:
            raise ConfigError(f"SpecEntry {self.family!r}: gen must be a non-empty str")
        _check_weight(f"SpecEntry {self.family!r}", self.weight, self.weight_schedule)
        clash = sorted(set(self.params) & set(self.param_schedules))
        if clash:
            raise ConfigError(f"SpecEntry {self.family!r}: {clash} set in both params "
                              f"and param_schedules")
        for k, s in self.param_schedules.items():
            if not isinstance(s, Schedule):
                raise ConfigError(f"SpecEntry {self.family!r}: param_schedules[{k!r}] "
                                  f"must be a Schedule, got {s!r}")


def entry_params(entry: SpecEntry, clocks: Clocks) -> dict:
    """A deep copy of entry.params with every param_schedules value resolved
    at `clocks` (what the generator receives)."""
    params = copy.deepcopy(entry.params)
    for k, s in entry.param_schedules.items():
        params[k] = resolve(s, clocks)
    return params


@config_section
class OtherSource:
    """A source for non-learner seats: a fixed agent id ('bot:<name>',
    'run/step', ...) or a pool selector (opaque here; expanded by the
    runtime's pool_resolver). Exactly one of agent / pool."""
    agent: str | None = knob(None, cls="data", doc="fixed agent id")
    pool: dict | None = knob(None, cls="data",
                             doc="pool selector {select, n, pfsp, ...}")
    w: float = knob(1.0, cls="data", doc="relative weight among the entry's others")

    def __post_init__(self) -> None:
        if (self.agent is None) == (self.pool is None):
            raise ConfigError("OtherSource needs exactly one of agent / pool",
                              context={"agent": self.agent, "pool": self.pool})
        if self.agent is not None and not self.agent:
            raise ConfigError("OtherSource.agent must be a non-empty str")
        if not (math.isfinite(self.w) and self.w >= 0.0):
            raise ConfigError(f"OtherSource.w must be finite and >= 0, got {self.w!r}")


def _parse_slot_dist(d: Mapping[str, float], where: str) -> tuple[tuple[int, ...], tuple[float, ...]]:
    ks, ps = [], []
    for k, p in d.items():
        try:
            ki = int(k)
        except (TypeError, ValueError):
            raise ConfigError(f"{where}: learner_slots keys must be ints (as str in "
                              f"JSON), got {k!r}") from None
        if ki < 1:
            raise ConfigError(f"{where}: learner_slots keys must be >= 1, got {k!r}")
        if not (isinstance(p, (int, float)) and not isinstance(p, bool)
                and math.isfinite(p) and p >= 0):
            raise ConfigError(f"{where}: learner_slots probabilities must be finite "
                              f"and >= 0, got {p!r}")
        ks.append(ki)
        ps.append(float(p))
    if not ks or sum(ps) <= 0:
        raise ConfigError(f"{where}: learner_slots distribution needs positive mass")
    return tuple(ks), tuple(ps)


@config_section
class SeatingEntry:
    """One entry of the seating mixture."""
    name: str = knob(cls="data", doc="stored in each record as seating_entry")
    weight: float = knob(1.0, cls="data", doc="relative weight over applicable entries")
    weight_schedule: Schedule | None = knob(
        None, cls="data", doc="if set, replaces `weight` (evaluated at the run clocks)")
    learner_slots: int | str | dict[str, float] = knob(
        "all", cls="data",
        doc="int k, 'all' (mirror), 'all_but_one', or {k: p} (str keys in JSON); "
            "clipped to [1, n-1] for entries with others")
    others: tuple[OtherSource, ...] = knob((), cls="data",
                                           doc="sources for the non-learner seats")
    fill: str = knob("independent", cls="data", choices=FILLS,
                     doc="'independent': each other seat draws its own source and "
                         "agent; 'shared': one draw fills every other seat")
    families: tuple[str, ...] | None = knob(
        None, cls="data", doc="apply only to these spec families")
    num_players: tuple[int, ...] | None = knob(
        None, cls="data", doc="apply only to these player counts")
    paired: bool = knob(False, cls="data",
                        doc="duplicate style: games share spec and seed, learner "
                            "slots rotated (applied by the runtime)")

    def __post_init__(self) -> None:
        where = f"SeatingEntry {self.name!r}"
        if not self.name:
            raise ConfigError("SeatingEntry.name must be a non-empty str")
        _check_weight(where, self.weight, self.weight_schedule)
        ls = self.learner_slots
        if isinstance(ls, str):
            if ls not in SLOT_WORDS:
                raise ConfigError(f"{where}: learner_slots str must be one of "
                                  f"{SLOT_WORDS}, got {ls!r}")
        elif isinstance(ls, int):
            if ls < 1:
                raise ConfigError(f"{where}: learner_slots must be >= 1, got {ls}")
        else:
            _parse_slot_dist(ls, where)
        if self.others:
            if ls == "all":
                raise ConfigError(f"{where}: learner_slots='all' leaves no seat for "
                                  f"`others`; use 'all_but_one', an int or {{k: p}}")
            if sum(o.w for o in self.others) <= 0:
                raise ConfigError(f"{where}: others need positive total w")
        elif ls != "all":
            raise ConfigError(f"{where}: learner_slots={ls!r} needs non-empty `others` "
                              f"(an entry without others is a mirror entry)")
        if self.families is not None and not self.families:
            raise ConfigError(f"{where}: families=() matches nothing; use None")
        if self.num_players is not None:
            if not self.num_players or any(n < 1 for n in self.num_players):
                raise ConfigError(f"{where}: num_players must be None or ints >= 1")

    @property
    def is_mirror(self) -> bool:
        return not self.others


_IMPLICIT_MIRROR = SeatingEntry(name=MIRROR)


# ----------------------------------------------------------------------------
# weights and draws
# ----------------------------------------------------------------------------
def entry_weight(entry: SpecEntry | SeatingEntry, clocks: Clocks) -> float:
    """The entry's unnormalised weight at `clocks` (schedule wins)."""
    if entry.weight_schedule is not None:
        return resolve(entry.weight_schedule, clocks)
    return entry.weight


def resolved_weights(entries: Sequence[SpecEntry | SeatingEntry],
                     clocks: Clocks) -> tuple[float, ...]:
    """Normalised weights at `clocks` (for draws and for logging).
    ConfigError if they sum to 0."""
    w = [entry_weight(e, clocks) for e in entries]
    total = sum(w)
    if not total > 0:
        raise ConfigError("mixture weights sum to 0 at these clocks",
                          context={"entries": [_label(e) for e in entries],
                                   "weights": w})
    return tuple(x / total for x in w)


def _label(e: Any) -> str:
    return getattr(e, "family", None) or getattr(e, "name", "?")


def _pick(rng: np.random.Generator, probs: Sequence[float]) -> int:
    """Index drawn by `probs` (unnormalised OK) with ONE uniform from rng."""
    c = np.cumsum(np.asarray(probs, dtype=np.float64))
    i = int(np.searchsorted(c, rng.random() * c[-1], side="right"))
    return min(i, len(c) - 1)


def _spec_entries(entries: Sequence[SpecEntry] | None) -> Sequence[SpecEntry]:
    return entries if entries else (SpecEntry(family=DEFAULT_FAMILY),)


def validate_mixture(gm: Any, entries: Sequence[SpecEntry] | None) -> None:
    """Every entry's generator exists in gm.spec_generators (the default
    mixture needs spec_generators['default'])."""
    for e in _spec_entries(entries):
        if not isinstance(e, SpecEntry):
            raise ConfigError(f"spec mixture entries must be SpecEntry, got {e!r}")
        if e.gen not in gm.spec_generators:
            raise ConfigError(f"spec family {e.family!r}: unknown generator {e.gen!r} "
                              f"for game {gm.name!r} (has {sorted(gm.spec_generators)})",
                              context={"family": e.family, "gen": e.gen})


def draw_spec(gm: Any, entries: Sequence[SpecEntry] | None, rng_spec: np.random.Generator,
              game_cfg: Any, clocks: Clocks) -> tuple[str, dict]:
    """(family, spec) for one game. Empty entries: one 'default' family using
    spec_generators['default']. Consumes only `rng_spec` (one uniform for the
    family when there are >= 2 entries, then whatever the generator draws).
    The generator gets a deep copy of params (scheduled params resolved at
    `clocks`, entry_params), so it cannot mutate the config."""
    es = _spec_entries(entries)
    validate_mixture(gm, es)
    w = resolved_weights(es, clocks)            # rejects an all-zero mixture
    e = es[_pick(rng_spec, w)] if len(es) > 1 else es[0]
    spec = gm.spec_generators[e.gen](rng_spec, entry_params(e, clocks), game_cfg)
    if not isinstance(spec, dict):
        raise EngineError(f"spec generator {e.gen!r} returned {type(spec).__name__}, "
                          f"not a dict", context={"family": e.family, "gen": e.gen})
    gm.num_players(spec)                        # validates the reserved key
    return e.family, spec


@dataclass(frozen=True)
class SeatingDraw:
    """Result of draw_seating. `others`: seat -> agent id for every
    non-learner seat (empty for a mirror game)."""
    entry: str
    learner_seats: tuple[int, ...]
    others: dict[int, str]


def _check_agent_id(agent: str, where: str) -> None:
    if not isinstance(agent, str) or not agent:
        raise ConfigError(f"{where}: agent id must be a non-empty str, got {agent!r}")


def validate_seating(entries: Sequence[SeatingEntry] | None) -> None:
    """Cross-entry checks: SeatingEntry instances, unique names.
    Field-level checks (empty others on a non-mirror entry, bad
    learner_slots, ...) already ran at construction."""
    seen: set[str] = set()
    for e in entries or ():
        if not isinstance(e, SeatingEntry):
            raise ConfigError(f"seating entries must be SeatingEntry, got {e!r}")
        if e.name in seen:
            raise ConfigError(f"duplicate seating entry name {e.name!r}")
        seen.add(e.name)
        for o in e.others:
            if o.agent is not None:
                _check_agent_id(o.agent, f"seating entry {e.name!r}")


def _applies(e: SeatingEntry, family: str, n: int) -> bool:
    if e.families is not None and family not in e.families:
        return False
    if e.num_players is not None and n not in e.num_players:
        return False
    return e.is_mirror or n >= 2          # an entry with others needs a free seat


def _draw_k(e: SeatingEntry, n: int, rng: np.random.Generator) -> int:
    ls = e.learner_slots
    if e.is_mirror:
        return n
    if ls == "all_but_one":
        k = n - 1
    elif isinstance(ls, int):
        k = ls
    else:
        ks, ps = _parse_slot_dist(ls, f"SeatingEntry {e.name!r}")
        k = ks[_pick(rng, ps)]
    return min(max(k, 1), n - 1)


def _expand(src: OtherSource, entry: str, clocks: Clocks,
            pool_resolver: PoolResolver | None) -> tuple[list[str], list[float]]:
    if src.agent is not None:
        return [src.agent], [1.0]
    where = f"seating entry {entry!r}"
    if pool_resolver is None:
        raise ConfigError(f"{where}: a pool source needs a pool_resolver",
                          context={"pool": src.pool})
    members = list(pool_resolver(src.pool, clocks))
    if not members:
        raise ConfigError(f"{where}: pool_resolver returned no agents for {src.pool!r}",
                          context={"pool": src.pool})
    ids, ws = [], []
    for agent, w in members:
        _check_agent_id(agent, where)
        w = float(w)
        if not (math.isfinite(w) and w >= 0):
            raise ConfigError(f"{where}: pool weight for {agent!r} must be finite and "
                              f">= 0, got {w!r}")
        ids.append(agent)
        ws.append(w)
    if sum(ws) <= 0:
        raise ConfigError(f"{where}: pool weights sum to 0 for {src.pool!r}")
    return ids, ws


def draw_seating(entries: Sequence[SeatingEntry] | None, *, family: str, num_players: int,
                 rng_seating: np.random.Generator, clocks: Clocks,
                 pool_resolver: PoolResolver | None = None) -> SeatingDraw:
    """Who sits where in one game. Consumes only `rng_seating`.

    1 applicable entries: families / num_players filters match (entries with
      others also need n >= 2); none, or all at weight 0 -> implicit mirror
    2 entry by resolved weights at `clocks`
    3 k: mirror -> n; 'all_but_one' -> n-1; int; {k: p} drawn; clipped to
      [1, n-1]
    4 learner seats: k seats chosen uniformly (paired rotation is the
      runtime's job)
    5 other seats: source by w (once for fill='shared', else per seat); a
      pool source is expanded by pool_resolver(pool, clocks) ->
      [(agent_id, weight)] (called at most once per source per call), then
      an agent drawn by weight.
    """
    n = int(num_players)
    if n < 1:
        raise ConfigError(f"num_players must be >= 1, got {num_players!r}")
    applicable = [e for e in entries or () if _applies(e, family, n)]
    ws = [entry_weight(e, clocks) for e in applicable]
    if not applicable or sum(ws) <= 0:
        e = _IMPLICIT_MIRROR
    elif len(applicable) == 1:
        e = applicable[0]
    else:
        e = applicable[_pick(rng_seating, ws)]

    k = _draw_k(e, n, rng_seating)
    if k == n:
        return SeatingDraw(entry=e.name, learner_seats=tuple(range(n)), others={})
    learner = tuple(sorted(int(s) for s in rng_seating.choice(n, size=k, replace=False)))
    other_seats = [s for s in range(n) if s not in learner]

    cache: dict[int, tuple[list[str], list[float]]] = {}
    src_w = [o.w for o in e.others]

    def draw_agent() -> str:
        i = _pick(rng_seating, src_w)
        if i not in cache:
            cache[i] = _expand(e.others[i], e.name, clocks, pool_resolver)
        ids, aw = cache[i]
        return ids[_pick(rng_seating, aw)] if len(ids) > 1 else ids[0]

    if e.fill == "shared":
        a = draw_agent()
        others = {s: a for s in other_seats}
    else:
        others = {s: draw_agent() for s in other_seats}
    for a in set(others.values()):
        _check_agent_id(a, f"seating entry {e.name!r}")
    return SeatingDraw(entry=e.name, learner_seats=learner, others=others)


__all__ = ["DEFAULT_FAMILY", "MIRROR", "SpecEntry", "OtherSource",
           "SeatingEntry", "SeatingDraw", "entry_weight", "entry_params", "resolved_weights",
           "validate_mixture", "validate_seating", "draw_spec", "draw_seating"]

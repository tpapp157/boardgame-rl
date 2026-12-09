"""Runtime view of the spec mixture.

The draw itself lives in core.mixture so actors, the stage and
tests use one implementation; this module adds the stage-side object:
validated at stage start (unknown generator -> ConfigError BEFORE any
process is spawned), resolved weights per clock for the round event, and
a draw per game from that game's 'spec' stream. WeightedEntries is the
generic part; runtime.seating uses it for the seating weights.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Generic, TypeVar

import numpy as np

from bgrl.core.errors import ConfigError
from bgrl.core.mixture import (DEFAULT_FAMILY, SpecEntry, _pick, draw_spec, entry_params,
                               entry_weight, resolved_weights, validate_mixture)

E = TypeVar("E")


class WeightedEntries(Generic[E]):
    """Named entries with (scheduled) weights. name_of(entry) -> label."""

    def __init__(self, entries: Sequence[E], name_of: Any):
        if not entries:
            raise ConfigError("a mixture needs >= 1 entry")
        self.entries = tuple(entries)
        self.names = tuple(name_of(e) for e in self.entries)
        if len(set(self.names)) != len(self.names):
            dup = sorted({n for n in self.names if self.names.count(n) > 1})
            raise ConfigError(f"mixture entry names must be unique, repeated: {dup}",
                              context={"names": list(self.names)})

    def raw_weights(self, clocks: Any) -> tuple[float, ...]:
        return tuple(entry_weight(e, clocks) for e in self.entries)

    def weights_at(self, clocks: Any) -> dict[str, float]:
        """Normalised weights at `clocks` (ConfigError if they sum to 0)."""
        return dict(zip(self.names, resolved_weights(self.entries, clocks)))

    def pick(self, rng: np.random.Generator, clocks: Any) -> E:
        """One entry by weight; consumes ONE uniform when there are >= 2
        entries (the same rule as core.mixture.draw_spec)."""
        if len(self.entries) == 1:
            return self.entries[0]
        return self.entries[_pick(rng, resolved_weights(self.entries, clocks))]


class SpecMixture(WeightedEntries[SpecEntry]):
    """selfplay.specs for one game module."""

    def __init__(self, entries: Sequence[SpecEntry], gm: Any):
        es = tuple(entries) or (SpecEntry(family=DEFAULT_FAMILY),)
        super().__init__(es, lambda e: e.family)
        self.gm = gm

    @classmethod
    def from_config(cls, entries: Sequence[SpecEntry] | None, gm: Any) -> SpecMixture:
        """Validate generator names against gm.spec_generators."""
        es = tuple(entries or ())
        validate_mixture(gm, es)
        return cls(es, gm)

    def gen_of(self, family: str) -> SpecEntry:
        return self.entries[self.names.index(family)]

    def draw(self, rng: np.random.Generator, clocks: Any) -> tuple[str, str, dict]:
        """(family, gen, params) -- the family choice only."""
        e = self.pick(rng, clocks)
        return e.family, e.gen, entry_params(e, clocks)

    def draw_spec(self, rng_spec: np.random.Generator, game_cfg: Any, clocks: Any
                  ) -> tuple[str, str, dict]:
        """(family, gen, spec) for one game from its 'spec' stream
        (core.mixture.draw_spec: family uniform first, then the generator)."""
        family, spec = draw_spec(self.gm, self.entries, rng_spec, game_cfg, clocks)
        return family, self.gen_of(family).gen, spec


__all__ = ["WeightedEntries", "SpecMixture"]

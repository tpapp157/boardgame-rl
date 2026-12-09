"""Seed derivation and per-purpose random streams.

Every random draw in the framework comes from a SeedSequence derived from
(run_id, context, game_idx, purpose), so a game is replayable from its
recorded seed and separate purposes never disturb each other: changing the
spec mixture leaves engine and action draws untouched. Global numpy/stdlib
randomness is forbidden in library and game code, because it makes games
unreplayable; check_no_global_random enforces this.
"""

from __future__ import annotations

import ast
import copy
import types
import zlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PURPOSES = ("engine", "action", "spec", "seating", "opening", "sym",
            "bootstrap", "pool")


def purpose_key(purpose: str) -> int:
    return zlib.crc32(purpose.encode("utf-8"))


def derive(run_id: str, context: int, game_idx: int, purpose: str) -> np.random.SeedSequence:
    """context = round number (self-play) or study / cell id (eval)."""
    return np.random.SeedSequence([zlib.crc32(run_id.encode("utf-8")), int(context),
                                   int(game_idx), purpose_key(purpose)])


def seeds_key(run_id: str, context: int, game_idx: int) -> list[int]:
    """[crc32(run_id), context, game_idx] -- the WorkToken form of derive's inputs."""
    return [zlib.crc32(run_id.encode("utf-8")), int(context), int(game_idx)]


def derive_key(key: "list[int] | tuple[int, ...]", purpose: str) -> np.random.SeedSequence:
    """derive() from a seeds_key: derive_key(seeds_key(r, c, g), p) == derive(r, c, g, p)."""
    return np.random.SeedSequence([int(x) for x in key] + [purpose_key(purpose)])


def _int63(ss: np.random.SeedSequence) -> int:
    hi, lo = (int(x) for x in ss.generate_state(2, np.uint32))
    return ((hi << 32) | lo) & ((1 << 63) - 1)


@dataclass(frozen=True)
class GameSeeds:
    """All seeds one game needs. `engine` is the int passed to new_state
    and recorded in the GameRecord; the rest seed agent-side streams."""
    engine: int
    action: np.random.SeedSequence
    opening: np.random.SeedSequence
    sym: np.random.SeedSequence
    bootstrap: np.random.SeedSequence

    @classmethod
    def for_game(cls, run_id: str, context: int, game_idx: int) -> "GameSeeds":
        d = lambda p: derive(run_id, context, game_idx, p)  # noqa: E731
        return cls(engine=_int63(d("engine")), action=d("action"),
                   opening=d("opening"), sym=d("sym"), bootstrap=d("bootstrap"))

    @classmethod
    def from_key(cls, seeds_key: "list[int] | tuple[int, ...]") -> "GameSeeds":
        """Same seeds as for_game from a WorkToken seeds_key
        [crc32(run_id), context, game_idx]."""
        d = lambda p: derive_key(seeds_key, p)  # noqa: E731
        return cls(engine=_int63(d("engine")), action=d("action"),
                   opening=d("opening"), sym=d("sym"), bootstrap=d("bootstrap"))

    def gen(self, purpose: str) -> np.random.Generator:
        """A fresh PCG64 Generator for `purpose` (same result every call)."""
        if purpose == "engine":
            return np.random.Generator(np.random.PCG64(self.engine))
        ss = getattr(self, purpose)
        return np.random.Generator(np.random.PCG64(ss))


class RngStreams:
    """Optional engine mixin: one independent Generator per purpose, all
    derived from the game's single engine seed. rng_for('dice') and
    rng_for('deck') never interfere, which keeps common random numbers in
    duplicate evaluation."""

    def __init__(self, seed: int):
        self._rng_seed = int(seed)
        self._streams: dict[str, np.random.Generator] = {}

    def rng_for(self, purpose: str) -> np.random.Generator:
        g = self._streams.get(purpose)
        if g is None:
            ss = np.random.SeedSequence(self._rng_seed, spawn_key=(purpose_key(purpose),))
            g = self._streams[purpose] = np.random.Generator(np.random.PCG64(ss))
        return g

    def reseed(self, rng: np.random.Generator,
               purposes: Iterable[str] | str | None = None) -> None:
        """Replace streams with fresh ones seeded from `rng`, in place. For
        resample_hidden, on the clone: a clone's streams continue exactly
        like the original's, so without this a planner sees the real future.

        purposes None: every stream, including those not used yet (the seed
        they derive from is replaced too). Names (or one name): only those;
        the others, used or not, keep following the original game. Name them
        when the state still derives something public from its seed.
        Always takes one draw from `rng`, and the order of the names does
        not matter."""
        fresh = RngStreams(int(rng.integers(1 << 63, dtype=np.uint64)))
        if purposes is None:
            self._rng_seed, self._streams = fresh._rng_seed, {}
            return
        for p in (purposes,) if isinstance(purposes, str) else purposes:
            self._streams[p] = fresh.rng_for(p)

    def clone_streams(self) -> "RngStreams":
        """An independent copy whose every stream continues identically
        (a state's clone() must behave exactly like the original)."""
        new = RngStreams.__new__(RngStreams)
        new._rng_seed = self._rng_seed
        new._streams = {}
        for k, g in self._streams.items():
            bg = type(g.bit_generator)()
            bg.state = copy.deepcopy(g.bit_generator.state)
            new._streams[k] = np.random.Generator(bg)
        return new

    def _copy_streams_into(self, other: "RngStreams") -> None:
        """For subclasses: give `other` (a fresh instance) this object's
        streams, e.g. inside an engine's clone()."""
        c = self.clone_streams()
        other._rng_seed, other._streams = c._rng_seed, c._streams


_ALLOWED_NP_RANDOM = frozenset({"default_rng", "Generator", "SeedSequence",
                                "PCG64", "PCG64DXSM", "BitGenerator", "Philox",
                                "SFC64", "MT19937"})


def _attr_chain(node: ast.AST) -> list[str]:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return parts[::-1]


def _scan_source(src: str, label: str) -> list[str]:
    out = []
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [f"{label}:{exc.lineno}: cannot parse ({exc.msg})"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "random":
                    out.append(f"{label}:{node.lineno}: import random")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "random" and node.level == 0:
                out.append(f"{label}:{node.lineno}: from random import ...")
        elif isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            if (len(chain) == 3 and chain[0] in ("np", "numpy")
                    and chain[1] == "random" and chain[2] not in _ALLOWED_NP_RANDOM):
                out.append(f"{label}:{node.lineno}: {'.'.join(chain)}(...) uses "
                           f"the global numpy generator")
    return out


def check_no_global_random(target: types.ModuleType | str | Path) -> list[str]:
    """Static scan of a module, a .py file or a directory tree for global
    randomness: calls to numpy's module-level random functions (anything
    but the Generator constructors) and any use of the stdlib `random`
    module. Returns 'file:line: what' strings; empty means clean."""
    if isinstance(target, types.ModuleType):
        target = Path(target.__file__)
        if target.name == "__init__.py":
            target = target.parent
    p = Path(target)
    files = sorted(p.rglob("*.py")) if p.is_dir() else [p]
    out: list[str] = []
    for f in files:
        out.extend(_scan_source(f.read_text(encoding="utf-8"), str(f)))
    return out


__all__ = ["PURPOSES", "purpose_key", "derive", "seeds_key", "derive_key", "GameSeeds",
           "RngStreams",
           "check_no_global_random"]

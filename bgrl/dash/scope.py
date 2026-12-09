"""Which runs a dashboard shows.

One dashboard per game PACKAGE; the module is a facet inside it:

  resolve_scope("mygame")                     every run whose state.json game
                                              is mygame.<module>:<attr>
  resolve_scope("mygame.variant")             runs of that module only
  resolve_scope("mygame.variant:GAME")        that exact GameModule

The store belongs to the package either way. display_name() is the page
header's game name (GameHooks.dash display_name, else the GameModule name,
else the package as written). Torch-free.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from bgrl.core.errors import ConfigError

_DOTTED = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
_ATTR = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def split_ref(game: str) -> tuple[str, str, str]:
    """'pkg.mod:ATTR' -> ('pkg', 'pkg.mod', 'ATTR'); a missing part is ''."""
    mod, _, attr = str(game or "").partition(":")
    return mod.split(".")[0], mod, attr


@dataclass(frozen=True)
class Scope:
    pkg: str
    module: str | None = None        # 'mygame.variant' (None: every module)
    attr: str | None = None          # 'GAME_V3' (None: every attr)

    def matches(self, game: str | None) -> bool:
        if not game:
            return False
        pkg, mod, attr = split_ref(game)
        if pkg != self.pkg:
            return False
        if self.module is not None and mod != self.module:
            return False
        return self.attr is None or attr == self.attr

    @property
    def display(self) -> str:
        """The header's fallback name: the package as written ('mygame', not
        title-cased). display_name() prefers the game's own name. The module
        / attr, if any, stay in `label`."""
        return self.pkg

    def game_refs(self, games: Iterable[str | None]) -> list[str]:
        """The scope's game refs among `games` (run state.json games), the
        scope's own module:attr first when it names one."""
        refs = sorted({g for g in games if g and self.matches(g)})
        if self.module and self.attr:
            own = f"{self.module}:{self.attr}"
            refs = [own] + [g for g in refs if g != own]
        return refs

    @property
    def label(self) -> str:
        if self.module is None:
            return self.pkg
        return self.module + (f":{self.attr}" if self.attr else "")


def display_name(scope: Scope, games: Iterable[str | None], decl_for: Callable[[str], Any]
                 ) -> str:
    """The page header's game name: the first declared GameHooks.dash
    display_name among the scope's games, else the first GameModule name, else the package as written. decl_for(ref) ->
    a dash.decl.Decl (errors kept, never raised)."""
    decls = [decl_for(g) for g in scope.game_refs(games)]
    for d in decls:
        if getattr(getattr(d, "dash", None), "display_name", None):
            return d.dash.display_name
    for d in decls:
        if getattr(d, "name", None):
            return str(d.name)
    return scope.display


def resolve_scope(game_arg: str) -> Scope:
    """--game value -> Scope; ConfigError for a malformed value."""
    g = str(game_arg or "").strip()
    mod, colon, attr = g.partition(":")
    if not _DOTTED.match(mod) or (colon and not _ATTR.match(attr)):
        raise ConfigError(f"--game {game_arg!r}: expected a package ('mygame'), a module "
                          f"('mygame.variant') or a game ('mygame.variant:GAME')")
    pkg = mod.split(".")[0]
    if colon:
        return Scope(pkg, mod, attr)
    return Scope(pkg, mod if "." in mod else None)


__all__ = ["Scope", "resolve_scope", "split_ref", "display_name"]

"""A synthetic ASYMMETRIC fixture game for the dashboard's role axis: two
seats with fixed roles, seat 0 = 'side_a', seat 1 =
'side_b' (generic names; no real game). The runs under
tests/fixtures/dash/asym_runs (tools/make_dash_fixtures.py --asym) name the
game ref GAME_REF, a package that is not importable on purpose: the tests
pin its declaration with pin_asym(), which hands the dashboard a torch-free
role_of, as GameModule.role_of would.

  GAME_REF      'sidegame.game:GAME' (scope / store package 'sidegame')
  role_of       (spec, seat) -> 'side_a' | 'side_b' (fixed seat -> role)
  DASH          the GameHooks.dash value (display_name, fanout, allow)
  pin_asym()    dash.decl.set_decl(GAME_REF, ...) with role_of and DASH
"""

from __future__ import annotations

from types import SimpleNamespace

GAME_REF = "sidegame.game:GAME"
SCOPE = "sidegame"
ROLES = ("side_a", "side_b")
DISPLAY_NAME = "Side game (fixture)"

DASH = {"display_name": DISPLAY_NAME}


def role_of(spec, seat):
    """Fixed seat -> role (torch-free; a plain function of the spec)."""
    return ROLES[int(seat)]


def pin_asym(dash=DASH, role_of=role_of) -> None:
    """Declare the fixture game for every DeclCache (tests); role_of=None
    gives the same runs with no roles."""
    from bgrl.dash import decl as D
    hooks = SimpleNamespace(dash=dash)
    D.set_decl(GAME_REF, D.from_hooks(GAME_REF, hooks, outcome="ffa", primary_stream="win",
                                      role_of=role_of, name="sidegame"))

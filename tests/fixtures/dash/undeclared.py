"""Pin the dashboard fixture runs' game refs to "no GameHooks.dash".

The fixture runs (tests/fixtures/dash/runs) name the modules of a real,
external game package (FIXTURE_GAMES) as their game. That game declares
GameHooks.dash, so loading its modules would make bgrl's tests depend on an
external game's current declarations. The dashboard tests therefore see those
modules WITHOUT a declaration (their other hooks intact), and a test that
wants one sets its own (tests/fixtures/dash/decl_game.py via decl.set_decl).
"""

from __future__ import annotations

from types import SimpleNamespace

FIXTURE_GAMES = ("hexrailway.game3:GAME_V3", "hexrailway.game:GAME")


def pin_undeclared(games=FIXTURE_GAMES) -> None:
    from bgrl.core.game import load_game
    from bgrl.dash import decl as D
    for g in games:
        try:
            gm = load_game(g)
        except Exception:                 # game not installed: decl_for shows the error
            continue
        bare = SimpleNamespace(**{n: getattr(gm.hooks, n, None) for n in D.HOOK_NAMES})
        bare.dash = None
        D.set_decl(g, D.from_hooks(g, bare, outcome=gm.outcome,
                                   primary_stream=gm.primary_stream, role_of=gm.role_of,
                                   name=gm.name))

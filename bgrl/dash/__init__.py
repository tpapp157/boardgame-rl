"""bgrl.dash: the training dashboard.

A local, per-game-package browser dashboard over run artifacts: run health,
strength, curves and cycling, picking a checkpoint and comparing runs. It
reads run directories and ledgers and never writes into them; its own files live under <runs_root>/_dash/<pkg>/{derived,computed,user}.

Layering: bgrl.dash sits above every other bgrl package and nothing imports
it. Every module is torch-free at module scope; checkpoint jobs import
bgrl.nn lazily and run CPU-only by default. Games describe themselves to it
through GameHooks.dash (plain data, bgrl.core.dashdecl), never by importing
it.

Console script: bgrl-dash (bgrl.dash.cli).
"""

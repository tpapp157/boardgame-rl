"""bgrl -- a generic board-game reinforcement-learning framework.

Start with README.md and docs/README.md. Subpackages follow the
layering core <- learn <- nn <- runtime <- eval <- analysis (render and
play sit beside them). Importing `bgrl` itself imports no subpackage.
"""

__version__ = "0.4.0"
framework_version = __version__

__all__ = ["__version__", "framework_version"]

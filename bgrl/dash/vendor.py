"""Plotly.js for the page, served from the pinned `plotly` Python package
(dependency of the `dash` extra).

The file is plotly/package_data/plotly.min.js. It is located without
importing plotly (find_spec), read once and kept in memory. The page and
`bgrl-dash export` both use plotly_js(). Torch-free.
"""

from __future__ import annotations

import importlib.util
import re
from functools import lru_cache
from pathlib import Path

from bgrl.core.errors import ConfigError

PLOTLY_JS_MAJOR = 4               # plotly.js major the page is tested with (plotly 7.x)
INSTALL_HINT = "pip install -e \".[dash]\" from the bgrl checkout  (installs the pinned plotly package)"


def plotly_js_path() -> Path:
    spec = importlib.util.find_spec("plotly")
    if spec is None or not spec.submodule_search_locations:
        raise ConfigError(f"bgrl-dash needs the plotly package: {INSTALL_HINT}")
    p = Path(list(spec.submodule_search_locations)[0]) / "package_data" / "plotly.min.js"
    if not p.is_file():
        raise ConfigError(f"no plotly.min.js in the plotly package at {p}: {INSTALL_HINT}")
    return p


@lru_cache(maxsize=1)
def plotly_js() -> bytes:
    return plotly_js_path().read_bytes()


def plotly_js_version() -> str:
    m = re.search(rb"plotly\.js v(\d+\.\d+\.\d+)", plotly_js()[:400])
    if not m:
        raise ConfigError(f"cannot read the plotly.js version from {plotly_js_path()}")
    return m.group(1).decode()


__all__ = ["plotly_js", "plotly_js_path", "plotly_js_version", "PLOTLY_JS_MAJOR"]

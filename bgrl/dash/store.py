"""The dashboard's own store.

  <runs_root>/_dash/<pkg>/derived/   tail offsets, fold state, strength
                                     cache, job status: rebuilt from the runs
                                     at will (`bgrl-dash serve --rebuild`
                                     drops it). Tables and figures are held
                                     in memory only
  <runs_root>/_dash/<pkg>/computed/  checkpoint-job results by weights_hash,
                                     study fits, frozen sets: expensive, pruned
                                     only by `bgrl-dash gc`
  <runs_root>/_dash/<pkg>/user/      dash.json, notes.jsonl, states/*.json:
                                     what the user made; never dropped

$BGRL_DASH_STORE=<dir> moves the whole store to <dir>/<pkg> (tests point it
at a scratch dir so nothing is written under the real runs root). The dashboard never writes anywhere
else. Every write is atomic (core.io). Torch-free.
"""

from __future__ import annotations

import copy
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any, Mapping

from bgrl.core.errors import ConfigError
from bgrl.core.io import atomic_write_json, ensure_dir, read_json

log = logging.getLogger(__name__)

STORE_ENV = "BGRL_DASH_STORE"
STORE_DIR = "_dash"
SETTINGS_FILE = "dash.json"
SETTINGS_VERSION = 1
_PKG = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# dash.json: key -> (type, default). Unknown keys are kept as they are.
SETTINGS_SCHEMA: dict[str, tuple[type, Any]] = {
    "eval_roots": (list, []),          # extra eval roots holding studies (tournament trees)
    "pools": (dict, {}),               # name -> PoolSpec dict (eval.ledger)
    "module_groups": (dict, {}),       # label -> [module refs] shown as one facet value
    "saved_views": (dict, {}),         # name -> view state
    "run_colours": (dict, {}),         # run id -> palette index (stable colours)
    "last_seen": (dict, {}),           # run id -> {cycle, ts, best, version}: "since last look"
    "pinned": (list, []),              # run ids kept in the Runs default filter
    "acks": (dict, {}),                # "<run>|<alarm>" -> note id
}


def default_settings() -> dict[str, Any]:
    return {"version": SETTINGS_VERSION,
            **{k: copy.deepcopy(d) for k, (_t, d) in SETTINGS_SCHEMA.items()}}


def validate_settings(d: Any) -> dict[str, Any]:
    """dash.json content -> settings with every known key present.
    ConfigError names the bad key."""
    if not isinstance(d, Mapping):
        raise ConfigError(f"{SETTINGS_FILE} must hold a JSON object")
    v = d.get("version", SETTINGS_VERSION)
    if v != SETTINGS_VERSION:
        raise ConfigError(f"{SETTINGS_FILE} version {v!r}, this bgrl reads {SETTINGS_VERSION}")
    out = default_settings()
    for k, val in d.items():
        if k in SETTINGS_SCHEMA:
            typ = SETTINGS_SCHEMA[k][0]
            if not isinstance(val, typ):
                raise ConfigError(f"{SETTINGS_FILE}: {k!r} must be a {typ.__name__}",
                                  context={"key": k, "got": type(val).__name__})
        out[k] = val
    return out


class Store:
    """Paths and settings of one game package's dashboard store."""

    def __init__(self, runs_root: str | os.PathLike, pkg: str, *,
                 override: str | os.PathLike | None = None):
        if not _PKG.match(pkg or ""):
            raise ConfigError(f"bad game package name {pkg!r}")
        self.runs_root = Path(runs_root)
        self.pkg = pkg
        base = override if override is not None else os.environ.get(STORE_ENV) or None
        self.root = (Path(base) / pkg) if base else self.runs_root / STORE_DIR / pkg
        self.overridden = bool(base)

    @property
    def derived(self) -> Path:
        return self.root / "derived"

    @property
    def computed(self) -> Path:
        return self.root / "computed"

    @property
    def user(self) -> Path:
        return self.root / "user"

    @property
    def settings_path(self) -> Path:
        return self.user / SETTINGS_FILE

    def ensure(self) -> "Store":
        for d in (self.derived, self.computed, self.user):
            ensure_dir(d)
        return self

    def run_derived(self, run_id: str) -> Path:
        """derived/runs/<run>/ (the collector's fold.jsonl journal + head.json,
        the strength cache, replays)."""
        if not run_id or "/" in run_id or "\\" in run_id or run_id.startswith("."):
            raise ConfigError(f"bad run id {run_id!r}")
        return self.derived / "runs" / run_id

    def rebuild(self) -> None:
        """Drop derived/ only (computed/ and user/ are kept)."""
        d = self.derived
        if d.exists():
            if d.resolve().parent != self.root.resolve():      # belt and braces
                raise ConfigError(f"refusing to delete {d}")
            shutil.rmtree(d)
        ensure_dir(d)

    # ---- settings ---------------------------------------------------------------
    def load_settings(self) -> dict[str, Any]:
        p = self.settings_path
        if not p.is_file():
            return default_settings()
        try:
            raw = read_json(p)
        except (OSError, ValueError) as exc:
            raise ConfigError(f"cannot read {p}: {exc}") from exc
        return validate_settings(raw)

    def save_settings(self, settings: Mapping[str, Any]) -> dict[str, Any]:
        s = validate_settings(settings)
        ensure_dir(self.user)
        atomic_write_json(self.settings_path, s)
        return s

    def __repr__(self) -> str:
        return f"Store({self.pkg!r}, root={str(self.root)!r})"


__all__ = ["Store", "STORE_ENV", "STORE_DIR", "SETTINGS_FILE", "SETTINGS_SCHEMA",
           "default_settings", "validate_settings"]

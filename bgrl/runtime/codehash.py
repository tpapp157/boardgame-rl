"""Code fingerprints of a run.

Every stage of a run is a fresh `python -m` process that imports the game
by 'module:attr'; with an editable install an edit to the game package (or
to bgrl) is picked up by the NEXT stage of a running run. schema_hash
catches schema changes only, not engine, feature-value or bot changes.

So the driver records a fingerprint of the game's top-level package and of
bgrl in runs/<id>/code.json at every start / resume (a change between
invocations is logged as event 'code_change' and printed), and every stage
compares the code it imported with that file: a difference is logged as
event 'code_drift' {stage, packages, before, after} and a WARNING in the
stage log. Nothing is refused; the record makes the change visible in the
run history.

fingerprint = {package, version (importlib.metadata, may be None),
source_hash: sha256 over the sorted (relative path, bytes) of every .py
file under the package directory, files: count}. Torch-free.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import logging
from pathlib import Path
from typing import Any

from bgrl.core import metrics
from bgrl.core.io import atomic_write_json, read_json

log = logging.getLogger("bgrl.codehash")

CODE_FILE = "code.json"


def _package_dir(top: str) -> Path | None:
    try:
        mod = importlib.import_module(top)
    except ImportError:
        return None
    paths = list(getattr(mod, "__path__", []) or [])
    if paths:
        return Path(paths[0])
    f = getattr(mod, "__file__", None)
    return Path(f).parent if f else None


def fingerprint(top: str) -> dict[str, Any]:
    """Fingerprint of the top-level package `top` (see the module doc)."""
    d = _package_dir(top)
    try:
        version = importlib.metadata.version(top)
    except importlib.metadata.PackageNotFoundError:
        version = None
    if d is None or not d.is_dir():
        return {"package": top, "version": version, "source_hash": None, "files": 0}
    h = hashlib.sha256()
    files = sorted(p for p in d.rglob("*.py") if "__pycache__" not in p.parts)
    for p in files:
        h.update(p.relative_to(d).as_posix().encode("utf-8") + b"\0")
        h.update(p.read_bytes() + b"\0")
    return {"package": top, "version": version, "source_hash": h.hexdigest(),
            "files": len(files)}


def run_fingerprints(game: str) -> dict[str, dict]:
    """{'game': fingerprint(game's top-level package), 'bgrl': fingerprint('bgrl')}."""
    top = game.split(":", 1)[0].split(".", 1)[0]
    return {"game": fingerprint(top), "bgrl": fingerprint("bgrl")}


def _changed(a: dict, b: dict) -> list[str]:
    return [k for k in ("game", "bgrl")
            if (a.get(k) or {}).get("source_hash") != (b.get(k) or {}).get("source_hash")
            or (a.get(k) or {}).get("version") != (b.get(k) or {}).get("version")]


def record_at_start(run_path: Path, game: str) -> list[str]:
    """Driver: write code.json for this invocation. Returns the packages
    whose code differs from the previous invocation's record (logged as
    event 'code_change'); [] for a new run or no change."""
    p = Path(run_path) / CODE_FILE
    now = run_fingerprints(game)
    old = read_json(p) if p.exists() else None
    changed = _changed(old, now) if isinstance(old, dict) else []
    if changed:
        metrics.log("event", None, name="code_change", packages=changed,
                    before={k: old.get(k) for k in changed}, after={k: now[k] for k in changed})
    atomic_write_json(p, now)
    return changed


def check_stage(run_path: Path, game: str, stage: str) -> list[str]:
    """Stage: compare the imported code with the driver's code.json; on a
    difference log a WARNING and event 'code_drift'. Returns the packages
    that drifted ([] when code.json is missing: a stage run by hand)."""
    p = Path(run_path) / CODE_FILE
    if not p.exists():
        return []
    rec = read_json(p)
    now = run_fingerprints(game)
    drift = _changed(rec, now) if isinstance(rec, dict) else []
    if drift:
        log.warning("%s stage: the code of %s changed since this run invocation started "
                    "(edited while the run trains?); this stage uses the NEW code",
                    stage, drift)
        metrics.log("event", None, name="code_drift", stage=stage, packages=drift,
                    before={k: rec.get(k) for k in drift}, after={k: now[k] for k in drift})
    return drift


__all__ = ["fingerprint", "run_fingerprints", "record_at_start", "check_stage", "CODE_FILE"]

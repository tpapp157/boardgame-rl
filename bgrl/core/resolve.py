"""Checkpoint / entrant ids -> what they name.

In core because the runtime, play and nn all need it. Torch-free: a checkpoint is identified by reading its JSON
files (meta.json, manifest.json, latest.json) only.

Id forms:
  "<run>/<step>"           archive/<step:08d>/ of runs_root/<run>
  "<run>/latest"           follows runs/<run>/latest.json; a corrupt or
                           dangling pointer falls back to latest.prev.json
                           with a warning (the archive is authoritative)
  "bot:<name>"             a bot of the game module (no path)
  "external:<name>"        an external agent
Ledger identity is canonical_id + weights_hash, so a moved / renamed run
still matches its rows.

runs_root: explicit argument (--runs-root) > $BGRL_RUNS > a runs/ folder
beside the bgrl checkout (located relative to this package, not the cwd).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bgrl.core.errors import ConfigError
from bgrl.core.io import read_json

log = logging.getLogger(__name__)

RUNS_ENV = "BGRL_RUNS"
LATEST = "latest.json"
LATEST_PREV = "latest.prev.json"
ARCHIVE = "archive"
META = "meta.json"
MANIFEST = "manifest.json"
WEIGHTS_FILE = "model.safetensors"
KINDS = ("run", "bot", "external")

# the folder that holds the checkout; parents of this file: core, bgrl (package),
# the checkout (any name), that folder
_MMD = Path(__file__).resolve().parents[3]


def default_runs_root() -> Path:
    return _MMD / "runs"


def runs_root(override: str | os.PathLike | None = None) -> Path:
    """--runs-root > $BGRL_RUNS > runs/ beside the bgrl checkout."""
    if override:
        return Path(override)
    env = os.environ.get(RUNS_ENV)
    if env:
        return Path(env)
    return default_runs_root()


def step_dirname(step: int) -> str:
    return f"{int(step):08d}"


@dataclass(frozen=True)
class Resolved:
    """What an id names. path is the checkpoint dir (run) or None
    (bot, external). meta is the checkpoint's meta.json."""
    kind: str
    canonical_id: str
    path: Path | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    weights_hash: str | None = None
    run_id: str | None = None
    step: int | None = None
    name: str | None = None          # bot / external name

    def identity(self) -> tuple[str, str | None]:
        """(canonical_id, weights_hash) -- the ledger entrant key."""
        return self.canonical_id, self.weights_hash


def _read_json_or_none(path: Path) -> Any:
    try:
        return read_json(path)
    except FileNotFoundError:
        return None
    except (ValueError, UnicodeDecodeError) as exc:
        log.warning("corrupt JSON %s: %s", path, exc)
        return None


def _step_dir(run_dir: Path, step: int) -> Path | None:
    for name in (step_dirname(step), str(int(step))):
        d = run_dir / ARCHIVE / name
        if (d / META).is_file():
            return d
    return None


def _weights_hash(ckpt_dir: Path, meta: dict) -> str | None:
    wh = meta.get("weights_hash")
    if wh:
        return str(wh)
    man = _read_json_or_none(ckpt_dir / MANIFEST)
    if isinstance(man, dict):
        if man.get("weights_hash"):
            return str(man["weights_hash"])
        files = man.get("files", man)
        if isinstance(files, dict) and isinstance(files.get(WEIGHTS_FILE), str):
            return files[WEIGHTS_FILE]
    return None


def _checkpoint(run_id: str, run_dir: Path, step: int) -> Resolved:
    d = _step_dir(run_dir, step)
    if d is None:
        raise ConfigError(f"checkpoint {run_id}/{step} not found under {run_dir / ARCHIVE}",
                          context={"run": run_id, "step": step})
    meta = _read_json_or_none(d / META)
    if not isinstance(meta, dict):
        raise ConfigError(f"checkpoint {run_id}/{step}: unreadable {META}",
                          context={"run": run_id, "step": step, "path": str(d)})
    return Resolved(kind="run", canonical_id=f"{run_id}/{int(step)}", path=d, meta=meta,
                    weights_hash=_weights_hash(d, meta), run_id=run_id, step=int(step))


def _pointer_step(ptr: Any) -> int | None:
    if not isinstance(ptr, dict):
        return None
    s = ptr.get("step")
    if isinstance(s, bool) or not isinstance(s, int) or s < 0:
        return None
    return s


def read_latest(run_dir: str | os.PathLike) -> int | None:
    """Step named by latest.json, falling back to latest.prev.json (with a
    warning) when the pointer is corrupt or names a missing checkpoint.
    None when the run has no checkpoint yet."""
    run_dir = Path(run_dir)
    for name in (LATEST, LATEST_PREV):
        p = run_dir / name
        step = _pointer_step(_read_json_or_none(p))
        if step is not None and _step_dir(run_dir, step) is not None:
            if name == LATEST_PREV:
                log.warning("%s: %s is corrupt or dangling; using %s (step %d)",
                            run_dir.name, LATEST, LATEST_PREV, step)
            return step
        if p.exists():
            log.warning("%s: pointer %s is corrupt or dangling", run_dir.name, p.name)
    return None


def _resolve_run(ckpt_id: str, root: Path) -> Resolved:
    run_id, _, tail = ckpt_id.rpartition("/")
    if not run_id or not tail:
        raise ConfigError(f"bad checkpoint id {ckpt_id!r}; expected '<run>/<step>' or "
                          "'<run>/latest'", context={"id": ckpt_id})
    run_dir = root / run_id
    if not run_dir.is_dir():
        raise ConfigError(f"unknown run {run_id!r} (no {run_dir})",
                          context={"run": run_id, "runs_root": str(root)})
    if tail == "latest":
        step = read_latest(run_dir)
        if step is None:
            raise ConfigError(f"run {run_id!r} has no usable latest pointer",
                              context={"run": run_id})
        return _checkpoint(run_id, run_dir, step)
    try:
        step = int(tail)
    except ValueError:
        raise ConfigError(f"bad step {tail!r} in checkpoint id {ckpt_id!r}",
                          context={"id": ckpt_id}) from None
    if step < 0:
        raise ConfigError(f"negative step in {ckpt_id!r}", context={"id": ckpt_id})
    return _checkpoint(run_id, run_dir, step)


def resolve(ckpt_id: str, runs_root_: str | os.PathLike | None = None) -> Resolved:
    """Resolve any entrant / checkpoint id (module docstring). Unknown run,
    missing checkpoint or malformed id -> ConfigError naming it."""
    if not isinstance(ckpt_id, str) or not ckpt_id:
        raise ConfigError(f"checkpoint id must be a non-empty string, got {ckpt_id!r}")
    head, sep, rest = ckpt_id.partition(":")
    if sep and head in ("bot", "external"):
        if not rest:
            raise ConfigError(f"empty name in {ckpt_id!r}", context={"id": ckpt_id})
        return Resolved(kind=head, canonical_id=f"{head}:{rest}", name=rest)
    return _resolve_run(ckpt_id, runs_root(runs_root_))


def list_checkpoints(run_id: str, runs_root_: str | os.PathLike | None = None
                     ) -> list[Resolved]:
    """Every complete checkpoint of a run (has meta.json), oldest first.
    '.tmp_*' dirs and anything non-numeric are skipped. Unknown run ->
    ConfigError. Titles for a UI: Resolved.canonical_id + meta."""
    root = runs_root(runs_root_)
    run_dir = root / run_id
    if not run_dir.is_dir():
        raise ConfigError(f"unknown run {run_id!r} (no {run_dir})",
                          context={"run": run_id, "runs_root": str(root)})
    steps: set[int] = set()
    try:
        entries = list((run_dir / ARCHIVE).iterdir())
    except OSError:
        entries = []
    for d in entries:
        if d.is_dir() and d.name.isdigit() and (d / META).is_file():
            steps.add(int(d.name))
    out = []
    for s in sorted(steps):
        try:
            out.append(_checkpoint(run_id, run_dir, s))
        except ConfigError as exc:        # vanished / corrupt mid-listing
            log.warning("skipping %s/%d: %s", run_id, s, exc)
    return out


def canonical_id(ckpt_id: str, runs_root_: str | os.PathLike | None = None) -> str:
    """Canonical form of an id ('run/latest' -> 'run/<step>')."""
    return resolve(ckpt_id, runs_root_).canonical_id


__all__ = ["RUNS_ENV", "KINDS", "Resolved", "default_runs_root", "runs_root", "step_dirname",
           "read_latest", "resolve", "list_checkpoints", "canonical_id"]

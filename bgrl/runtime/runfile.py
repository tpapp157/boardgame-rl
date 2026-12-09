"""Run files (`bgrl-run --run-file`, `bgrl-test --run-config`).

  {"_doc": "what this run tests",          optional, shown by the dashboard
   "tags": ["baseline"],                   optional, shown by the dashboard
   "game": "mygame.game:GAME",
   "run":  "mg_v5",
   "set":  {"learner.lr": 0.0003, ...}}    dotted config path -> JSON value

A run file is a saved `--game`, `--run` and `--set` list, nothing more: each
"set" entry becomes the override string 'path=<json value>', placed BEFORE
the command line's own --set, so the config of a run started from a file is
the config of the same run started from flags, on a resume too. bgrl-run
copies the file to <run>/run_file.json, where the dashboard reads "_doc" and
"tags". Torch-free.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bgrl.core.config import CLOCKS, from_dict
from bgrl.core.errors import ConfigError
from bgrl.core.io import atomic_write_json, read_bytes
from bgrl.core.mixture import SpecEntry, entry_params
from bgrl.runtime.config import RunConfig, fresh_config

KEYS = ("_doc", "tags", "game", "run", "set")


@dataclass(frozen=True)
class RunFile:
    path: Path
    data: dict[str, Any]                    # the file's content, unchanged
    game: str | None = None
    run: str | None = None
    sets: list[str] = field(default_factory=list)       # 'path=<json>' in file order

    def save_copy(self, dest: str | os.PathLike) -> None:
        atomic_write_json(dest, self.data)


def _read_object(path: str | os.PathLike, what: str) -> dict[str, Any]:
    try:
        d = json.loads(read_bytes(path).decode("utf-8-sig"))    # editors may add a BOM
    except OSError as exc:
        raise ConfigError(f"{what} {path}: cannot read it ({exc})") from None
    except ValueError as exc:
        raise ConfigError(f"{what} {path}: not valid JSON ({exc})") from None
    if not isinstance(d, dict):
        raise ConfigError(f"{what} {path}: expected a JSON object, got {type(d).__name__}")
    return d


def _parse(path: str | os.PathLike, d: dict[str, Any]) -> RunFile:
    where = f"run file {path}"
    unknown = sorted(set(d) - set(KEYS))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown} (allowed: {list(KEYS)}; config "
                          f"values go inside \"set\")", context={"unknown": unknown})
    for k in ("game", "run"):
        if k in d and not (isinstance(d[k], str) and d[k]):
            raise ConfigError(f"{where}: {k!r} must be a non-empty string, got {d[k]!r}")
    if not isinstance(d.get("_doc", ""), str):
        raise ConfigError(f"{where}: '_doc' must be a string")
    tags = d.get("tags", [])
    if not (isinstance(tags, list) and all(isinstance(t, str) for t in tags)):
        raise ConfigError(f"{where}: 'tags' must be a list of strings, got {tags!r}")
    sets = d.get("set", {})
    if not isinstance(sets, dict):
        raise ConfigError(f"{where}: 'set' must be an object {{\"dotted.path\": value}}")
    bad = [k for k in sets if "=" in k]
    if bad:
        raise ConfigError(f"{where}: 'set' keys are config paths without '=': {bad}")
    return RunFile(path=Path(path), data=d, game=d.get("game"), run=d.get("run"),
                   sets=[f"{k}={json.dumps(v)}" for k, v in sets.items()])


def load_run_file(path: str | os.PathLike) -> RunFile:
    """Read and validate a run file. ConfigError names the file and problem."""
    return _parse(path, _read_object(path, "run file"))


# ----------------------------------------------------------------------------
# what a run config asks of the spec generators (bgrl-test --run-config)
# ----------------------------------------------------------------------------
def load_run_source(path: str | os.PathLike) -> RunFile | RunConfig:
    """A run file, or a run's config.json (told apart by 'config_version')."""
    d = _read_object(path, "run config")
    if "config_version" in d:
        return from_dict(RunConfig, d)
    return _parse(path, d)


def resolved_config(gm: Any, src: RunFile | RunConfig) -> RunConfig:
    """The RunConfig of `src`; a run file is applied like a NEW run of gm."""
    return fresh_config(gm, src.sets) if isinstance(src, RunFile) else src


def generator_params(entries: Sequence[SpecEntry]) -> dict[str, list[dict]]:
    """{generator: [params, ...]} of a spec mixture, without repeats. An entry
    with param_schedules gives two: every schedule at its start value and
    every schedule at its end value, merged with the constant params
    (entry_params: exactly what self-play passes to the generator)."""
    out: dict[str, list[dict]] = {}
    for e in entries:
        ends = (float("-inf"), float("inf")) if e.param_schedules else (0.0,)
        for t in ends:
            params = entry_params(e, dict.fromkeys(CLOCKS, t))
            seen = out.setdefault(e.gen, [])
            if params not in seen:
                seen.append(params)
    return out


__all__ = ["RunFile", "load_run_file", "load_run_source", "resolved_config",
           "generator_params", "KEYS"]

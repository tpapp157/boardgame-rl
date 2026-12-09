"""Run directory layout and driver state files.

  runs/<run_id>/
    config.json  config_history/NNNN.json  state.json  segments.json
    run_file.json (the run file last passed with --run-file)
    latest.json  latest.prev.json  archive/<step:08d>/  clocks.json
    experience/shard_<round:06d>.bgrl.gz[.partial]  shard_<round:06d>.summary.json
    logs/metrics.jsonl  logs/<stage>_<cycle:04d>.log
    crash_logs/<round:06d>_<game_idx:08d>_<kind>.json
    pool_manifest.jsonl  eval/<study>/{results.jsonl, plan.json}
    _archived_<stamp>/

Every write goes through core.io.atomic_write_json (tmp + os.replace with
retries, because a sync client may hold the file), so a reader never sees
partial JSON. Torch-free.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bgrl import framework_version
from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.io import atomic_write_json, ensure_dir, list_complete, read_json, with_retry
from bgrl.core.records import PARTIAL_SUFFIX, ShardReader, list_shards, shard_name
from bgrl.core.resolve import LATEST, LATEST_PREV, read_latest, runs_root, step_dirname

log = logging.getLogger(__name__)

_SHARD_RE = re.compile(r"^shard_(\d+)\.bgrl\.gz$")
_HIST_RE = re.compile(r"^(\d{4,})\.json$")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class RunState:
    """state.json. cycle = cycles completed; round = next
    self-play round index. Run clocks step/epoch live in checkpoint meta."""
    run_id: str
    game: str
    schema_hash: str
    framework_version: str = framework_version
    cycle: int = 0
    round: int = 0
    config_segment: int = 0
    parent: dict[str, str] | None = None        # {ckpt_id, weights_hash} (forks)
    created: str = field(default_factory=now_iso)
    updated: str = field(default_factory=now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunState:
        names = {f.name for f in fields(cls)}
        missing = {"run_id", "game", "schema_hash"} - set(d)
        if missing:
            raise SchemaError(f"state.json misses {sorted(missing)}",
                              context={"missing": sorted(missing)})
        unknown = set(d) - names
        if unknown:
            log.warning("state.json: ignoring unknown keys %s", sorted(unknown))
        return cls(**{k: v for k, v in d.items() if k in names})


def shard_round(path: str | os.PathLike) -> int | None:
    """Round index of a shard path (finished or .partial), else None."""
    name = Path(path).name
    if name.endswith(PARTIAL_SUFFIX):
        name = name[: -len(PARTIAL_SUFFIX)]
    m = _SHARD_RE.match(name)
    return int(m.group(1)) if m else None


class RunDir:
    """Typed paths for one run plus the state-file IO."""

    def __init__(self, run_id: str, root: str | os.PathLike | None = None):
        if not run_id or any(c in run_id for c in "/\\:") or run_id.startswith("."):
            raise ConfigError(f"bad run id {run_id!r} (no '/', '\\\\', ':' or leading '.')",
                              context={"run": run_id})
        self.run_id = run_id
        self.runs_root = runs_root(root)
        self.path = self.runs_root / run_id

    def __repr__(self) -> str:
        return f"RunDir({self.run_id!r}, {str(self.runs_root)!r})"

    # ---- paths --------------------------------------------------------------
    @property
    def config_json(self) -> Path: return self.path / "config.json"
    @property
    def config_history_dir(self) -> Path: return self.path / "config_history"
    @property
    def state_json(self) -> Path: return self.path / "state.json"
    @property
    def run_file_json(self) -> Path: return self.path / "run_file.json"
    @property
    def segments_json(self) -> Path: return self.path / "segments.json"
    @property
    def clocks_json(self) -> Path: return self.path / "clocks.json"
    @property
    def latest_json(self) -> Path: return self.path / LATEST
    @property
    def latest_prev_json(self) -> Path: return self.path / LATEST_PREV
    @property
    def archive_dir(self) -> Path: return self.path / "archive"
    @property
    def experience_dir(self) -> Path: return self.path / "experience"
    @property
    def logs_dir(self) -> Path: return self.path / "logs"
    @property
    def metrics_path(self) -> Path: return self.logs_dir / "metrics.jsonl"
    @property
    def crash_dir(self) -> Path: return self.path / "crash_logs"
    @property
    def pool_manifest(self) -> Path: return self.path / "pool_manifest.jsonl"
    @property
    def eval_root(self) -> Path: return self.path / "eval"

    def checkpoint_dir(self, step: int) -> Path:
        return self.archive_dir / step_dirname(step)

    def shard_path(self, round_: int) -> Path:
        return self.experience_dir / shard_name(round_)

    def partial_path(self, round_: int) -> Path:
        return self.experience_dir / (shard_name(round_) + PARTIAL_SUFFIX)

    def summary_path(self, round_: int) -> Path:
        return self.experience_dir / f"shard_{int(round_):06d}.summary.json"

    def stage_log(self, stage: str, cycle: int) -> Path:
        return self.logs_dir / f"{stage}_{int(cycle):04d}.log"

    def crash_path(self, round_: int, game_idx: int, kind: str) -> Path:
        return self.crash_dir / f"{int(round_):06d}_{int(game_idx):08d}_{kind}.json"

    def eval_dir(self, study: str) -> Path:
        return self.eval_root / study

    def ledger_path(self, study: str) -> Path:
        return self.eval_dir(study) / "results.jsonl"

    def plan_path(self, study: str) -> Path:
        return self.eval_dir(study) / "plan.json"

    # ---- lifecycle ----------------------------------------------------------
    def exists(self) -> bool:
        return self.path.is_dir()

    def create(self) -> RunDir:
        for d in (self.path, self.config_history_dir, self.archive_dir, self.experience_dir,
                  self.logs_dir, self.crash_dir, self.eval_root):
            ensure_dir(d)
        return self

    # ---- config.json / history ----------------------------------------------
    def read_config(self) -> dict | None:
        return read_json(self.config_json) if self.config_json.exists() else None

    def write_config(self, cfg: dict) -> None:
        atomic_write_json(self.config_json, cfg)

    def history_paths(self) -> list[Path]:
        ps = [p for p in list_complete(self.config_history_dir, "*.json") if _HIST_RE.match(p.name)]
        return sorted(ps, key=lambda p: int(_HIST_RE.match(p.name).group(1)))

    def append_config_history(self, old_config: dict, diff: list[dict],
                              replaced_at: dict[str, int]) -> Path:
        """Write config_history/NNNN.json {n, replaced_at, config, diff}."""
        ensure_dir(self.config_history_dir)
        hs = self.history_paths()
        n = int(_HIST_RE.match(hs[-1].name).group(1)) + 1 if hs else 1
        p = self.config_history_dir / f"{n:04d}.json"
        atomic_write_json(p, {"n": n, "replaced_at": dict(replaced_at),
                              "config": old_config, "diff": list(diff)})
        return p

    def read_config_history(self) -> list[dict]:
        return [read_json(p) for p in self.history_paths()]

    # ---- state.json ---------------------------------------------------------
    def read_state(self) -> RunState | None:
        if not self.state_json.exists():
            return None
        return RunState.from_dict(read_json(self.state_json))

    def write_state(self, state: RunState) -> RunState:
        """Atomic write, stamping `updated`; returns what was written."""
        if state.run_id != self.run_id:
            raise ConfigError(f"state.run_id {state.run_id!r} != run dir {self.run_id!r}")
        state = replace(state, updated=now_iso())
        ensure_dir(self.path)
        atomic_write_json(self.state_json, state.to_dict())
        return state

    # ---- segments.json ------------------------------------------------------
    def read_segments(self) -> list[dict]:
        return read_json(self.segments_json) if self.segments_json.exists() else []

    def write_segments(self, segments: list[dict]) -> None:
        atomic_write_json(self.segments_json, list(segments))

    def append_segment(self, data_hash: str, started_round: int, reason: str, *,
                       fields: list[str] | None = None, compatible: bool | None = None
                       ) -> int:
        """Start a new config segment; returns its config_segment number.
        `fields` are the DATA paths that opened it; `compatible` says whether
        every one is declared compatible (learner.cross_segment may span the
        boundary)."""
        segs = self.read_segments()
        n = (max(s["config_segment"] for s in segs) + 1) if segs else 0
        entry: dict[str, Any] = {"config_segment": n, "data_hash": data_hash,
                                 "started_round": int(started_round), "reason": reason}
        if fields is not None:
            entry["fields"] = list(fields)
        if compatible is not None:
            entry["compatible"] = bool(compatible)
        segs.append(entry)
        self.write_segments(segs)
        return n

    # ---- checkpoints / shards -----------------------------------------------
    def latest_step(self) -> int | None:
        return read_latest(self.path)

    def finished_shards(self, segment: int | None = None) -> list[Path]:
        """Finished shards, oldest round first; with `segment`, only those
        whose header config_segment equals it (reads headers only)."""
        shards = [p for p in list_shards(self.experience_dir) if shard_round(p) is not None]
        shards.sort(key=shard_round)
        if segment is None:
            return shards
        return [p for p in shards if ShardReader(p).header.get("config_segment") == segment]

    def next_round(self) -> int:
        """state.round, but never at or below a round that already has a
        finished shard (a stage that died after its shard was finished but
        before state.json was written)."""
        st = self.read_state()
        r = st.round if st is not None else 0
        done = [shard_round(p) for p in self.finished_shards()]
        if done:
            r = max(r, max(done) + 1)
        return r

    def prune(self, keep_shards: int) -> list[Path]:
        """Delete all but the newest `keep_shards` FINISHED shards. Summaries
        and .partial files are never touched. Returns the removed paths."""
        if keep_shards < 1:
            raise ConfigError(f"keep_shards must be >= 1, got {keep_shards}")
        shards = self.finished_shards()
        victims = shards[:-keep_shards] if len(shards) > keep_shards else []
        removed = []
        for p in victims:
            def _rm(p: Path = p) -> None:
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass
            with_retry(_rm, what=f"prune {p}")
            removed.append(p)
        return removed


__all__ = ["RunState", "RunDir", "shard_round", "now_iso"]

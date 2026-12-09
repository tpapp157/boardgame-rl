"""Discovery of runs, checkpoints and shards, with provenance.

One place decides WHICH shards and checkpoints an analysis reads, so the
choice is recorded and changeable.
  * a self-play round writes exactly ONE shard, so a shard is one cycle and
    the 'cycle' policy is the newest shard;
  * provenance comes from the shard HEADER (generator checkpoint, round,
    config_segment, data_hash), not from file names or train logs;
  * checkpoints come from core.resolve (archive/<step>/meta.json).

Selection policies (select()): 'newest' the last n shards, 'cycle' the
shard of the last self-play cycle, 'all' every finished shard; `offset`
skips that many shards back from the newest. '.partial' shards are never
listed.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bgrl.core.errors import ConfigError, InfraError, SchemaError
from bgrl.core.io import read_json
from bgrl.core.records import ShardReader, list_shards
from bgrl.core.resolve import Resolved, list_checkpoints, read_latest, runs_root
from bgrl.runtime.rundir import RunDir, shard_round

log = logging.getLogger(__name__)

POLICIES = ("newest", "cycle", "all")
SHARDS_PER_CYCLE = 1          # one self-play round writes one shard


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RunInfo:
    run_id: str
    path: Path
    state: dict[str, Any]
    latest_step: int | None

    @property
    def game(self) -> str | None:
        return self.state.get("game")

    @property
    def config_segment(self) -> int:
        return int(self.state.get("config_segment") or 0)

    @property
    def rundir(self) -> RunDir:
        return RunDir(self.run_id, self.path.parent)


def run_info(run: str | RunDir | RunInfo, runs_root_: str | os.PathLike | None = None
             ) -> RunInfo:
    """RunInfo for a run id / RunDir. Unknown run or missing state.json ->
    ConfigError."""
    if isinstance(run, RunInfo):
        return run
    rd = run if isinstance(run, RunDir) else RunDir(str(run), runs_root_)
    if not rd.state_json.is_file():
        raise ConfigError(f"run {rd.run_id!r}: no state.json under {rd.path}",
                          context={"run": rd.run_id, "runs_root": str(rd.runs_root)})
    try:
        state = read_json(rd.state_json)
    except (ValueError, UnicodeDecodeError) as exc:
        raise SchemaError(f"run {rd.run_id!r}: corrupt state.json ({exc})") from exc
    return RunInfo(rd.run_id, rd.path, dict(state), read_latest(rd.path))


def discover_runs(runs_root_: str | os.PathLike | None = None) -> list[RunInfo]:
    """Every run under runs_root (a directory holding state.json), by id.
    Corrupt runs are skipped with a warning."""
    root = runs_root(runs_root_)
    out = []
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return []
    for d in entries:
        if not d.is_dir() or d.name.startswith((".", "_")) or not (d / "state.json").is_file():
            continue
        try:
            out.append(run_info(d.name, root))
        except (ConfigError, SchemaError) as exc:
            log.warning("skipping run %s: %s", d.name, exc)
    return out


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------
def discover_checkpoints(run: str | RunDir | RunInfo,
                         runs_root_: str | os.PathLike | None = None) -> list[Resolved]:
    """Every complete checkpoint of the run, oldest first (core.resolve)."""
    ri = run_info(run, runs_root_)
    return list_checkpoints(ri.run_id, ri.path.parent)


def downsample_ckpts(ckpts: Sequence[Resolved], k: int) -> list[Resolved]:
    """k checkpoints evenly spaced BY STEP, both ends kept (spacing by
    index would spend the budget where the archive is dense)."""
    ckpts = list(ckpts)
    if k <= 0 or len(ckpts) <= k:
        return ckpts
    k = max(k, 2)
    steps = [int(c.step or 0) for c in ckpts]
    lo, hi = steps[0], steps[-1]
    picked: dict[int, None] = {}
    for i in range(k):
        target = lo + (hi - lo) * i / (k - 1)
        picked[min(range(len(steps)), key=lambda j: abs(steps[j] - target))] = None
    return [ckpts[j] for j in sorted(picked)]


@dataclass(frozen=True)
class CheckpointSelection:
    ckpts: tuple[Resolved, ...]
    n_available: int
    max_ckpts: int

    def __iter__(self):
        return iter(self.ckpts)

    def __len__(self) -> int:
        return len(self.ckpts)

    @property
    def ids(self) -> list[str]:
        return [c.canonical_id for c in self.ckpts]

    def describe(self) -> str:
        return (f"{len(self.ckpts)} of {self.n_available} checkpoints (max={self.max_ckpts}, "
                f"0 = all): {', '.join(self.ids)}")


def select_checkpoints(run: str | RunDir | RunInfo, *, max_ckpts: int = 6,
                       steps: Iterable[int] | None = None,
                       runs_root_: str | os.PathLike | None = None) -> CheckpointSelection:
    """Explicit `steps`, else every checkpoint downsampled to max_ckpts
    (0 = all). No checkpoint / unknown step -> ConfigError."""
    allck = discover_checkpoints(run, runs_root_)
    if not allck:
        raise ConfigError(f"run {run_info(run, runs_root_).run_id!r} has no checkpoints")
    if steps is not None:
        by_step = {c.step: c for c in allck}
        want = [int(s) for s in steps]
        missing = [s for s in want if s not in by_step]
        if missing:
            raise ConfigError(f"no checkpoint at steps {missing}; available "
                              f"{allck[0].step}..{allck[-1].step} ({len(allck)})")
        return CheckpointSelection(tuple(by_step[s] for s in want), len(allck), 0)
    return CheckpointSelection(tuple(downsample_ckpts(allck, max_ckpts)), len(allck),
                               max_ckpts)


# ---------------------------------------------------------------------------
# shards
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ShardInfo:
    """A finished shard and its header provenance."""
    path: Path
    round: int | None
    header: dict[str, Any] = field(repr=False)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def generator(self) -> str | None:
        return self.header.get("generator")

    @property
    def config_segment(self) -> int | None:
        return self.header.get("config_segment")

    @property
    def data_hash(self) -> str | None:
        return self.header.get("data_hash")

    @property
    def schema_hash(self) -> str | None:
        return self.header.get("schema_hash")

    @property
    def summary_path(self) -> Path:
        r = self.round if self.round is not None else -1
        return self.path.with_name(f"shard_{int(r):06d}.summary.json")

    def summary(self) -> dict | None:
        """The round summary written next to the shard, if any."""
        try:
            return read_json(self.summary_path)
        except FileNotFoundError:
            return None
        except (ValueError, UnicodeDecodeError) as exc:
            log.warning("corrupt round summary %s: %s", self.summary_path, exc)
            return None


def shard_info(path: str | os.PathLike) -> ShardInfo:
    """Header of one finished shard (reads only the first frame)."""
    p = Path(path)
    h = ShardReader(p).header
    r = h.get("round")
    return ShardInfo(p, int(r) if isinstance(r, int) else shard_round(p), dict(h))


def discover_shards(run: str | RunDir | RunInfo | os.PathLike,
                    runs_root_: str | os.PathLike | None = None) -> list[ShardInfo]:
    """Finished shards of a run (or of an experience directory given as a
    path), oldest first. An unreadable header is skipped with a warning."""
    # run ids never contain a path separator (RunDir), so such a str is a path
    if isinstance(run, Path) or (isinstance(run, str) and any(c in run for c in "/\\")):
        exp = Path(run)
    else:
        exp = run_info(run, runs_root_).path / "experience"
    out = []
    for p in list_shards(exp):
        try:
            out.append(shard_info(p))
        except (InfraError, SchemaError) as exc:
            log.warning("skipping shard %s: %s", p.name, exc)
    out.sort(key=lambda s: (s.round if s.round is not None else -1, s.name))
    return out


@dataclass(frozen=True)
class ShardSelection:
    """The shards an analysis read and enough context to interpret them."""
    shards: tuple[ShardInfo, ...]
    policy: str
    n_available: int

    def __iter__(self):
        return iter(self.shards)

    def __len__(self) -> int:
        return len(self.shards)

    @property
    def paths(self) -> list[Path]:
        return [s.path for s in self.shards]

    @property
    def segments(self) -> list[int | None]:
        return sorted({s.config_segment for s in self.shards}, key=lambda x: (x is None, x))

    @property
    def generators(self) -> list[str]:
        return list(dict.fromkeys(str(s.generator) for s in self.shards))

    def provenance(self) -> dict[str, Any]:
        return {"shard_policy": self.policy, "shards": [s.name for s in self.shards],
                "rounds": [s.round for s in self.shards], "segments": self.segments,
                "generators": self.generators,
                "data_hashes": sorted({str(s.data_hash) for s in self.shards}),
                "n_shards": len(self.shards), "n_shards_available": self.n_available}

    def describe(self) -> str:
        """The provenance lines of a report header."""
        return (f"shards: {len(self.shards)} of {self.n_available} [policy={self.policy}]: "
                f"{', '.join(s.name for s in self.shards)}\n"
                f"config segments: {self.segments}\n"
                f"generators: {', '.join(self.generators)}")


def select(shards: Sequence[ShardInfo] | str | RunDir | RunInfo, policy: str = "newest",
           n: int = 1, *, offset: int = 0,
           runs_root_: str | os.PathLike | None = None) -> ShardSelection:
    """Pick shards (module docstring). `shards` may be a run (discovered
    here) or a discover_shards() list."""
    if policy not in POLICIES:
        raise ConfigError(f"shard policy {policy!r} not in {POLICIES}")
    if not isinstance(shards, (list, tuple)):
        shards = discover_shards(shards, runs_root_)
    avail = list(shards)
    if not avail:
        raise ConfigError("no finished shards to select from")
    if offset < 0 or offset >= len(avail):
        raise ConfigError(f"offset {offset} out of range for {len(avail)} shards")
    pool = avail[:len(avail) - offset]
    if policy == "newest":
        if n < 1:
            raise ConfigError(f"n must be >= 1 for policy 'newest', got {n}")
        picked = pool[-n:]
    elif policy == "cycle":
        picked = pool[-SHARDS_PER_CYCLE:]
    else:
        picked = pool
    label = policy if not offset else f"{policy}@offset{offset}"
    return ShardSelection(tuple(picked), label, len(avail))


def held_out_pair(shard: ShardInfo, shards: Sequence[ShardInfo]) -> tuple[str | None,
                                                                          str | None]:
    """(generator, trained_on) checkpoint ids for a shard: the generator
    produced it and never trained on it (the honest value-head contrast);
    trained_on is the generator of the next round's
    shard (the checkpoint written by the train stage after this round), or
    None when no later shard exists."""
    later = [s for s in shards if s.round is not None and shard.round is not None
             and s.round > shard.round]
    nxt = min(later, key=lambda s: s.round) if later else None
    return shard.generator, (nxt.generator if nxt is not None else None)


# ---------------------------------------------------------------------------
# round events
# ---------------------------------------------------------------------------
def read_events(run: str | RunDir | RunInfo, kind: str | None = None,
                runs_root_: str | os.PathLike | None = None) -> list[dict]:
    """Events of logs/metrics.jsonl (optionally of one kind), file order. A
    torn last line (crash mid-write) is skipped with a warning."""
    path = run_info(run, runs_root_).path / "logs" / "metrics.jsonl"
    out = []
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            log.warning("%s: unparsable line %d skipped", path, i + 1)
            continue
        if kind is None or ev.get("kind") == kind:
            out.append(ev)
    return out


def round_events(run: str | RunDir | RunInfo,
                 runs_root_: str | os.PathLike | None = None) -> list[dict]:
    """'round' events, one per round (the last one wins when a round was
    re-run), ordered by round."""
    by_round: dict[int, dict] = {}
    for ev in read_events(run, "round", runs_root_):
        r = ev.get("round")
        if isinstance(r, int):
            by_round[r] = ev
    return [by_round[r] for r in sorted(by_round)]


__all__ = ["POLICIES", "RunInfo", "run_info", "discover_runs", "discover_checkpoints",
           "downsample_ckpts", "CheckpointSelection", "select_checkpoints", "ShardInfo",
           "shard_info", "discover_shards", "ShardSelection", "select", "held_out_pair",
           "read_events", "round_events"]

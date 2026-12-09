"""The collector: incremental, read-only reads of run directories.

Per run, each collect_run() call reads only what changed since the last:
  metrics.jsonl     Tail: from the saved byte offset to the last complete
                    line (a partial last line is left for next time). The
                    file is re-read from 0 when it shrank or its first line
                    changed (--fresh moved the run dir and a new log began).
                    Events go into the run's CycleFold (runtime.report).
  eval/mini_c*/     one Tail per results.jsonl; new files are found by
  results.jsonl     listing. New rows are handed out in the ChangeSet (the
                    collector does not keep ledger rows: consumers keep
                    their own aggregates in the store).
  archive/          the checkpoint index {step: {weights_hash, cycle,
                    created, present, mtime_ns}}; a pruned step stays,
                    present=false; meta.json is re-read when its mtime
                    changes (a step re-created in place by a rollback).
  small files       state, config, segments, clocks, latest, code,
                    run_file: re-read when their mtime changes.
  logs/             the newest stage-log mtime (last activity). IN MEMORY
                    ONLY: it is not data, so it never bumps the version and
                    is never persisted.
PERSISTENCE (writes are O(change), not O(run)), under
<store>/derived/runs/<run>/:
  fold.jsonl  an append-only journal. One record per persisting call:
              {"fold": CycleFold.delta()} at a FOLD CHECKPOINT (the newest
              cycle moved: a new cycle began, or a rollback; or 1 MiB of log
              since the last checkpoint), plus the checkpoint-index entries
              and ledger tails that changed. A closed cycle is written once
              more when it changes later (a late mini-eval); the last record
              wins. A record with "full": true replaces everything before it
              (first write, a new log, compaction once the journal exceeds 3x
              its last compacted size + 1 MiB).
  head.json   {version, tail (the metrics.jsonl tail AT the last fold
              checkpoint), journal_bytes, compacted_bytes}: small, rewritten
              whenever a record is appended.
A call that only adds events to the open cycle writes NOTHING: a restart
loads the journal (up to journal_bytes; a torn tail past it is cut off)
and replays metrics.jsonl from the checkpoint offset, which gives exactly
the fold a cold read gives (CycleFold: consecutive feeds == one feed). The
small files are not persisted (a restart re-reads them; they are small).
Because the version is not written on every bump, a restart moves it past
anything the previous process can have handed out (+ the bytes replayed;
every unpersisted bump consumed at least one log byte), so an ETag is never
reused for other content. Every data change bumps the run's `version` (the
API's ETag). Calls for one run are serialised (KeyedLock); different runs
can be collected in parallel: the server's background refresher does so on
a small thread pool. Never writes into a run dir.
Torch-free.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from bgrl.core.io import atomic_write_bytes, ensure_dir, read_json, with_retry
from bgrl.dash.meta import RunMeta
from bgrl.dash.store import Store
from bgrl.play.httpcore import KeyedLock
from bgrl.runtime.report import CycleFold

log = logging.getLogger(__name__)

STATE_VERSION = 2
HEAD_FILE = "head.json"
JOURNAL_FILE = "fold.jsonl"
CKPT_BYTES = 1 << 20         # a fold checkpoint at least every 1 MiB of log
COMPACT_FACTOR = 3           # rewrite the journal past 3x its compacted size ...
COMPACT_MIN = 1 << 20        # ... + 1 MiB
SMALL_FILES = ("state.json", "config.json", "segments.json", "clocks.json", "latest.json",
               "code.json", "run_file.json")
HEAD_MAX = 1 << 20           # bytes read to find the first line


# ----------------------------------------------------------------------------
# tail
# ----------------------------------------------------------------------------
@dataclass
class TailState:
    offset: int = 0
    size: int = -1
    mtime_ns: int = -1
    head: str | None = None              # sha1 of the first complete line

    def to_json(self) -> dict:
        return {"offset": self.offset, "size": self.size, "mtime_ns": self.mtime_ns,
                "head": self.head}

    @classmethod
    def from_json(cls, d: Mapping[str, Any] | None) -> "TailState":
        d = d or {}
        return cls(int(d.get("offset", 0)), int(d.get("size", -1)),
                   int(d.get("mtime_ns", -1)), d.get("head"))


def _first_line_hash(path: Path) -> str | None:
    def _read() -> bytes:
        with open(path, "rb") as f:
            return f.read(HEAD_MAX)
    data = with_retry(_read, what=f"read {path}")
    nl = data.find(b"\n")
    return None if nl < 0 else hashlib.sha1(data[:nl]).hexdigest()


def tail_read(path: Path, st: TailState) -> tuple[list[dict], TailState, bool]:
    """(new events, new state, reset). reset: the file was replaced or
    truncated (or vanished) and the caller must start over."""
    try:
        s = path.stat()
    except FileNotFoundError:
        if st.offset or st.head:
            return [], TailState(), True
        return [], st, False
    if s.st_size == st.size and s.st_mtime_ns == st.mtime_ns:
        return [], st, False
    head = _first_line_hash(path)
    reset = False
    offset = st.offset
    if s.st_size < st.offset or (st.head is not None and head != st.head):
        reset, offset = True, 0
    def _read() -> bytes:
        with open(path, "rb") as f:
            f.seek(offset)
            return f.read()
    data = with_retry(_read, what=f"read {path}")
    end = data.rfind(b"\n")
    chunk = data[:end + 1] if end >= 0 else b""
    events = []
    for line in chunk.split(b"\n"):
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            log.warning("%s: skipping a corrupt line", path)
            continue
        if isinstance(ev, dict):
            events.append(ev)
    new = TailState(offset + len(chunk), s.st_size, s.st_mtime_ns, head)
    if end < 0:                          # nothing complete yet: retry on any change
        new.size, new.mtime_ns = st.size, st.mtime_ns
    return events, new, reset


# ----------------------------------------------------------------------------
# change set and per-run state
# ----------------------------------------------------------------------------
@dataclass
class ChangeSet:
    run: str
    version: int
    reset: bool = False                  # the fold was rebuilt from 0
    cycles: set[int] = field(default_factory=set)
    events: list[dict] = field(default_factory=list)       # new timeline events
    ledgers: dict[str, list[dict]] = field(default_factory=dict)   # study -> new rows
    ledger_reset: set[str] = field(default_factory=set)    # studies re-read from 0
    ckpts: list[int] = field(default_factory=list)         # steps added / pruned
    small: list[str] = field(default_factory=list)         # small files changed
    activity: bool = False           # stage-log mtime moved (not a data change)

    @property
    def changed(self) -> bool:
        """A DATA change (bumps the version); activity alone is not one."""
        return bool(self.reset or self.cycles or self.events or self.ledgers
                    or self.ledger_reset or self.ckpts or self.small)


@dataclass
class RunState:
    run: str
    version: int = 0
    tail: TailState = field(default_factory=TailState)
    fold: CycleFold = field(default_factory=CycleFold)
    ledgers: dict[str, TailState] = field(default_factory=dict)
    ckpts: dict[int, dict] = field(default_factory=dict)
    small: dict[str, dict] = field(default_factory=dict)   # name -> {mtime_ns, data}
    logs_mtime_ns: int = -1          # in memory only (never persisted)
    # ---- persistence bookkeeping (in memory) ----
    ckpt_tail: TailState = field(default_factory=TailState)  # metrics tail at the checkpoint
    ckpt_top: int | None = None      # newest cycle at the last fold checkpoint
    journal_bytes: int = 0           # valid bytes of fold.jsonl
    compacted_bytes: int = 0         # its size after the last full rewrite
    rewrite: bool = True             # the next persist writes a full journal
    replay_from: int | None = None   # restored: the checkpoint offset (version jump)
    bytes_written: int = 0           # by this process, for this run (measurements)

    def __post_init__(self) -> None:
        if not self.fold.tracking:
            self.fold.track()

    def full_record(self) -> dict:
        """One journal record holding the whole persisted state."""
        return {"v": STATE_VERSION, "full": True, "fold": self.fold.snapshot(),
                "ckpts": {str(k): v for k, v in sorted(self.ckpts.items())},
                "ledgers": {k: v.to_json() for k, v in sorted(self.ledgers.items())}}

    def apply(self, rec: Mapping[str, Any]) -> None:
        """Apply one journal record (load)."""
        if rec.get("v") != STATE_VERSION:
            raise ValueError(f"journal record version {rec.get('v')!r}")
        if rec.get("full"):
            self.fold, self.ckpts, self.ledgers = CycleFold(), {}, {}
        if rec.get("fold") is not None:
            self.fold.apply_delta(rec["fold"])
        for k, v in (rec.get("ckpts") or {}).items():
            self.ckpts[int(k)] = v
        for k, v in (rec.get("ledgers") or {}).items():
            if v is None:
                self.ledgers.pop(k, None)
            else:
                self.ledgers[k] = TailState.from_json(v)

    def top(self) -> int | None:
        cyc = self.fold.cycles()
        return cyc[-1] if cyc else None

    def small_data(self, name: str) -> Any:
        return (self.small.get(name) or {}).get("data")


def _dumps(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


# ----------------------------------------------------------------------------
# collector
# ----------------------------------------------------------------------------
def _mtime_ns(p: Path) -> int | None:
    try:
        return p.stat().st_mtime_ns
    except OSError:
        return None


def _read_json(p: Path) -> Any:
    try:
        return read_json(p)
    except (OSError, ValueError):
        return None


class Collector:
    """Incremental reads of every run of one store; thread-safe per run."""

    def __init__(self, store: Store, *, persist: bool = True):
        self.store = store
        self.persist = persist
        self.locks = KeyedLock()
        self._runs: dict[str, RunState] = {}
        self._load_lock = threading.Lock()
        self.bytes_written = 0           # every run, this process (measurements)

    # ---- state ------------------------------------------------------------------
    def _dir(self, run: str) -> Path:
        return self.store.run_derived(run)

    def state(self, run: str) -> RunState:
        """The in-memory state of a run (loaded from the store on first use;
        a missing / old / corrupt state starts over and re-reads the run)."""
        st = self._runs.get(run)
        if st is not None:
            return st
        with self._load_lock:            # one load per run (it may truncate)
            st = self._runs.get(run)
            if st is None:
                st = RunState(run)
                if self.persist:
                    try:
                        st = self._load(run) or st
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        log.info("collector state of %s not reused (%s): re-reading", run, exc)
                        st = RunState(run)
                self._runs[run] = st
            return st

    def _load(self, run: str) -> RunState | None:
        d = self._dir(run)
        head_p, jour_p = d / HEAD_FILE, d / JOURNAL_FILE
        if not head_p.is_file():
            return None
        head = read_json(head_p)
        if head.get("version_state") != STATE_VERSION or head.get("run") != run:
            raise ValueError("collector head version / run changed")
        jb = int(head["journal_bytes"])

        def _read() -> bytes:
            with open(jour_p, "rb") as f:
                return f.read()
        data = with_retry(_read, what=f"read {jour_p}")
        if len(data) < jb:
            raise ValueError(f"{JOURNAL_FILE} is shorter than its head says")
        if len(data) > jb:               # appended, then the process died before the head
            def _cut() -> None:
                with open(jour_p, "r+b") as f:
                    f.truncate(jb)
            with_retry(_cut, what=f"truncate {jour_p}")
        st = RunState(run, version=int(head.get("version", 0)))
        for line in data[:jb].split(b"\n"):
            if line.strip():
                st.apply(json.loads(line))
        st.fold.track()
        st.tail = st.ckpt_tail = TailState.from_json(head.get("tail"))
        st.ckpt_top = st.top()
        st.journal_bytes = jb
        st.compacted_bytes = int(head.get("compacted_bytes", jb))
        st.rewrite = False
        st.replay_from = st.tail.offset
        return st

    # ---- writes -----------------------------------------------------------------
    def _write_head(self, st: RunState) -> None:
        data = _dumps({"version_state": STATE_VERSION, "run": st.run, "version": st.version,
                       "tail": st.ckpt_tail.to_json(), "journal_bytes": st.journal_bytes,
                       "compacted_bytes": st.compacted_bytes})
        atomic_write_bytes(self._dir(st.run) / HEAD_FILE, data)
        self._count(st, len(data))

    def _count(self, st: RunState, n: int) -> None:
        st.bytes_written += n
        self.bytes_written += n

    def _write_full(self, st: RunState) -> None:
        """Replace the journal by one full record (first write, a new log,
        compaction) and write the head. Also a fold checkpoint."""
        ensure_dir(self._dir(st.run))
        data = _dumps(st.full_record())
        atomic_write_bytes(self._dir(st.run) / JOURNAL_FILE, data)
        self._count(st, len(data))
        st.fold.track()                              # everything is in the record
        st.ckpt_tail, st.ckpt_top = st.tail, st.top()
        st.journal_bytes = st.compacted_bytes = len(data)
        st.rewrite = False
        self._write_head(st)

    def _persist(self, st: RunState, cs: ChangeSet, ledgers: dict[str, Any]) -> None:
        """Write what this call changed (see the module docstring)."""
        top = st.top()
        if st.rewrite or cs.reset or \
                st.journal_bytes > COMPACT_FACTOR * st.compacted_bytes + COMPACT_MIN:
            self._write_full(st)
            return
        rec: dict[str, Any] = {"v": STATE_VERSION}
        checkpoint = st.fold.pending() and (
            top != st.ckpt_top or st.tail.offset - st.ckpt_tail.offset >= CKPT_BYTES)
        if checkpoint:
            rec["fold"] = st.fold.delta()
        if cs.ckpts:
            rec["ckpts"] = {str(s): st.ckpts[s] for s in cs.ckpts}
        if ledgers:
            rec["ledgers"] = ledgers
        if len(rec) == 1:
            return                       # events of the open cycle only: replayed on restart
        data = _dumps(rec)
        p = self._dir(st.run) / JOURNAL_FILE

        # only the open is retried: a retried write could append twice
        f = with_retry(lambda: open(p, "ab"), what=f"append {p}")
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        finally:
            f.close()
        self._count(st, len(data))
        st.journal_bytes += len(data)
        if checkpoint:
            st.ckpt_tail, st.ckpt_top = st.tail, top
        self._write_head(st)

    def forget(self, run: str) -> None:
        self._runs.pop(run, None)

    # ---- one run --------------------------------------------------------------
    def collect_run(self, meta: RunMeta | str | os.PathLike, run_id: str | None = None
                    ) -> ChangeSet:
        """Read what changed in one run dir (a RunMeta or a path)."""
        path = Path(meta.path if isinstance(meta, RunMeta) else meta)
        rid = run_id or (meta.run_id if isinstance(meta, RunMeta) else path.name)
        with self.locks.hold(rid):
            st = self.state(rid)
            cs = ChangeSet(rid, st.version)
            self._metrics(path, st, cs)
            if st.replay_from is not None:
                # first call after a restore: the previous process may have
                # bumped the version once per unpersisted call, each of which
                # read at least one byte of what is replayed now
                st.version += max(0, st.tail.offset - (0 if cs.reset else st.replay_from))
                st.replay_from = None
            ledgers = self._ledgers(path, st, cs)
            self._ckpts(path, st, cs)
            self._small(path, st, cs)
            lm = max((m for m in (_mtime_ns(p) for p in _iter_logs(path)) if m is not None),
                     default=-1)
            if lm != st.logs_mtime_ns:
                st.logs_mtime_ns, cs.activity = lm, True
            if cs.changed:
                st.version += 1
                cs.version = st.version
                if self.persist:
                    self._persist(st, cs, ledgers)
            return cs

    def _metrics(self, path: Path, st: RunState, cs: ChangeSet) -> None:
        evs, tail, reset = tail_read(path / "logs" / "metrics.jsonl", st.tail)
        st.tail = tail
        if reset:                    # tail_read already re-read from byte 0
            st.fold = CycleFold().track()
            cs.reset = True
        if evs:
            n0 = len(st.fold.timeline)
            cs.cycles |= st.fold.feed(evs)
            cs.events.extend(st.fold.timeline[n0:])

    def _ledgers(self, path: Path, st: RunState, cs: ChangeSet) -> dict[str, Any]:
        """Tail the mini-eval ledgers; returns {study: tail json | None
        (gone)} of the studies whose rows were handed out / reset (what the
        journal records)."""
        eval_dir = path / "eval"
        try:
            studies = sorted(d.name for d in eval_dir.iterdir()
                             if d.name.startswith("mini_c") and d.is_dir())
        except OSError:
            studies = []
        out: dict[str, Any] = {}
        for study in studies:
            ts = st.ledgers.get(study, TailState())
            rows, new, reset = tail_read(eval_dir / study / "results.jsonl", ts)
            st.ledgers[study] = new
            if reset:
                cs.ledger_reset.add(study)
            if rows:
                cs.ledgers.setdefault(study, []).extend(rows)
            if (reset or rows) and new != ts:
                out[study] = new.to_json()
        for gone in sorted(set(st.ledgers) - set(studies)):
            del st.ledgers[gone]
            cs.ledger_reset.add(gone)
            out[gone] = None
        return out

    def _ckpts(self, path: Path, st: RunState, cs: ChangeSet) -> None:
        arch = path / "archive"
        try:
            dirs = {int(d.name): d for d in arch.iterdir() if d.name.isdigit()}
        except OSError:
            dirs = {}
        for step, d in sorted(dirs.items()):
            cur = st.ckpts.get(step)
            # meta.json is re-read when its mtime changes: a rollback that
            # re-creates a step in place gets its new weights_hash
            mt = _mtime_ns(d / "meta.json")
            if cur is not None and cur.get("present") and cur.get("mtime_ns") == mt:
                continue
            meta = _read_json(d / "meta.json")
            if not isinstance(meta, dict):
                continue                                # still being written
            st.ckpts[step] = {"weights_hash": meta.get("weights_hash"),
                              "cycle": (meta.get("clocks") or {}).get("cycle"),
                              "created": meta.get("created"), "present": True,
                              "mtime_ns": mt}
            cs.ckpts.append(step)
        for step, info in st.ckpts.items():
            if info.get("present") and step not in dirs:
                info["present"] = False
                cs.ckpts.append(step)
        cs.ckpts.sort()

    def _small(self, path: Path, st: RunState, cs: ChangeSet) -> None:
        for name in SMALL_FILES:
            m = _mtime_ns(path / name)
            have = st.small.get(name)
            if m is None:
                if have is not None:
                    del st.small[name]
                    cs.small.append(name)
                continue
            if have is not None and have.get("mtime_ns") == m:
                continue
            st.small[name] = {"mtime_ns": m, "data": _read_json(path / name)}
            cs.small.append(name)


def _iter_logs(path: Path):
    try:
        yield from (p for p in (path / "logs").iterdir() if p.suffix == ".log")
    except OSError:
        return


__all__ = ["Collector", "ChangeSet", "RunState", "TailState", "tail_read", "SMALL_FILES",
           "STATE_VERSION", "HEAD_FILE", "JOURNAL_FILE", "CKPT_BYTES"]

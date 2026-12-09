"""Notes on runs: free-text comments on a run, one of its checkpoints or a
cycle. A record of what was seen; the dashboard monitors and compares runs,
it does not manage them.

  <store>/user/notes.jsonl     one record per line, APPEND-ONLY: a record is
                               never edited or deleted in place

A record: {id, ts, run, text, [step], [cycle], [view_url], [supersedes],
[tombstone]}
  step / cycle  what the note is about (a checkpoint's step, a cycle); none:
                the run as a whole
  view_url      the page's '#...' link when the note was written
  supersedes    the id this record replaces (an edit)
  tombstone     the id this record deletes (with the chain it belongs to)

LATEST WINS: records are grouped into chains by `supersedes`; a chain shows
its newest record; a tombstone naming any member hides the whole chain.
History stays in the file (an edit or delete never loses text).
Torch-free.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from bgrl.core.errors import ConfigError
from bgrl.core.io import append_line, ensure_dir

log = logging.getLogger(__name__)

NOTES_FILE = "notes.jsonl"
MAX_TEXT = 2000
MAX_URL = 2000
_FIELDS = ("run", "text", "step", "cycle", "view_url", "supersedes", "tombstone")

_write_lock = threading.Lock()


def notes_path(store: Any) -> Path:
    return Path(store.user) / NOTES_FILE


def new_id() -> str:
    return secrets.token_hex(6)


def _int_or_none(x: Any, field: str) -> int | None:
    if x is None or x == "":
        return None
    if isinstance(x, bool) or not isinstance(x, (int, str)):
        raise ConfigError(f"note {field} must be an integer", context={"field": field})
    try:
        return int(x)
    except ValueError:
        raise ConfigError(f"note {field} must be an integer", context={"field": field}) from None


def make_record(body: Mapping[str, Any], *, ts: float, runs: Iterable[str],
                existing: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Validate a note from the page (POST /api/notes) and return the record
    to append (fresh id and ts). ConfigError names the bad field. `existing`
    maps id -> record: supersedes / tombstone must name a note of the same run."""
    if not isinstance(body, Mapping):
        raise ConfigError("a note must be a JSON object", context={"field": "body"})
    unknown = sorted(set(body) - set(_FIELDS))
    if unknown:
        raise ConfigError(f"unknown note field {unknown[0]!r}", context={"field": unknown[0]})
    run = body.get("run")
    if not isinstance(run, str) or run not in set(runs):
        raise ConfigError(f"no run {run!r}", context={"field": "run"})
    rec: dict[str, Any] = {"id": new_id(), "ts": float(ts), "run": run}
    for ref in ("supersedes", "tombstone"):
        rid = body.get(ref)
        if rid is None:
            continue
        old = (existing or {}).get(rid) if isinstance(rid, str) else None
        if old is None:
            raise ConfigError(f"{ref}: no note {rid!r}", context={"field": ref})
        if old.get("run") != run:
            raise ConfigError(f"{ref}: note {rid!r} belongs to another run",
                              context={"field": ref})
        rec[ref] = rid
    if "supersedes" in rec and "tombstone" in rec:
        raise ConfigError("a note supersedes or tombstones, not both",
                          context={"field": "tombstone"})
    if "tombstone" in rec:                    # a deletion carries nothing else
        rec["text"] = ""
        return rec
    text = body.get("text", "")
    if not isinstance(text, str) or len(text) > MAX_TEXT:
        raise ConfigError(f"note text must be a string of at most {MAX_TEXT} characters",
                          context={"field": "text"})
    rec["text"] = text.strip()
    if not rec["text"]:
        raise ConfigError("a note needs text", context={"field": "text"})
    for f in ("step", "cycle"):
        v = _int_or_none(body.get(f), f)
        if v is not None:
            rec[f] = v
    url = body.get("view_url")
    if url is not None:
        if not isinstance(url, str) or not url.startswith("#") or len(url) > MAX_URL:
            raise ConfigError("view_url must be a '#...' link of this page",
                              context={"field": "view_url"})
        rec["view_url"] = url
    return rec


# ---- the file ------------------------------------------------------------------------
def read_records(path: str | Path) -> tuple[list[dict[str, Any]], int]:
    """(records in file order, number of unreadable lines skipped)."""
    p = Path(path)
    if not p.is_file():
        return [], 0
    out, bad = [], 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if not isinstance(r, dict) or not isinstance(r.get("id"), str) or \
                    not isinstance(r.get("run"), str):
                bad += 1
                continue
            out.append(r)
    if bad:
        log.warning("%s: %d unreadable line(s) skipped", p, bad)
    return out, bad


def append(path: str | Path, rec: Mapping[str, Any]) -> None:
    """Append one record (core.io.append_line: one write + fsync; a torn
    trailing line is skipped by read_records)."""
    p = Path(path)
    with _write_lock:
        ensure_dir(p.parent)
        append_line(p, json.dumps(dict(rec), sort_keys=True, ensure_ascii=False))


# ---- latest wins ---------------------------------------------------------------------
def live(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The notes to show: per supersede chain its newest record, chains with
    a tombstone dropped; tombstone records themselves never show. Newest
    first. Each shown note carries 'root' (the chain's first id) and
    'versions' (how many records the chain has)."""
    by_id = {r["id"]: r for r in records}

    def root(rid: str) -> str:
        seen = set()
        while rid in by_id and by_id[rid].get("supersedes") in by_id and rid not in seen:
            seen.add(rid)
            rid = by_id[rid]["supersedes"]
        return rid

    dead: set[str] = set()
    chains: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
    for i, r in enumerate(records):
        if r.get("tombstone"):
            dead.add(root(r["tombstone"]))
            continue
        chains.setdefault(root(r["id"]), []).append((i, r))
    out = []
    for rt, rs in chains.items():
        if rt in dead:
            continue
        # newest by ts, file order breaks ties (an edit written in the same second)
        _, newest = max(rs, key=lambda t: (float(t[1].get("ts") or 0.0), t[0]))
        out.append({**newest, "root": rt, "versions": len(rs)})
    out.sort(key=lambda r: -float(r.get("ts") or 0.0))
    return out


class NoteBook:
    """The store's notes, re-read when the file changes (mtime + size); a
    `version` that moves on every change keys the ETags."""

    def __init__(self, store: Any):
        self.path = notes_path(store)
        self._sig: tuple | None = None
        self._records: list[dict[str, Any]] = []
        self._live: list[dict[str, Any]] = []
        self.skipped = 0
        self.version = 0
        self._lock = threading.Lock()

    def _stat(self) -> tuple | None:
        try:
            s = self.path.stat()
        except OSError:
            return None
        return (s.st_mtime_ns, s.st_size)

    def _load(self) -> None:
        sig = self._stat()
        if sig == self._sig:
            return
        self._records, self.skipped = read_records(self.path)
        self._live = live(self._records)
        self._sig = sig
        self.version += 1

    def current_version(self) -> int:
        """The version after re-checking the file (another process may append)."""
        with self._lock:
            self._load()
            return self.version

    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            self._load()
            return self._records

    def live(self) -> list[dict[str, Any]]:
        with self._lock:
            self._load()
            return self._live

    def add(self, body: Mapping[str, Any], *, ts: float, runs: Iterable[str]) -> dict[str, Any]:
        with self._lock:
            self._load()
            rec = make_record(body, ts=ts, runs=runs,
                              existing={r["id"]: r for r in self._records})
            append(self.path, rec)
            self._load()
            return rec


__all__ = ["NOTES_FILE", "NoteBook", "make_record", "read_records", "append", "live",
           "notes_path", "new_id"]

"""User settings (user/dash.json) and the server pid file.

Settings is the ONE writer of dash.json in a server process:
  * `current` is the settings dict readers use. It is never mutated by a
    write: update() builds a new dict and swaps it in (copy-on-write), so a
    reader that holds it, or json-dumps it for an ETag, never sees a half
    applied change.
  * snapshot() is a deep copy (for a reader that wants to keep it).
  * update(fn) holds the lock, re-reads dash.json when its mtime or size
    moved since this process last read or wrote it (a hand edit, or another
    server), applies fn to a copy, writes it atomically and bumps
    `version`. Hand edits made while the server runs are kept.
  * version is monotonic per process (ETags may key on it).
Unreadable or invalid dash.json on a re-read keeps the current settings
(logged); the write still goes through the store's validation.

The server pid file (user/server.pid): a starting server records
{pid, ctime, port, started}. Two servers on one store are allowed; the
dashboard only warns ("settings may be overwritten"): other_server()
names a live server other than this one. Torch-free.
"""

from __future__ import annotations

import copy
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

from bgrl.core.errors import BgrlError
from bgrl.core.io import atomic_write_json, read_json

log = logging.getLogger(__name__)

PID_FILE = "server.pid"
T = TypeVar("T")


def _stamp(p: Path) -> tuple[int, int] | None:
    try:
        st = p.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


class Settings:
    """dash.json behind a lock, with copy-on-write readers (see module doc)."""

    def __init__(self, store: Any):
        self.store = store
        self._lock = threading.RLock()
        self.version = 0
        self._stamp = _stamp(store.settings_path)
        self._data: dict[str, Any] = store.load_settings()

    @property
    def path(self) -> Path:
        return self.store.settings_path

    @property
    def current(self) -> dict[str, Any]:
        """The current settings. Read-only by contract: write with update()."""
        return self._data

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)

    def _reread(self) -> None:
        """Pick up a change made outside this process (lock held)."""
        now = _stamp(self.path)
        if now == self._stamp:
            return
        try:
            self._data = self.store.load_settings()
        except (OSError, BgrlError) as exc:
            log.warning("dash.json changed on disk but cannot be read (%s); keeping the "
                        "settings in memory", exc)
        self._stamp = now

    def update(self, fn: Callable[[dict[str, Any]], T]) -> T:
        """Apply fn to a copy of the latest settings, write it atomically and
        swap it in; returns fn's result. OSError / BgrlError from the write
        propagate (nothing is swapped in)."""
        with self._lock:
            self._reread()
            new = copy.deepcopy(self._data)
            out = fn(new)
            saved = self.store.save_settings(new)
            self._data = saved
            self._stamp = _stamp(self.path)
            self.version += 1
            return out


def update_or_unavailable(app: Any, fn: Callable[[dict[str, Any]], T]) -> T:
    """app.prefs.update(fn) for a user action: a failed write is an HTTP 503
    ('unavailable'), not a crash (the views' actions share this)."""
    from bgrl.play.httpcore import HttpError
    try:
        return app.prefs.update(fn)
    except (OSError, BgrlError) as exc:
        raise HttpError("unavailable", f"could not save dash.json: {exc}", {}) from exc


# ---- server pid file ---------------------------------------------------------------
def pid_path(store: Any) -> Path:
    return Path(store.user) / PID_FILE


def read_pid(store: Any) -> dict[str, Any] | None:
    try:
        d = read_json(pid_path(store))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and isinstance(d.get("pid"), int) else None


def _is_live(rec: dict[str, Any] | None) -> bool:
    from bgrl.dash.fitworker import pid_alive
    return bool(rec) and pid_alive(rec.get("pid"), rec.get("ctime"))


def _same(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    return bool(a) and bool(b) and a.get("pid") == b.get("pid") and a.get("port") == b.get("port")


def claim_pid(store: Any, port: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Record this server in user/server.pid -> (our record, the live
    server that held it before us, or None). The newest server owns the
    file; an older live one is reported, never stopped."""
    from bgrl.dash.fitworker import proc_id
    me = {**proc_id(), "port": int(port), "started": time.time()}
    before = read_pid(store)
    other = before if _is_live(before) and not _same(before, me) else None
    try:
        os.makedirs(store.user, exist_ok=True)
        atomic_write_json(pid_path(store), me)
    except (OSError, BgrlError) as exc:
        log.warning("could not write %s: %s", pid_path(store), exc)
    if other is not None:
        log.warning("another bgrl-dash (pid %s, port %s) uses this store %s: settings may be "
                    "overwritten", other.get("pid"), other.get("port"), store.root)
    return me, other


def other_server(store: Any, me: dict[str, Any] | None,
                 seen: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """A live bgrl-dash other than `me` on this store: the one that owned
    server.pid when we started (`seen`), or one that claimed it since."""
    cur = read_pid(store)
    if cur is not None and not _same(cur, me) and _is_live(cur):
        return cur
    if seen is not None and _is_live(seen):
        return seen
    return None


def release_pid(store: Any, me: dict[str, Any] | None) -> None:
    """Remove server.pid on a clean exit -- only when it is still ours."""
    if me is None:
        return
    if _same(read_pid(store), me):
        try:
            pid_path(store).unlink()
        except OSError:
            pass


def banner_text(other: dict[str, Any] | None) -> str:
    if not other:
        return ""
    return (f"another bgrl-dash (port {other.get('port')}) uses this store: settings may be "
            "overwritten")


__all__ = ["Settings", "update_or_unavailable", "PID_FILE", "pid_path", "read_pid", "claim_pid", "other_server",
           "release_pid", "banner_text"]

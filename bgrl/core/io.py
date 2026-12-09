"""Atomic, retrying file IO.

The runs folder may lie in a synced folder (OneDrive, Dropbox) or be scanned
by a virus checker, and such a program can briefly lock any file. Every
framework write therefore goes through
atomic_open: write a unique tmp file, then os.replace it onto the target,
retrying on Windows sharing violations. Readers never see a partial file,
and tmp files a crash leaves behind are ignored (list_complete) and swept
(sweep_tmp). Never assume a just-deleted file is gone.
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

import numpy as np

from bgrl.core.errors import InfraError

T = TypeVar("T")
log = logging.getLogger(__name__)

RETRY_WINERRORS = frozenset({5, 32, 33})   # access denied, sharing, lock
retry_count = 0                             # read by metrics
_jitter = np.random.default_rng()           # backoff jitter only


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, PermissionError):
        return True
    return isinstance(exc, OSError) and getattr(exc, "winerror", None) in RETRY_WINERRORS


def with_retry(fn: Callable[[], T], *, retries: int = 20, base: float = 0.05,
               cap: float = 2.0, what: str = "") -> T:
    """Call fn(); on a retryable OSError back off exponentially (with
    jitter) and try again, up to `retries` retries. Exhaustion raises
    InfraError with context {'what', 'attempts'}."""
    global retry_count
    attempt = 0
    while True:
        try:
            return fn()
        except OSError as exc:
            if not _retryable(exc):
                raise
            if attempt >= retries:
                raise InfraError(f"IO failed after {attempt + 1} attempts: {exc}",
                                 context={"what": what, "attempts": attempt + 1}) from exc
            delay = min(cap, base * 2 ** attempt) * (0.5 + _jitter.random())
            attempt += 1
            retry_count += 1
            log.debug("retry %d for %s after %r (sleep %.3fs)", attempt, what, exc, delay)
            time.sleep(delay)


@contextmanager
def atomic_open(path: str | os.PathLike, mode: str = "wb") -> Iterator[Any]:
    """Yield a file object on '<path>.<pid>.<token>.tmp'. A clean exit
    flushes, fsyncs and replaces the target; an exception removes the tmp
    file and re-raises, leaving any previous target untouched."""
    if not any(c in mode for c in "wx"):
        raise ValueError(f"atomic_open needs a write mode, got {mode!r}")
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")
    f = with_retry(lambda: open(tmp, mode), what=f"open {tmp}")
    try:
        yield f
        f.flush()
        os.fsync(f.fileno())
        f.close()
        with_retry(lambda: os.replace(tmp, path), what=f"replace {path}")
    except BaseException:
        f.close()
        try:
            os.remove(tmp)
        except OSError:
            pass                            # swept later by sweep_tmp
        raise


def atomic_write_bytes(path: str | os.PathLike, data: bytes) -> None:
    with atomic_open(path, "wb") as f:
        f.write(data)


def atomic_write_text(path: str | os.PathLike, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | os.PathLike, obj: Any, *, indent: int | None = 1) -> None:
    text = json.dumps(obj, indent=indent, sort_keys=True, allow_nan=False)
    atomic_write_text(path, text + "\n")


def append_line(path: str | os.PathLike, line: str, *, fsync: bool = True) -> None:
    """Append one text line (newline added) with a SINGLE write + flush (+
    fsync), so a crash leaves at most one torn trailing line, which readers
    of append-only JSONL files skip. Only the open is retried: re-running a
    write that may have landed could duplicate the line. If the file ends
    in a torn line (no trailing newline), a newline is written first so the
    new line is never glued onto it."""
    if "\n" in line:
        raise ValueError("append_line takes one line without newlines")
    data = (line + "\n").encode("utf-8")
    f = with_retry(lambda: open(path, "ab+"), what=f"append {path}")
    try:
        if f.seek(0, os.SEEK_END) > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                data = b"\n" + data
        f.write(data)
        f.flush()
        if fsync:
            os.fsync(f.fileno())
    finally:
        f.close()


def read_bytes(path: str | os.PathLike) -> bytes:
    def _read() -> bytes:
        with open(path, "rb") as f:
            return f.read()
    return with_retry(_read, what=f"read {path}")


def read_json(path: str | os.PathLike) -> Any:
    return json.loads(read_bytes(path).decode("utf-8"))


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    with_retry(lambda: p.mkdir(parents=True, exist_ok=True), what=f"mkdir {p}")
    return p


def _is_incomplete(name: str) -> bool:
    return name.endswith(".partial") or name.endswith(".tmp")


def list_complete(directory: str | os.PathLike, pattern: str = "*") -> list[Path]:
    """Sorted files matching `pattern`, skipping *.partial and *.tmp.
    A missing directory yields []; files vanishing mid-listing are fine."""
    d = Path(directory)
    try:
        names = [p for p in d.glob(pattern) if not _is_incomplete(p.name)]
    except OSError:
        return []
    return sorted(names)


def sweep_tmp(directory: str | os.PathLike, older_than_s: float = 3600.0) -> int:
    """Remove *.tmp files older than `older_than_s`; returns how many."""
    now = time.time()
    removed = 0
    for p in Path(directory).glob("*.tmp"):
        try:
            if now - p.stat().st_mtime > older_than_s:
                p.unlink()
                removed += 1
        except OSError:
            continue
    return removed


__all__ = ["RETRY_WINERRORS", "with_retry", "atomic_open", "atomic_write_bytes",
           "atomic_write_text", "atomic_write_json", "append_line", "read_bytes", "read_json",
           "ensure_dir", "list_complete", "sweep_tmp"]

import os
import time

import pytest

from bgrl.core import io as bio
from bgrl.core.errors import InfraError


def test_io_atomic_write_and_read(tmp_path):
    p = tmp_path / "a.json"
    bio.atomic_write_json(p, {"b": 1, "a": [1, 2]})
    assert bio.read_json(p) == {"a": [1, 2], "b": 1}
    assert [x.name for x in tmp_path.iterdir()] == ["a.json"]   # no tmp left


def test_io_atomic_failed_write_leaves_no_file(tmp_path):
    p = tmp_path / "shard.bin"
    with pytest.raises(RuntimeError):
        with bio.atomic_open(p) as f:
            f.write(b"half")
            raise RuntimeError("writer died")
    assert list(tmp_path.iterdir()) == []


def test_io_atomic_failed_rewrite_keeps_previous(tmp_path):
    p = tmp_path / "x.txt"
    bio.atomic_write_text(p, "v1")
    with pytest.raises(RuntimeError):
        with bio.atomic_open(p) as f:
            f.write(b"v2-partial")
            raise RuntimeError
    assert p.read_text() == "v1"


def test_list_complete_skips_partial_and_tmp(tmp_path):
    for name in ["shard_000002.gz", "shard_000001.gz", "shard_000003.gz.partial",
                 "shard_000004.gz.123.ab.tmp"]:
        (tmp_path / name).write_bytes(b"")
    got = [p.name for p in bio.list_complete(tmp_path, "shard_*")]
    assert got == ["shard_000001.gz", "shard_000002.gz"]
    assert bio.list_complete(tmp_path / "missing") == []


def test_io_retry_then_success(tmp_path, monkeypatch):
    real_replace = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 3:
            raise PermissionError(13, "sharing violation")
        return real_replace(src, dst)

    monkeypatch.setattr(bio.os, "replace", flaky)
    monkeypatch.setattr(bio.time, "sleep", lambda s: None)
    before = bio.retry_count
    bio.atomic_write_text(tmp_path / "f.txt", "ok")
    assert (tmp_path / "f.txt").read_text() == "ok"
    assert bio.retry_count - before == 3


def test_io_retry_exhausted_raises_infra(monkeypatch):
    monkeypatch.setattr(bio.time, "sleep", lambda s: None)

    def always():
        raise PermissionError(13, "locked")

    with pytest.raises(InfraError) as ei:
        bio.with_retry(always, retries=3, what="test")
    assert ei.value.context == {"what": "test", "attempts": 4}


def test_non_retryable_error_propagates():
    def missing():
        raise FileNotFoundError("nope")
    with pytest.raises(FileNotFoundError):
        bio.with_retry(missing)


def test_sweep_tmp(tmp_path):
    old = tmp_path / "x.1.aa.tmp"
    new = tmp_path / "y.1.bb.tmp"
    old.write_bytes(b"")
    new.write_bytes(b"")
    past = time.time() - 7200
    os.utime(old, (past, past))
    assert bio.sweep_tmp(tmp_path) == 1
    assert not old.exists() and new.exists()

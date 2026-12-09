"""Run directory paths, state files, atomic writes, prune."""

import json
import os
import threading

import pytest

import bgrl.core.io as cio
from bgrl.core.errors import ConfigError
from bgrl.core.records import ShardWriter, make_header
from bgrl.runtime.rundir import RunDir, RunState, shard_round


def finish_shard(rd: RunDir, round_: int, segment: int = 0) -> None:
    h = make_header(game="g:G", encoder_version="1", schema_hash="s", data_hash="d",
                    full_hash="f", config_segment=segment, generator="r1/0", run_id="r1",
                    round=round_, streams=["win"], phases=["main"])
    ShardWriter(rd.shard_path(round_), h).close()


def test_rundir_roundtrip(tmp_path):
    rd = RunDir("r1", tmp_path).create()
    assert rd.path == tmp_path / "r1" and rd.experience_dir.is_dir()
    assert rd.read_state() is None and rd.read_segments() == []

    st = RunState(run_id="r1", game="bgrl.games.goofspiel:GAME", schema_hash="s" * 64,
                  cycle=2, round=7, config_segment=1,
                  parent={"ckpt_id": "r0/4", "weights_hash": "w"})
    written = rd.write_state(st)
    assert rd.read_state() == written
    assert written.round == 7 and written.parent["ckpt_id"] == "r0/4"
    assert set(json.loads(rd.state_json.read_text())) >= {
        "run_id", "framework_version", "game", "schema_hash", "cycle", "round",
        "config_segment", "parent", "created", "updated"}

    assert rd.append_segment("d0", 0, "initial") == 0
    assert rd.append_segment("d1", 7, "config_change") == 1
    assert rd.read_segments() == [
        {"config_segment": 0, "data_hash": "d0", "started_round": 0, "reason": "initial"},
        {"config_segment": 1, "data_hash": "d1", "started_round": 7, "reason": "config_change"}]

    cfg = {"learner": {"alpha": 0.1}}
    rd.write_config(cfg)
    assert rd.read_config() == cfg
    diff = [{"path": "learner.alpha", "old": 0.1, "new": 0.2, "class": "FREE"}]
    p1 = rd.append_config_history(cfg, diff, {"cycle": 2, "step": 40})
    p2 = rd.append_config_history({"learner": {"alpha": 0.2}}, [], {"cycle": 3, "step": 60})
    assert (p1.name, p2.name) == ("0001.json", "0002.json")
    hist = rd.read_config_history()
    assert hist[0] == {"n": 1, "replaced_at": {"cycle": 2, "step": 40}, "config": cfg,
                       "diff": diff}
    assert hist[1]["n"] == 2

    assert rd.crash_path(3, 17, "engine").name == "000003_00000017_engine.json"
    assert rd.ledger_path("mini") == rd.path / "eval" / "mini" / "results.jsonl"
    assert rd.stage_log("selfplay", 3).name == "selfplay_0003.log"
    assert rd.checkpoint_dir(12).name == "00000012"


def test_bad_run_id(tmp_path):
    for bad in ("", "a/b", "a:b", ".hidden"):
        with pytest.raises(ConfigError):
            RunDir(bad, tmp_path)


def test_atomic_retry(tmp_path, monkeypatch):
    rd = RunDir("r1", tmp_path).create()
    real_replace = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(32, "sharing violation")
        return real_replace(src, dst)

    monkeypatch.setattr(cio.os, "replace", flaky)
    monkeypatch.setattr(cio.time, "sleep", lambda s: None)
    rd.write_segments([{"config_segment": 0}])
    assert calls["n"] == 3
    assert rd.read_segments() == [{"config_segment": 0}]
    monkeypatch.undo()
    assert not list(rd.path.glob("*.tmp"))

    # a reader racing a writer never sees partial JSON
    big = {"x": list(range(20000))}
    stop = threading.Event()
    errors = []

    def writer():
        i = 0
        while not stop.is_set():
            rd.write_config({**big, "i": i})
            i += 1

    t = threading.Thread(target=writer)
    rd.write_config({**big, "i": -1})
    t.start()
    try:
        for _ in range(60):
            try:
                d = rd.read_config()
                assert d["x"][-1] == 19999
            except json.JSONDecodeError as exc:       # pragma: no cover - the failure mode
                errors.append(exc)
    finally:
        stop.set()
        t.join()
    assert not errors


def test_next_round_and_segments(tmp_path):
    rd = RunDir("r1", tmp_path).create()
    assert rd.next_round() == 0
    finish_shard(rd, 0, 0)
    finish_shard(rd, 1, 1)
    rd.partial_path(2).write_bytes(b"junk")
    assert [shard_round(p) for p in rd.finished_shards()] == [0, 1]
    assert [shard_round(p) for p in rd.finished_shards(segment=1)] == [1]
    assert rd.next_round() == 2                   # no state.json yet: from shards
    rd.write_state(RunState(run_id="r1", game="g:G", schema_hash="s", round=5))
    assert rd.next_round() == 5
    assert shard_round(rd.partial_path(2)) == 2


def test_prune_keeps_summaries(tmp_path):
    rd = RunDir("r1", tmp_path).create()
    for r in range(5):
        finish_shard(rd, r)
        rd.summary_path(r).write_text("{}")
    rd.partial_path(5).write_bytes(b"in progress")
    removed = rd.prune(keep_shards=2)
    assert [shard_round(p) for p in removed] == [0, 1, 2]
    assert [shard_round(p) for p in rd.finished_shards()] == [3, 4]
    assert all(rd.summary_path(r).exists() for r in range(5))
    assert rd.partial_path(5).exists()
    with pytest.raises(ConfigError):
        rd.prune(0)

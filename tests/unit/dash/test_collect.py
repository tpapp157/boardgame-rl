"""The incremental collector (tails, fold persistence, ledger tails,
checkpoint index, small files, versions), on copies of the fixture runs
(tests/fixtures/dash/runs) so appends and prunes never touch the fixtures."""

import json
import os
import shutil
import stat
import time
from pathlib import Path

import pytest

from bgrl.dash.collect import Collector, TailState, tail_read
from bgrl.dash.store import Store
from bgrl.runtime import report
from support.fixture_copy import copy_fixture

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"


def _copy(tmp_path, run="hx_v1_3p"):
    """A writable copy (OneDrive marks fixture dirs read-only; copytree keeps
    the attribute, and Windows then refuses rmdir)."""
    dst = tmp_path / "runs" / run
    copy_fixture(RUNS / run, dst)
    for p in [dst, *dst.rglob("*")]:
        os.chmod(p, stat.S_IWRITE | stat.S_IREAD | (stat.S_IEXEC if p.is_dir() else 0))
    return dst


def _store(tmp_path):
    return Store(tmp_path / "runs", "hexrailway", override=tmp_path / "store").ensure()


def _lines(path):
    return path.read_bytes().split(b"\n")[:-1]


def test_incremental_append(tmp_path):
    run = _copy(tmp_path)
    log = run / "logs" / "metrics.jsonl"
    lines = _lines(log)
    half = len(lines) // 2
    log.write_bytes(b"\n".join(lines[:half]) + b"\n")
    col = Collector(_store(tmp_path))
    cs1 = col.collect_run(run)
    assert cs1.changed and cs1.version == 1 and cs1.cycles
    with open(log, "ab") as f:
        f.write(b"\n".join(lines[half:]) + b"\n")
    cs2 = col.collect_run(run)
    assert cs2.version == 2 and not cs2.reset
    one = Collector(Store(tmp_path, "hexrailway", override=tmp_path / "s2"))
    one.collect_run(RUNS / "hx_v1_3p")
    assert col.state("hx_v1_3p").fold.snapshot() == one.state("hx_v1_3p").fold.snapshot()
    # no change -> same version, nothing reported
    cs3 = col.collect_run(run)
    assert not cs3.changed and cs3.version == 2
    # a new process resumes from the persisted state without re-reading the
    # log (only the small files are re-read; nothing is written)
    col2 = Collector(col.store)
    st = col2.state("hx_v1_3p")
    assert st.version == 2 and st.tail.offset == log.stat().st_size
    cs4 = col2.collect_run(run)
    assert not (cs4.cycles or cs4.events or cs4.reset or cs4.ledgers or cs4.ckpts)
    assert col2.bytes_written == 0


def test_partial_line_not_consumed(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_bytes(b'{"kind": "event", "name": "a"}\n{"kind": "ev')
    evs, st, reset = tail_read(p, TailState())
    assert [e["name"] for e in evs] == ["a"] and not reset
    assert st.offset == len(b'{"kind": "event", "name": "a"}\n')
    with open(p, "ab") as f:
        f.write(b'ent", "name": "b"}\n')
    evs, st, _ = tail_read(p, st)
    assert [e["name"] for e in evs] == ["b"] and st.offset == p.stat().st_size
    # a first line still being written: nothing consumed, retried on change
    q = tmp_path / "q.jsonl"
    q.write_bytes(b'{"kind"')
    evs, st, _ = tail_read(q, TailState())
    assert evs == [] and st.offset == 0 and st.size == -1
    # a missing file is no events, no reset
    assert tail_read(tmp_path / "none.jsonl", TailState()) == ([], TailState(), False)


def test_fresh_start_detected(tmp_path):
    run = _copy(tmp_path)
    col = Collector(_store(tmp_path))
    col.collect_run(run)
    assert col.state("hx_v1_3p").fold.cycles()
    # --fresh: the run dir was moved away and a new log begins (a different
    # first line), even when the new file is LONGER than the old offset
    log = run / "logs" / "metrics.jsonl"
    old = _lines(log)
    new_first = json.dumps({"kind": "event", "name": "fresh", "ts": 1.0, "run": "x"}).encode()
    log.write_bytes(b"\n".join([new_first] + old[1:] + old[1:3]) + b"\n")
    cs = col.collect_run(run)
    assert cs.reset
    assert col.state("hx_v1_3p").fold.events == len(old) - 1 + 1    # dupes dropped
    # truncation also resets; a vanished log resets to an empty fold
    log.write_bytes(new_first + b"\n")
    assert col.collect_run(run).reset
    log.unlink()
    cs = col.collect_run(run)
    assert cs.reset and col.state("hx_v1_3p").fold.cycles() == []


def test_rollback_fixture_tables(tmp_path):
    col = Collector(_store(tmp_path), persist=False)
    col.collect_run(RUNS / "hx_v1_3p")
    fold = col.state("hx_v1_3p").fold
    want = report.collect(report.read_events(RUNS / "hx_v1_3p" / "logs" / "metrics.jsonl"))
    assert fold.collect_view() == want
    assert want[1]["round"] is None and want[1]["epochs"]       # rolled back cycle 1
    assert "rollback" in [e["name"] for e in fold.timeline]


def test_ledgers_tailed(tmp_path):
    run = _copy(tmp_path, "hx_ts_mixaug")
    col = Collector(_store(tmp_path))
    cs = col.collect_run(run)
    studies = sorted(d.name for d in (run / "eval").iterdir())
    assert sorted(cs.ledgers) == studies and all(len(r) == 24 for r in cs.ledgers.values())
    # appended rows arrive once; a new study is picked up by listing
    led = run / "eval" / studies[0] / "results.jsonl"
    row = _lines(led)[0]
    with open(led, "ab") as f:
        f.write(row + b"\n")
    new = run / "eval" / "mini_c0999"
    new.mkdir()
    (new / "results.jsonl").write_bytes(row + b"\n")
    cs = col.collect_run(run)
    assert {k: len(v) for k, v in cs.ledgers.items()} == {studies[0]: 1, "mini_c0999": 1}
    shutil.rmtree(new)
    cs = col.collect_run(run)
    assert cs.ledger_reset == {"mini_c0999"} and cs.changed


def test_ckpt_index_pruned_steps(tmp_path):
    run = _copy(tmp_path, "hx_ts_mixaug")
    col = Collector(_store(tmp_path))
    cs = col.collect_run(run)
    steps = sorted(int(d.name) for d in (run / "archive").iterdir())
    assert cs.ckpts == steps
    idx = col.state("hx_ts_mixaug").ckpts
    assert idx[130000]["cycle"] == 64 and len(idx[130000]["weights_hash"]) == 64
    shutil.rmtree(run / "archive" / f"{steps[1]:08d}")           # retention prunes one
    cs = col.collect_run(run)
    assert cs.ckpts == [steps[1]] and idx[steps[1]]["present"] is False
    assert idx[steps[1]]["weights_hash"]                          # identity kept
    # a step dir without meta.json yet (being written) is not indexed
    (run / "archive" / "00999000").mkdir()
    assert not col.collect_run(run).ckpts


def test_small_files_on_mtime(tmp_path):
    run = _copy(tmp_path)
    col = Collector(_store(tmp_path))
    cs = col.collect_run(run)
    assert {"state.json", "config.json", "run_file.json"} <= set(cs.small)
    st = col.state("hx_v1_3p")
    assert st.small_data("state.json")["run_id"] == "hx_v1_3p"
    assert not col.collect_run(run).small
    # stage-log activity
    (run / "logs" / "train_0011.log").write_text("x")
    assert col.collect_run(run).activity


def test_collect_never_writes_run_dir(tmp_path):
    run = _copy(tmp_path, "lt_v4")
    before = {p: p.stat().st_mtime_ns for p in run.rglob("*")}
    col = Collector(_store(tmp_path))
    col.collect_run(run)
    after = {p: p.stat().st_mtime_ns for p in run.rglob("*")}
    assert before == after
    assert (col.store.derived / "runs" / "lt_v4" / "head.json").is_file()


@pytest.mark.slow
def test_timing_cold_and_warm(tmp_path):
    """A ~2 MB log: cold < 3 s, warm no-change < 50 ms, one new cycle
    < 200 ms."""
    run = _copy(tmp_path, "hx_ts_mixaug")
    log = run / "logs" / "metrics.jsonl"
    lines = _lines(log)
    body = [ln for ln in lines]
    # repeat the cycle events with shifted cycles until ~2 MB
    evs = [json.loads(x) for x in lines]
    out, k = [], 0
    while sum(len(x) for x in out) < 2_000_000:
        for e in evs:
            e2 = dict(e)
            if "cycle" in e2 and isinstance(e2["cycle"], int):
                e2["cycle"] += 100 * k
            if isinstance(e2.get("clocks"), dict):
                e2["clocks"] = {**e2["clocks"], "cycle": e2["clocks"].get("cycle", 0) + 100 * k}
            if "ts" in e2 and isinstance(e2["ts"], float):
                e2["ts"] += k
            out.append(json.dumps(e2).encode())
        k += 1
    log.write_bytes(b"\n".join(out) + b"\n")
    del body
    col = Collector(_store(tmp_path))
    t0 = time.perf_counter()
    col.collect_run(run)
    cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    col.collect_run(run)
    warm = time.perf_counter() - t0
    with open(log, "ab") as f:
        f.write(b"\n".join(out[:30]).replace(b'"ts": ', b'"ts": 9') + b"\n")
    t0 = time.perf_counter()
    col.collect_run(run)
    one = time.perf_counter() - t0
    print(f"cold {cold:.3f}s warm {warm * 1000:.1f}ms one-cycle {one * 1000:.1f}ms")
    assert cold < 3.0 and warm < 0.05 and one < 0.2 + 0.0 * os.cpu_count()

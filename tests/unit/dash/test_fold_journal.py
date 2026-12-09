"""Incremental fold persistence -- an append-only journal + a small head; a
poll that adds nothing writes nothing, one new cycle writes O(cycle); a restart (load + replay of the tail) equals a cold
collect. On copies of the fixture runs (tests/fixtures/dash/runs)."""

import json
import os
import shutil
import stat
from pathlib import Path

from bgrl.dash import collect as C
from bgrl.dash.collect import Collector
from bgrl.dash.store import Store
from bgrl.runtime import report
from bgrl.runtime.report import CycleFold
from support.fixture_copy import copy_fixture

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"


def _copy(tmp_path, run="hx_v1_3p"):
    dst = tmp_path / "runs" / run
    copy_fixture(RUNS / run, dst)
    for p in [dst, *dst.rglob("*")]:
        os.chmod(p, stat.S_IWRITE | stat.S_IREAD | (stat.S_IEXEC if p.is_dir() else 0))
    return dst


def _store(tmp_path, name="store"):
    return Store(tmp_path / "runs", "hexrailway", override=tmp_path / name).ensure()


def _split_last_cycle(log):
    """(lines before the last cycle, the last cycle's lines)."""
    lines = log.read_bytes().split(b"\n")[:-1]
    evs = [json.loads(x) for x in lines]
    cyc = [report._round_cycle(e) if e.get("kind") == "round" else e.get("cycle") for e in evs]
    last = max(c for c in cyc if isinstance(c, int))
    first = next(i for i, c in enumerate(cyc) if c == last)
    return lines[:first], lines[first:], last


def _state_files(store, run):
    d = store.run_derived(run)
    return {p.name: p.read_bytes() for p in d.iterdir() if p.is_file()}


def _whole(st):
    return (st.fold.snapshot(), st.ckpts,
            {k: v.to_json() for k, v in st.ledgers.items()}, st.tail.to_json())


def test_fold_incremental_bytes(tmp_path):
    run = _copy(tmp_path, "hx_ts_mixaug")
    log = run / "logs" / "metrics.jsonl"
    before, last_lines, last = _split_last_cycle(log)
    log.write_bytes(b"\n".join(before) + b"\n")
    col = Collector(_store(tmp_path))
    col.collect_run(run)
    files0 = _state_files(col.store, run.name)
    assert set(files0) == {C.HEAD_FILE, C.JOURNAL_FILE}
    # no new data -> 0 bytes, files untouched
    w0 = col.bytes_written
    assert not col.collect_run(run).changed
    assert col.bytes_written == w0 and _state_files(col.store, run.name) == files0
    # one new cycle -> O(cycle): <= 2 x that cycle's snapshot
    with open(log, "ab") as f:
        f.write(b"\n".join(last_lines) + b"\n")
    cs = col.collect_run(run)
    assert last in cs.cycles
    slot = col.state(run.name).fold.state()[last]
    one = len(json.dumps([last, slot], sort_keys=True, separators=(",", ":")))
    wrote = col.bytes_written - w0
    assert 0 < wrote <= 2 * one, (wrote, one)
    # an event added to the open cycle only: nothing written (replayed on restart)
    ev = json.loads(last_lines[-1])
    ev["ts"] = (ev.get("ts") or 0) + 1.5
    ev["_probe"] = 1
    with open(log, "ab") as f:
        f.write(json.dumps(ev).encode() + b"\n")
    w1 = col.bytes_written
    assert col.collect_run(run).changed
    assert col.bytes_written == w1
    # the journal grew by records, it was never rewritten
    j = (col.store.run_derived(run.name) / C.JOURNAL_FILE).read_bytes()
    assert j.startswith(files0[C.JOURNAL_FILE]) and len(j) > len(files0[C.JOURNAL_FILE])


def test_fold_restart_equivalent(tmp_path):
    """load + tail == cold collect (the cold collect is the golden), through
    partial collects, an open-cycle-only append, a restart, a ledger append,
    a pruned checkpoint and a torn journal tail."""
    run = _copy(tmp_path, "hx_ts_mixaug")
    log = run / "logs" / "metrics.jsonl"
    lines = log.read_bytes().split(b"\n")[:-1]
    third = len(lines) // 3
    log.write_bytes(b"\n".join(lines[:third]) + b"\n")
    col = Collector(_store(tmp_path))
    col.collect_run(run)
    with open(log, "ab") as f:                     # mid-cycle: nothing persisted
        f.write(b"\n".join(lines[third:third + 5]) + b"\n")
    v_seen = col.collect_run(run).version
    # restart: journal + replay from the checkpoint offset
    col2 = Collector(col.store)
    with open(log, "ab") as f:
        f.write(b"\n".join(lines[third + 5:]) + b"\n")
    cs = col2.collect_run(run)
    assert cs.version > v_seen                     # an ETag is never reused
    cold = Collector(_store(tmp_path, "cold"), persist=False)
    cold.collect_run(run)
    assert _whole(col2.state(run.name)) == _whole(cold.state(run.name))
    want = report.collect(report.read_events(log))
    assert col2.state(run.name).fold.collect_view() == want

    # a ledger row, a pruned checkpoint: journalled, restored
    studies = sorted(d.name for d in (run / "eval").iterdir())
    led = run / "eval" / studies[0] / "results.jsonl"
    with open(led, "ab") as f:
        f.write(led.read_bytes().split(b"\n")[0] + b"\n")
    steps = sorted(int(d.name) for d in (run / "archive").iterdir())
    shutil.rmtree(run / "archive" / f"{steps[1]:08d}")
    col2.collect_run(run)
    cold.collect_run(run)
    # a crash after an append but before the head: the torn tail is cut off
    jp = col.store.run_derived(run.name) / C.JOURNAL_FILE
    with open(jp, "ab") as f:
        f.write(b'{"v": 2, "fold": {"tor')
    col3 = Collector(col.store)
    st3 = col3.state(run.name)
    assert jp.stat().st_size == st3.journal_bytes
    col3.collect_run(run)
    assert _whole(st3) == _whole(cold.state(run.name))
    assert st3.ckpts[steps[1]]["present"] is False


def test_fold_rollback_and_new_log(tmp_path):
    """The rollback fixture (cycle 1 re-run) through the journal, and a
    --fresh log (reset) rewrites the journal from one full record."""
    run = _copy(tmp_path)                           # hx_v1_3p holds a rollback
    log = run / "logs" / "metrics.jsonl"
    lines = log.read_bytes().split(b"\n")[:-1]
    col = Collector(_store(tmp_path))
    for k in range(1, len(lines) + 1, 7):          # many small polls
        log.write_bytes(b"\n".join(lines[:k]) + b"\n")
        col.collect_run(run)
    log.write_bytes(b"\n".join(lines) + b"\n")
    col.collect_run(run)
    again = Collector(col.store)
    again.collect_run(run)
    assert again.state(run.name).fold.collect_view() == \
        report.collect(report.read_events(log))
    new_first = json.dumps({"kind": "event", "name": "fresh", "ts": 1.0, "run": "x"}).encode()
    log.write_bytes(new_first + b"\n")
    assert again.collect_run(run).reset
    j = (again.store.run_derived(run.name) / C.JOURNAL_FILE).read_bytes()
    assert j.count(b"\n") == 1 and json.loads(j)["full"] is True
    assert Collector(again.store).state(run.name).fold.events == 1


def test_cyclefold_delta_roundtrip():
    """Deltas applied in order == the fold; a snapshot restores it too."""
    log = RUNS / "hx_v1_3p" / "logs" / "metrics.jsonl"
    evs = report.read_events(log)
    f = CycleFold().track()
    g = CycleFold()
    for i in range(0, len(evs), 9):
        f.feed(evs[i:i + 9])
        g.apply_delta(json.loads(json.dumps(f.delta())))
        assert not f.pending()
    assert g.snapshot() == f.snapshot()
    h = CycleFold()
    h.apply_delta(f.snapshot())                    # a snapshot is a delta from empty
    assert h.snapshot() == f.snapshot() == CycleFold.restore(f.snapshot()).snapshot()
    assert not CycleFold().tracking

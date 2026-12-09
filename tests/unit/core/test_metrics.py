import json

import numpy as np
import pytest

from bgrl.core import metrics as M


@pytest.fixture(autouse=True)
def _reset():
    M.drain()
    yield
    M.configure(None)
    M.drain()


def _lines(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]


def test_metrics_lines(tmp_path):
    p = tmp_path / "logs" / "metrics.jsonl"
    M.configure(p, stage="selfplay")
    for i in range(1000):
        M.log("step", i, loss=np.float32(0.5), arr=np.arange(3), bad=float("nan"))
    rows = _lines(p)
    assert len(rows) == 1000
    r = rows[7]
    assert r["kind"] == "step" and r["step"] == 7 and r["stage"] == "selfplay"
    assert r["loss"] == 0.5 and r["arr"] == [0, 1, 2] and r["bad"] is None
    assert {"ts", "pid"} <= set(r)
    with pytest.raises(ValueError):
        M.log("nonsense", 0)


def test_metrics_buffer_drain_ingest(tmp_path):
    M.configure(None, stage="actor", worker=3)
    M.log("event", None, what="hello")
    M.log("round", 2, games=10)
    events = M.drain()
    assert len(events) == 2 and events[0]["worker"] == "3"
    assert M.drain() == []
    p = tmp_path / "m.jsonl"
    M.configure(p, stage="parent")
    M.ingest(events)
    rows = _lines(p)
    assert [r["kind"] for r in rows] == ["event", "round"]
    assert rows[0]["stage"] == "actor" and rows[1]["games"] == 10


def test_perf_timer_merge_percentile():
    a, b = M.PerfCounters(), M.PerfCounters()
    with a.timer("fwd"):
        sum(range(1000))
    a.add("x", 100)
    b.add("x", 5000)
    b.count("x", 0)
    a.merge(b.snapshot())
    s = a.snapshot()["x"]
    assert s["calls"] == 2 and s["total_ns"] == 5100 and s["max_ns"] == 5000
    assert a.snapshot()["fwd"]["calls"] == 1

    rng = np.random.default_rng(0)
    c = M.PerfCounters()
    vals = rng.lognormal(10, 1, size=5000).astype(int)
    for v in vals:
        c.add("t", int(v))
    for q in (50, 90, 99):
        true = np.percentile(vals, q)
        got = c.percentile("t", q)
        assert true / 2 <= got <= true * 2       # within one log2 bin
    assert c.percentile("missing", 50) == 0

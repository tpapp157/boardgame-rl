"""CycleFold (the incremental metrics fold shared by the cycle report
and the dashboard) on trimmed real logs (tests/fixtures/dash/metrics/,
recorded fixture)."""

import json
import random
from pathlib import Path
from typing import Mapping, Sequence

import pytest

from bgrl.runtime import report
from bgrl.runtime.report import CycleFold

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "metrics"
NAMES = ["hx_v1_3p", "hx_ts_mixaug", "lt_v4"]


def _events(name: str) -> list[dict]:
    return report.read_events(FIX / f"{name}_trim.jsonl")


def _old_collect(events: Sequence[Mapping], since_cycle: int = 0) -> dict[int, dict]:
    """report.collect as it was before CycleFold (frozen oracle)."""
    cyc: dict[int, dict] = {}

    def slot(c: int) -> dict:
        return cyc.setdefault(c, {"round": None, "epochs": [], "gpu": [], "eval": None})
    for ev in events:
        kind = ev.get("kind")
        if kind == "event" and ev.get("name") == "rollback":
            to = ev.get("to_cycle")
            if isinstance(to, int):
                for c in [c for c in cyc if c >= to]:
                    del cyc[c]
            continue
        if kind == "round":
            c = report._round_cycle(ev)
            if c is not None and c >= since_cycle:
                slot(c)["round"] = ev
        elif kind == "epoch":
            c = ev.get("cycle")
            if isinstance(c, int) and c >= since_cycle:
                s = slot(c)
                if s["epochs"] and ev.get("round") != s["epochs"][-1].get("round"):
                    s["epochs"] = []
                s["epochs"].append(ev)
        elif kind == "event" and ev.get("name") == "gpu":
            c = ev.get("cycle")
            if isinstance(c, int) and c >= since_cycle:
                slot(c)["gpu"].append(ev)
        elif kind == "event" and ev.get("name") == "eval" and ev.get("study") == "mini":
            c = ev.get("cycle")
            if isinstance(c, int) and c >= since_cycle:
                slot(c)["eval"] = ev
    return dict(sorted(cyc.items()))


def _whole(events, since=0) -> CycleFold:
    f = CycleFold(since)
    f.feed(events)
    return f


@pytest.mark.parametrize("name", NAMES)
def test_fold_chunked_equals_whole(name):
    evs = _events(name)
    whole = _whole(evs).snapshot()
    rng = random.Random(name)
    for _ in range(50):
        cuts = sorted(rng.sample(range(1, len(evs)), k=rng.randint(1, 6)))
        f, lo = CycleFold(), 0
        for hi in cuts + [len(evs)]:
            f.feed(evs[lo:hi])
            lo = hi
        assert f.snapshot() == whole


@pytest.mark.parametrize("name", NAMES)
def test_fold_snapshot_restore_resumes(name):
    evs = _events(name)
    cut = len(evs) // 2
    f = _whole(evs[:cut])
    snap = json.loads(json.dumps(f.snapshot()))        # through JSON, as stored
    g = CycleFold.restore(snap)
    g.feed(evs[cut:])
    assert g.snapshot() == _whole(evs).snapshot()
    with pytest.raises(ValueError, match="version"):
        CycleFold.restore({**snap, "version": 0})


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("since", [0, 2, 66, 18])
def test_fold_matches_collect(name, since):
    evs = _events(name)
    assert report.collect(evs, since) == _old_collect(evs, since)


def test_rollback_drops_cycles():
    evs = _events("hx_v1_3p")
    i = next(k for k, e in enumerate(evs) if e.get("name") == "rollback")
    to = evs[i]["to_cycle"]
    before = _whole(evs[:i])
    assert to in before.cycles() and before.state()[to]["round"] is not None
    f = CycleFold.restore(before.snapshot())
    changed = f.feed(evs[i:i + 1])
    assert changed == {c for c in before.cycles() if c >= to}
    assert all(c < to for c in f.cycles())
    # the re-run cycle comes back from the events after the rollback, without
    # the discarded round (the rollback kept that round's experience)
    full = _whole(evs).state()
    assert full[to]["round"] is None and full[to]["epochs"]
    assert all(e["round"] == full[to]["epochs"][0]["round"] for e in full[to]["epochs"])
    assert [e["name"] for e in f.timeline].count("rollback") == 1


def test_rerun_cycle_replaces_epochs():
    ep = {"kind": "epoch", "cycle": 3}
    f = CycleFold()
    f.feed([{**ep, "round": 3, "step": 1}, {**ep, "round": 3, "step": 2}])
    assert len(f.state()[3]["epochs"]) == 2
    assert f.feed([{**ep, "round": 4, "step": 3}]) == {3}
    assert [e["step"] for e in f.state()[3]["epochs"]] == [3]


def test_duplicate_lines_dropped():
    evs = _events("lt_v4")
    f = CycleFold()
    f.feed(evs)
    f.feed(evs[10:30])                                  # a re-appended stretch
    assert f.duplicates == 20 and f.events == len(evs)
    assert f.snapshot()["cycles"] == _whole(evs).snapshot()["cycles"]


def test_timeline_and_slots():
    f = _whole(_events("lt_v4"))
    names = [e.get("name") for e in f.timeline]
    for n in ("fresh", "paused", "segment_start", "config_change", "resume", "stage_fail"):
        assert n in names
    assert "gpu" not in names and "eval" not in names
    s = f.state()[0]
    assert s["eval"]["study"] == "mini" and s["gpu"] and s["alarms"]
    assert all(a["cycle"] == 0 for a in s["alarms"])
    g = _whole(_events("hx_ts_mixaug"))
    assert {"fork", "code_change"} <= {e.get("name") for e in g.timeline}
    assert g.cycles()[0] == 65


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("since", [0, 2])
def test_cycle_report_unchanged(name, since):
    """cycle_table text is byte-identical to the pre-refactor goldens."""
    want = (FIX / f"{name}_trim_table_s{since}.txt").read_text(encoding="utf-8")
    assert report.cycle_table(FIX / f"{name}_trim.jsonl", since) + "\n" == want

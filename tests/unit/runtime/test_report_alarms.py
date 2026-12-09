"""The cycle report prints an alarm in full at its onset, one short line
while it stays on and one when it clears; the footer explains onsets only.
The log still gets an 'alarm' event every cycle (the dashboard's episodes)."""

import subprocess
import sys
from pathlib import Path

import pytest

from bgrl.core import metrics
from bgrl.runtime import report
from bgrl.runtime.rundir import RunDir

KL = "probe_kl_max"
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def _metrics_reset():
    yield
    metrics.configure(None)


@pytest.fixture
def rd(tmp_path):
    rd = RunDir("r", tmp_path)
    rd.create()
    metrics.configure(rd.metrics_path, stage="run")
    return rd


def _cycle(rd, c, alarms=(), *, rung=0, notes=()):
    """Log cycle c with the given learner alarms [(name, value, where)];
    returns the report's lines about alarms."""
    metrics.log("round", None, round=c, clocks={"cycle": c}, cycle=c, games=100)
    metrics.log("epoch", None, cycle=c, round=c,
                plan={"rung": rung, "shortfall": 10 * c, "notes": list(notes)},
                alarms=[{"name": n, "value": v, "threshold": 1.0, "where": w}
                        for n, v, w in alarms])
    text = report.cycle_report(rd.metrics_path, c)
    return [ln.strip() for ln in text.splitlines()
            if ln.startswith(("  ALARM", "  still on", "  cleared"))]


def test_onset_still_on_cleared(rd):
    assert _cycle(rd, 0) == []
    assert _cycle(rd, 1, [(KL, 1.5, "")]) == [f"ALARM {KL}: 1.5 (threshold 1)"]
    assert _cycle(rd, 2, [(KL, 1.2, "")]) == [f"still on since c1: {KL} 1.2"]
    # a resumed driver is a new process: the state comes from the log alone
    metrics.configure(None)
    metrics.configure(rd.metrics_path, stage="run")
    metrics.log("event", None, name="resume", cycle=3)
    assert _cycle(rd, 3, [(KL, 1.3, "")]) == [f"still on since c1: {KL} 1.3"]
    assert _cycle(rd, 4) == [f"cleared: {KL} (on since c1)"]
    assert _cycle(rd, 5) == []
    assert _cycle(rd, 6, [(KL, 2.0, "")]) == [f"ALARM {KL}: 2 (threshold 1)"]     # a new onset
    assert [a["cycle"] for a in report.fired_alarms(rd.metrics_path)] == [1, 2, 3, 6]


def test_places_are_separate_alarms(rd):
    _cycle(rd, 0, [("entropy_min", 0.1, "bid")])
    assert _cycle(rd, 1, [("entropy_min", 0.1, "bid"), ("entropy_min", 0.2, "main")]) == [
        "ALARM entropy_min [main]: 0.2 (threshold 1)",
        "still on since c0: entropy_min [bid] 0.1"]
    assert _cycle(rd, 2, [("entropy_min", 0.2, "main")]) == [
        "still on since c1: entropy_min [main] 0.2", "cleared: entropy_min [bid] (on since c0)"]


def test_shortfall_text_does_not_restart_it(rd):
    assert _cycle(rd, 0, rung=1, notes=["a"])[0].startswith("ALARM shortfall [a]: ladder rung 1")
    assert _cycle(rd, 1, rung=2, notes=["b"]) == ["still on since c0: shortfall 2"]


def test_rolled_back_cycles_do_not_count(rd):
    _cycle(rd, 0)
    _cycle(rd, 1, [(KL, 1.5, "")])
    metrics.log("event", None, name="rollback", to_cycle=1)
    assert _cycle(rd, 1, [(KL, 1.6, "")]) == [f"ALARM {KL}: 1.6 (threshold 1)"]


def test_footer_explains_onsets_only(rd):
    for c, al in enumerate([[KL], [KL], [KL, "ratio_p95_max"], [KL], [KL, "ratio_p95_max"]]):
        _cycle(rd, c, [(n, 2.0, "") for n in al])
    text = report.footer(rd, 0)
    assert "alarms started (2):" in text
    assert f"  {KL} (cycles 0-4): read the train log's probe KL" in text
    assert "  ratio_p95_max (cycles 2,4): read " in text
    text = report.footer(rd, 2)                         # a session that began at cycle 2
    assert "alarms started (1):" in text and f"  {KL} (cycles" not in text
    assert f"alarms from before cycle 2: {KL} (since c0)" in text
    assert "no alarms fired" in report.footer(rd, 5)


def test_dashboard_copy_of_the_defaults():
    from bgrl.dash.views.health import LEARNER_ALARMS
    from bgrl.nn.metrics import DEFAULT_ALARMS
    assert LEARNER_ALARMS == {k: DEFAULT_ALARMS[k] for k in LEARNER_ALARMS}


def test_override_wins_over_the_default():
    from bgrl.nn.metrics import DEFAULT_ALARMS, evaluate_alarms
    th = DEFAULT_ALARMS[KL]
    m = {"probe_kl_end": 0.9 * th}
    assert evaluate_alarms(m) == []
    assert [a["name"] for a in evaluate_alarms(m, {KL: 0.5 * th})] == [KL]
    assert evaluate_alarms({"probe_kl_end": 2 * th}, {KL: None}) == []


def test_evidence_tool_on_a_log(rd):
    for c in range(3):
        _cycle(rd, c)
    metrics.log("epoch", None, cycle=3, round=3, metrics={"probe_kl_end": 0.7},
                ratio={"p95": 1.8, "p05": 0.1}, alarms=[])
    r = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "alarm_evidence.py"),
                        str(rd.path.parent), "--try", f"{KL}=0.5"],
                       capture_output=True, text=True, check=True)
    row = next(ln for ln in r.stdout.splitlines() if ln.startswith("ALL"))
    assert row.split() == ["ALL", "0%", "0%", "100%"]

"""Cycle table and alarms from a fixture metrics.jsonl; the footer;
bgrl-config explain / diff."""

import io
import json
from pathlib import Path

import pytest

from bgrl.core import metrics
from bgrl.core.config import CLASSES
from bgrl.runtime import config_cli, report
from bgrl.runtime.rundir import RunDir

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "report_metrics.jsonl"
GAME_COLS = [("score", ".1f")]
ALARMS = {"trunc": [">", 0.2], "gpu_shared_mb": [">", 400], "res": ["<", 10]}

EXPECTED_TABLE = """\
 cyc round  games  res%  trunc    rows  cover  pres      kl   r05   r95 entF   shMB  score   loss parts
   0     0    100  90.0  0.100    5000  0.800  2.50  0.0200 0.950 1.080    0    160   12.5   policy=0.5 value:win=0.25
   1     1    120  70.0  0.300    4000  0.750  2.00  0.1500 0.900 1.600    1    420   14.0   policy=0.4 value:win=0.2
  big          40  50.0      -    1000                                                18.0
  small        80  80.0      -    3000                                                12.0"""


@pytest.fixture(autouse=True)
def _metrics_reset():
    yield
    metrics.configure(None)


def test_cycle_table_from_fixture_metrics(tmp_path):
    assert report.cycle_table(FIX, 0, game_columns=GAME_COLS) == EXPECTED_TABLE
    # since_cycle drops earlier cycles; no events at all -> a one-line note
    assert report.cycle_table(FIX, 1, game_columns=GAME_COLS).splitlines()[1].startswith(
        "   1     1")
    assert "no round or epoch events" in report.cycle_table(tmp_path / "none.jsonl")

    # alarms: cycle 0 fires nothing; cycle 1 fires the two configured
    # breaches (res < 10 does not), abandoned, both learner alarms, shortfall
    data = report.collect(report.read_events(FIX))
    assert report.cycle_alarms(0, data[0], ALARMS, game_columns=GAME_COLS) == []
    fired = report.cycle_alarms(1, data[1], ALARMS, game_columns=GAME_COLS)
    assert [a["alarm"] for a in fired] == ["trunc", "gpu_shared_mb", "abandoned",
                                           "probe_kl_max", "entropy_floor", "shortfall"]
    # game column alarms work too
    assert [a["alarm"] for a in report.evaluate_alarms(
        report.row_values(1, data[1], GAME_COLS), {"score": [">=", 14]})] == ["score"]

    # the full report: config diff on top, table, alarm lines; alarms logged once
    m = tmp_path / "metrics.jsonl"
    m.write_text(FIX.read_text())
    metrics.configure(m, stage="run")
    text = report.cycle_report(m, 1, since_cycle=0, alarms_cfg=ALARMS, game_columns=GAME_COLS)
    lines = text.splitlines()
    assert lines[:3] == ["config change before cycle 1 (FREE 1):",
                         "  learner.lr  0.0005 -> 0.001  [FREE]",
                         "CYCLE REPORT (cycles 0-1):"]
    assert "\n".join(lines[3:8]) == EXPECTED_TABLE
    assert lines[8:] == [
        "  ALARM trunc: 0.3 > 0.2",
        "  ALARM gpu_shared_mb: 420 > 400",
        "  ALARM abandoned: 1 > 0",
        "  ALARM probe_kl_max: 0.15 (threshold 0.1)",
        "  ALARM entropy_floor [bid]: 0.1 (threshold 0.2)",
        "  ALARM shortfall [admit truncated]: ladder rung 1 taken (1200 rows short)"]
    logged = report.fired_alarms(m, 0)
    assert len(logged) == 6 and {a["cycle"] for a in logged} == {1}


def test_footer_from_alarms(tmp_path):
    rd = RunDir("r", tmp_path)
    rd.create()
    metrics.configure(rd.metrics_path, stage="run")
    text = report.footer(rd, 0)
    assert text.startswith("what to read:") and "no alarms fired" in text
    for name in ("abandoned", "probe_kl_max", "abandoned"):
        metrics.log("event", None, name="alarm", alarm=name, cycle=3, value=1)
    text = report.footer(rd, 0)
    assert "alarms started (2):" in text
    assert "  abandoned (cycles 3): read crash dumps" in text
    assert "probe_kl_max (cycles 3): read the train log's probe KL" in text
    assert "no alarms fired" in report.footer(rd, 4)           # since_cycle filters


def test_report_shows_the_epoch_draw(tmp_path):
    m = tmp_path / "metrics.jsonl"
    metrics.configure(m, stage="run")
    metrics.log("round", None, round=0, clocks={"cycle": 0}, cycle=0, games=100)
    metrics.log("epoch", 1, cycle=0, plan={
        "rung": 0, "cap": 64, "cap_unit": "seat", "games_drawn": 95, "eligible_rows": 2000,
        "discarded_frac": 0.655})
    text = report.cycle_report(m, 0, alarms_cfg={"disc": [">", 0.5], "ep_games": ["<", 50]})
    assert ("epoch draw: 95 games, 2000 eligible learner rows, 65.5% discarded "
            "(cap 64 per seat)") in text.splitlines()
    assert "ALARM disc: 0.655 > 0.5" in text and "ALARM ep_games" not in text
    assert "epoch draw" not in report.cycle_report(FIX, 0, log_alarms=False)   # no numbers


def test_footer_notes_zero_weight_streams(tmp_path):
    rd = RunDir("r", tmp_path)
    rd.create()
    metrics.configure(rd.metrics_path, stage="run")
    metrics.log("epoch", 1, cycle=0, metrics={"zero_weight_streams": ["margin", "pace"]})
    text = report.footer(rd, 0)
    assert "no policy weight: margin, pace (learner.stream_weights" in text
    assert "no alarms fired" in text                           # a note, not an alarm
    metrics.log("epoch", 2, cycle=1, metrics={"zero_weight_streams": []})
    assert "no policy weight" not in report.footer(rd, 0)      # the newest epoch counts
    metrics.log("epoch", 3, cycle=2, metrics={})               # an event without the key
    assert "no policy weight" not in report.footer(rd, 0)


def test_explain_lists_every_field():
    rows = config_cli.explain_rows()
    paths = [r["path"] for r in rows]
    assert len(paths) == len(set(paths)) and len(rows) > 50
    undocumented = [r["path"] for r in rows if not r["doc"].strip()]
    assert undocumented == [], f"knobs without a rationale (add doc=...): {undocumented}"
    assert all(r["class"].lower() in CLASSES for r in rows)
    by = {r["path"]: r for r in rows}
    assert by["model.dim"]["class"] == "STRUCTURAL"
    assert by["selfplay.play.random_opening_plies"]["class"] == "DATA"
    assert by["learner.lr"]["class"] == "FREE"
    for r in ("report.alarms", "gpumon.interval_s"):
        assert r in by
    # CLI: one field, a section, an unknown path, the game section
    out = io.StringIO()
    assert config_cli.main(["explain", "learner.lr"], out=out) == 0
    assert out.getvalue().splitlines()[:2] == [
        "learner.lr = 0.0005  [FREE]",
        f"    {by['learner.lr']['doc']}"]
    out = io.StringIO()
    assert config_cli.main(["explain", "gpumon"], out=out) == 0
    assert out.getvalue().count("[FREE") == 3
    out = io.StringIO()
    assert config_cli.main(["explain", "learner.nope"], out=out) == 2
    assert "no config field" in out.getvalue()
    out = io.StringIO()
    assert config_cli.main(["explain", "game", "--game",
                            "bgrl.games.goofspiel:GOOFSPIEL"], out=out) == 0
    assert out.getvalue().strip()


def test_config_diff_cli(tmp_path):
    rd = RunDir("r", tmp_path)
    rd.create()
    out = io.StringIO()
    assert config_cli.main(["diff", "nope", "--runs-root", str(tmp_path)], out=out) == 2
    rd.config_json.write_text("{}")
    rd.append_segment("a", 0, "initial")
    out = io.StringIO()
    assert config_cli.main(["diff", "r", "--runs-root", str(tmp_path)], out=out) == 0
    assert "no config changes" in out.getvalue()
    rd.append_config_history({}, [{"path": "selfplay.play.random_opening_plies", "old": 0,
                                   "new": 1, "class": "DATA"}], {"cycle": 2, "step": 600})
    rd.append_segment("b", 2, "config_change", fields=["selfplay.play.random_opening_plies"],
                      compatible=False)
    out = io.StringIO()
    assert config_cli.main(["diff", "r", "--runs-root", str(tmp_path)], out=out) == 0
    assert out.getvalue().splitlines() == [
        "run r: 1 config change(s)",
        "#1 at cycle 2, step 600 (DATA):",
        "  selfplay.play.random_opening_plies  0 -> 1  [DATA]",
        "config segments:",
        "  0: from round 0 (initial)",
        "  1: from round 2 (config_change: selfplay.play.random_opening_plies)"]
    json.loads(rd.segments_json.read_text())


def test_balance_table_only_when_on(tmp_path):
    m = tmp_path / "m.jsonl"
    metrics.configure(m, stage="run")
    row = {"natural_rows": 900, "natural_share": 0.9, "drawn_rows": 600, "trained_rows": 500,
           "trained_share": 0.625, "weight_min": 1.2, "weight_max": 1.6, "repeat": 1.0}
    rare = {**row, "natural_rows": 100, "natural_share": 0.1, "trained_rows": 300,
            "trained_share": 0.375, "weight_min": None, "weight_max": None, "repeat": None}
    for c, (plan, extra) in enumerate((({}, {}), ({"balance": "log, n0 1"},
                                                  {"balance": {"play/card": row,
                                                               "play/pass": rare}}))):
        metrics.log("round", None, round=c, clocks={"cycle": c}, cycle=c, games=100)
        metrics.log("epoch", c + 1, cycle=c, plan=plan, metrics=extra)
    assert "balanced draw" not in report.cycle_report(m, 0, log_alarms=False)
    lines = report.cycle_report(m, 1, log_alarms=False).splitlines()
    i = lines.index("balanced draw (log, n0 1), learner policy rows:")
    assert lines[i + 2].split() == ["play/pass", "100", "10.00%", "300", "37.50%", "-", "-"]
    assert lines[i + 3].split() == ["play/card", "900", "90.00%", "500", "62.50%", "1.20-1.60",
                                    "1.00"]

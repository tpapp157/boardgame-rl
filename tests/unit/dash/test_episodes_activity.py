"""Alarm episodes (states, tiers, acks, escalation), the age and cadence of a
run from timestamps, data-quality warnings."""

from pathlib import Path

from bgrl.dash import episodes as E
from bgrl.dash import activity as L
from bgrl.dash import quality as Q
from bgrl.dash.meta import run_meta
from bgrl.dash.tables import TableBuilder
from bgrl.runtime.report import CycleFold, read_events

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash"


def _seq(pattern, name="probe_kl_max", values=None, op="learner", th=0.1):
    """by_cycle from a string like '..xx.xxxx' ('x' = fired)."""
    out = {}
    for c, ch in enumerate(pattern):
        v = (values[c] if values else 0.3)
        out[c] = [{"alarm": name, "value": v, "threshold": th, "op": op}] if ch == "x" else []
    return out


def test_episode_states():
    (ep,) = E.episodes("r", _seq("..x"))
    assert ep.state == "NEW" and ep.onset_cycle == 2 and ep.tier == "soft"
    (ep,) = E.episodes("r", _seq("xxxxxxxxx.x"))           # 9 of the last 10
    assert ep.state == "CHRONIC" and ep.n_cycles == 10
    (ep,) = E.episodes("r", _seq("xxxx..."))                # absent 3 cycles
    assert ep.state == "CLEARED" and ep.last_cycle == 3
    (ep,) = E.episodes("r", _seq("xxx"))                    # too few cycles to be chronic
    assert ep.state == "NEW"
    # ack holds while the value stays within 1.25 x the acked worst ratio
    vals = [0.3] * 12
    (ep,) = E.episodes("r", _seq("x" * 12, values=vals),
                       acks={"probe_kl_max": {"worst_ratio": 3.0}})
    assert ep.state == "ACKED" and ep.acked
    vals[-1] = 0.4                                           # ratio 4.0 > 1.25 x 3.0
    (ep,) = E.episodes("r", _seq("x" * 12, values=vals),
                       acks={"probe_kl_max": {"worst_ratio": 3.0}})
    assert ep.state != "ACKED"
    # escalation: far above the run's own history in 2 of the last 3 cycles
    # re-opens NEW; a single spike does not (test_alarm_calibration.py)
    vals = [0.30, 0.32, 0.31, 0.29, 0.30, 0.31, 0.30, 0.32, 0.31, 0.95, 0.95]
    (ep,) = E.episodes("r", _seq("x" * 11, values=vals))
    assert ep.state == "NEW" and ep.escalated and ep.escalations == 1
    assert ep.worst_value == 0.95 and abs(ep.current_ratio - 9.5) < 1e-9
    # a '<' alarm's ratio is threshold / value
    (ep,) = E.episodes("r", _seq("x", name="res", op="<", th=10, values=[5.0]))
    assert abs(ep.current_ratio - 2.0) < 1e-12
    assert E.episodes("r", {}) == []


def test_fixture_chronic():
    f = CycleFold()
    f.feed(read_events(FIX / "metrics" / "hx_ts_mixaug_trim.jsonl"))
    by = E.alarms_by_cycle(f, gpu_baseline_mb=E.gpu_baseline(f))
    eps = E.episodes("hx_ts_mixaug", by, kl_stop_off=E.kl_stop_is_off(f))
    soft = [e for e in eps if e.tier == "soft"]
    assert {e.alarm for e in soft} == {"probe_kl_max", "ratio_p95_max"}
    assert all(e.state == "CHRONIC" for e in soft)
    pk = next(e for e in soft if e.alarm == "probe_kl_max")
    assert "kl_stop off" in pk.badges and "probe KL" in pk.hint
    light = E.status_light([e for e in eps if e.tier == "soft"])
    # probe KL worst ~10x its threshold: graded 'standing'
    assert light["light"] == "ok" and light["text"] == "0 new · 2 chronic (1 standing)"


def test_hard_tier_stage_fail():
    f = CycleFold()
    f.feed(read_events(FIX / "metrics" / "lt_v4_trim.jsonl"))
    by = E.alarms_by_cycle(f)
    eps = E.episodes("lt_v4", by)
    sf = [e for e in eps if e.alarm == "stage_fail"]
    assert sf and sf[0].tier == "hard"
    assert sf[0].state == "CLEARED"                           # long ago in the fixture
    active = E.episodes("x", {0: [{"alarm": "abandoned", "value": 2, "threshold": 0,
                                   "op": ">"}]})
    assert E.status_light(active)["light"] == "bad"
    # GPU spill: shared memory above baseline + 200 MB
    g = CycleFold()
    g.feed([{"kind": "event", "name": "gpu", "cycle": c, "shared_mb": 180.0,
             "shared_max_mb": 180.0 + (400 if c == 4 else 0), "ts": float(c)}
            for c in range(5)])
    by = E.alarms_by_cycle(g, gpu_baseline_mb=E.gpu_baseline(g))
    assert [a["alarm"] for a in by[4]] == ["gpu_spill"] and not by[3]


def _fold_ts(ts, extra=()):
    f = CycleFold()
    evs = []
    for c, t in enumerate(ts):
        evs.append({"kind": "round", "clocks": {"cycle": c, "step": c}, "round": c, "ts": t})
        evs.append({"kind": "epoch", "cycle": c, "round": c, "step": c + 1, "ts": t + 50})
        evs.append({"kind": "event", "name": "eval", "study": "mini", "cycle": c,
                    "ts": t + 80})
    f.feed(evs + list(extra))
    return f


def test_activity_and_cadence():
    ts = [1000.0 + 100 * i for i in range(12)]
    f = _fold_ts(ts)
    assert L.cadence(f) == 100.0
    last = ts[-1] + 80
    # facts only: the age and the typical cycle, however old the run is
    assert L.activity(f, now=last + 150) == {"age_s": 150.0, "cadence_s": 100.0}
    assert L.activity(f, now=last + 1e6) == {"age_s": 1e6, "cadence_s": 100.0}
    # a later log write is activity too; a clock behind the files reads 0
    assert L.activity(f, now=last + 150, logs_mtime=last + 100)["age_s"] == 50.0
    assert L.activity(f, now=last + 150, metrics_mtime=last + 120)["age_s"] == 30.0
    assert L.activity(f, now=0.0)["age_s"] == 0.0
    assert L.activity(CycleFold(), now=1.0) == {"age_s": None, "cadence_s": None}


def test_quality_degenerate_split():
    f = CycleFold()
    f.feed(read_events(FIX / "metrics" / "hx_ts_mixaug_trim.jsonl"))
    tb = TableBuilder()
    tb.update(f)
    m = run_meta(FIX / "runs" / "hx_ts_mixaug")
    w = Q.warnings(tb.tables(f), m.config)
    assert [x["code"] for x in w] == ["degenerate_split"]
    assert "num_players" in w[0]["fix"]
    cfg = {"eval.families": ["3p", "6p"], "selfplay.specs.0.family": "3p",
           "selfplay.specs.0.weight": 1.0}
    assert [x["code"] for x in Q.warnings(None, cfg)] == ["eval_families"]
    assert Q.single_seed_note({"a": 1, "b": 1})["code"] == "single_seed"
    assert Q.single_seed_note({"a": 2, "b": 1}) is None

"""The Curves view (bgrl/dash/views/curves.py): picker payload with
"unusual now", fork stitching on the x axes, the debiased EMA with resets,
and the schedule ribbon. CPU only, no server except the API test."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from bgrl.dash import keys as K
from bgrl.dash import tables as T
from bgrl.dash.figures import base
from bgrl.dash.meta import run_meta
from bgrl.dash.panels import PanelCtx
from bgrl.dash.views import curves as C
from bgrl.play.httpcore import HttpError
from bgrl.runtime.report import CycleFold, read_events

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash"
RUNS = FIX / "runs"
LANE_ROLES = ("event", "guide")          # the event lane's traces


def _drawn(fig):
    """The figure's traces without the event lane's."""
    return [tr for tr in fig["data"] if tr["meta"]["role"] not in LANE_ROLES]


def _tables(name):
    f = CycleFold()
    f.feed(read_events(FIX / "metrics" / f"{name}_trim.jsonl"))
    tb = T.TableBuilder()
    tb.update(f)
    return tb.tables(f)


def _meta(**kw):
    return SimpleNamespace(**{"fork_step": None, "parent_run": None, "path": None,
                              "config": {}, **kw})


def _ctx(views, runs, **params):
    return PanelCtx(None, runs, views, params, base.run_styles(runs, runs))


def _synth(n, cols, events=None, group=None):
    """Minimal tables: n cycles, 2000 steps each, rounds 10 min apart."""
    cyc = {"cycle": list(range(n)), "step": [2000 * (i + 1) for i in range(n)],
           "step_round": [2000 * i for i in range(n)],
           "step_epoch": [2000 * (i + 1) for i in range(n)],
           "ts_round": [1e9 + 600.0 * i for i in range(n)],
           "ts_epoch": [1e9 + 600.0 * i + 300 for i in range(n)],
           "round": list(range(n)), "games": [100.0] * n, **cols}
    keys = sorted(cols)
    cat = {"key": keys, "source": ["round"] * len(keys), "dims": [[] for _ in keys],
           "group": [group or K.group_of(k) for k in keys],
           "scale": [K.scale_of(k) for k in keys], "help": [""] * len(keys)}
    ev = {"name": [], "cycle": [], "step": [], "ts": [], "detail": []}
    for name, step in events or []:
        ev["name"].append(name)
        ev["cycle"].append(None)
        ev["step"].append(step)
        ev["ts"].append(None)
        ev["detail"].append("")
    empty_dims = {c: [] for c in ("cycle", "step", "source", "key", "dims", "value")}
    return {"version": 1, "cycles": cyc, "dims": empty_dims, "keys": cat, "events": ev}


# ---------------------------------------------------------------------------
def test_unusual_now_ranks_outlier():
    n = 40
    calm = [1.0 + 0.01 * ((i * 7) % 5) for i in range(n)]
    jump = [5.0 + 0.1 * ((i * 3) % 4) for i in range(n - 1)] + [9.0]
    t = _synth(n, {"a.calm": calm, "b.jump": jump, "c.flat": [2.0] * n})
    p = C.picker({"r": t})
    assert p["unusual"][0] == "b.jump"
    e = {k["key"]: k for g in p["groups"] for k in g["keys"]}
    assert e["b.jump"]["z"] > 10 and e["b.jump"]["z_run"] == "r"
    assert e["c.flat"]["z"] == 0.0
    assert abs(e["a.calm"]["z"]) < 3
    assert len(e["b.jump"]["spark"]) == n and e["b.jump"]["spark"][-1] == 9.0
    assert C.unusual_z([1, 2, 3]) is None                    # too little history
    assert C.unusual_z([1.0] * 8 + [2.0]) == C.Z_CAP          # jump off a flat line
    # real fixture: groups in keys.GROUPS order, dims keys carry their split dims
    p = C.picker({"hx_ts_mixaug": _tables("hx_ts_mixaug")})
    order = [g["group"] for g in p["groups"]]
    assert order == [g for g in K.GROUPS if g in order]
    e = {k["key"]: k for g in p["groups"] for k in g["keys"]}
    assert e["per_family.games"]["dims"] == ["family"] and e["per_family.games"]["spark"]
    assert "family" in p["dims"] and p["n_keys"] == len(e)


def test_fork_stitch_offsets():
    child, parent = _tables("hx_ts_mixaug"), _tables("hx_v1_3p")
    views = {"hx_ts_mixaug": SimpleNamespace(
                 meta=_meta(fork_step=130000, parent_run="hx_ts_3p"), tables=child),
             "hx_ts_3p": SimpleNamespace(meta=_meta(), tables=parent)}
    pg = [g for g in parent["cycles"]["games"] if g is not None]
    # games: the fork continues from the parent's cumulative games at the fork
    fig = C.chart(_ctx(views, ["hx_ts_mixaug"], key="games", x="games"))
    pre = [tr for tr in fig["data"] if tr["meta"]["role"] == "prefix"]
    ser = [tr for tr in fig["data"] if tr["meta"]["role"] == "series"]
    assert len(pre) == 1 and len(ser) == 1
    assert pre[0]["x"][-1] == pytest.approx(sum(pg))             # parent total at the fork
    assert ser[0]["x"][0] == pytest.approx(sum(pg))              # line starts at the fork
    assert ser[0]["x"][1] == pytest.approx(sum(pg) + child["cycles"]["games"][0])
    assert pre[0]["opacity"] == pytest.approx(0.4)
    # step: the clock continues by itself; the prefix is the parent's steps
    fig = C.chart(_ctx(views, ["hx_ts_mixaug"], key="games", x="step"))
    pre = [tr for tr in fig["data"] if tr["meta"]["role"] == "prefix"][0]
    ser = [tr for tr in fig["data"] if tr["meta"]["role"] == "series"][0]
    assert pre["x"][-1] == 22000 and ser["x"][1] == child["cycles"]["step_round"][0]
    # wall: offset by the parent's wall hours at the fork
    pa = C.RunAxes(parent).at_or_before(130000)
    fig = C.chart(_ctx(views, ["hx_ts_mixaug"], key="games", x="wall"))
    ser = [tr for tr in fig["data"] if tr["meta"]["role"] == "series"][0]
    assert ser["x"][1] == pytest.approx(pa["wall"]) and pa["wall"] > 2.5
    # the parent picked too: drawn once as its own line, the fork still offset
    fig = C.chart(_ctx(views, ["hx_ts_3p", "hx_ts_mixaug"], key="games", x="games"))
    assert not [tr for tr in fig["data"] if tr["meta"]["role"] == "prefix"]
    mix = [tr for tr in fig["data"] if tr["meta"]["run"] == "hx_ts_mixaug"][0]
    assert mix["x"][0] == pytest.approx(sum(pg) + child["cycles"]["games"][0])
    # the parent not in scope: no prefix, counted from the fork, and said so
    alone = {"hx_ts_mixaug": views["hx_ts_mixaug"]}
    fig = C.chart(_ctx(alone, ["hx_ts_mixaug"], key="games", x="games"))
    assert not [tr for tr in fig["data"] if tr["meta"]["role"] == "prefix"]
    assert fig["data"][0]["x"][0] == child["cycles"]["games"][0]
    assert "not in scope" in fig["layout"]["title"]["text"]


def test_active_wall_collapses_idle_gaps():
    ts = [0, 600, 1200, 1200 + 7200, 1200 + 7800]          # a 2 h pause
    a = C.active_clock(ts)
    assert a[1200 + 7200] == pytest.approx(1800)              # pause counted as 600 s
    assert a[1200 + 7800] == pytest.approx(2400)
    with pytest.raises(HttpError):
        C.parse_x("hours")
    assert C.parse_x("sched:a.b") == "sched:a.b"


def test_ema_debiased_and_reset():
    assert C.ema([5.0] * 10, 0.9) == pytest.approx([5.0] * 10)    # debiased: no ramp
    y = [0.0] * 10 + [10.0] * 10
    lag = C.ema(y, 0.8)
    reset = C.ema(y, 0.8, resets=[10])
    assert lag[10] < 5 and reset[10] == pytest.approx(10.0)
    assert reset[:10] == pytest.approx([0.0] * 10)
    # a 150-cycle run with a rollback: smoothing on, raw faint, reset after it
    n = 150
    vals = [float(i % 7) + (50.0 if i >= 75 else 0.0) for i in range(n)]
    t = _synth(n, {"ratio.p95": vals}, events=[("rollback", 2000 * 75)])
    views = {"r": SimpleNamespace(meta=_meta(), tables=t)}
    fig = C.chart(_ctx(views, ["r"], key="ratio.p95", sm="0.9"))
    raw = [tr for tr in fig["data"] if tr["meta"]["role"] == "raw"]
    sm = [tr for tr in fig["data"] if tr["meta"]["role"] == "series"]
    assert len(raw) == 1 and len(sm) == 1 and fig["meta"]["smooth"]["on"]
    assert raw[0]["opacity"] < 0.5 and raw[0]["meta"]["no_smooth"]
    assert sm[0]["meta"]["no_smooth"]                         # never smoothed twice
    assert sm[0]["y"][0] == pytest.approx(vals[0])
    assert sm[0]["y"][75] == pytest.approx(vals[75])          # reset at the rollback
    assert sm[0]["y"][74] != pytest.approx(vals[74])
    assert "EMA 0.9" in fig["layout"]["title"]["text"]
    # below 100 points: off, and the subtitle says why
    t = _synth(60, {"ratio.p95": vals[:60]})
    fig = C.chart(_ctx({"r": SimpleNamespace(meta=_meta(), tables=t)}, ["r"],
                       key="ratio.p95", sm="0.9"))
    assert not fig["meta"]["smooth"]["on"]
    assert not [tr for tr in fig["data"] if tr["meta"]["role"] == "raw"]
    assert "fewer than 100" in fig["layout"]["title"]["text"]
    # estimates are never smoothed
    t = _synth(n, {"eval.elo": vals}, group="Strength")
    fig = C.chart(_ctx({"r": SimpleNamespace(meta=_meta(), tables=t)}, ["r"],
                       key="eval.elo", sm="0.9"))
    assert not fig["meta"]["smooth"]["on"] and fig["meta"]["smooth"]["banned"]
    with pytest.raises(HttpError):
        C.chart(_ctx({"r": SimpleNamespace(meta=_meta(), tables=t)}, ["r"],
                     key="eval.elo", sm="2"))


def test_segment_resets_and_split():
    meta = run_meta(RUNS / "lt_v4")
    t = _tables("lt_v4")
    # segment 1 starts at round 19 = cycle 18
    assert 18 in C.reset_cycles(t, meta)
    # split by family: 6 families > 3 -> one small multiple per family, solid
    # lines in the run's colour, the family first in each title
    t = _tables("hx_ts_mixaug")
    views = {"m": SimpleNamespace(meta=_meta(), tables=t)}
    fig = C.chart(_ctx(views, ["m"], key="per_family.games", split="family"))
    drawn = [tr for tr in fig["data"] if tr["meta"]["role"] not in LANE_ROLES]
    fams = {tr["meta"]["split"] for tr in drawn}
    assert {"3p", "4p", "5p"} <= fams and len(fams) == 6
    assert {tr["line"]["dash"] for tr in drawn} == {"solid"}
    assert fig["meta"]["grid"]["rows"] * fig["meta"]["grid"]["cols"] >= 6
    titles = [a["text"] for a in fig["layout"]["annotations"] if a.get("name") == "panel-title"]
    assert titles[0] == "3p · family"
    # <= 3 values share the chart, dash keyed by the value
    fig = C.chart(_ctx(views, ["m"], key="per_family.games", split="family", value="3p,4p,5p"))
    assert {tr["meta"]["split"]: tr["line"]["dash"] for tr in _drawn(fig)} == \
        {"3p": "solid", "4p": "dash", "5p": "dot"}
    fig = C.chart(_ctx(views, ["m"], key="per_family.games", split="family", value="3p"))
    assert {tr["meta"]["split"] for tr in _drawn(fig)} == {"3p"}
    fig = C.chart(_ctx(views, ["m"], key="per_family.games", split="none"))
    assert len(_drawn(fig)) == 1 and "mean over family" in fig["layout"]["title"]["text"]


def test_schedule_ribbon():
    meta = run_meta(RUNS / "lt_v4")
    t = _tables("lt_v4")
    views = {"lt_v4": SimpleNamespace(meta=meta, tables=t)}
    rs = C.RunSchedules(meta)
    p0 = "selfplay.specs.0.param_schedules.exped_cost"
    assert set(rs.paths) == {p0, "selfplay.specs.1.param_schedules.exped_cost"}
    # each cycle uses the schedule in force then (config_history): cycle 17 ran
    # under at=[4, 30] -> 10.0, not the later at=[4, 18, ...] -> 9.29
    assert rs.value(p0, 17, None) == pytest.approx(10.0)
    assert rs.value(p0, 2, None) == 0.0 and rs.value(p0, 22, None) == pytest.approx(10.0)
    fig = C.schedules_panel(_ctx(views, ["lt_v4"]))
    assert len(fig["data"]) == 2 and set(fig["meta"]["scale"]) == {"y", "y2"}
    ys = fig["data"][0]["y"]
    assert fig["data"][0]["x"] == t["cycles"]["step_round"]
    assert ys == pytest.approx([0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 10.0])
    assert all(tr["meta"]["no_smooth"] for tr in fig["data"])
    # x = the scheduled parameter
    fig = C.chart(_ctx(views, ["lt_v4"], key="games", x="sched:" + p0))
    assert fig["meta"]["x"] == "sched" and fig["data"][0]["x"] == ys
    assert "exped_cost" in fig["layout"]["xaxis"]["title"]["text"]
    # a run without schedules: an empty ribbon that says why
    ig = {"m": SimpleNamespace(meta=_meta(), tables=_tables("hx_ts_mixaug"))}
    assert C.schedules_panel(_ctx(ig, ["m"]))["meta"]["empty"]
    # payload: schedules become x options
    p = C.keys_payload(_ctx(views, ["lt_v4"]))
    assert "sched:" + p0 in p["x_options"] and p["schedules"][0]["runs"] == ["lt_v4"]


def test_api_curves_endpoints(tmp_path):
    from tests.unit.dash.test_server import NOW, _get  # noqa: F401
    from bgrl.dash.scope import resolve_scope
    from bgrl.dash.server import DashApp
    from bgrl.dash.store import Store
    a = DashApp(RUNS, resolve_scope("hexrailway"),
                store=Store(RUNS, "hexrailway", override=tmp_path / "store"),
                clock=lambda: NOW)
    with a:
        st, _, p = _get(a, "/api/view/curves/keys?runs=hx_ts_mixaug,hx_v1_3p")
        assert st == 200 and p["groups"] and p["unusual"] and "games" in p["x_options"]
        st, _, fig = _get(a, "/api/figure/curves/chart?runs=hx_ts_mixaug,hx_v1_3p"
                             "&key=ratio.p95&x=games&sm=0.6")
        assert st == 200 and fig["meta"]["x"] == "games"
        assert {tr["meta"]["run"] for tr in fig["data"]
                if tr["meta"]["role"] not in LANE_ROLES} == {"hx_ts_mixaug", "hx_v1_3p"}
        assert fig["meta"]["lane"]["events"]                # the event lane row
        st, _, fig = _get(a, "/api/figure/curves/schedules?runs=hx_v1_3p")
        assert st == 200 and fig["meta"]["empty"]
        assert _get(a, "/api/figure/curves/chart?runs=hx_v1_3p&key=games&x=nope")[0] == 400



# ---- constant keys sink into their own fold ----------------------------------------------
def test_constant_keys_grouped():
    from bgrl.dash.views import curves as CV
    flat = {"keys": {"key": ["a.flat", "a.moves"], "source": ["epoch", "epoch"],
                     "dims": [[], []], "group": ["Learner", "Learner"],
                     "scale": ["unit", "unit"], "help": ["", ""]},
            "cycles": {"cycle": [1, 2, 3, 4, 5, 6], "step_epoch": [1, 2, 3, 4, 5, 6],
                       "step_round": [1, 2, 3, 4, 5, 6],
                       "a.flat": [0.5] * 6, "a.moves": [0.1, 0.9, 0.2, 0.8, 0.3, 0.7]}}
    out = CV.picker({"r": flat})
    by ={e["key"]: e for g in out["groups"] for e in g["keys"]}
    assert by["a.flat"]["constant"] is True and by["a.moves"]["constant"] is False
    g = next(g for g in out["groups"] if g["group"] == "Learner")
    assert g["n_constant"] == 1
    assert "a.flat" not in out["unusual"]                  # flat keys are never "unusual"

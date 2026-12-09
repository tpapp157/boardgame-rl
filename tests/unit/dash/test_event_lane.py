"""The event lane: a thin top row of every grid that shares the x axis
(Health areas, Curves, the Strength grids, Compare's Health charts), faint
guides for config_change / fork / rollback through every panel, and events
without a step placed at their cycle's step or listed as unplaced. CPU
only."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from bgrl.dash import panels, views
from bgrl.dash.figures import base, lane, layout
from bgrl.dash.scope import resolve_scope
from bgrl.dash.series import cycle_x
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.dash.views import compare as CMP
from bgrl.dash.views import health as HV

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0
TWO = ["hx_ts_mixaug", "hx_v1_3p"]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    views.load_all()
    yield DashApp(RUNS, resolve_scope("hexrailway"),
                  store=Store(RUNS, "hexrailway", override=tmp_path_factory.mktemp("store")),
                  clock=lambda: NOW)


def _ctx(app, runs, **params):
    vs = {r: app.refresh(r) for r in runs}
    return panels.PanelCtx(app, runs, vs, params, base.run_styles(runs, runs))


def _lane_ok(fig, what):
    """The figure carries a lane row: lane axes above every panel, x matched
    to the panels'. Returns the x of each event by (run, kind)."""
    lay_ = fig["layout"]
    ln = fig["meta"].get("lane")
    assert ln, what
    assert ln["axes"] and len(ln["axes"]) == len(ln["lane_x"]), what
    panel_tops = [lay_[k]["domain"][1] for k in lay_ if k.startswith("yaxis")
                  and k not in ln["axes"] and "domain" in lay_[k]]
    for ya, xa in zip(ln["axes"], ln["lane_x"]):
        assert lay_[ya]["domain"][1] == 1.0, what
        assert lay_[ya]["domain"][0] > max(panel_tops), what      # above every panel
        assert lay_[xa]["matches"], what                             # one shared x
    assert fig["meta"]["size"]["lane_h"] == ln["px"] + ln["gap"], what
    assert layout.height_for(fig["meta"]["size"], 1200) >= ln["px"] + ln["gap"]
    xs = {(e["run"], e["kind"]): e["x"] for e in ln["events"]}
    return xs


def test_lane_on_every_shared_x_grid(app):
    ctx = _ctx(app, TWO)
    figs = {f"health/{c}": panels.build("health", c, ctx) for c in HV.GRID}
    figs["health/more"] = panels.build("health", "more", ctx)
    figs["strength/elo"] = panels.build("strength", "elo", ctx)
    figs["strength/anchors"] = panels.build("strength", "anchors", ctx)
    figs["curves/chart"] = panels.build("curves", "chart", _ctx(app, TWO, key="ratio.p95"))
    figs["curves/split"] = panels.build("curves", "chart", _ctx(
        app, ["hx_ts_mixaug"], key="per_family.games", split="family"))
    figs["curves/cycle"] = panels.build("curves", "chart", _ctx(app, TWO, key="ratio.p95",
                                                                 x="cycle"))
    figs["curves/games"] = panels.build("curves", "chart", _ctx(app, TWO, key="ratio.p95",
                                                                 x="games"))
    # Compare "Health over steps" draws these Health cell figures (x = step)
    page = CMP.page(_ctx(app, TWO))
    for m in page["multiples"]:
        figs[f"compare/{m['cell']}"] = panels.build("health", m["cell"], _ctx(app, TWO, x="step"))
    for what, fig in figs.items():
        assert not fig["meta"].get("empty"), what
        xs = _lane_ok(fig, what)
        if what in ("curves/cycle",):
            assert xs[("hx_ts_mixaug", "fork")] == 64, what
        elif what == "curves/games":
            assert xs[("hx_ts_mixaug", "fork")] > 0, what
        else:
            assert xs[("hx_ts_mixaug", "fork")] == 130000, what
            assert xs[("hx_ts_mixaug", "config_change")] in (130000, 172000), what
    # a grid with several columns gets one lane strip per column
    an = figs["strength/anchors"]
    assert len(an["meta"]["lane"]["axes"]) == an["meta"]["grid"]["cols"]
    # episode spans: the Learner area's alarm episodes as thin bars
    assert figs["health/learner"]["meta"]["lane"]["spans"] >= 2
    # a single-panel figure keeps its title on the panel, under the lane
    for fig in figs.values():
        if fig["meta"].get("grid"):
            continue
        assert all(a.get("yref") != "paper" for a in fig["layout"]["annotations"])


def test_guides_only_for_lifecycle_kinds(app):
    ctx = _ctx(app, TWO)
    fig = panels.build("health", "learner", ctx)
    ln = fig["meta"]["lane"]
    kinds_drawn = {e["kind"] for e in ln["events"]}
    assert {"resume", "stage_fail", "config_change", "fork", "rollback"} <= kinds_drawn
    guides = [s for s in fig["layout"]["shapes"] if str(s.get("name", "")).startswith("guide:")]
    assert {s["name"].split(":")[1] for s in guides} == {"config_change", "fork", "rollback"}
    assert {g["kind"] for g in ln["guides"]} == {"config_change", "fork", "rollback"}
    # each guide runs through every panel of the grid and the lane strip(s)
    n_panels = sum(1 for k, v in fig["layout"].items()
                   if k.startswith("xaxis") and v.get("visible") is not False)
    assert len(guides) == len(ln["guides"]) * n_panels
    for s in guides:
        assert s["yref"].endswith(" domain") and (s["y0"], s["y1"]) == (0, 1)
        assert s["x0"] == s["x1"]
    # a guide's hover names the event and the changed config keys
    hov = [t for tr in fig["data"] if tr["meta"]["role"] == "guide" for t in tr["text"]]
    assert any("learner.ratio_tol" in t and "config change" in t for t in hov)
    assert not any("resume" in t or "stage failed" in t for t in hov)
    # guides only for highlighted runs
    ctx2 = panels.PanelCtx(app, TWO, ctx.views, {}, base.run_styles(TWO, ["hx_ts_mixaug"]))
    fig2 = panels.build("health", "learner", ctx2)
    assert {g["run"] for g in fig2["meta"]["lane"]["guides"]} == {"hx_ts_mixaug"}


def test_unplaced_events_listed(app):
    ctx = _ctx(app, ["hx_ts_mixaug"])
    placed, unplaced = lane.lane_events(ctx.views, ctx.runs, "step")
    # stage_fail "c86 · step -": at cycle 86's step
    sf = [e for e in placed if e["kind"] == "stage_fail"]
    assert len(sf) == 1 and sf[0]["by_cycle"] and sf[0]["cycle"] == 86
    assert sf[0]["x"] == cycle_x(ctx.views["hx_ts_mixaug"], "step")[86] == 174000
    # stage_fail "c- · step -" and the code change have no cycle: unplaced
    assert sorted(e["kind"] for e in unplaced) == ["code_change", "stage_fail"]
    fig = panels.build("health", "system", ctx)
    assert len(fig["meta"]["lane"]["unplaced"]) == 2
    ann = [a for a in fig["layout"]["annotations"] if a.get("name") == "lane-unplaced"]
    assert len(ann) == 1 and ann[0]["text"] == "unplaced (2)"
    assert "stage failed" in ann[0]["hovertext"] and "code change" in ann[0]["hovertext"]
    # x = cycle: the cycle is the place; still unplaced without one
    placed_c, unplaced_c = lane.lane_events(ctx.views, ctx.runs, "cycle")
    assert any(e["kind"] == "stage_fail" and e["x"] == 86 for e in placed_c)
    assert len(unplaced_c) == 2


def test_lane_synthetic_rules():
    """No lane on an empty figure or with nothing to show; a single figure
    shrinks its panel and moves paper-ref titles onto it."""
    tables = {"events": {"name": ["fork", "resume", "fresh"], "cycle": [3, None, None],
                         "step": [300, None, None], "ts": [1, 2, 3], "detail": ["", "", ""]},
              "cycles": {"cycle": [1, 2, 3], "step": [100, 200, 300]}}
    v = SimpleNamespace(tables=tables, episodes=[])
    placed, unplaced = lane.lane_events({"r": v}, ["r"], "step")
    assert [e["kind"] for e in placed] == ["fork"]
    assert [e["kind"] for e in unplaced] == ["resume"]          # 'fresh' is not a lane kind
    styles = base.run_styles(["r"], ["r"])
    fig = base.figure(x="step")
    fig["data"].append({"x": [100, 300], "y": [1, 2], "yaxis": "y",
                        "meta": {"role": "series", "run": "r"}})
    fig["layout"]["annotations"].append({"xref": "paper", "yref": "paper", "x": 0, "y": 1,
                                         "yanchor": "bottom", "text": "title"})
    lane.add_lane(fig, placed, unplaced, ["r"], styles)
    assert fig["layout"]["yaxis"]["domain"][1] < fig["layout"]["yaxis2"]["domain"][0]
    assert fig["layout"]["annotations"][0]["yref"] == "y domain"
    assert fig["meta"]["lane"]["gap"] == lane.LANE_TITLE_GAP_PX
    empty = panels.empty("nothing")
    assert lane.add_lane(empty, placed, unplaced, ["r"], styles) is empty
    assert "lane" not in empty["meta"]
    bare = base.figure(x="step")
    bare["data"].append({"x": [1], "y": [1], "meta": {"role": "series", "run": "r"}})
    lane.add_lane(bare, [], [], ["r"], styles)
    assert "lane" not in bare["meta"]

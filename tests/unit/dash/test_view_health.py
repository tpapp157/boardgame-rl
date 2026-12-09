"""The Health grid (views/health.py) on the fixture runs_root
(tests/fixtures/dash/runs), store in a tmp dir. CPU only."""

from pathlib import Path

import pytest

from bgrl.dash import panels, views
from bgrl.dash.figures import base
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.dash.views import health

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0
LANE_ROLES = ("event", "guide")          # the event lane's traces


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    views.load_all()
    a = DashApp(RUNS, resolve_scope("hexrailway"),
                store=Store(RUNS, "hexrailway", override=tmp_path_factory.mktemp("store")),
                clock=lambda: NOW)
    yield a


def _ctx(app, runs, **params):
    vs = {r: app.refresh(r) for r in runs}
    return panels.PanelCtx(app, runs, vs, params, base.run_styles(runs, runs))



def test_health_panels_present(app):
    ctx = _ctx(app, ["hx_ts_mixaug"])
    figs = {c: panels.build("health", c, ctx) for c in health.GRID}
    assert set(figs) == {"strength", "data", "learner", "value", "policy", "system"}
    for c, f in figs.items():
        assert not f["meta"].get("empty"), c
        assert f["data"], c
        assert f["layout"]["xaxis"]["range"], c                     # one shared x range
    ranges = {tuple(f["layout"]["xaxis"]["range"]) for f in figs.values()}
    assert len(ranges) == 1
    # expected sub-panels (one scale each)
    sc = {c: list(f["meta"]["scale"].values()) for c, f in figs.items()}
    assert "kl_x_target" in sc["learner"] and "key:ratio.p95" in sc["learner"]
    # System has batch size and sample reuse; Value has early / late BSS
    assert sc["system"] == ["rate:games_per_min", "key:perf.server.batch",
                            "key:value_presentations", "mb", "mb"]      # dedicated, shared
    assert sc["value"] == ["bss", "bss", "ev"]
    # 4 phases > 3: one sub-panel per phase, phase first in the title
    # ... then the newest checkpoint vs the previous one per N
    assert sc["policy"] == ["unit"] * 4 + ["tv"] * 4 + [
        f"anchor_score:prev:{n}p:learners_vs_prev" for n in (3, 4, 5)]
    pt = [a["text"] for a in figs["policy"]["layout"]["annotations"]
          if a.get("name") == "panel-title"]
    assert pt[0].startswith("auction") and "normalised entropy" in pt[0]
    assert {"prob", "unit", "count"} <= set(sc["data"])
    assert "per_seat_share" not in sc["data"]   # no per_seat_share key declared in the fixture
    # the headline score per N only (1 learner vs bots here); the bot
    # anchors and the Elo live on Strength
    assert sc["strength"] and all(s.endswith("learner_vs_bots") for s in sc["strength"])
    assert not any(s.startswith("elo_mini") for s in sc["strength"])
    # CI series (anchor dots, refit dots, their medians and bands) are never smoothed
    st = [tr for tr in figs["strength"]["data"] if tr["meta"]["role"] not in LANE_ROLES]
    assert {tr["meta"]["role"] for tr in st} == {"dots", "band", "median"}
    assert all(tr["meta"]["no_smooth"] for tr in st)
    assert any("error_y" in tr for tr in st if tr["meta"]["role"] == "dots")
    # logged lines may be smoothed by the page
    assert not any(tr["meta"]["no_smooth"] for tr in figs["learner"]["data"]
                   if tr["meta"]["role"] not in LANE_ROLES)
    # thresholds as out-of-bounds bands; chronic probe-KL episodes as tints
    shapes = figs["learner"]["layout"]["shapes"]
    # the threshold is a line; its tint covers only out-of-bounds x
    # ranges, or nothing when the series is out of bounds almost everywhere
    assert any(s.get("name") == "threshold" for s in shapes)
    assert not any(s["type"] == "rect" and s["xref"] == "paper" for s in shapes)
    # chronic episodes over > 80% of the range are not tinted; the
    # panel title says so instead
    titles = " ".join(a["text"] for a in figs["learner"]["layout"]["annotations"]
                      if a.get("name") == "panel-title")
    assert any(s["type"] == "rect" and s["xref"].startswith("x") for s in shapes) or \
        "above limit on" in titles or "alarm episode over" in titles
    sys_shapes = figs["system"]["layout"]["shapes"]
    assert any(s["type"] == "line" for s in sys_shapes)                         # spill line
    # probe KL is drawn as a multiple of kl_target (0.1): its band sits at 1.0
    kl = next(tr for tr in figs["learner"]["data"] if tr["yaxis"] == "y")
    raw = health.key_pts(ctx.views["hx_ts_mixaug"], "metrics.probe_kl_end")
    assert kl["y"][-1] == pytest.approx(raw[-1][2] / 0.1)
    # More health fold
    more = panels.build("health", "more", ctx)
    assert more["data"] and "loss" in more["meta"]["scale"].values()


def test_health_grid_payload_subtitles_and_status(app):
    ctx = _ctx(app, ["hx_ts_mixaug", "hx_v1_3p"])
    g = views.PAYLOADS[("health", "grid")](ctx)
    cells = {c["id"]: c for c in g["cells"]}
    assert list(cells) == list(health.GRID) + ["more"] and cells["more"]["more"]
    lrn = {ln["run"]: ln for ln in cells["learner"]["lines"]}
    mix = lrn["hx_ts_mixaug"]
    assert "× target" in mix["text"] and "kl_stop off" in mix["text"]
    # chronic SOFT episodes are shown, never red; beyond 3x the threshold they
    # stay amber as a standing violation (probe KL worst ~10x)
    assert mix["status"]["level"] == "warn" and "probe_kl_max" in mix["status"]["alarms"]
    assert mix["status"]["word"].startswith("standing violation, not noise: probe_kl_max")
    # the stage_fail episode is CLEARED: system is not red
    assert {ln["run"]: ln for ln in cells["system"]["lines"]}["hx_ts_mixaug"]["status"][
        "level"] == "ok"
    assert "Elo" in cells["strength"]["lines"][0]["text"]
    assert any("pooled" in n for n in g["notes"])


def test_health_x_cycle_and_two_runs(app):
    ctx = _ctx(app, ["hx_ts_mixaug", "hx_v1_3p"], x="cycle")
    f = panels.build("health", "data", ctx)
    assert f["meta"]["x"] == "cycle"
    assert {tr["meta"]["run"] for tr in f["data"]
            if tr["meta"]["role"] not in LANE_ROLES} == {"hx_ts_mixaug", "hx_v1_3p"}
    assert f["layout"]["showlegend"] is False        # runs: run bar + end labels
    # no Elo sub-panels on Health
    s = panels.build("health", "strength", ctx)
    assert not any(v.startswith("elo_mini") for v in s["meta"]["scale"].values())


def test_health_empty_cells(app):
    class V:                       # a run with nothing logged yet
        tables, strength, episodes = {}, {}, []
        meta = type("M", (), {"config": {}})()
    ctx = panels.PanelCtx(app, ["x"], {"x": V()}, {}, base.run_styles(["x"], ["x"]))
    for c in health.GRID:
        f = panels.build("health", c, ctx)
        assert f["meta"]["empty"]["why"], c
    assert "value job" in panels.build("health", "value", ctx)["meta"]["empty"]["next"]


def test_action_tv_and_trunc_by_n(app):
    v = app.refresh("hx_ts_mixaug")
    tv = health.action_tv(v)
    assert set(tv) == {"auction", "build", "initial_auction", "main"}
    assert all(0.0 <= p[2] <= 1.0 for pts in tv.values() for p in pts)
    tr = health._trunc(v, "step")
    assert set(tr) == {"3p", "4p", "5p"}                   # families merged per N (config)
    assert health.family_n(v)["3p_aug"] == 3


def test_seat_share_from_declared_label_kind(app):
    """The seat sub-panel draws only keys the game declared per_seat_share
    (GameHooks.dash labels); no key name is hard-coded."""
    import copy
    import dataclasses
    v = app.refresh("hx_ts_mixaug")
    t = copy.deepcopy(v.tables)
    cat = t["keys"]
    key = next(k for k, d in zip(cat["key"], cat["dims"])
               if k.startswith("game_diag.") and "family" in d)
    for i, k in enumerate(cat["key"]):
        if k == key:
            cat["scale"][i] = "per_seat_share"
    v2 = dataclasses.replace(v, tables=t)
    dev = health.seat_share(v2, "step")
    assert set(dev) == {"3p", "4p", "5p"}
    ctx = panels.PanelCtx(app, ["r"], {"r": v2}, {}, base.run_styles(["r"], ["r"]))
    assert "per_seat_share" in panels.build("health", "data", ctx)["meta"]["scale"].values()


# ---- status matrix, worst area, collapsed areas -----------------------------------------
def _payload(app, runs):
    from bgrl.dash.views import PAYLOADS
    return PAYLOADS[("health", "grid")](_ctx(app, runs))


def test_matrix_cells_and_reasons(app):
    g = _payload(app, ["hx_ts_mixaug", "hx_v1_3p"])
    m = g["matrix"]
    assert [a["id"] for a in m["areas"]] == ["strength", "data", "learner", "value", "policy",
                                             "system"]
    assert [r["run"] for r in m["rows"]] == ["hx_ts_mixaug", "hx_v1_3p"]
    for row in m["rows"]:
        assert set(row["cells"]) == {a["id"] for a in m["areas"]}
        for c in row["cells"].values():
            assert c["level"] in ("ok", "warn", "bad", "muted") and c["reason"]
            # one line, and never the same words twice
            assert "\n" not in c["reason"]
            words = c["reason"].split(" · ")
            assert len(words) == len(set(words)), c["reason"]
    learner = m["rows"][0]["cells"]["learner"]
    # ONE fact per cell (the worst sub-metric against its limit); the
    # standing-violation word and the rest are the detail / area subtitle
    assert learner["level"] == "warn" and learner["reason"].startswith("probe_kl_max ")
    assert "standing violation" in learner["detail"]
    assert m["rows"][0]["cells"]["system"]["reason"].endswith("games/min")   # ok -> first value
    assert m["rows"][0]["cells"]["system"]["detail"].endswith("MB")


def test_worst_area_default(app):
    g = _payload(app, ["hx_ts_mixaug", "hx_v1_3p"])
    # learner has chronic alarms on both runs
    assert g["matrix"]["worst"] == "learner"
    from bgrl.dash.views import health as H
    rows = [{"run": "a", "cells": {c: {"level": "ok", "alarms": []} for c in H.GRID}}]
    rows[0]["cells"]["policy"]["level"] = "warn"
    cells = [{"id": c, "title": c, "more": False,
              "lines": [{"text": "x", "status": rows[0]["cells"][c]}]} for c in H.GRID]

    class Ctx:
        runs = ["a"]
    assert H.matrix(Ctx(), cells)["worst"] == "policy"


def test_constant_area_collapsed(app):
    import copy
    import dataclasses
    g = _payload(app, ["hx_ts_mixaug", "hx_v1_3p"])
    by = {c["id"]: c for c in g["cells"]}
    # the median game length moves, so Data draws its charts
    assert by["data"]["collapsed"] is None
    # without the length series the rest of Data is constant: one OK line
    vs = {}
    for r in ["hx_ts_mixaug", "hx_v1_3p"]:
        v = app.refresh(r)
        t = copy.deepcopy(v.tables)
        d = t["dims"]
        keep = [i for i, k in enumerate(d["key"]) if k != "per_family.median_len"]
        t["dims"] = {c: [col[i] for i in keep] for c, col in d.items()}
        vs[r] = dataclasses.replace(v, tables=t, series=None)
    ctx = panels.PanelCtx(app, list(vs), vs, {}, base.run_styles(list(vs), list(vs)))
    data = health.area_collapse(ctx, "data")
    assert data and data["line"].startswith("All within bounds and constant: ")
    assert "resolved % 100%" in data["line"] and data["sparks"]
    # moving series (learner) or alarms never collapse
    assert by["learner"]["collapsed"] is None and by["system"]["collapsed"] is None

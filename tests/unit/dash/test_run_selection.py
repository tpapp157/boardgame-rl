"""One run-selection model (the view registry's group and arity),
the Runs table grouping / filter payload (also the run bar's "+ Add run"
list), and the x range (last N cycles) that panels.build applies to a
figure. Fixture runs_root, store in tmp. CPU only."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from bgrl.dash import views, xrange
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashCore
from bgrl.dash.store import Store
from bgrl.dash.views import runs as R
from bgrl.play.httpcore import HttpError

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "fixtures" / "dash" / "runs"
NOW = 1795400000.0
RUN_IDS = ["hx_ts_mixaug", "hx_v1_3p"]


@pytest.fixture(scope="module")
def core(tmp_path_factory):
    return DashCore(RUNS, resolve_scope("hexrailway"),
                    store=Store(RUNS, "hexrailway", override=tmp_path_factory.mktemp("store")),
                    clock=lambda: NOW)


# ---- the registry -------------------------------------------------------------------
def test_views_group_and_arity():
    """Every nav view has a group; the views that take runs say how many
    (Compare 2-4; Pick, Cycling, Gallery one; Health, Strength, Curves 1-4);
    Runs and Studies take none; the nav label is "Pick"."""
    by = {v.id: v for v in views.VIEWS}
    assert {g for g, _ in views.GROUPS} == {"monitor", "decide", "inspect"}
    assert [v.id for v in views.VIEWS if v.group == "monitor"] == \
        ["runs", "health", "strength", "cycling", "curves"]
    assert [v.id for v in views.VIEWS if v.group == "decide"] == ["pick", "compare"]
    assert [v.id for v in views.VIEWS if v.group == "inspect"] == ["studies", "gallery", "game"]
    assert all(v.group for v in views.VIEWS if v.nav)
    assert by["compare"].arity == (2, 4)
    for v in ("pick", "cycling", "gallery"):
        assert by[v].arity == (1, 1), v
    for v in ("health", "strength", "curves"):
        assert by[v].arity == (1, 4), v
    for v in ("runs", "studies", "run"):
        assert by[v].arity is None, v
    assert by["pick"].label == "Pick"
    js = {v["id"]: v for v in views.nav()}
    assert js["compare"]["arity"] == [2, 4] and js["runs"]["arity"] is None


# ---- Runs grouping and filter ------------------------------------------------------
def _facet(key, values, group="learner"):
    return SimpleNamespace(key=key, group=group, values=values)


def test_grouping_pure():
    runs = ["a1", "a2", "b1", "c1"]
    fs = [_facet("learner.lr", {"a1": "0.001", "a2": "0.001", "b1": "0.003", "c1": "0.001"})]
    sgs = [SimpleNamespace(label="a1 ×2", runs=["a1", "a2"])]
    g = R.grouping(runs, fs, sgs)
    assert [o["id"] for o in g["options"]] == ["seed", "f:learner.lr"]
    assert g["groups"]["seed"] == [{"label": "a1 ×2", "runs": ["a1", "a2"]},
                                   {"label": R.NO_SEED_GROUP, "runs": ["b1", "c1"]}]
    # groups in the order the runs come (the table's sort), every run once
    assert g["groups"]["f:learner.lr"] == [{"label": "0.001", "runs": ["a1", "a2", "c1"]},
                                           {"label": "0.003", "runs": ["b1"]}]
    assert g["of_run"]["b1"] == {"seed": R.NO_SEED_GROUP, "f:learner.lr": "0.003"}
    # no replicates: no seed option
    assert [o["id"] for o in R.grouping(runs, fs, [])["options"]] == ["f:learner.lr"]
    s = R.search_text("run_a", {"learner.lr": "0.001"}, "run_a ×2", None, ["side_a"], "extra")
    assert "run_a" in s and "0.001" in s and "side_a" in s and "extra" in s and s == s.lower()


def test_runs_grouping_payload(core):
    """/api/view/runs/table carries the grouping options (seed group when
    replicates exist, one per differing facet), the groups of each option
    covering every row once, and each row's group labels and filter text;
    the run bar payload carries the same options and per-run search text."""
    t = core.get("/api/view/runs/table")
    rows = {r["run"]: r for r in t["rows"]}
    assert set(rows) == set(RUN_IDS)
    g = t["grouping"]
    ids = [o["id"] for o in g["options"]]
    assert ids == (["seed"] if t["seed_groups"] else []) + ["f:" + k for k in t["variations"]]
    assert ids, "the fixture runs differ in at least one facet"
    for o in g["options"]:
        assert o["label"] and o["group_label"]
        grouped = [r for grp in g["groups"][o["id"]] for r in grp["runs"]]
        assert sorted(grouped) == sorted(rows), o["id"]          # every row once
        for grp in g["groups"][o["id"]]:
            for r in grp["runs"]:
                assert rows[r]["groups"][o["id"]] == grp["label"]
    for r, row in rows.items():
        assert row["search"].startswith(r.lower())
        for k in t["variations"]:                     # facet values are searchable
            assert row["variations"][k].rstrip(" *").lower() in row["search"]
    bar = core.get("/api/view/runs/bar?sel=" + RUN_IDS[0])
    assert [o["id"] for o in bar["grouping"]["options"]] == ids
    for r in bar["runs"]:
        assert r["search"].startswith(r["run"].lower())
        assert set(r["groups"]) == set(ids)
        assert r["facet_text"]


# ---- x range -----------------------------------------------------------------------
def _view(cycles, steps):
    return SimpleNamespace(tables={"cycles": {"cycle": cycles, "step": steps}})


def test_x_window_lead_run():
    vs = {"a": _view(list(range(10)), [100 * i for i in range(10)]),
          "b": _view(list(range(5)), [100 * i for i in range(5)])}
    # the run reaching furthest sets the window: its last 3 cycles
    assert xrange.window(vs, ["b", "a"], 3, "cycle") == (7.0, 9.0)
    assert xrange.window(vs, ["a", "b"], 3, "step") == (700.0, 900.0)
    assert xrange.window(vs, ["a"], 10, "cycle") is None             # not longer than N
    assert xrange.parse("") is None and xrange.parse("all") is None
    assert xrange.parse("20") == 20
    with pytest.raises(HttpError):
        xrange.parse("-3")


def test_x_clip_drops_points_and_sets_range():
    fig = {"data": [
        {"type": "scatter", "x": [1, 5, 8, 9], "y": [1, 2, 3, 4], "customdata": [[1], [2], [3], [4]],
         "error_y": {"array": [0.1, 0.2, 0.3, 0.4]}, "meta": {"run": "a"}},
        {"type": "scatter", "x": [0, 9], "y": [1, 1], "meta": {"run": None}},     # a reference line
        {"type": "heatmap", "x": [0, 1], "z": [[1, 2]], "meta": {"run": "a"}},
        {"type": "scatter", "x": [2, 8], "y": [0, 0], "xaxis": "x2", "meta": {"run": "b"}}],
        "layout": {"xaxis": {}}, "meta": {}}
    out = xrange.clip(fig, 7.0, 9.0)
    a = out["data"][0]
    assert a["x"] == [8, 9] and a["y"] == [3, 4] and a["customdata"] == [[3], [4]]
    assert a["error_y"]["array"] == [0.3, 0.4]
    assert out["data"][1]["x"] == [0, 9]                     # not a run's: the range clips it
    assert out["data"][2]["x"] == [0, 1]                     # heatmaps untouched
    assert out["data"][3]["x"] == [8]
    for ax in ("xaxis", "xaxis2"):
        lo, hi = out["layout"][ax]["range"]
        assert lo < 7.0 < 9.0 < hi and out["layout"][ax]["autorange"] is False
    assert out["meta"]["x_window"] == {"lo": 7.0, "hi": 9.0, "clipped": True}


def test_x_range_figure_route(core):
    """?xr=N on a figure: every run's points lie in the lead run's last N
    cycles; without it the figure is unchanged."""
    q = f"runs={','.join(RUN_IDS)}&key=games&x=cycle"
    full = core.get("/api/figure/curves/key?" + q)
    xs = [x for tr in full["data"] if (tr.get("meta") or {}).get("run") for x in tr["x"]]
    assert xs and "x_window" not in full["meta"]
    cut = core.get("/api/figure/curves/key?" + q + "&xr=2")
    w = cut["meta"]["x_window"]
    kept = [x for tr in cut["data"] if (tr.get("meta") or {}).get("run") for x in tr["x"]]
    assert kept and all(x >= w["lo"] for x in kept) and len(kept) < len(xs)
    assert w["hi"] == max(xs)
    assert cut["layout"]["xaxis"]["range"][0] < w["lo"]
    with pytest.raises(HttpError):
        core.get("/api/figure/curves/key?" + q + "&xr=x")

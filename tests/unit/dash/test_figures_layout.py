"""Figure layout rules: size hints instead of fixed heights, a grid
for many panels, no legend on multiples (an encoding key instead), right-
margin labels that stack instead of colliding, threshold shading only where
the series is out of bounds, tight ranges for constant series, and every
view panel of the fixture runs_root following them."""

from pathlib import Path

import pytest

from bgrl.dash import panels
from bgrl.dash.figures import base, layout, multiples, series
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashCore
from bgrl.dash.store import Store
from bgrl.play.httpcore import HttpError

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "tests" / "fixtures" / "dash" / "runs"
NOW = 1795400000.0


def _panel(i: int, scale: str = "s", n: int = 6) -> dict:
    st = base.run_styles(["a", "b"], ["a", "b"])
    f = base.figure(y_title="score", scale=scale)
    for r in ("a", "b"):
        series.dots_ci(f, style=st[r], x=list(range(n)), y=[i + k * 0.1 for k in range(n)],
                       lo=[i] * n, hi=[i + 1] * n, scale=scale)
    return f


# ---- size hints -------------------------------------------------------------------
def test_size_hints_no_fixed_height():
    f = base.figure()
    assert "height" not in f["layout"] and f["meta"]["size"]["kind"] == "single"
    s = f["meta"]["size"]
    assert layout.height_for(s, 1400) == s["max_h"]           # clamp at the top
    assert layout.height_for(s, 300) == s["min_h"]            # ... and the bottom
    assert layout.height_for(s, 720) == round(720 / s["aspect"])
    assert base.figure(height=300)["meta"]["size"]["min_h"] == 300
    m = multiples.combine([_panel(0, "s0"), _panel(1, "s1")], panel_height=150)
    g = m["meta"]["size"]
    assert "height" not in m["layout"] and g["kind"] == "grid" and g["panel_min_h"] == 150
    assert layout.height_for(g, 1000) > layout.height_for(g, 400) >= 2 * 150


# ---- grid, legends, keys -----------------------------------------------------------
def test_grid_for_many_panels():
    figs = [_panel(i, f"anchor{i}") for i in range(11)]
    m = multiples.combine(figs, titles=[f"anchor {i}" for i in range(11)])
    assert m["meta"]["grid"]["rows"] * m["meta"]["grid"]["cols"] >= 11
    assert (m["meta"]["grid"]["rows"], m["meta"]["grid"]["cols"]) == (4, 3)
    assert m["meta"]["size"]["cols"] == 3
    # 3 distinct x domains (columns), x axes shared, each panel titled once
    doms = {tuple(m["layout"][f"xaxis{'' if i == 0 else i + 1}"]["domain"]) for i in range(11)}
    assert len(doms) == 3
    assert all(m["layout"][f"xaxis{i + 1}"]["matches"] == "x" for i in range(1, 11))
    titles = [a["text"] for a in m["layout"]["annotations"] if a.get("name") == "panel-title"]
    assert titles == [f"anchor {i}" for i in range(11)]
    # 'score' is the same on every panel of the grid: no rotated y titles
    assert not any((m["layout"][k].get("title") or {}).get("text")
                   for k in m["layout"] if k.startswith("yaxis"))
    # different scales -> y not shared; one scale -> shared across the grid
    assert "matches" not in m["layout"]["yaxis2"]
    # similar ranges: the range guard keeps panels whose data would fill < 25%
    # of the shared span apart (test_alt_tables_and_y_ranges.py)
    one = multiples.combine([_panel(0, "same") for _i in range(6)])
    assert one["meta"]["grid"]["shared_y"] == "all" and one["layout"]["yaxis6"]["matches"] == "y"
    # a long title wraps to 2 lines, then a middle ellipsis (full text on hover),
    # never into the next column and never cut at its tail
    long = multiples.combine([_panel(i, f"s{i}") for i in range(6)],
                             titles=["x" * 199 + "Z"] * 6)
    ann = next(a for a in long["layout"]["annotations"] if a.get("name") == "panel-title")
    assert "…" in ann["text"] and ann["text"].count("<br>") == 1
    assert ann["text"].endswith("Z") and ann["hovertext"] == "x" * 199 + "Z"
    # up to 4 panels: one column
    assert multiples.combine([_panel(i, f"s{i}") for i in range(4)])["meta"]["grid"]["cols"] == 1


def test_no_legend_on_multiples():
    m = multiples.combine([_panel(0, "a"), _panel(1, "b")])
    assert m["layout"]["showlegend"] is False
    assert not any(tr.get("showlegend") for tr in m["data"])


def test_encoding_key_present():
    st = base.run_styles(["a"], ["a"])["a"]
    f = base.figure(scale="k")
    series.rolling_band(f, style=st, x=[0, 1, 2], y=[1, 2, 3], scale="k")
    series.dots_ci(f, style=st, x=[0, 1, 2], y=[1, 2, 3], lo=[0, 1, 2], hi=[2, 3, 4], scale="k")
    marks = {e["mark"]: e["label"] for e in f["meta"]["encoding"]}
    assert set(marks) == {"line", "band", "dot"} and "95% CI" in marks["dot"]
    m = multiples.combine([f, _panel(0, "z")])
    assert len(m["meta"]["encoding"]) == 3                    # merged, de-duplicated
    with pytest.raises(ValueError):
        layout.add_key(f, "sparkle", "nope")


def test_single_chart_no_run_legend_but_end_labels():
    st = base.run_styles(["a", "b"], ["a", "b"])
    f = base.figure(scale="k")
    series.line(f, style=st["a"], x=[0, 1, 2], y=[1.0, 2.0, 3.0], scale="k")
    series.line(f, style=st["b"], x=[0, 1, 2], y=[1.0, 2.0, 3.01], scale="k")
    base.finalize(f, st)
    assert f["layout"]["showlegend"] is False
    ends = [a for a in f["layout"]["annotations"] if a.get("name") == "end-label"]
    assert sorted(a["text"] for a in ends) == ["a", "b"]
    assert abs(ends[0]["ay"] - ends[1]["ay"]) > 0.01         # nudged apart, not on top
    # a non-run entry (a phase) may keep its legend, top right, never below the axis
    f.setdefault("data", []).append({"type": "scatter", "x": [0], "y": [1], "name": "phase",
                                     "showlegend": True, "meta": {"run": None, "role": "ref"}})
    base.legend_rules(f)
    assert f["layout"]["showlegend"] is True and f["layout"]["legend"]["y"] >= 1


# ---- labels -----------------------------------------------------------------------
def test_label_collision_stacks():
    # two anchors 5 Elo apart on a 0..600 axis, 150 px plot: 5 Elo ~ 1.25 px
    ys = layout.place_labels([533.0, 528.0], 0.0, 600.0, plot_px=150)
    gap = layout.LABEL_GAP_PX * 600.0 / 150
    assert abs(ys[0] - ys[1]) >= gap - 1e-9
    assert ys[0] > ys[1]                                     # order kept
    assert abs(ys[1] - 528.0) < 1e-9                         # the lower one stays put
    # a stack that would leave the range is pushed back inside
    top = layout.place_labels([599.0, 598.0, 597.0], 0.0, 600.0, plot_px=150)
    assert max(top) <= 600.0 + 1e-9 and min(top) < 597.0
    # far-apart labels do not move
    assert layout.place_labels([10.0, 500.0], 0.0, 600.0, plot_px=150) == [10.0, 500.0]


def test_margin_labels_with_leaders():
    st = base.run_styles(["a"], ["a"])["a"]
    f = base.figure(scale="k")
    series.line(f, style=st, x=[0, 1], y=[0.0, 600.0], scale="k")
    layout.queue_label(f, 533.0, "bot:clock +533")
    layout.queue_label(f, 528.0, "bot:investor +528")
    base.finalize(f, None)
    labs = [a for a in f["layout"]["annotations"] if a.get("name") == "margin-label"]
    assert len(labs) == 2 and all(a["xref"] == "paper" and a["x"] == 1 for a in labs)
    assert all(a["showarrow"] and a["ayref"] == "y" for a in labs)   # leader to the value
    assert abs(labs[0]["ay"] - labs[1]["ay"]) > 5
    assert f["layout"]["margin"]["r"] >= 24 + 10 * len("bot:investor +528") * 0.6 - 1
    assert "labels_pending" not in f["meta"]


# ---- thresholds and ranges ---------------------------------------------------------
def test_threshold_shading_segments_and_mostly_out():
    st = base.run_styles(["r"], ["r"])["r"]
    f = base.figure(scale="kl")
    series.line(f, style=st, x=[0, 10, 20, 30, 40, 50], y=[0.0, 0.5, 0.6, 0.0, 0.0, 0.7],
                scale="kl")
    info = series.threshold_band(f, threshold=0.1, op=">", label="limit 0.1")
    rects = [s for s in f["layout"]["shapes"] if s.get("name") == "out-of-bounds"]
    assert [(r["x0"], r["x1"]) for r in rects] == [(5.0, 25.0), (45.0, 55.0)]
    assert info["note"] is None and info["frac_out"] == pytest.approx(0.5)
    # out of bounds on > 80% of points: line only, and a note says so
    g = base.figure(scale="kl")
    series.line(g, style=st, x=list(range(25)), y=[0.5] * 23 + [0.0, 0.0], scale="kl")
    info = series.threshold_band(g, threshold=0.1, op=">", label="limit")
    assert not [s for s in g["layout"]["shapes"] if s.get("name") == "out-of-bounds"]
    assert [s["name"] for s in g["layout"]["shapes"]] == ["threshold"]
    assert info["note"] == "above limit on 92% of points"
    assert "above limit on 92% of points" in g["meta"]["notes"]
    below = base.figure(scale="kl")
    series.line(below, style=st, x=[0, 1, 2], y=[0.0, 0.0, 0.0], scale="kl")
    assert series.threshold_band(below, threshold=0.1, op="<")["note"].startswith("below")


def test_constant_series_range():
    st = base.run_styles(["r"], ["r"])["r"]
    f = base.figure(scale="frac")
    series.line(f, style=st, x=[0, 1, 2, 3], y=[1.0, 1.0, 1.0, 1.0], scale="frac")
    base.finalize(f, None, fmt_value=lambda v: f"{v:.0%}")
    lo, hi = f["layout"]["yaxis"]["range"]
    assert lo == pytest.approx(0.9) and hi == pytest.approx(1.1)
    assert f["meta"]["notes"] == ["constant at 100%"]
    assert layout.tight_range([0.0, 0.0])[0] == [-1e-3, 1e-3]
    assert layout.tight_range([1.0, 2.0]) is None            # a varying series: autorange


# ---- every view panel of the fixture follows the rules ----------------------------
@pytest.fixture(scope="module")
def core(tmp_path_factory):
    return DashCore(RUNS, resolve_scope("hexrailway"),
                    store=Store(RUNS, "hexrailway", override=tmp_path_factory.mktemp("store")),
                    clock=lambda: NOW)


def test_view_panels_follow_layout_rules(core):
    runs = ",".join(core.get("/api/status")["runs"])
    keys = core.get(f"/api/view/curves/keys?runs={runs}")
    some = [e["key"] for g in keys["groups"] for e in g["keys"]][:3]
    n = 0
    for (view, name) in sorted(panels.PANELS):
        for q in (f"?runs={runs}", *(f"?runs={runs}&key={k}" for k in some)):
            try:
                fig = core.get(f"/api/figure/{view}/{name}{q}")
            except HttpError:
                continue
            where = f"{view}/{name}{q}"
            assert "height" not in fig["layout"], where
            if fig["meta"].get("empty"):
                continue
            n += 1
            assert fig["meta"].get("size", {}).get("kind") in ("single", "grid", "rows"), where
            assert "labels_pending" not in fig["meta"], where
            n_y = sum(1 for k in fig["layout"] if k.startswith("yaxis"))
            if n_y > 1:                                          # multiples: no legend
                assert fig["layout"]["showlegend"] is False, where
            # runs never in a legend
            assert not any(tr.get("showlegend") and (tr.get("meta") or {}).get("run")
                           for tr in fig["data"]), where
    assert n >= 8

"""Rules of the figure engine: one label pass per panel (run end labels and
reference labels in the right gutter, never mid-plot), dash keyed by the
split value (facets above 3 values), titles with the varying part first
and never tail-truncated, the anchor grid's rows / columns, one shared x
range per page, tints not stacking or filling a panel, log axes for the
x-target ratios, thin marks past 2 runs, x-unified hover. CPU only."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from bgrl.dash import panels, views
from bgrl.dash import decl as D
from bgrl.dash.figures import base, layout, multiples, series
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.dash.views import curves as C
from bgrl.dash.views import health as HV
from bgrl.dash.views import strength as S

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


def _labels(fig, names=("end-label", "margin-label")):
    return [a for a in fig["layout"]["annotations"] if a.get("name") in names]


def _boxes_px(fig, plot_px):
    """Label boxes (top, bottom) in px of a single-axis figure, for its plot
    height plot_px, from the label positions (ay) and the axis' range."""
    vals = [a["y"] for a in _labels(fig)] + [a["ay"] for a in _labels(fig)]
    vals += list(layout.axis_values(fig, "y", roles=("series", "dots", "median", "band")))
    lo, hi = min(vals), max(vals)
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    out = []
    for a in _labels(fig):
        c = (a["ay"] - lo) / (hi - lo) * plot_px
        out.append((c - layout.LABEL_GAP_PX / 2 + 0.5, c + layout.LABEL_GAP_PX / 2 - 0.5,
                    a["text"]))
    return out


# ---- labels -----------------------------------------------------------------------------
def test_labels_no_overlap():
    """Runs and thresholds ending at the same y: one pass places them all
    apart, in the gutter, and the gutter holds the longest label."""
    st = base.run_styles(["run_alpha", "run_beta", "run_gamma"],
                         ["run_alpha", "run_beta", "run_gamma"])
    f = base.figure(scale="k")
    for r in ("run_alpha", "run_beta", "run_gamma"):
        series.line(f, style=st[r], x=[0, 10, 20], y=[0.0, 1.0, 2.0], scale="k")
    layout.queue_label(f, 2.0, "a_long_threshold_name_max")
    layout.queue_label(f, 2.0, "reference")
    base.finalize(f, st)
    labs = _labels(f)
    assert sorted(a["text"] for a in labs) == ["a_long_threshold_name_max", "reference",
                                               "run_alpha", "run_beta", "run_gamma"]
    # every label in the gutter (right of the plot edge, with a leader to its value)
    assert all(a["xref"] == "paper" and a["x"] == 1 and a["xanchor"] == "left"
               and a["showarrow"] and a["ax"] == layout.LEADER_PX for a in labs)
    boxes = sorted(_boxes_px(f, layout.min_plot_px(f["meta"]["size"])))
    for (t0, b0, _), (t1, b1, _) in zip(boxes, boxes[1:]):
        assert b0 <= t1, (boxes,)                                   # disjoint
    longest = max(layout.label_px(a["text"]) for a in labs)
    assert f["layout"]["margin"]["r"] >= layout.LEADER_PX + longest   # inside the gutter
    assert f["meta"]["gutter_px"] == f["layout"]["margin"]["r"]
    # the end label is the run only, never "run · split value"
    assert not any(" · " in a["text"] for a in labs)


def test_labels_inside_grid_gutter():
    """In a grid the column gap holds the widest gutter; a narrow grid drops
    to fewer columns."""
    st = base.run_styles(["a_run_with_a_long_name", "b"], ["a_run_with_a_long_name", "b"])
    figs = []
    for i in range(9):
        f = base.figure(scale=f"s{i}")
        for r in st:
            series.line(f, style=st[r], x=[0, 1, 2], y=[0.0, 1.0, 2.0 + i], scale=f"s{i}")
        figs.append(base.finalize(f, st))
    m = multiples.combine(figs)
    g = m["meta"]["gutter_px"]
    cols = m["meta"]["grid"]["cols"]
    assert cols < 3                                       # 3 columns would be too narrow
    xa, xb = m["layout"]["xaxis"]["domain"], m["layout"]["xaxis2"]["domain"]
    gap_px = (xb[0] - xa[1]) * multiples.MIN_GRID_PX
    assert gap_px >= g - 1e-6                             # the next column starts past it


def test_one_run_has_no_end_labels():
    st = base.run_styles(["solo"], ["solo"])
    f = base.figure(scale="k")
    series.line(f, style=st["solo"], x=[0, 1, 2], y=[1.0, 2.0, 3.0], scale="k")
    base.finalize(f, st)
    assert not _labels(f, ("end-label",))


def test_no_mid_plot_label_for_fork_parent():
    """A parent ending mid-plot is never labelled at its end inside the
    plot: in the gutter if its slot is free, else not at all (run bar)."""
    st = base.run_styles(["parent", "child"], ["parent", "child"])
    f = base.figure(scale="k")
    series.line(f, style=st["parent"], x=[0, 50, 100], y=[0.0, 1.0, 2.0], scale="k")
    series.line(f, style=st["child"], x=[100, 150, 200], y=[2.0, 3.0, 10.0], scale="k")
    base.finalize(f, st)
    ends = _labels(f, ("end-label",))
    assert all(a["xref"] == "paper" and a["x"] == 1 for a in ends)   # never at x = 100
    assert {a["text"] for a in ends} == {"parent", "child"}          # free slot: labelled
    # the parent's slot taken by a threshold label: left to the run bar
    g = base.figure(scale="k")
    series.line(g, style=st["parent"], x=[0, 50, 100], y=[0.0, 1.0, 2.0], scale="k")
    series.line(g, style=st["child"], x=[100, 150, 200], y=[2.0, 3.0, 10.0], scale="k")
    layout.queue_label(g, 2.0, "limit")
    base.finalize(g, st)
    assert {a["text"] for a in _labels(g, ("end-label",))} == {"child"}
    assert g["meta"]["unlabelled"] == ["parent"]
    assert all(a["xref"] == "paper" for a in _labels(g))


# ---- dash by value, facets -----------------------------------------------------------------
def test_dash_by_value_stable_across_runs(app):
    assert layout.dash_map(["5p", "3p"]) == {"3p": "solid", "5p": "dash"}
    assert layout.dash_map(["10p", "3p", "4p"]) == {"3p": "solid", "4p": "dash", "10p": "dot"}
    # Health: a split with <= 3 levels shares the sub-panel, same level ->
    # same dash in both runs, colour = run (the data truncated share per N)
    ctx = _ctx(app, TWO)
    sub = next(s for s in HV.CELLS["data"].subs(ctx) if s.title.startswith("truncated"))
    f = HV._sub_figure(ctx, sub, "step")
    by_level: dict = {}
    for tr in f["data"]:
        if tr["meta"]["role"] == "series":
            by_level.setdefault(tr["meta"]["split"], set()).add(tr["line"]["dash"])
            assert tr["line"]["color"] == ctx.styles[tr["meta"]["run"]].colour
    assert by_level["3p"] == {"solid"} and all(len(d) == 1 for d in by_level.values())
    assert {e["label"] for e in f["meta"]["encoding"]} >= {"3p", "4p", "5p"}


def test_split_over_3_facets(app):
    with pytest.raises(ValueError):
        layout.dash_map(["a", "b", "c", "d"])
    assert layout.needs_facets(["a", "b", "c", "d"]) and not layout.needs_facets(["a", "b", "c"])
    ctx = _ctx(app, TWO)
    subs = HV.split_levels(ctx, HV.CELLS["policy"].subs(ctx), "step")
    ent = [s.title for s in subs if s.scale == "unit"]
    assert ent == [f"{ph} · normalised entropy per phase"
                   for ph in ("auction", "build", "initial_auction", "main")]
    f = panels.build("health", "policy", ctx)
    assert {tr["line"]["dash"] for tr in f["data"] if tr["meta"]["role"] == "series"} == {"solid"}


def test_game_panel_no_run_legend(app):
    from fixtures.dash.decl_game import DASH
    for g in ("hexrailway.game3:GAME_V3", "hexrailway.game:GAME"):
        D.set_decl(g, D.from_hooks(g, SimpleNamespace(dash=DASH)))
    app.decls.clear() if hasattr(app.decls, "clear") else None
    ctx = _ctx(app, TWO, id="seat_fair")
    f = panels.build("game", "panel", ctx)
    assert not f["layout"]["showlegend"] and not any(t.get("showlegend") for t in f["data"])
    dash = {(t["meta"]["split"], t["line"]["dash"]) for t in f["data"]}
    assert dash == {("3p", "solid"), ("4p", "dash"), ("5p", "dot")}


# ---- titles -------------------------------------------------------------------------------
def test_title_varying_part_first(app):
    assert S.cell_title({"label": "bot:clock", "mixed": False}, "3p", None) == "3p · bot:clock"
    # wrap to 2 lines, then a middle ellipsis; never cut at the tail
    t, n, full = layout.wrap_title("bot:clock · bots vs learners · 5p", 20)
    assert n == 2 and full is None and t.endswith("5p") and "<br>" in t
    t, n, full = layout.wrap_title("x" * 99 + "TAIL", 20)
    assert n == 2 and "…" in t and t.endswith("TAIL") and full == "x" * 99 + "TAIL"
    assert layout.wrap_title("short", 20) == ("short", 1, None)
    # a long head before ' · ': one ellipsis in the head, the tail line whole
    long_ = "pooled N (normalised by mirror E[1/N]) · learner among bots"
    t, n, full = layout.wrap_title(long_, 22)
    assert n == 2 and t.count("…") == 1 and t.endswith("<br>learner among bots")
    assert all(len(p) <= 22 for p in t.split("<br>")) and full == long_
    # curves facets: the split value first
    t = C._tables if hasattr(C, "_tables") else None
    ctx = _ctx(app, ["hx_ts_mixaug"], key="per_family.games", split="family")
    f = C.chart(ctx)
    titles = [a["text"] for a in f["layout"]["annotations"] if a.get("name") == "panel-title"]
    assert titles and all(tt.split(" · ")[1] == "family" for tt in titles)


def test_anchor_grid_rows_cols(app):
    ctx = _ctx(app, ["hx_ts_mixaug"])
    g = S.anchor_grid(ctx)
    # rows = anchor, then the pooled series as a "mixed N" row; cols = N only
    assert [(r["anchor"], r["mixed"]) for r in g["rows"]] == \
        [("bot:clock", False), ("bot:investor", False), ("bots", True)]
    # 4p: bot:clock 4p has a cycle with a score of exactly 0, which counts, so it
    # is not at its ceiling
    assert g["cols"] == ["3p", "4p", "5p"]
    mixed_r = len(g["rows"]) - 1
    assert set(c for (r, c) in g["cells"] if r == mixed_r) == {0}
    # the shared design string is said once (card header), not per panel
    assert "bots vs learners" in g["header"]
    f = panels.build("strength", "anchors", ctx)
    assert not any("bots vs learners" in t for t in f["meta"]["titles"])
    assert f["meta"]["titles"][0] == "3p · bot:clock"
    assert any(t.startswith("pooled N") for t in f["meta"]["titles"])


# ---- sizing -------------------------------------------------------------------------------
def test_shared_x_range_on_page(app):
    ctx = _ctx(app, TWO)
    want = HV.x_range(ctx, "step")
    assert want
    figs = [panels.build("health", c, ctx) for c in HV.GRID]
    figs += [panels.build("strength", p, ctx) for p in ("elo", "anchors")]
    for f in figs:
        for k, v in f["layout"].items():
            if k.startswith("xaxis") and v.get("visible", True) and "range" in v:
                assert v["range"] == want, k
    # Curves: every chart of a page gets the same x range and plot edges,
    # whatever key it draws (fork offsets included)
    a = C.chart(_ctx(app, TWO, key="ratio.p95"))
    b = C.chart(_ctx(app, TWO, key="per_family.resolved", split="family"))
    assert a["layout"]["xaxis"]["range"] == b["layout"]["xaxis"]["range"]
    assert a["layout"]["margin"]["l"] == b["layout"]["margin"]["l"]
    assert a["layout"]["margin"]["r"] == b["layout"]["margin"]["r"]


def test_ratio_panels_log_by_default(app):
    f = panels.build("health", "learner", _ctx(app, TWO))
    assert f["layout"]["yaxis"]["type"] == "log" and f["meta"]["yscale"] == "log"
    assert f["layout"]["yaxis2"]["type"] == "log"
    assert f["layout"]["yaxis3"]["type"] == "log"               # ratio p05
    assert f["layout"]["yaxis4"].get("type") != "log"           # sign agreement: linear
    lin = panels.build("health", "learner", _ctx(app, TWO, ys="linear"))
    assert lin["layout"]["yaxis"].get("type") != "log"
    clip = panels.build("health", "learner", _ctx(app, TWO, ys="clip"))
    assert clip["meta"]["yscale"] == "clip"
    with pytest.raises(Exception):
        panels.build("health", "learner", _ctx(app, TWO, ys="bogus"))
    g = views.PAYLOADS[("health", "grid")](_ctx(app, TWO))
    assert g["ratio_areas"] == ["learner"] and g["yscales"][0] == "log"
    for ax in ("yaxis", "yaxis2"):                  # labelled log ticks, >= 2 per panel
        assert len(f["layout"][ax]["tickvals"]) >= 2


def test_log_ticks_label_several_values():
    assert layout.log_ticks([1.3, 3.5]) == [1.5, 2.0, 3.0]          # inside one decade
    assert layout.log_ticks([0.6, 150]) == [1.0, 10.0, 100.0]       # decades
    assert layout.log_ticks([0.9, 12]) == [1.0, 2.0, 5.0, 10.0]     # 1-2-5
    t = layout.log_ticks([1.02, 1.1])
    assert t and len(t) <= layout.LOG_TICKS_MAX
    assert layout.log_ticks([0.0, -1.0]) is None


def test_thin_marks_past_two_runs():
    runs = ["a", "b", "c"]
    st = base.run_styles(runs, runs)
    f = base.figure(scale="k")
    for r in runs:
        series.dots_ci(f, style=st[r], x=[0, 1], y=[1.0, 2.0], lo=[0.5, 1.5], hi=[1.5, 2.5],
                       scale="k")
    base.finalize(f, st)
    dots = [t for t in f["data"] if t["meta"]["role"] == "dots"]
    assert all(t["marker"]["size"] < 8 and t["marker"]["line"]["width"] == 0 for t in dots)
    assert all(t["error_y"]["thickness"] == 1 for t in dots)
    two = base.figure(scale="k")
    for r in runs[:2]:
        series.dots_ci(two, style=st[r], x=[0, 1], y=[1.0, 2.0], scale="k")
    base.finalize(two, st)
    assert all(t["marker"]["size"] == 8 for t in two["data"])


# ---- tint ----------------------------------------------------------------------------------
def test_tint_union_and_dropped_over_80():
    st = base.run_styles(["r"], ["r"])["r"]
    f = base.figure(scale="k")
    series.line(f, style=st, x=[0, 100], y=[0.0, 1.0], scale="k")
    # two runs' overlapping spans: drawn once, as disjoint pieces
    info = series.episode_tints(f, [{"x0": 10, "x1": 30, "tier": "soft"},
                                    {"x0": 20, "x1": 40, "tier": "soft"},
                                    {"x0": 25, "x1": 35, "tier": "hard"}], x_range=[0, 100])
    rects = [s for s in f["layout"]["shapes"] if s.get("name") == "episode"]
    assert [(r["x0"], r["x1"]) for r in rects] == [(10, 25), (25, 35), (35, 40)]
    assert info["frac"] == pytest.approx(0.3) and info["note"] is None
    g = base.figure(scale="k")
    series.line(g, style=st, x=[0, 100], y=[0.0, 1.0], scale="k")
    info = series.episode_tints(g, [{"x0": 0, "x1": 90, "tier": "soft"}], x_range=[0, 100])
    assert not g["layout"]["shapes"] and info["note"] == "alarm episode over 90% of the range"
    assert info["note"] in g["meta"]["notes"]


# ---- hover --------------------------------------------------------------------------------
def test_hover_x_unified_with_header(app):
    f = panels.build("health", "learner", _ctx(app, TWO))
    assert f["layout"]["hovermode"] == "x unified"
    assert f["layout"]["xaxis"]["unifiedhovertitle"]["text"].startswith("probe KL")
    assert "step %{x" in f["layout"]["xaxis"]["unifiedhovertitle"]["text"]
    assert base.theme.plotly_template()["layout"]["xaxis"]["showspikes"] is True
    c = C.chart(_ctx(app, TWO, key="ratio.p95", x="cycle"))
    assert c["layout"]["hovermode"] == "x unified"
    assert c["layout"]["xaxis"]["unifiedhovertitle"]["text"].endswith("cycle %{x}")

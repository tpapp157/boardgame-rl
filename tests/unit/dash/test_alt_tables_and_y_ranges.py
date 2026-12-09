"""Data-table text alternatives for the caterpillar and the anchor dot plot
(meta.alt_table), the instability bar's text, ?narrow=1 honoured by view
payloads as well as figures, and the guard that splits a shared y range. The
page side is checked in the browser tests (tests/browser). CPU only."""

import http.client
import json
import re
from pathlib import Path

from bgrl.dash import panels
from bgrl.dash import views as dash_views
from bgrl.dash.figures import base, multiples
from bgrl.dash.figures.caterpillar import caterpillar
from bgrl.dash.figures.dotplot import anchor_dots
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import STATIC_DIR, DashApp
from bgrl.dash.store import Store

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0


def _rows(n, tied):
    return [{"rank": i + 1, "id": f"r/{i}", "step_text": f"{i}k", "elo_v": 800 - 15 * i,
             "lo_v": 780 - 15 * i, "hi_v": 820 - 15 * i, "bound": None, "tied": i < tied}
            for i in range(n)]


def test_alt_table_helper_stringifies():
    fig = base.figure(x="step")
    base.alt_table(fig, "cap", ["a", 2], [[1, None], ["x", 2.5]])
    assert fig["meta"]["alt_table"] == {"caption": "cap", "columns": ["a", "2"],
                                        "rows": [["1", ""], ["x", "2.5"]]}


def test_caterpillar_has_data_table():
    fig = caterpillar(_rows(5, 2), style=base.run_styles(["r"], ["r"])["r"], y_title="Elo")
    t = fig["meta"]["alt_table"]
    assert t["columns"][:4] == ["#", "Checkpoint", "Elo", "95% CI"]
    assert len(t["rows"]) == 5 and t["rows"][0][:2] == ["1", "0k"]
    assert [r[4] for r in t["rows"]] == ["tied with #1"] * 2 + [""] * 3
    assert "5 checkpoints" in t["caption"]


def test_dot_plot_has_data_table():
    rows = [{"label": "bot:a · 3p", "design": "d", "saturated": False,
             "runs": {"a": {"score": 1.1, "lo": 0.9, "hi": 1.3, "text": "1.10", "ci": "[0.9, 1.3]"},
                      "b": {"score": 0.6, "lo": 0.5, "hi": 0.7, "text": "0.60", "ci": ""}}},
            {"label": "bot:a · 4p", "design": "d", "saturated": False,
             "runs": {"a": {"score": 2.0, "lo": 1.9, "hi": 2.1, "text": "2.00", "ci": ""}}}]
    fig = anchor_dots(rows, ["a", "b"], base.run_styles(["a", "b"], ["a", "b"]))
    t = fig["meta"]["alt_table"]
    assert t["columns"] == ["Anchor", "Run", "Score", "95% CI"]
    # one row per (anchor row, run) that has a score; b lacks the second row
    assert [r[1:3] for r in t["rows"]] == [["a", "1.10"], ["b", "0.60"], ["a", "2.00"]]
    assert "empty" not in fig["meta"]


def test_ins_bar_has_text_alternative():
    """The instability bar is aria-hidden; its reading and scale are in an
    sr-only span next to the visible number; .sr-only exists in the CSS."""
    js = (STATIC_DIR / "views" / "cycling.js").read_text(encoding="utf-8")
    i = js.index("function insBar(")
    body = js[i:js.index("\n}", i)]
    assert 'class: "sr-only"' in body and "level_word" in body
    css = (STATIC_DIR / "style.css").read_text(encoding="utf-8")
    assert re.search(r"\.sr-only \{[^}]*clip", css)
    lib = (STATIC_DIR / "lib.js").read_text(encoding="utf-8")
    assert "function dataTable(" in lib and "aria-details" in lib


def test_narrowed_context_sets_and_resets():
    ctx = panels.PanelCtx(None, [], {}, {"narrow": "1"}, {})
    assert multiples.NARROW.get() is False
    with panels.narrowed(ctx):
        assert multiples.NARROW.get() is True
    assert multiples.NARROW.get() is False


def test_payload_honours_narrow_over_http(tmp_path):
    """A payload that builds an auto-column grid lays it out in one column
    for ?narrow=1 (lib.js adds it to view payloads under 1000 px too),
    and the two answers are cached apart."""
    def grid_payload(ctx):
        figs = [base.figure(x="step", y_title="v", scale=f"s{i}") for i in range(6)]
        return {"cols": multiples.combine(figs, titles=list("abcdef"))["meta"]["grid"]["cols"]}
    key = ("runs", "narrow_grid")
    dash_views.PAYLOADS[key] = grid_payload
    app = DashApp(RUNS, resolve_scope("hexrailway"),
                  store=Store(RUNS, "hexrailway", override=tmp_path / "store"), clock=lambda: NOW)

    def get(path):
        c = http.client.HTTPConnection("127.0.0.1", app.port, timeout=60)
        c.request("GET", path, headers={"Host": f"127.0.0.1:{app.port}",
                                        "X-BGRL-Secret": app.secret})
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, r.getheader("ETag"), body
    try:
        with app:
            st, tag, body = get("/api/view/runs/narrow_grid")
            assert st == 200 and json.loads(body) == {"cols": 2}
            st, tag_n, body = get("/api/view/runs/narrow_grid?narrow=1")
            assert st == 200 and json.loads(body) == {"cols": 1}
            assert tag_n != tag
            st, _t, body = get("/api/view/runs/narrow_grid")         # memo kept apart
            assert json.loads(body) == {"cols": 2}
    finally:
        dash_views.PAYLOADS.pop(key, None)
    assert multiples.NARROW.get() is False


def test_lib_js_sizes_view_payloads():
    """sized() covers /api/view/ as well as /api/figure/, is idempotent, and
    api() applies it to GETs only."""
    lib = (STATIC_DIR / "lib.js").read_text(encoding="utf-8")
    i = lib.index("export function sized(")
    body = lib[i:lib.index("\n}", i)]
    assert '"/api/view/"' in body and '"/api/figure/"' in body and "narrow=" in body
    j = lib.index("export async function api(")
    assert "sized(path)" in lib[j:lib.index("\n}", j)]


# ---- the y range guard in combine() --------------------------------------------------
def _panel(ys, scale="count", yrange=None, log=False):
    f = base.figure(x="step", y_title="v", scale=scale)
    base.add(f, {"type": "scatter", "x": list(range(len(ys))), "y": list(ys)}, scale=scale)
    if yrange:
        f["layout"]["yaxis"]["range"] = list(yrange)
    if log:
        f["layout"]["yaxis"]["type"] = "log"
    return base.finalize(f, None)


def _matched(fig):
    return {k: v.get("matches") for k, v in fig["layout"].items()
            if k.startswith("yaxis") and v.get("matches")}


def test_guard_unshares_1000x_apart():
    """Two COUNT panels 1000x apart: each keeps its own y; the note says so."""
    fig = multiples.combine([_panel([1, 2, 3]), _panel([1000, 2000, 3000])], titles=["a", "b"])
    assert not _matched(fig)
    assert fig["meta"]["grid"].get("y_split") is True
    assert multiples.Y_SPLIT_NOTE in fig["meta"]["notes"]


def test_guard_keeps_similar_ranges_shared():
    fig = multiples.combine([_panel([1, 2, 3]), _panel([1.5, 2.5, 3.5])], titles=["3p", "4p"])
    assert _matched(fig) == {"yaxis2": "y"}
    assert "y_split" not in fig["meta"]["grid"]
    assert multiples.Y_SPLIT_NOTE not in (fig["meta"].get("notes") or [])


def test_guard_fixed_ranges_share():
    """Panels with an explicit 0..1 range share as declared, whatever the data."""
    fig = multiples.combine([_panel([0.01, 0.02], yrange=(0, 1)),
                             _panel([0.5, 0.9], yrange=(0, 1))], titles=["a", "b"])
    assert _matched(fig) == {"yaxis2": "y"}


def test_guard_flat_panel_does_not_split_alone():
    """A constant panel inside the others' range does not break sharing."""
    fig = multiples.combine([_panel([1, 5, 9]), _panel([4, 4.0001, 4])], titles=["a", "b"])
    assert _matched(fig) == {"yaxis2": "y"}


def test_guard_y_groups_and_rows():
    """y_groups and 'row' sharing are guarded per group / row."""
    figs = [_panel([1, 2, 3], "a"), _panel([1.2, 2.2, 3.2], "a"),
            _panel([1, 2, 3], "b"), _panel([500, 900, 1300], "b")]
    fig = multiples.combine(figs, titles=list("wxyz"), y_groups=["g1", "g1", "g2", "g2"], cols=2)
    assert _matched(fig) == {"yaxis2": "y"}                       # g1 shared, g2 split
    assert multiples.Y_SPLIT_NOTE in fig["meta"]["notes"]
    fig = multiples.combine(figs, titles=list("wxyz"), shared_y="row", cols=2)
    assert _matched(fig) == {"yaxis2": "y"}                       # row 2 split


def test_guard_log_axes_compare_in_log_space():
    """On log axes 1..10 and 100..1000 have equal spans (1 decade each) in a
    3-decade union: 33% each, so they share; 1..2 vs 100..1000 do not."""
    fig = multiples.combine([_panel([1, 10], log=True), _panel([100, 1000], log=True)],
                            titles=["a", "b"])
    assert _matched(fig) == {"yaxis2": "y"}
    fig = multiples.combine([_panel([1, 2], log=True), _panel([100, 1000], log=True)],
                            titles=["a", "b"])
    assert not _matched(fig)


def test_guard_labels_on_own_range_when_split():
    """label_range (labels placed on the shared span) only when shared."""
    a, b = _panel([1, 2, 3]), _panel([1000, 2000, 3000])
    multiples.combine([a, b], titles=["a", "b"])
    assert "label_range" not in a["meta"] and "label_range" not in b["meta"]
    c, d = _panel([1, 2, 3]), _panel([1.5, 2.5, 3.5])
    multiples.combine([c, d], titles=["a", "b"])
    assert c["meta"]["label_range"] == d["meta"]["label_range"]


def test_game_panel_scale_per_metric(tmp_path):
    """A declared panel matching several metrics: each metric's facet has
    its own scale id (no shared y across metrics); split values of one
    metric keep one scale."""
    from types import SimpleNamespace

    from bgrl.dash import decl as D
    from bgrl.dash.server import DashCore
    from fixtures.dash.decl_game import DASH

    dash = {**DASH, "panels": [dict(p, split_by="none") if p["id"] == "premiums" else p
                               for p in DASH["panels"]]}
    games = ("hexrailway.game3:GAME_V3", "hexrailway.game:GAME")
    dash_views.load_all()
    D.clear()
    hooks = SimpleNamespace(dash=dash, render=None, render_static=None, summarize_round=object(),
                            cycle_report_columns=None, summary_splits=None)
    for g in games:
        D.set_decl(g, D.from_hooks(g, hooks))
    try:
        core = DashCore(RUNS, resolve_scope("hexrailway"),
                        store=Store(RUNS, "hexrailway", override=tmp_path / "store"),
                        clock=lambda: 0.0)
        runs = ["hx_ts_mixaug"]
        ctx = panels.PanelCtx(core, runs, core.refresh_many(runs), {"id": "premiums"},
                              base.run_styles(runs, runs))
        fig = panels.build("game", "panel", ctx)
        sc = fig["meta"]["scale"]
        assert len(sc) == 2 and len(set(sc.values())) == 2              # one per metric
        assert all(s.startswith("panel:premiums:game_diag.premium_") for s in sc.values())
        assert not _matched(fig)
    finally:
        D.clear()

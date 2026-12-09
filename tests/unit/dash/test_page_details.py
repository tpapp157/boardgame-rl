"""Details of single views: the Pick caterpillar and the collapsed rank
table, the Game integration table / titles / wide table, the Studies one-table natural order, the Cycling reading scale, the Curves
picker labels and smoothing flags, the Strength anchor dot plot. CPU only."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from bgrl.dash import decl as D
from bgrl.dash import panels, studies, views
from bgrl.dash.figures import base
from bgrl.dash.figures.caterpillar import caterpillar, tied_span
from bgrl.dash.figures.dotplot import anchor_dots
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp, DashCore
from bgrl.dash.store import Store
from bgrl.dash.views import curves as CV
from bgrl.dash.views import cycling as CY
from bgrl.dash.views import game as G
from bgrl.dash.views import pick

from fixtures.dash.decl_game import DASH
from support.fixture_copy import copy_fixture

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash"
RUNS = FIX / "runs"
MINI = FIX / "ledgers" / "hx_tk_mini"
NOW = 1795400000.0
GAMES = ("hexrailway.game3:GAME_V3", "hexrailway.game:GAME")


def _rows(n, tied):
    """n ranked rows, best first; the first `tied` reach #1's lower bound."""
    out = []
    for i in range(n):
        elo = 800 - 15 * i
        w = 60 if i < tied else 20
        out.append({"rank": i + 1, "id": f"r/{i}", "step": 1000 * i, "step_text": f"{i}k",
                    "elo_v": elo, "lo_v": elo - w, "hi_v": elo + w, "bound": None,
                    "tied": i < tied, "selectable": i != 2, "p_best_v": None,
                    "p_best": "–"})
    return out


# ---- Pick ---------------------------------------------------------------------------------
def test_pick_caterpillar_figure():
    rows = _rows(46, 8)
    fig = caterpillar(rows, style=base.run_styles(["r"], ["r"])["r"], y_title="Elo",
                      ref=(rows[0]["lo_v"], "#1's lower 95% bound"))
    tr = [t for t in fig["data"] if t["meta"]["role"] == "marks"]
    assert len(tr) == 2                                   # tied block + the rest
    xs = sorted(x for t in tr for x in t["x"])
    assert xs == list(range(1, 47))                       # one dot per checkpoint, by rank
    tied_tr = next(t for t in tr if t["name"] == "tied with #1")
    assert tied_tr["x"] == list(range(1, 9))
    # every dot has its CI bar: hi - elo and elo - lo
    assert tied_tr["error_y"]["array"][0] == 60 and tied_tr["error_y"]["arrayminus"][0] == 60
    # the not-archived checkpoint is an open dot
    assert tied_tr["marker"]["symbol"][2] == "circle-open"
    rect = [s for s in fig["layout"]["shapes"] if s["type"] == "rect"]
    assert len(rect) == 1 and rect[0]["x0"] == 0.5 and rect[0]["x1"] == 8.5
    assert fig["meta"]["tied_span"] == 8 and tied_span(rows) == 8
    assert any(s["type"] == "line" and s["y0"] == rows[0]["lo_v"] for s in fig["layout"]["shapes"])
    marks = {e["mark"] for e in fig["meta"]["encoding"]}
    assert {"band", "dot", "dotted"} <= marks
    # 46 ticks would crowd: thinned
    assert len(fig["layout"]["xaxis"]["tickvals"]) <= 30
    assert "height" not in fig["layout"] and fig["meta"]["size"]["kind"] == "single"
    # nothing tied: no shaded block
    assert tied_span(_rows(5, 1)) == 0
    assert not [s for s in caterpillar(_rows(5, 1))["layout"]["shapes"] if s["type"] == "rect"]


def test_pick_rows_collapsed():
    """The table shows the tied block + the next 5; "show all" lists the rest."""
    assert pick.shown_rows(_rows(46, 8)) == 13
    assert pick.shown_rows(_rows(46, 1)) == 6             # #1 alone + 5
    assert pick.shown_rows(_rows(4, 3)) == 4               # never more than there are
    # the tied block runs through the LAST tied row, even past an untied one
    rows = _rows(20, 3)
    rows[6]["tied"] = True
    assert pick.shown_rows(rows) == 12
    # the copy states the confirmation cap when the tied set is larger
    assert "square of the entrants" in pick.cap_text(8, pick.MAX_CANDIDATES)
    assert pick.cap_text(4, 4) == ""
    cands = pick.candidates(_rows(46, 8))
    h = pick.header(_rows(46, 8), 3, cands, 382, 50)
    assert "top 6" in h and "square of the entrants" in h


@pytest.fixture()
def app(tmp_path, monkeypatch):
    views.load_all()
    monkeypatch.setitem(studies.DEFAULT_OPTIONS, "n_boot", 20)
    a = DashApp(RUNS, resolve_scope("hexrailway"),
                store=Store(RUNS, "hexrailway", override=tmp_path / "store"), clock=lambda: NOW)
    return a


def test_pick_payload_has_caterpillar(app):
    from bgrl.dash import fitworker
    from bgrl.dash.views import studies as SV
    t = SV.targets(app)[1]["r:hx_v1_3p"]
    k = studies.fit_key(t)
    fitworker.start(app.store, t, k, spawn=False)
    assert fitworker.run_job(fitworker.fit_dir(app.store, k) / "job.json") == 0
    vs = app.refresh_many(["hx_v1_3p"])
    ctx = panels.PanelCtx(app, ["hx_v1_3p"], vs, {}, base.run_styles(["hx_v1_3p"], ["hx_v1_3p"]))
    p = views.PAYLOADS[("pick", "table")](ctx)
    cat = p["caterpillar"]
    assert cat["meta"]["n"] == len(p["rows"]) and cat["meta"]["tied_span"] >= 2
    assert p["shown"] == min(len(p["rows"]), cat["meta"]["tied_span"] + pick.NEXT_ROWS)


# ---- Game ---------------------------------------------------------------------------------
@pytest.fixture()
def core(tmp_path):
    views.load_all()
    D.clear()
    for g in GAMES:
        D.set_decl(g, D.from_hooks(g, SimpleNamespace(
            dash=DASH, render=None, render_static=None, summarize_round=object(),
            cycle_report_columns=None, summary_splits=None)))
    c = DashCore(RUNS, resolve_scope("hexrailway"),
                 store=Store(RUNS, "hexrailway", override=tmp_path / "store"), clock=lambda: 0.0)
    yield c
    D.clear()


def _ctx(core, runs, **params):
    vs = core.refresh_many(runs)
    return panels.PanelCtx(core, runs, vs, params, base.run_styles(runs, runs))


def test_game_integration_table_merged(core):
    runs = ["hx_ts_mixaug", "hx_v1_3p"]                  # two game modules
    p = views.PAYLOADS[("game", "page")](_ctx(core, runs))
    assert len(p["modules"]) == 2
    ig = p["integration"]
    assert ig["modules"] == [m["game"] for m in p["modules"]]
    assert ig["same"] is True                             # one declaration for both
    ids = [r["id"] for r in ig["rows"]]
    assert ids == [c["id"] for c in p["modules"][0]["checklist"]]
    assert all(len(r["ok"]) == 2 for r in ig["rows"])
    assert ig["runs"] == [m["runs"] for m in p["modules"]]
    # differing modules: the table says so
    mods = [dict(m) for m in p["modules"]]
    mods[1] = {**mods[1], "checklist": [{**c, "ok": not c["ok"]} if c["id"] == "panels" else c
                                        for c in mods[1]["checklist"]]}
    assert G.integration(mods)["same"] is False
    # one module: no table (its card stays)
    assert views.PAYLOADS[("game", "page")](_ctx(core, ["hx_ts_mixaug"]))["integration"] is None


def test_game_titles_labels(core):
    assert G.title_of("rail_build_heat") == "Rail build heat"
    assert G.title_of("diag_table") == "Diag table"
    d = SimpleNamespace(labels={"game_diag.winner_money": SimpleNamespace(label="winner money")})
    assert G.title_of("game_diag.winner_money", d) == "Winner money"
    p = views.PAYLOADS[("game", "page")](_ctx(core, ["hx_ts_mixaug"]))
    fns = {f["name"]: f["title"] for m in p["modules"] for k in ("metrics", "figures")
           for f in m[k]}
    assert fns["turns_table"] == "Turns table" and fns["svg_box"] == "Svg box"
    titles = {x["id"]: x["title"] for x in p["panels"]}
    assert titles["premiums"] == "Auction premiums"        # a declared title wins
    assert titles["diag_bar"] == "Diag bar"                # never the raw id


def test_game_diagnostics_table_wide(core):
    fig = panels.build("game", "panel", _ctx(core, ["hx_ts_mixaug", "hx_v1_3p"], id="diag_table"))
    w = fig["meta"]["wide"]
    assert w["runs"] == ["hx_ts_mixaug", "hx_v1_3p"]
    assert len(w["rows"]) == 1 and w["rows"][0]["series"]
    cells = w["rows"][0]["cells"]
    for r in w["runs"]:
        assert cells[r]["latest"] != "–" and 2 <= len(cells[r]["spark"]) <= G.SPARK_MAX


# ---- Studies ------------------------------------------------------------------------------
def test_studies_natural_sort(tmp_path):
    views.load_all()
    root = tmp_path / "trees" / "hx_tk"
    src = MINI / "hx_ts16_t1"
    for name in ("hx_ts10_t1", "hx_ts2_t1", "hx_ts2_t10", "hx_ts2_t2", "hx_ts1_t1"):
        copy_fixture(src, root / name)
    a = DashApp(RUNS, resolve_scope("hexrailway"),
                store=Store(RUNS, "hexrailway", override=tmp_path / "store"), clock=lambda: NOW)
    a.settings["eval_roots"] = [str(root)]
    ctx = panels.PanelCtx(a, [], {}, {}, base.run_styles([], []))
    p = views.PAYLOADS[("studies", "list")](ctx)
    names = [r["name"] for r in p["rows"] if r["root"] == "hx_tk"]
    assert names == ["hx_ts1_t1", "hx_ts2_t1", "hx_ts2_t2", "hx_ts2_t10", "hx_ts10_t1"]
    r0 = next(r for r in p["rows"] if r["root"] == "hx_tk")
    assert set(r0) >= {"target", "name", "root_text", "games_text", "mtime", "state", "kind_text"}
    assert r0["games_text"] == "–" and r0["kind_text"] == ""   # no fit yet; not typed
    # a run's mini-evals are rows too (the page hides them unless asked)
    assert any(r["mini"] for r in p["rows"])


# ---- Cycling ------------------------------------------------------------------------------
def test_cycling_reading_scale():
    lv = CY.reading_level
    assert lv(None, 0.0) is None and lv(5.0, -0.5, saturated=True) is None
    assert lv(1.2, -0.9) == 0                              # noise, whatever lag-1 says
    assert lv(2.3, 0.3) == 1                               # drift
    assert lv(2.3, 0.0) == 2 and lv(2.3, -0.3) == 2        # moves more than noise
    assert lv(6.3, -0.26) == 3                             # oscillating
    assert [s["word"] for s in CY.READING_SCALE] == ["noise", "drift", "moves more than noise",
                                                     "oscillating"]
    f = CY.reading_fields(4.0, -0.3, False)
    assert f["ins_unit"] == "4× noise SD" or f["ins_unit"].endswith("× noise SD")
    assert f["ins_bar"] == pytest.approx(0.5) and f["level_word"] == "oscillating"
    assert CY.reading_fields(20.0, 0.0, False)["ins_bar"] == 1.0


# ---- Curves -------------------------------------------------------------------------------
def test_curves_picker_label_and_smoothing_flags():
    e = CV.picker_label({"key": "ratio.p95", "help": "95th percentile of pi/mu on trained "
                         "rows. Good: below 3.", "group": "Learner", "scale": "ratio",
                         "n_max": 40})
    assert e["label"] == "95th percentile of pi/mu on trained rows"
    assert e["no_smooth"] is False and e["smooth_ok"] is False          # 40 < 100 points
    e = CV.picker_label({"key": "x.y", "help": "", "group": "Learner", "scale": "",
                         "n_max": 500})
    assert e["label"] == "" and e["smooth_ok"] is True
    e = CV.picker_label({"key": "elo.lo", "help": "x", "group": "Strength", "scale": "elo",
                         "n_max": 500})
    assert e["no_smooth"] and not e["smooth_ok"]


# ---- Strength -----------------------------------------------------------------------------
def test_strength_anchor_dot_plot():
    rows = [{"label": "bot:clock · 3p", "design": "bots vs learners", "saturated": False,
             "runs": {"a": {"score": 1.1, "lo": 0.9, "hi": 1.3, "text": "1.10", "ci": "[0.9, 1.3]"},
                      "b": {"score": 0.6, "lo": 0.5, "hi": 0.7, "text": "0.60", "ci": ""}}},
            {"label": "bot:clock · 4p", "design": "bots vs learners", "saturated": True,
             "runs": {"a": {"score": 2.0, "lo": 1.9, "hi": 2.0, "text": "2.00", "ci": ""}}}]
    st = base.run_styles(["a", "b"], ["a", "b"])
    fig = anchor_dots(rows, ["a", "b"], st)
    tr = {t["meta"]["run"]: t for t in fig["data"]}
    assert set(tr) == {"a", "b"}
    assert tr["a"]["x"] == [1.1, 2.0] and len(tr["b"]["x"]) == 1          # b lacks row 2
    assert tr["a"]["error_x"]["arrayminus"][0] == pytest.approx(0.2)
    assert tr["a"]["marker"]["color"] == st["a"].colour
    # dodged within the row; rows top to bottom in table order
    assert tr["a"]["y"][0] != tr["b"]["y"][0] and abs(tr["a"]["y"][0]) < 0.5
    assert fig["layout"]["yaxis"]["ticktext"][1].endswith("(at ceiling)")
    assert fig["meta"]["size"]["kind"] == "rows" and fig["meta"]["size"]["rows"] == 2
    assert any(s.get("x0") == 1.0 and s["line"].get("dash") == "dot"
               for s in fig["layout"]["shapes"])
    assert anchor_dots([], ["a"], st)["meta"]["empty"]

"""GameHooks.dash in the dashboard: declared panels from the key
catalogue (kinds, splits, thresholds), the 0-match explanation, per-seat-share
scaling, labels / rules / passive consumed, metrics and figures run with
errors isolated, the Game page and the panel promoted to Health."""

from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from bgrl.dash import decl as D
from bgrl.dash import panels, views
from bgrl.dash.figures import base
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashCore
from bgrl.dash.store import Store
from bgrl.dash.views import game as G
from bgrl.dash.views import health as HV

from fixtures.dash.decl_game import DASH
from fixtures.dash.undeclared import pin_undeclared

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
GAMES = ("hexrailway.game3:GAME_V3", "hexrailway.game:GAME")
RUN = "hx_ts_mixaug"


def _hooks(dash, **kw):
    return SimpleNamespace(dash=dash, render=kw.get("render"), render_static=None,
                           summarize_round=object(), cycle_report_columns=None,
                           summary_splits=None)


@pytest.fixture()
def core(tmp_path):
    views.load_all()
    D.clear()
    for g in GAMES:
        D.set_decl(g, D.from_hooks(g, _hooks(DASH)))
    c = DashCore(RUNS, resolve_scope("hexrailway"),
                 store=Store(RUNS, "hexrailway", override=tmp_path / "store"), clock=lambda: 0.0)
    yield c
    D.clear()


def _ctx(core, runs, **params):
    vs = core.refresh_many(runs)
    return panels.PanelCtx(core, runs, vs, params, base.run_styles(runs, runs))


def _fig(core, pid, runs=(RUN,), **params):
    return panels.build("game", "panel", _ctx(core, list(runs), id=pid, **params))


# ---------------------------------------------------------------------------
def test_panel_from_decl(core):
    fig = _fig(core, "premiums")
    names = [t["name"] for t in fig["data"] if t.get("type") == "scatter"]
    # two keys x three table sizes: one panel per key (facets), N as a dash
    # keyed by its value; no legend
    assert len(names) == 6 and {n.split(" · ")[-1] for n in names} == {"3p", "4p", "5p"}
    assert any("game_diag.premium_initial" in n for n in names)
    assert fig["meta"]["grid"]["rows"] * fig["meta"]["grid"]["cols"] == 2
    assert not fig["layout"]["showlegend"] and not any(t.get("showlegend") for t in fig["data"])
    dash = {(t["meta"]["split"], t["line"]["dash"]) for t in fig["data"]
            if t.get("type") == "scatter"}
    assert dash == {("3p", "solid"), ("4p", "dash"), ("5p", "dot")}
    assert fig["meta"]["title"] == "Auction premiums" and "table size" in fig["meta"]["help"]
    ys = [s["y0"] for s in fig["layout"]["shapes"] if s.get("type") == "line"]
    assert 0 in ys and 2.5 in ys                                   # thresholds
    # kinds
    bar = _fig(core, "diag_bar")
    assert [t["type"] for t in bar["data"]] == ["bar"] and len(bar["data"][0]["x"]) == 2
    heat = _fig(core, "diag_heat")
    assert heat["data"][0]["type"] == "heatmap" and len(heat["data"][0]["y"]) == 2
    tab = _fig(core, "diag_table")
    assert tab["meta"]["table"][0]["series"] == "game_diag.turns" and tab["meta"]["table"][0]["n"] > 3
    stat = _fig(core, "diag_stat")
    assert stat["meta"]["stat"][0]["latest"].endswith("£")       # the declared unit
    st = _fig(core, "by_phase", x="cycle")
    assert all(t.get("stackgroup") == RUN for t in st["data"] if t.get("type") == "scatter")
    assert len(st["data"]) >= 3
    # two runs: one colour per run, dash per series
    two = _fig(core, "premiums", runs=(RUN, "hx_v1_3p"))
    runs_seen = {t["meta"]["run"] for t in two["data"] if t.get("type") == "scatter"}
    assert runs_seen == {RUN, "hx_v1_3p"}
    # the same N gets the same dash in both runs; colour = run
    by = {}
    for t in two["data"]:
        if t.get("type") == "scatter" and t["meta"]["role"] == "series":
            by.setdefault(t["meta"]["split"], set()).add(t["line"]["dash"])
    assert all(len(d) == 1 for d in by.values()) and by["3p"] == {"solid"}
    assert not any(t.get("showlegend") for t in two["data"])
    with pytest.raises(Exception):
        _fig(core, "nope")


def test_zero_match_suggestion(core):
    fig = _fig(core, "typo")
    e = fig["meta"]["empty"]
    assert "no metric key matches game_diag.premium_initail" in e["why"]
    assert "game_diag.premium_initial" in e["next"] and e["next"].startswith("did you mean")
    assert D.suggest("specials_*", ["game_diag.specials", "game_diag.turns"])
    assert D.suggest("zzz.qqq", ["game_diag.specials", "x.y"]) == []


def test_per_seat_share_scaling(core):
    """first_seat_win is declared per_seat_share: drawn as share x N (1.0 =
    a fair seat), with the fair-share line."""
    ctx = _ctx(core, [RUN])
    v = ctx.views[RUN]
    raw = G.levels(v, "game_diag.first_seat_win", "num_players")
    fig = _fig(core, "seat_fair")
    tr = {t["meta"]["split"]: t for t in fig["data"] if t.get("type") == "scatter"}
    for lv, pts in raw.items():
        n = int(lv.rstrip("p"))
        assert np.allclose(tr[lv]["y"], [p[2] * n for p in pts])
    assert any(s.get("y0") == 1.0 for s in fig["layout"]["shapes"])
    assert fig["layout"]["yaxis"]["title"]["text"] == "share x N"
    # the catalogue carries the declared kind / label / unit and the scale
    cat = v.tables["keys"]
    i = cat["key"].index("game_diag.first_seat_win")
    assert cat["kind"][i] == "per_seat_share" and cat["scale"][i] == "per_seat_share"
    assert cat["label"][i] == "first seat wins"
    j = cat["key"].index("game_diag.winner_money")
    assert cat["unit"][j] == "£"
    # Health's seat-share deviation sees the declared key
    assert HV.seat_share_keys(v) == ["game_diag.first_seat_win"]


def test_metric_fn_error_isolated(core):
    p = views.PAYLOADS[("game", "page")](_ctx(core, [RUN]))
    (m,) = p["modules"]
    assert m["game"] == GAMES[0] and m["declared"] and m["error"] is None
    # the page lists the declared functions; each card fetches game/declared
    # (this core has no refresher, so the answer waits for the call)
    assert [r["name"] for r in m["metrics"]] == ["turns_table", "broken"]

    def res(kind, name):
        return views.PAYLOADS[("game", "declared")](
            _ctx(core, [RUN], kind=kind, name=name))
    met = {n: res("metrics", n) for n in ("turns_table", "broken")}
    assert met["turns_table"]["error"] is None and met["turns_table"]["columns"] == ["cycle", "turns"]
    assert met["turns_table"]["state"] == "done" and len(met["turns_table"]["rows"]) > 3
    assert "ValueError: this metric always fails" in met["broken"]["error"]
    figs = {n: res("figures", n) for n in ("svg_box", "plotly_line")}
    assert figs["svg_box"]["svg"].startswith("<svg") and figs["plotly_line"]["figure"]["data"]
    ck = {c["id"]: c["ok"] for c in m["checklist"]}
    assert ck["panels"] and ck["rules"] and ck["passive"] and not ck["render"] and not ck["states"]
    assert p["promoted"] == {"id": "seat_fair", "title": "First seat"}
    assert [x["id"] for x in p["panels"]][:2] == ["premiums", "seat_fair"]
    # an invalid declaration is shown, never raised
    D.set_decl(GAMES[0], D.from_hooks(GAMES[0], _hooks({"panels": [{"id": "x", "zz": 1}]})))
    c2 = DashCore(RUNS, resolve_scope("hexrailway"), store=core.store, clock=lambda: 0.0)
    p2 = views.PAYLOADS[("game", "page")](_ctx(c2, [RUN]))
    assert "unknown field(s) ['zz']" in p2["modules"][0]["error"]


def test_rules_passive_and_health(core):
    ctx = _ctx(core, [RUN, "hx_v1_3p"])
    f = views.PAYLOADS[("runs", "facets")](ctx)
    assert f["rules_declared"] is True
    # both modules declare that they share rules: no rule key differs -> ANCHOR
    assert f["comparability"][RUN]["hx_v1_3p"]["cls"] == "ANCHOR"
    # passive share per phase from action_mix: auction passes, build stops
    ps = G.passive_share(ctx.views[RUN])
    assert set(ps) == {"auction", "build", "initial_auction"}
    assert all(0 <= p[2] <= 1 for pts in ps.values() for p in pts)
    subs = [s.title for s in HV.CELLS["policy"].subs(ctx)]
    # (one "vs previous checkpoint" sub-panel per N > 2 follows these)
    assert subs[2].startswith("passive share per phase") and \
        len([t for t in subs if not t.startswith("vs previous")]) == 5
    assert len(HV.CELLS["policy"].subs(None)) == 2
    fig = panels.build("health", "policy", ctx)
    assert fig["data"]
    g = views.PAYLOADS[("health", "grid")](ctx)
    # 'seat_fair' shows only a per_seat_share key, which the Data area
    # draws (Wilson bands): not promoted again, a note says where it went
    assert g["game_panel"] is None and any("'seat_fair'" in n for n in g["notes"])
    # undeclared: no passive panels, no promoted panel, undeclared rules
    D.clear()
    pin_undeclared()
    c2 = DashCore(RUNS, resolve_scope("hexrailway"), store=core.store, clock=lambda: 0.0)
    ctx2 = _ctx(c2, [RUN])
    assert len([s for s in HV.CELLS["policy"].subs(ctx2)
                if not s.title.startswith("vs previous")]) == 2
    assert views.PAYLOADS[("health", "grid")](ctx2)["game_panel"] is None

"""A declared metrics / figures entry may be a dict {fn, title?,
help?, columns?} besides 'module:fn' / a callable. DashDecl validates it and
keeps .metrics / .figures as {name: fn ref}; the Game page's card carries the
declared title, help and column help (generic text when there is none); the
function still runs and panels_check still resolves it."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from bgrl.core import dashdecl as DD
from bgrl.core.errors import ConfigError
from bgrl.dash import decl as D
from bgrl.dash import panels, panels_check, views
from bgrl.dash.figures import base
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashCore
from bgrl.dash.store import Store
from bgrl.dash.views import game as G

from fixtures.dash import decl_game as F

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
GAMES = ("hexrailway.game3:GAME_V3", "hexrailway.game:GAME")
RUN = "hx_ts_mixaug"


def _hooks(dash):
    return SimpleNamespace(dash=dash, render=None, render_static=None, summarize_round=object(),
                           cycle_report_columns=None, summary_splits=None)


def _core(tmp_path, dash):
    views.load_all()
    D.clear()
    for g in GAMES:
        D.set_decl(g, D.from_hooks(g, _hooks(dash)))
    return DashCore(RUNS, resolve_scope("hexrailway"),
                    store=Store(RUNS, "hexrailway", override=tmp_path / "store"),
                    clock=lambda: 0.0)


@pytest.fixture()
def core(tmp_path):
    c = _core(tmp_path, F.DASH_HELP)
    yield c
    D.clear()


def _page(core):
    vs = core.refresh_many([RUN])
    ctx = panels.PanelCtx(core, [RUN], vs, {}, base.run_styles([RUN], [RUN]))
    (m,) = views.PAYLOADS[("game", "page")](ctx)["modules"]
    return m


# ---------------------------------------------------------------------------
def test_fn_decl_dict_form_parsed_and_validated():
    d = DD.validate(F.DASH_HELP)
    # .metrics / .figures stay {name: fn ref}: every consumer reads the ref
    assert d.metrics == {"turns_table": "fixtures.dash.decl_game:turns_table",
                         "broken": "fixtures.dash.decl_game:broken"}
    assert d.figures["svg_box"] == "fixtures.dash.decl_game:svg_box"
    fd = d.fn_decl("metrics", "turns_table")
    assert fd == DD.FnDecl(fn="fixtures.dash.decl_game:turns_table", title="Turns per cycle",
                           help=F.TURNS_HELP, columns={"turns": F.TURNS_COL_HELP})
    assert d.fn_decl("figures", "svg_box").help == F.SVG_HELP
    # the plain form is an FnDecl with no text
    assert d.fn_decl("metrics", "broken") == DD.FnDecl(fn="fixtures.dash.decl_game:broken")
    assert d.fn_decl("metrics", "nope") is None and d.fn_decl("panels", "x") is None
    assert DD.validate(d) == d and d.validate() is d          # round-trips with the text
    fn = lambda ctx: []                                        # noqa: E731
    assert DD.validate({"metrics": {"m": {"fn": fn}}}).metrics["m"] is fn

    def bad(metrics, match):
        with pytest.raises(ConfigError, match=match):
            DD.validate({"metrics": metrics})
    bad({"m": {"title": "x"}}, r"metrics\['m'\].*needs 'fn'")
    bad({"m": {"fn": "no_colon"}}, r"metrics\['m'\]\.fn")
    bad({"m": {"fn": "a:b", "help": 3}}, r"metrics\['m'\]\.help")
    bad({"m": {"fn": "a:b", "colour": "red"}}, "unknown field")
    bad({"m": {"fn": "a:b", "columns": ["turns"]}}, r"metrics\['m'\]\.columns.*dict")
    bad({"m": {"fn": "a:b", "columns": {"turns": 1}}}, r"columns\['turns'\]")
    bad({"m": {"fn": "a:b", "columns": {"": "x"}}}, "non-empty")
    with pytest.raises(ConfigError, match="unknown field"):
        DD.validate({"fn_decls": {}})                          # not a declaration field


def test_plain_form():
    d = DD.validate(F.DASH)
    assert d.metrics["turns_table"] == "fixtures.dash.decl_game:turns_table"
    assert d.fn_decl("metrics", "turns_table") == DD.FnDecl(
        fn="fixtures.dash.decl_game:turns_table")


def test_game_page_card_uses_declared_help(core):
    m = _page(core)
    by = {f["name"]: f for f in m["metrics"] + m["figures"]}
    assert by["turns_table"]["title"] == "Turns per cycle"            # declared title wins
    assert by["turns_table"]["help"] == F.TURNS_HELP
    assert by["turns_table"]["columns"] == {"turns": F.TURNS_COL_HELP}
    assert by["svg_box"]["help"] == F.SVG_HELP and by["svg_box"]["title"] == "Svg box"
    # no declared help: empty (the page falls back to game.metrics / game.figures)
    assert by["broken"]["help"] == "" and by["broken"]["columns"] == {}
    assert by["plotly_line"]["help"] == ""
    # the dict-form entry still runs (game/declared resolves its fn)
    r = core.get(f"/api/view/game/declared?runs={RUN}&kind=metrics&name=turns_table")
    assert r["state"] == "done" and r["error"] is None and "turns" in r["columns"]
    s = core.get(f"/api/view/game/declared?runs={RUN}&kind=figures&name=svg_box")
    assert s["error"] is None and s["svg"].startswith("<svg")
    # panels_check resolves the fn of either form
    rep = panels_check.check(core, RUN)
    refs = {(x["kind"], x["name"]): x for x in rep["modules"][0]["refs"]}
    assert refs[("metrics", "turns_table")]["ok"]
    assert refs[("metrics", "turns_table")]["ref"] == "fixtures.dash.decl_game:turns_table"
    assert all(x["ok"] for x in refs.values()) and len(refs) == 4


def test_game_page_plain_form_generic(tmp_path):
    c = _core(tmp_path, F.DASH)
    try:
        m = _page(c)
        f = {x["name"]: x for x in m["metrics"]}["turns_table"]
        assert f["help"] == "" and f["columns"] == {} and f["title"] == G.title_of("turns_table")
    finally:
        D.clear()

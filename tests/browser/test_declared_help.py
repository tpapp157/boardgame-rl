"""Declared help in the browser: a declared metrics / figures entry in the dict
form gives its card the declared title and info text and its table's own
columns their icons; an entry in the plain form keeps the generic text, and
a column without declared help keeps data-nohelp."""

from types import SimpleNamespace

import pytest

from bgrl.dash import decl as D
from bgrl.dash import helptext as H

from fixtures.dash import decl_game as F

pytestmark = pytest.mark.browser
GAMES = ("hexrailway.game3:GAME_V3", "hexrailway.game:GAME")


@pytest.fixture
def declared():
    D.clear()
    for g in GAMES:
        D.set_decl(g, D.from_hooks(g, SimpleNamespace(dash=F.DASH_HELP)))
    yield
    D.clear()


def _pop_text(dash, btn):
    btn.scroll_into_view_if_needed()
    btn.hover()
    pop = dash.page.locator("#" + btn.get_attribute("aria-describedby"))
    pop.wait_for(state="visible", timeout=3000)
    text = pop.inner_text().strip()
    dash.page.mouse.move(1, 1)
    return text


def test_declared_fn_help_in_cards_and_columns(dash, declared):
    dash.open("v=game&r=hx_ts_mixaug")
    dash.settle("game")
    sec = dash.view("game")
    for fn in ("turns_table", "broken", "svg_box", "plotly_line"):
        dash.page.wait_for_selector(f'[data-fn="{fn}"][data-state="done"]', timeout=15000)
    card = sec.locator('[data-fn-group="turns_table"]')
    assert "Turns per cycle" in card.locator(".panel-title").inner_text()   # declared title
    assert _pop_text(dash, card.locator(".panel-head .info-btn")) == F.TURNS_HELP
    # the declared column has its icon and text; the other column opts out
    heads = card.locator("thead th")                       # the function's columns: cycle, turns
    assert heads.count() == 2
    cyc, turns = heads.nth(0), heads.nth(1)
    assert turns.locator(".th-label").inner_text() == "turns"
    assert _pop_text(dash, turns.locator(".info-btn")) == F.TURNS_COL_HELP
    assert cyc.inner_text().strip() == "cycle"
    assert cyc.get_attribute("data-nohelp") == "" and cyc.locator(".info").count() == 0
    svg = sec.locator('[data-fn-group="svg_box"]')
    assert _pop_text(dash, svg.locator(".panel-head .info-btn")) == F.SVG_HELP
    # plain-form entries: the generic text
    line = sec.locator('[data-fn-group="plotly_line"]')
    assert _pop_text(dash, line.locator(".panel-head .info-btn")) == H.UI["game.figures"]
    broken = sec.locator('[data-fn-group="broken"]')
    assert _pop_text(dash, broken.locator(".panel-head .info-btn")) == H.UI["game.metrics"]
    assert not dash.page.evaluate("[...(window.__bgrlMissingHelp || [])]")

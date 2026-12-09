"""The Game tab in a browser with a declared GameHooks.dash: the
checklist, declared panels (charts, the 0-match explanation, a table panel),
declared metrics / figures with a failing one isolated, the panel
promoted to Health, and the computing / timed-out states of declared
functions."""

import os
import time
from types import SimpleNamespace

import pytest

from bgrl.dash import decl as D

from fixtures.dash import decl_game as F
from fixtures.dash.decl_game import DASH

pytestmark = pytest.mark.browser
SHOTS = os.environ.get("BGRL_TEST_SHOTS")          # a dir: save screenshots for review
GAMES = ("hexrailway.game3:GAME_V3", "hexrailway.game:GAME")


@pytest.fixture
def declared():
    D.clear()
    for g in GAMES:
        D.set_decl(g, D.from_hooks(g, SimpleNamespace(dash=DASH)))
    yield
    D.clear()


def test_game_tab_with_declarations(dash, declared):
    dash.open("v=game&r=hx_ts_mixaug")
    dash.settle("game")
    sec = dash.view("game")
    dash.scroll_settle("game")
    text = sec.inner_text()
    assert "Integration: hexrailway.game3:GAME_V3" in text
    assert sec.locator('[data-panel="premiums"] .js-plotly-plot').count() == 1
    for pid in ("diag_bar", "diag_heat", "by_phase"):             # lazy: load on view
        sec.locator(f'[data-panel="{pid}"]').scroll_into_view_if_needed()
        dash.page.wait_for_selector(f'[data-panel="{pid}"] .js-plotly-plot', timeout=15000)
    assert sec.locator('[data-panel="diag_bar"] .js-plotly-plot .bars path').count() >= 2
    assert sec.locator('[data-panel="diag_heat"] .js-plotly-plot .hm').count() == 1
    assert "did you mean game_diag.premium_initial" in \
        sec.locator('[data-panel="typo"]').inner_text().lower()
    assert sec.locator('[data-panel="diag_table"] table tbody tr').count() == 1
    assert "£" in sec.locator('[data-panel="diag_stat"]').inner_text()
    # declared functions answer asynchronously
    for fn in ("turns_table", "broken", "svg_box", "plotly_line"):
        dash.page.wait_for_selector(f'[data-fn="{fn}"][data-state="done"]', timeout=15000)
    assert sec.locator('[data-fn="turns_table"] table tbody tr').count() > 3
    assert "this metric always fails" in sec.locator('[data-fn="broken"]').inner_text()
    assert sec.locator('[data-fn="svg_box"] img.game-svg').count() == 1
    assert sec.locator('[data-fn="plotly_line"] .js-plotly-plot').count() == 1
    # Health shows the promoted panel below the areas
    dash.open("v=health&r=hx_ts_mixaug")
    dash.settle("health")
    dash.scroll_settle("health")
    gp = dash.view("health").locator('[data-game-panel="seat_fair"]')
    assert gp.count() == 1 and "First seat" in gp.inner_text()
    assert gp.locator(".js-plotly-plot").count() == 1


def _shot(dash, name):
    if SHOTS:
        dash.page.screenshot(path=os.path.join(SHOTS, name), full_page=True)


def test_game_computing_state(dash, dash_app):
    """Declared functions run off the request thread. A slow one
    shows "Computing…" (the server said so: the card names the time-out),
    then its table; one past the declaration's time-out (1.5 s) shows
    "timed out after 1.5 s" in its card; the others are unaffected; a v1
    function reading ctx.tables gets the message naming DeclCtx v2."""
    D.clear()
    for g in GAMES:
        D.set_decl(g, D.from_hooks(g, SimpleNamespace(dash=F.DASH_SLOW)))
    F.RELEASE.clear()
    run = "hx_ts_mixaug"
    try:
        # the refresher picks the declaration up on its next tick
        t0 = time.monotonic()
        while (getattr(dash_app.views.get(run), "decl", None) is None
               or dash_app.views[run].decl.dash.timeout_s != F.TIMEOUT_S):
            assert time.monotonic() - t0 < 15, "the refresher did not pick up the declaration"
            time.sleep(0.1)
        dash.open(f"v=game&r={run}")
        sec = dash.view("game")
        slow = sec.locator('[data-fn="slow_table"]')
        dash.page.wait_for_selector('[data-fn="slow_table"] >> text=stops after 1.5 s',
                                    timeout=15000)
        assert slow.get_attribute("data-state") == "computing"
        assert "Computing" in slow.inner_text()
        _shot(dash, "game_computing.png")
        dash.page.wait_for_selector('[data-fn="slow_table"][data-state="done"] table tbody tr',
                                    timeout=15000)
        assert run in slow.inner_text()
        # other declared functions are unaffected by the hanging one
        dash.page.wait_for_selector('[data-fn="turns_table"][data-state="done"] table tbody tr',
                                    timeout=15000)
        dash.page.wait_for_selector('[data-fn="uses_tables"][data-state="done"]', timeout=15000)
        assert "removed in DeclCtx v2" in sec.locator('[data-fn="uses_tables"]').inner_text()
        dash.page.wait_for_selector('[data-fn="hangs"][data-state="timed_out"]', timeout=15000)
        hang = sec.locator('[data-fn="hangs"]')
        assert "timed out after 1.5 s" in hang.inner_text()
        assert hang.locator(".empty.error").count() == 1 and hang.locator(".js-plotly-plot").count() == 0
        _shot(dash, "game_timed_out.png")
    finally:
        F.RELEASE.set()

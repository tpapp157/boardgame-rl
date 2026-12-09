"""Pick checkpoint in a browser -- the run-local refit starts in the
background, the ranked table fills in with P(best), tied marks and a
not-archived row and the confirmation commands."""

import pytest

from bgrl.dash import studies

pytestmark = pytest.mark.browser


def test_pick_fits_then_ranks(dash, monkeypatch):
    monkeypatch.setitem(studies.DEFAULT_OPTIONS, "n_boot", 20)    # a fast background fit
    dash.open("v=pick&r=hx_v1_3p")
    dash.settle("pick")
    sec = dash.view("pick")
    assert sec.locator("h1").first.inner_text().strip() == "Pick checkpoint"
    assert "Run-local refit" in sec.inner_text() or "run-local refit" in sec.inner_text()
    dash.page.wait_for_selector('section.view[data-view="pick"] .pick-table', timeout=90000)
    dash.settle("pick")
    text = sec.inner_text()
    assert "fit up to date" in text and "statistically tied for best" in text
    assert "3 players only" in text
    # the caterpillar above the table; the table collapsed to the
    # tied block + 5, "Show all" lists every checkpoint
    assert sec.locator(".pick-cat.js-plotly-plot").count() == 1
    more = sec.locator('button[data-act="show-all"]')
    if more.count():
        more.click()
        dash.settle("pick")
    assert "pa=1" in dash.page.url or not more.count()
    rows = sec.locator(".pick-table tbody tr")
    assert rows.count() >= 7
    assert sec.locator(".pick-table tr.tied").count() >= 2
    assert "not archived" in sec.locator('.pick-table tr[data-id="hx_v1_3p/20000"]').inner_text()
    assert sec.locator('.pick-table tr[data-id="hx_v1_3p/20000"] button').count() == 0
    assert "%" in rows.first.inner_text()                         # P(best)
    cmd = sec.locator("pre.pick-cmd").inner_text()
    assert cmd.count("bgrl-eval match") >= 1 and "bgrl-eval ratings --pool" in cmd
    assert sec.locator("text=Copy all").count() == 1
    assert "Rollback candidates" in text


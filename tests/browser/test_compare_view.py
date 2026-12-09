"""Compare in a browser -- Runs: tick two runs -> Compare; the page
shows what differs, the ANCHOR verdict of the fixture pair, the matched-
budget table (budget chips) and the Health charts on one step axis."""

import pytest

pytestmark = pytest.mark.browser


def test_compare_from_runs_table(dash):
    dash.open("v=runs")
    dash.page.wait_for_selector("tr.run-row", timeout=15000)
    view = dash.view("runs")
    for run in ("hx_v1_3p", "hx_ts_mixaug"):
        row = view.locator(f'tr.run-row[data-run="{run}"]')
        row.locator("input.pick").check()              # always visible, in the Run column
    dash.page.mouse.move(0, 0)
    assert view.locator('tr.run-row[data-run="hx_v1_3p"] input.pick').evaluate(
        "e => getComputedStyle(e).visibility") == "visible"
    cmp = view.get_by_role("button", name="Compare (2)")
    assert cmp.is_enabled()
    cmp.click()
    dash.settle("compare")
    sec = dash.view("compare")
    assert "v=compare" in dash.page.url
    assert sec.locator("h1").first.inner_text().strip() == "Compare"
    text = sec.inner_text()
    assert "What differs" in text and "fork of hx_ts_3p/130000" in text
    assert "Single seed" in text
    # the verdict is a matrix; its one cell opens the pair's tables
    cell = sec.locator(".verdict-matrix td.cell")
    assert cell.count() == 1 and cell.get_attribute("data-cls") == "ANCHOR"
    cell.click()
    pair = sec.locator(".verdict-pair")
    assert pair.count() == 1 and pair.get_attribute("data-cls") == "ANCHOR"
    assert "through shared bots" in pair.inner_text()
    assert pair.locator("tbody tr").count() == 3                   # three bots at 3p
    assert "Matched budget" in text and "rows per learner step differ" in text.lower()
    assert sec.locator(".matched-table tbody tr").count() > 10
    # budget chips: games
    sec.get_by_role("button", name="self-play games").click()
    dash.settle("compare")
    assert "b=games" in dash.page.url
    assert "games" in sec.locator(".matched-table thead").inner_text()
    # the Health charts below (folded by default), on one step axis
    sec.locator("details.cmp-health > summary").click()
    dash.page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    dash.settle("compare")
    assert sec.locator(".health-chart.js-plotly-plot").count() == 5

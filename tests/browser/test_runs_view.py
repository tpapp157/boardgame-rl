"""Browser checks for the Runs view: a row click opens the run, the Run
page, row actions appear on hover, and Compare needs two ticked runs."""

import pytest

pytestmark = pytest.mark.browser


def _table(dash):
    dash.open("v=runs")
    dash.page.wait_for_selector('section.view[data-view="runs"] table.data tr.run-row',
                                timeout=15000)


def test_row_click_navigates(dash):
    _table(dash)
    # a click anywhere on the row that is not a control opens the Run page
    dash.page.locator('tr.run-row[data-run="hx_v1_3p"] td.num').first.click()
    dash.settle("run")
    assert "v=run" in dash.page.url and "run=hx_v1_3p" in dash.page.url
    assert dash.view("run").locator("h1").inner_text().strip() == "hx_v1_3p"


def test_run_page_loads_from_runs_row(dash):
    _table(dash)
    dash.page.locator('tr.run-row[data-run="hx_ts_mixaug"] a.run-link').click()
    dash.settle("run")
    view = dash.view("run")
    assert not dash.page.locator("#runbar").is_visible()        # not a run-bar view
    assert dash.page.locator('#nav a[data-view="run"]').count() == 0
    strip = view.locator(".health-strip .hs-cell")
    assert strip.count() == 6
    assert all(c.locator(".hs-reason").inner_text().strip() for c in strip.all())
    for title in ("Strength", "Alarms", "Recent checkpoints", "Since last look", "Events"):
        assert view.locator("section.panel h2", has_text=title).count() == 1, title
    assert view.locator("section.panel .js-plotly-plot").count() == 1   # the event lane
    # the list is folded behind "List (n)"; unplaced events apart
    fold = view.locator("details.seg-fold")
    assert fold.count() == 1 and not fold.evaluate("e => e.open")
    fold.locator("summary").click()
    assert "learner.ratio_tol" in view.locator("ul.seg-list").first.inner_text()
    assert view.locator("ul.seg-list li").count() >= 5              # one line per change
    assert "Unplaced (2)" in fold.inner_text()
    assert "c– · step –" not in fold.inner_text()
    text = view.inner_text()
    assert "null" not in text and "undefined" not in text
    # a health cell opens that area of Health for this run
    view.locator('.hs-cell[data-area="system"]').click()
    dash.settle("health")
    assert "ha=system" in dash.page.url and "r=hx_ts_mixaug" in dash.page.url


def test_row_actions_on_hover_and_compare(dash):
    _table(dash)
    row = dash.page.locator('tr.run-row[data-run="hx_ts_mixaug"]')
    actions = row.locator(".row-actions")
    assert actions.evaluate("e => getComputedStyle(e).visibility") == "hidden"
    row.hover()
    assert actions.evaluate("e => getComputedStyle(e).visibility") == "visible"
    # Compare: a tick column; the button is enabled from 2 ticked runs
    view = dash.view("runs")
    assert view.locator("input.pick").count() == 2
    cmp = view.get_by_role("button", name="Compare")
    assert cmp.count() == 1 and cmp.is_disabled()
    # the strength header names the shared design; the cell carries a sparkline
    assert "Fair share" in view.locator("th .th-label", has_text="Fair share").inner_text()
    assert row.locator("td.strength-cell svg.spark").count() == 1
    # both fixture runs have the same alarms and warning: said once, the
    # alarms in the caption, the warning as a plain "1 note" chip
    cap = view.locator(".table-caption").inner_text()
    assert "alarms" in cap
    assert view.locator(".caption-row details.notes-chip").count() == 1
    assert view.locator("th", has_text="Alarms").count() == 0
    assert view.locator("th", has_text="Warnings").count() == 0


def test_alarm_one_liners_on_hover(dash):
    # the fixture collapses the alarms / warnings columns, so check the hover-cell
    # rule itself: its one-liners are hidden until the cell is hovered or focused
    dash.open("v=runs")
    dash.page.wait_for_selector("tr.run-row", timeout=15000)
    shown = dash.page.evaluate("""() => {
        const td = document.createElement('td'); td.className = 'hover-cell';
        const l = document.createElement('div'); l.className = 'hover-list'; td.append(l);
        document.querySelector('tr.run-row').append(td);
        const before = getComputedStyle(l).display;
        td.tabIndex = 0; td.focus();
        return [before, getComputedStyle(l).display]; }""")
    assert shown == ["none", "block"]

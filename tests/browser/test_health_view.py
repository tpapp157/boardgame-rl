"""Browser checks for Health: the status matrix comes first, the worst
area opens by default, a matrix click opens that area, and a constant
area shows one OK line instead of charts."""

import pytest

pytestmark = pytest.mark.browser

RUNS = "hx_ts_mixaug,hx_v1_3p"


def _area(dash):
    return dash.view("health").locator("section.health-cell").get_attribute("data-cell")


def test_matrix_click_opens_area(dash):
    dash.open(f"v=health&r={RUNS}")
    dash.settle("health")
    view = dash.view("health")
    m = view.locator("table.health-matrix")
    assert m.locator("tbody tr").count() == 2                  # one row per selected run
    assert m.locator("thead th").count() == 7                  # Run + six areas
    # the matrix sits above the area's charts
    my = m.bounding_box()["y"]
    assert my < view.locator("section.health-cell").bounding_box()["y"]
    assert _area(dash) == "learner"                            # the worst area by default
    assert view.locator("section.health-cell").count() == 1    # one area at a time
    # click the System cell of the second run
    m.locator('tbody tr[data-run="hx_v1_3p"] td[data-area="system"] button').click()
    dash.settle("health")
    assert _area(dash) == "system" and "ha=system" in dash.page.url
    # the area's chart + the stage wall-time figure under it
    assert view.locator("section.health-cell .js-plotly-plot").count() == 2
    assert view.locator('section.health-cell [data-extra="stage_time"] .js-plotly-plot').count() == 1
    assert m.locator('td.mcell.on[data-area="system"]').count() == 2   # the column is marked


def test_data_area_defaults_and_notes(dash):
    """Data draws the median game length per N (it moves, so the area
    does not collapse to one OK line on the fixture; the collapse rule is
    unit-tested in test_view_health.test_constant_area_collapsed) and names
    the defaults that wait for logging."""
    dash.open(f"v=health&r={RUNS}&ha=data")
    dash.settle("health")
    cell = dash.view("health").locator('section.health-cell[data-cell="data"]')
    text = cell.inner_text()
    assert "All within bounds and constant" not in text
    assert "median game length per N" in text
    assert cell.locator("p.health-note").count() == 2 and "Tie share per N" in text
    assert cell.locator(".js-plotly-plot").count() == 1

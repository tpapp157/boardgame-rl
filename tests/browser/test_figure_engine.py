"""Browser checks: the drawn annotation texts (run end labels,
threshold / reference labels, panel titles) never overlap, at 1280 and
1920 px; a hover in one panel draws the same x on every panel of the grid
(lib.js), and the x-unified box names the metric and the step."""

import pytest

pytestmark = pytest.mark.browser

RUNS = "hx_ts_mixaug,hx_v1_3p"

BOXES = """() => [...document.querySelectorAll(
    'section.view:not([hidden]) .js-plotly-plot g.annotation text')]
  .filter(t => t.textContent.trim())
  .map(t => { const r = t.getBoundingClientRect();
              return [t.textContent, r.left, r.top, r.right, r.bottom]; })"""


def _overlaps(boxes, tol=0.5):
    bad = []
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a[1] < b[3] - tol and b[1] < a[3] - tol and a[2] < b[4] - tol and b[2] < a[4] - tol:
                bad.append((a[0], b[0]))
    return bad


@pytest.mark.parametrize("width", [1280, 1920])
@pytest.mark.parametrize("area", ["more", "learner", "policy"])
def test_no_label_overlap_health_more(dash, width, area):
    dash.page.set_viewport_size({"width": width, "height": 1000})
    dash.open(f"v=health&r={RUNS}&ha={area}")
    dash.settle("health")
    chart = dash.view("health").locator("section.health-cell .js-plotly-plot")
    chart.scroll_into_view_if_needed()
    dash.settle("health", ms=600)
    boxes = dash.page.evaluate(BOXES)
    assert len(boxes) >= 4, boxes
    assert not _overlaps(boxes), _overlaps(boxes)
    # labels stay inside the chart (the gutter), never past its right edge
    right = dash.page.evaluate(
        "() => document.querySelector('section.health-cell .js-plotly-plot')"
        ".getBoundingClientRect().right")
    assert max(b[3] for b in boxes) <= right + 0.5


def test_hover_sync_spike(dash):
    dash.open(f"v=health&r={RUNS}&ha=learner")
    dash.settle("health")
    sel = "section.health-cell .js-plotly-plot"
    dash.page.locator(sel).scroll_into_view_if_needed()
    dash.settle("health", ms=500)
    n_panels = dash.page.evaluate(
        f"() => Object.keys(document.querySelector('{sel}')._fullLayout)"
        ".filter(k => /^xaxis\\d*$/.test(k)).length")
    assert n_panels >= 4
    # move the mouse over the first panel's plot area, right part (both runs' x)
    box = dash.page.locator(f"{sel} .nsewdrag").first.bounding_box()
    dash.page.mouse.move(box["x"] + box["width"] * 0.8, box["y"] + box["height"] * 0.5)
    dash.page.wait_for_timeout(500)
    spikes = dash.page.evaluate(
        f"() => [...document.querySelectorAll('{sel} .xspikes .xspike')]"
        ".map(s => parseFloat(s.style.left))")
    assert len(spikes) == n_panels, spikes                 # every panel of the grid
    # panels in one column share the same pixel x
    assert len({round(x) for x in spikes}) <= 2
    head = dash.page.evaluate(
        "() => [...document.querySelectorAll('.hoverlayer .legendtitletext')]"
        ".map(t => t.textContent).join(' | ')")
    assert "probe KL" in head and "step" in head, head
    # leaving the chart clears the lines
    dash.page.mouse.move(5, 5)
    dash.page.wait_for_timeout(300)
    assert dash.page.evaluate(f"() => document.querySelectorAll('{sel} .xspike').length") == 0

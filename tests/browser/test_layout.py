"""Browser checks: chart heights come from the figures' size hints
and follow the width (min heights hold), the JS height rule matches the
Python one, and the encoding key is drawn in the card header."""

import pytest

from bgrl.dash.figures import layout

pytestmark = pytest.mark.browser

SIZES = [dict(layout.SINGLE),
         {"kind": "grid", "rows": 4, "cols": 3, **layout.PANEL, "chrome_h": layout.CHROME_H},
         {"kind": "grid", "rows": 2, "cols": 1, **layout.PANEL, "chrome_h": layout.CHROME_H},
         {"kind": "rows", "rows": 3, "row_h": 28, "chrome_h": layout.CHROME_H},
         # the event lane row adds its px at any width
         {**layout.SINGLE, "lane_h": 30},
         {"kind": "grid", "rows": 2, "cols": 2, **layout.PANEL, "chrome_h": layout.CHROME_H,
          "lane_h": 64}]


def test_js_height_rule_matches_python(dash):
    dash.open("v=runs")
    for s in SIZES:
        for w in (300, 640, 1000, 1400):
            js = dash.page.evaluate(
                "async ([s, w]) => (await import('bgrl-dash/lib.js')).figHeight(s, w)", [s, w])
            assert js == layout.height_for(s, w), (s, w)


def _heights(dash, view):
    return dash.page.evaluate(
        f"""() => [...document.querySelectorAll('section.view[data-view="{view}"] .chart.sized')]
              .map(c => [c.dataset.key || c.dataset.url, c.getBoundingClientRect().width,
                         c.getBoundingClientRect().height])""")


def test_chart_heights_follow_width(dash):
    view = "curves"                         # single charts: height = width / aspect
    dash.open("v=curves&r=hx_ts_mixaug,hx_v1_3p")
    dash.settle(view)
    wide = {k: (w, h) for k, w, h in _heights(dash, view)}
    assert wide, "no sized chart"
    dash.page.set_viewport_size({"width": 1000, "height": 900})
    dash.page.wait_for_timeout(700)                      # ResizeObserver debounce + relayout
    narrow = {k: (w, h) for k, w, h in _heights(dash, view)}
    assert set(narrow) == set(wide)
    shrunk = 0
    for k, (w0, h0) in wide.items():
        w1, h1 = narrow[k]
        assert w1 < w0
        assert h1 <= h0 + 1                                 # never taller when narrower
        assert h1 >= 200                                    # min heights hold
        shrunk += h1 < h0 - 2
    assert shrunk >= 1                                      # at least one scaled down
    # the Plotly figure's own height matches its container
    for k, _w, h in _heights(dash, view):
        ph = dash.page.evaluate(
            "k => { const el = [...document.querySelectorAll('.chart.sized')]"
            ".find(c => (c.dataset.key || c.dataset.url) === k); return el._fullLayout.height; }", k)
        assert abs(ph - h) <= 2, (k, ph, h)


def test_encoding_key_in_card_header(dash):
    dash.open("v=strength&r=hx_ts_mixaug")
    dash.settle("strength")
    keys = dash.view("strength").locator(".panel-head .enc-key")
    assert keys.count() >= 1
    text = keys.first.inner_text()
    assert "rolling median" in text and "checkpoint" in text
    # no Plotly legend on the strength charts
    assert dash.page.locator('section.view[data-view="strength"] .legend').count() == 0

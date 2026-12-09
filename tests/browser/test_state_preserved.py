"""Changing a control inside a view keeps the reader's place --
page scroll, the Curves picker's own scroll, its open groups -- and does
not re-fetch charts that did not change."""

import pytest

RUN_IDS = ["hx_ts_mixaug", "hx_v1_3p"]

pytestmark = pytest.mark.browser

KEYS = ["ratio.p95", "metrics.probe_kl_end", "games", "ratio.mean"]


def _curves(dash, keys=KEYS):
    dash.page.set_viewport_size({"width": 1400, "height": 600})
    dash.open(f"v=curves&r={','.join(RUN_IDS)}&k={','.join(keys)}")
    dash.settle("curves")


def _picker_state(dash):
    return dash.page.evaluate("""() => {
        const p = document.querySelector('section.view[data-view="curves"] .picker');
        return { top: p.scrollTop,
                 open: [...p.querySelectorAll('details.kgroup')].map(d => d.open) };
    }""")


def test_curves_toggle_keeps_page_scroll(dash):
    _curves(dash)
    dash.page.mouse.wheel(0, 500)
    dash.page.wait_for_timeout(300)
    y0 = dash.scroll_y()
    assert y0 > 200, "fixture page too short to test scrolling"
    box = dash.page.locator('section.view[data-view="curves"] .krow input').nth(3)
    box.check()
    dash.settle("curves")
    assert abs(dash.scroll_y() - y0) < 50
    box.uncheck()
    dash.settle("curves")
    assert abs(dash.scroll_y() - y0) < 50


def test_curves_toggle_keeps_picker_scroll_and_groups(dash):
    _curves(dash)
    picker = dash.page.locator('section.view[data-view="curves"] .picker')
    # open every group so the picker has something to scroll, then scroll it
    dash.page.evaluate("""() => document.querySelectorAll(
        'section.view[data-view="curves"] details.kgroup').forEach(d => d.open = true)""")
    picker.evaluate("p => { p.scrollTop = 900; }")
    before = _picker_state(dash)
    assert before["top"] > 500
    # tick a key that is visible at this scroll position
    row = dash.page.evaluate("""() => {
        const p = document.querySelector('section.view[data-view="curves"] .picker');
        const pr = p.getBoundingClientRect();
        const rows = [...p.querySelectorAll('.krow')].filter(r => {
            const b = r.getBoundingClientRect();
            return b.top > pr.top + 40 && b.bottom < pr.bottom - 40; });
        rows[0].querySelector('input').setAttribute('data-probe', '1');
        return rows.length; }""")
    assert row
    dash.page.locator('input[data-probe="1"]').click()
    dash.settle("curves")
    after = _picker_state(dash)
    assert abs(after["top"] - before["top"]) < 30
    assert after["open"] == before["open"]


def test_curves_toggle_does_not_refetch_other_charts(dash):
    _curves(dash)
    dash.page.mouse.wheel(0, 2000)          # bring every chart in view (lazy load)
    dash.settle("curves")
    n0 = len(dash.figure_requests)
    dash.page.locator('section.view[data-view="curves"] .krow input:not(:checked)').first.check()
    dash.settle("curves")
    dash.page.mouse.wheel(0, 2000)
    dash.settle("curves")
    new = dash.figure_requests[n0:]
    assert len([u for u in new if "/curves/chart" in u]) == 1, new


def test_health_run_toggle_keeps_scroll(dash):
    dash.page.set_viewport_size({"width": 1400, "height": 600})
    dash.open(f"v=health&r={','.join(RUN_IDS)}")
    dash.settle("health")
    dash.page.mouse.wheel(0, 600)
    dash.page.wait_for_timeout(300)
    y0 = dash.scroll_y()
    assert y0 > 200
    # remove a run from the shared run bar
    # (a JS click: a pointer click would scroll the bar into view first)
    dash.page.evaluate("document.querySelector('#runbar .run-chip-sel .chip-x').click()")
    dash.settle("health")
    assert abs(dash.scroll_y() - y0) < 80


def test_no_zero_height_chart_during_update(dash):
    _curves(dash)
    heights = []
    dash.page.expose_function("probeHeights", lambda hs: heights.append(hs))
    # sample chart heights right after the update starts, before charts load
    dash.page.evaluate("""() => {
        const v = document.querySelector('section.view[data-view="curves"]');
        new MutationObserver(() => window.probeHeights(
            [...v.querySelectorAll('.chart')].map(c => c.getBoundingClientRect().height)))
          .observe(v, { childList: true, subtree: true });
    }""")
    dash.page.locator('section.view[data-view="curves"] .krow input:not(:checked)').first.check()
    dash.settle("curves")
    assert heights and all(h >= 100 for hs in heights for h in hs), heights[:3]

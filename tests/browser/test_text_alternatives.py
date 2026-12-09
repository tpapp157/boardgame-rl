"""Browser checks: the data-table text alternative under the Pick
caterpillar and the Strength dot plot, the instability bar's screen-reader
text on Cycling, narrow=1 on view payloads under 1000 px, and the shared
scroll_settle helper (tests/support/browser.py) giving a stable page height,
and figure meta.notes drawn above the chart."""

import pytest

pytestmark = pytest.mark.browser
RUNS = "hx_ts_mixaug,hx_v1_3p"


def _data_table(dash, view, chart_sel):
    sec = dash.view(view)
    chart = sec.locator(chart_sel).first
    chart.wait_for(timeout=15000)
    dash.page.wait_for_function(
        f"""() => {{ const c = document.querySelector('section.view[data-view="{view}"] {chart_sel}');
                    return c && c.getAttribute('aria-details'); }}""", timeout=15000)
    det_id = chart.get_attribute("aria-details")
    det = dash.page.locator(f"#{det_id}")
    assert det.evaluate("d => d.tagName") == "DETAILS"
    assert not det.evaluate("d => d.open")                   # folded by default
    det.locator("summary").click()
    rows = det.locator("tbody tr").count()
    assert rows > 0
    assert det.locator("caption").inner_text().strip()
    return det, rows


def test_pick_caterpillar_data_table(dash, monkeypatch):
    from bgrl.dash import studies
    monkeypatch.setitem(studies.DEFAULT_OPTIONS, "n_boot", 20)    # a fast background fit
    dash.open("v=pick&r=hx_v1_3p")
    dash.settle("pick")
    dash.page.wait_for_selector('section.view[data-view="pick"] .pick-table', timeout=90000)
    dash.settle("pick")
    det, rows = _data_table(dash, "pick", ".chart.pick-cat")
    head = det.locator("thead").inner_text()
    assert "Checkpoint" in head and "95% CI" in head
    assert f"Data table ({rows} rows)" in det.locator("summary").inner_text()


def test_strength_dot_plot_data_table(dash):
    dash.open(f"v=strength&r={RUNS}")
    dash.settle("strength")
    det, _rows = _data_table(dash, "strength", ".chart.anchor-dots")
    runs = set(det.locator("tbody tr td:nth-child(2)").all_inner_texts())
    assert runs <= set(RUNS.split(",")) and runs


def test_ins_bar_screen_reader_text(dash):
    dash.open(f"v=cycling&r={RUNS}")
    dash.settle("cycling")
    ins = dash.view("cycling").locator(".ins")
    if ins.count() == 0:
        pytest.skip("no instability reading in the fixture")
    sr = ins.first.locator(".sr-only")
    assert "1 = noise" in sr.inner_text() and "reading" in sr.inner_text()
    box = sr.bounding_box()
    assert box is None or (box["width"] <= 1 and box["height"] <= 1)   # not visible


def test_view_payloads_narrow_under_1000(dash):
    seen = []
    dash.page.on("request", lambda r: seen.append(r.url) if "/api/view/" in r.url else None)
    dash.page.set_viewport_size({"width": 990, "height": 900})
    dash.open(f"v=strength&r={RUNS}")
    dash.settle("strength")
    assert seen and all("narrow=1" in u for u in seen), seen
    seen.clear()
    dash.page.set_viewport_size({"width": 1400, "height": 900})
    dash.open(f"v=pick&r=hx_v1_3p")
    dash.settle("pick")
    assert seen and not any("narrow=1" in u for u in seen), seen


def test_scroll_settle_stable_height(dash):
    dash.page.set_viewport_size({"width": 1920, "height": 1000})
    dash.open(f"v=health&r={RUNS}")
    h1 = dash.scroll_settle("health")
    h2 = dash.scroll_settle("health")
    assert h1 == h2 and h1 > 1000
    # every rendered chart was drawn: none left loading or as a skeleton
    left = dash.page.evaluate("""() => [...document.querySelectorAll(
        'section.view[data-view="health"] .chart')].filter(c => !c.closest('details:not([open])') && c.offsetParent !== null &&
        (c.classList.contains('loading') || c.querySelector('.skeleton'))).length""")
    assert left == 0


def test_figure_notes_show_above_the_chart(dash):
    """meta.notes (e.g. the range guard's "y scales differ per panel") is one
    line right above the chart; a redraw without notes removes it."""
    dash.open("v=runs")
    dash.settle("runs")
    out = dash.page.evaluate("""async () => {
        const lib = await import('/static/lib.js');
        const host = document.createElement('div');
        const el = document.createElement('div');
        host.append(el); document.body.append(host);
        const fig = n => ({data: [{x: [0, 1], y: [0, 1], type: 'scatter'}], layout: {},
                           meta: n ? {notes: n} : {}});
        lib.draw(el, fig(['y scales differ per panel', 'constant at 0']));
        const first = el.previousElementSibling && el.previousElementSibling.textContent;
        lib.draw(el, fig(null));
        const after = el.previousElementSibling ? el.previousElementSibling.className : null;
        host.remove();
        return [first, after];
    }""")
    assert out == ["y scales differ per panel · constant at 0", None]

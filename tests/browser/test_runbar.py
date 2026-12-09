"""Browser checks: one run bar for every run view, the same
selection and colours everywhere, colours unique within the selection and
equal to the charts' colours, Cycling's focus run, and the Runs view
colouring only the selected runs."""

import pytest

from bgrl.dash import theme

pytestmark = pytest.mark.browser

RUNS = ["hx_ts_mixaug", "hx_v1_3p"]


def _bar(dash):
    return dash.page.evaluate("""() => [...document.querySelectorAll('#runbar .run-chip-sel')]
        .map(c => [c.dataset.run, getComputedStyle(c).borderTopColor])""")


def _rgb(hex_colour):
    h = hex_colour.lstrip("#")
    return "rgb(" + ", ".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4)) + ")"


def test_run_bar_same_on_every_view(dash):
    dash.open(f"v=health&r={','.join(RUNS)}")
    dash.settle("health")
    first = _bar(dash)
    assert [r for r, _ in first] == RUNS
    cols = [c for _, c in first]
    assert len(set(cols)) == 2                                   # unique in the selection
    assert set(cols) <= {_rgb(c) for c in theme.LIGHT["runs"]}
    for v in ("strength", "curves", "cycling"):
        dash.page.locator(f'#nav a[data-view="{v}"]').click()
        dash.settle(v)
        assert dash.page.locator("#runbar").is_visible()
        if v == "cycling":
            # a one-run view keeps the focus run's colour and greys
            # the other selected runs as context (same runs, same order)
            bar = _bar(dash)
            assert [r for r, _ in bar] == RUNS and bar[0] == first[0], v
            assert bar[1][1] != first[1][1], v
        else:
            assert _bar(dash) == first, v                        # same runs, same colours
        txt = dash.page.inner_text("#runbar")
        assert "null" not in txt and "undefined" not in txt, txt
        # the views have no run picker of their own
        assert dash.view(v).locator(".run-bar, .cycling-runs, label.ctl.run").count() == 0
    # the charts draw each run in its bar colour
    dash.page.locator('#nav a[data-view="curves"]').click()
    dash.settle("curves")
    trace_cols = dash.page.evaluate("""() => {
        const el = document.querySelector('section.view[data-view="curves"] .js-plotly-plot');
        const out = {};
        for (const t of el.data) if (t.meta && t.meta.role === 'series' && t.meta.run)
          out[t.meta.run] = t.line.color;
        return out; }""")
    for run, col in first:
        assert _rgb(trace_cols[run]) == col, run
    # Runs: no bar; colour dots for the selected runs only
    dash.page.locator('#nav a[data-view="runs"]').click()
    dash.page.wait_for_selector('section.view[data-view="runs"] table.data', timeout=15000)
    assert not dash.page.locator("#runbar").is_visible()


def test_add_and_remove_runs(dash):
    dash.open("v=strength&r=hx_ts_mixaug")
    dash.settle("strength")
    assert [r for r, _ in _bar(dash)] == ["hx_ts_mixaug"]
    # with few runs the unselected ones are plain chips: one click adds
    dash.page.locator('#runbar .run-chip-off[data-run="hx_v1_3p"]').click()
    dash.settle("strength")
    assert [r for r, _ in _bar(dash)] == RUNS
    assert "r=hx_ts_mixaug,hx_v1_3p" in dash.page.url
    dash.page.locator('#runbar .run-chip-sel[data-run="hx_ts_mixaug"] .chip-x').click()
    dash.settle("strength")
    assert [r for r, _ in _bar(dash)] == ["hx_v1_3p"]
    # the last run cannot be removed (no x on a lone chip)
    assert dash.page.locator("#runbar .chip-x").count() == 0


def test_cycling_focus_run(dash):
    dash.open(f"v=cycling&r={','.join(RUNS)}")
    dash.settle("cycling")
    focus = dash.page.locator("#runbar .run-chip-sel.focus")
    assert focus.count() == 1 and focus.get_attribute("data-run") == RUNS[0]
    assert "Showing hx_ts_mixaug" in dash.view("cycling").inner_text()
    dash.page.locator(f'#runbar .run-chip-sel[data-run="{RUNS[1]}"] .chip-main').click()
    dash.settle("cycling")
    assert dash.page.locator("#runbar .run-chip-sel.focus").get_attribute("data-run") == RUNS[1]
    assert "cr=hx_v1_3p" in dash.page.url
    assert "Showing hx_v1_3p" in dash.view("cycling").inner_text()
    # the selection itself is unchanged: focus is not selection
    assert [r for r, _ in _bar(dash)] == RUNS


def test_runs_view_colours_only_selected(dash):
    dash.open("v=runs&r=hx_v1_3p")
    dash.page.wait_for_selector('section.view[data-view="runs"] table.data', timeout=15000)
    dots = dash.page.evaluate("""() => Object.fromEntries([...document.querySelectorAll(
        'section.view[data-view="runs"] table.data tr[data-run]')].map(tr =>
        [tr.dataset.run, getComputedStyle(tr.querySelector('.run-chip')).backgroundColor]))""")
    # an unselected run's square is an empty slot, not grey
    assert dots["hx_ts_mixaug"] == "rgba(0, 0, 0, 0)"
    assert dots["hx_v1_3p"] in {_rgb(c) for c in theme.LIGHT["runs"]}

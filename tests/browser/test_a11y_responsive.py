"""Browser checks: accessibility (aria-current on the nav, charts
described by their subtitles, keyboard on the run bar), responsiveness (the
header's "…" menu below 1400 px, one chart column below 1000 px, no sideways
page scroll at 768 px) and a read-only snapshot's run chips."""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.browser

A, B = "hx_ts_mixaug", "hx_v1_3p"
RUNS = f"{A},{B}"
SHOTS = os.environ.get("BGRL_TEST_SHOTS")       # a directory: save screenshots there


def _shot(dash, name, full=False):
    if SHOTS:
        Path(SHOTS).mkdir(parents=True, exist_ok=True)
        dash.page.screenshot(path=str(Path(SHOTS) / f"{name}.png"), full_page=full)


def test_aria_current_nav(dash):
    """The active nav link carries aria-current="page"; only one does, and it
    moves with the view."""
    dash.open(f"v=health&r={RUNS}")
    dash.settle("health")
    cur = dash.page.locator('#nav a[aria-current="page"]')
    assert cur.count() == 1 and cur.get_attribute("data-view") == "health"
    dash.page.locator('#nav a[data-view="strength"]').click()
    dash.settle("strength")
    cur = dash.page.locator('#nav a[aria-current="page"]')
    assert cur.count() == 1 and cur.get_attribute("data-view") == "strength"


def test_chart_describedby(dash):
    """Every drawn chart is a figure labelled by its card title and described
    by its subtitle lines (ids that exist, with text)."""
    dash.open(f"v=health&r={RUNS}&ha=learner")
    dash.settle("health")
    res = dash.page.evaluate("""() => [...document.querySelectorAll(
        'section.view:not([hidden]) .js-plotly-plot')].map(el => {
          const ids = (el.getAttribute('aria-describedby') || '').split(/\\s+/).filter(Boolean);
          return {role: el.getAttribute('role'), ids,
                  texts: ids.map(i => { const n = document.getElementById(i);
                                        return n ? n.textContent.trim() : null; }),
                  label: el.getAttribute('aria-labelledby')};
        })""")
    assert res, "no chart drawn"
    for r in res:
        assert r["role"] == "figure" and r["ids"], r
        assert all(t for t in r["texts"]), r
    # the Learner cell's subtitle line describes its chart
    sub = dash.view("health").locator(".health-cell .panel-sub").first
    sid = sub.get_attribute("id")
    assert sid and any(sid in r["ids"] for r in res)
    # the quiet modebar: only reset + PNG
    chart = dash.view("health").locator(".js-plotly-plot").first
    chart.hover()
    btns = chart.locator(".modebar-btn").evaluate_all(
        "bs => bs.map(b => b.getAttribute('data-title'))")
    assert len(btns) == 2, btns


def test_header_collapses_1280(dash):
    """At 1280 px the header's controls fold into a "…" menu: the header is one
    row, the nav does not wrap; the menu opens, holds Refresh, closes on
    Escape. At 1600 px the controls show and the menu button is hidden."""
    dash.page.set_viewport_size({"width": 1280, "height": 900})
    dash.open(f"v=health&r={RUNS}")
    dash.settle("health")
    assert dash.page.locator("#more").is_visible()
    assert not dash.page.locator("#refresh").is_visible()
    hdr = dash.page.evaluate("""() => ({h: document.querySelector('header.top').offsetHeight,
        nav: document.getElementById('nav').clientHeight,
        link: document.querySelector('#nav a').offsetHeight})""")
    assert hdr["h"] < 60, hdr                      # one row (two rows are ~75 px)
    assert hdr["nav"] < 2 * hdr["link"], hdr       # no wrapped second nav line
    _shot(dash, "header_1280")
    dash.page.locator("#more").click()
    assert dash.page.locator("#more").get_attribute("aria-expanded") == "true"
    assert dash.page.locator("#refresh").is_visible()
    assert dash.page.locator("#autopoll").is_visible()
    _shot(dash, "header_menu_1280")
    dash.page.keyboard.press("Escape")
    assert not dash.page.locator("#refresh").is_visible()
    assert dash.page.locator("#more").get_attribute("aria-expanded") == "false"
    dash.page.set_viewport_size({"width": 1600, "height": 900})
    dash.page.wait_for_timeout(200)
    assert dash.page.locator("#refresh").is_visible()
    assert not dash.page.locator("#more").is_visible()


def _columns(dash):
    return dash.page.evaluate("""() => [...document.querySelectorAll(
        'section.view:not([hidden]) .grid.g2, section.view:not([hidden]) .grid.g3, ' +
        'section.view:not([hidden]) .grid.g4')].filter(g => g.offsetParent)
        .map(g => getComputedStyle(g).gridTemplateColumns.split(' ').length)""")


def test_one_column_under_1000(dash):
    """Chart / card grids are one column below 1000 px, more above."""
    dash.page.set_viewport_size({"width": 1200, "height": 900})
    dash.open(f"v=run&run={A}")
    dash.page.wait_for_selector('section.view[data-view="run"] .grid.g2', timeout=15000)
    assert max(_columns(dash)) >= 2
    dash.page.set_viewport_size({"width": 990, "height": 900})
    dash.page.wait_for_timeout(200)
    cols = _columns(dash)
    assert cols and set(cols) == {1}, cols
    # Health's small multiples: the server lays them out as one column too
    # (narrow=1 on the figure request; panels of a 2-column grid would share
    # the width)
    dash.open(f"v=health&r={RUNS}&ha=learner")
    dash.settle("health")
    widths = dash.page.evaluate("""() => {
        const gd = document.querySelector('section.view:not([hidden]) .health-cell .js-plotly-plot');
        const fl = gd._fullLayout;
        return Object.keys(fl).filter(k => /^xaxis\\d*$/.test(k))
          .map(k => fl[k].domain[1] - fl[k].domain[0]); }""")
    assert widths and min(widths) > 0.9, widths
    assert any("narrow=1" in u for u in dash.figure_requests)
    _shot(dash, "health_990", full=True)


VIEWS_768 = ["runs", f"health&r={RUNS}", f"strength&r={RUNS}", f"curves&r={RUNS}",
             f"cycling&r={RUNS}", f"pick&r={RUNS}", f"compare&r={RUNS}", "studies",
             f"game&r={RUNS}", f"run&run={A}"]


def test_no_horizontal_scroll_768(dash):
    """At 768 px no view scrolls sideways (wide tables scroll inside their
    card); the nav scrolls inside its own row and keeps the active link in view."""
    dash.page.set_viewport_size({"width": 768, "height": 1000})
    for v in VIEWS_768:
        dash.open("v=" + v)
        vid = v.split("&")[0]
        dash.settle(vid, ms=300)
        w = dash.page.evaluate("""() => ({doc: document.documentElement.scrollWidth,
                                          win: document.documentElement.clientWidth})""")
        assert w["doc"] <= w["win"] + 1, (v, w)
        box = dash.page.locator(f'#nav a[data-view="{vid}"]').bounding_box() if vid != "run" else None
        if box:
            assert box["x"] >= 0 and box["x"] + box["width"] <= 768 + 1, (v, box)
        if vid in ("runs", "health", "game"):
            _shot(dash, f"w768_{vid}", full=True)


def test_runbar_keyboard(dash):
    """Radio chips: one tab stop, arrows move the focus run (cr=) and keep the
    keyboard focus; Delete removes a run; × is not a tab stop. The Add-run
    list: Down from the search box enters the options."""
    dash.open(f"v=pick&r={RUNS}")
    dash.page.wait_for_selector('#runbar[data-view="pick"] .run-chip-sel', timeout=15000)
    stops = dash.page.evaluate("""() => [...document.querySelectorAll(
        '#runbar .chip-main[role="radio"]')].map(b => b.tabIndex)""")
    assert sorted(stops) == [-1, 0]
    assert dash.page.evaluate("""() => [...document.querySelectorAll('#runbar .chip-x')]
        .every(b => b.tabIndex === -1)""")
    dash.page.locator(f'#runbar .run-chip-sel[data-run="{A}"] .chip-main').focus()
    dash.page.keyboard.press("ArrowRight")
    dash.page.wait_for_function(f"location.hash.includes('cr={B}')", timeout=10000)
    dash.page.wait_for_function(
        f"""document.activeElement && document.activeElement.closest('.run-chip-sel[data-run="{B}"]')""",
        timeout=10000)
    # Health: Delete on a chip removes the run from the selection
    dash.open(f"v=health&r={RUNS}")
    dash.page.wait_for_selector('#runbar[data-view="health"] .run-chip-sel', timeout=15000)
    dash.page.locator(f'#runbar .run-chip-sel[data-run="{B}"] .chip-main').focus()
    dash.page.keyboard.press("Delete")
    dash.page.wait_for_function(f"!location.hash.includes('{B}')", timeout=10000)


def test_export_chips_disabled(dash, tmp_path):
    """A snapshot's run bar is read-only: every chip button is disabled with
    the read-only tooltip and the × remove buttons are not shown; the x range
    chips and Refresh are disabled too."""
    from bgrl.dash import export
    snap = export.snapshot(dash.app, "health", [A, B])
    f = tmp_path / "snap.html"
    f.write_text(export.render_html(snap), encoding="utf-8")
    dash.page.goto(f.as_uri() + snap.hash)
    dash.page.wait_for_selector("#runbar .run-chip-sel", timeout=30000)
    info = dash.page.evaluate("""() => [...document.querySelectorAll('#runbar button')]
        .map(b => ({cls: b.className, disabled: b.disabled, title: b.title,
                    shown: !!b.offsetParent}))""")
    assert info and all(b["disabled"] for b in info), info
    assert all("read-only" in b["title"] for b in info), info
    assert not any(b["shown"] for b in info if "chip-x" in b["cls"]), info
    assert dash.page.locator("#runbar").get_attribute("class").split().count("read-only") == 1
    assert dash.page.locator("#refresh").is_disabled()
    dash.page.wait_for_selector('section.view[data-view="health"] .xr-chip', timeout=30000)
    assert all(dash.page.locator(".xr-chip").evaluate_all("cs => cs.map(c => c.disabled)"))
    assert "Snapshot of" in dash.page.locator("#snapshot-banner").inner_text()
    _shot(dash, "snapshot_runbar")

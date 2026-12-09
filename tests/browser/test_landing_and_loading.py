"""Browser checks: the Health grid's facts are never cut, the Runs
landing (tick boxes always visible, "Compare (select 2-4)", a sticky Run
column, last finished cards when nothing is live), auto-refresh on while a
run is live, and the loading skeleton before a figure."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.browser
RUNS = Path(__file__).resolve().parents[1] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0                        # = conftest.NOW: the fixture runs are live
LATE = NOW + 3 * 86400                    # three days on: nothing is live
RUN_IDS = "hx_ts_mixaug,hx_v1_3p"


class Page:
    """The conftest Page helper's subset (conftest is not importable under
    --import-mode=importlib): console errors fail the test."""

    def __init__(self, page, app):
        self.page, self.app = page, app
        self.errors: list[str] = []
        page.on("console", lambda m: self.errors.append(f"{m.type}: {m.text}")
                if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: self.errors.append(f"pageerror: {e}"))

    def open(self, hash_: str) -> None:
        self.page.goto(self.app.url + "#" + hash_)
        self.page.wait_for_selector("#nav a", timeout=15000)

    def view(self, v: str):
        return self.page.locator(f'section.view[data-view="{v}"]')

    def settle(self, v: str, ms: int = 400) -> None:
        self.page.wait_for_selector(f'section.view[data-view="{v}"]:not([hidden])',
                                    timeout=15000)
        self.page.wait_for_timeout(ms)
        self.page.wait_for_function("!document.querySelector('.chart.loading')",
                                    timeout=60000)
        self.page.wait_for_timeout(ms)

CUT = """() => [...document.querySelectorAll('.hs-reason, .mreason')]
    .filter(e => e.offsetParent && (e.scrollWidth > e.clientWidth + 1
                                    || getComputedStyle(e).textOverflow === 'ellipsis'))
    .map(e => e.textContent)"""


@pytest.mark.parametrize("width", [1280, 1920])
def test_health_grid_no_ellipsis(dash, width):
    """Every Health matrix cell and Run page strip cell shows its one fact
    whole (it wraps, never '...'); there are no Area chips: the grid
    header selects the area."""
    dash.page.set_viewport_size({"width": width, "height": 1000})
    dash.open(f"v=health&r={RUN_IDS}")
    dash.settle("health")
    view = dash.view("health")
    assert view.locator(".mreason").count() == 12
    assert dash.page.evaluate(CUT) == []
    assert view.locator(".area-tabs").count() == 0
    assert view.locator("button.chip", has_text="Data").count() == 0     # no Area chips
    view.locator("button.area-head", has_text="System").click()
    dash.settle("health")
    assert "ha=system" in dash.page.url
    assert view.locator('section.health-cell[data-cell="system"]').count() == 1
    # More health has no column: its own toggle
    view.locator("button.more-health").click()
    dash.settle("health")
    assert "ha=more" in dash.page.url
    # the Run page's strip
    dash.open("v=run&run=hx_ts_mixaug")
    dash.settle("run")
    assert dash.view("run").locator(".hs-reason").count() == 6
    assert dash.page.evaluate(CUT) == []


def test_runs_checkbox_visible_and_compare_label(dash):
    dash.open("v=runs")
    dash.settle("runs")
    view = dash.view("runs")
    picks = view.locator("tr.run-row input.pick")
    assert picks.count() == 2
    # visible without hovering the row, inside the Run column
    dash.page.mouse.move(0, 0)
    for i in range(2):
        b = picks.nth(i)
        assert b.is_visible()
        assert b.evaluate("e => getComputedStyle(e).visibility") == "visible"
        assert b.evaluate("e => e.closest('td').classList.contains('run-col')")
    cmp = view.locator("button.compare-btn")
    assert cmp.inner_text() == "Compare (select 2-4)" and cmp.is_disabled()
    picks.nth(0).check()
    assert cmp.inner_text() == "Compare (select 2-4)" and cmp.is_disabled()
    picks.nth(1).check()
    assert cmp.inner_text() == "Compare (2)" and cmp.is_enabled()
    # an unselected run's swatch is an empty slot, not a grey square
    chips = view.locator("tr.run-row td.run-col .run-chip")
    assert chips.count() == 2
    assert all(c.evaluate("e => e.classList.contains('off') && "
                          "getComputedStyle(e).backgroundColor === 'rgba(0, 0, 0, 0)'")
               for c in chips.all())
    # Strength: one column per quantity, an N cue in every cell, the spark's range
    assert view.locator("th", has_text="Fair share · 1 learner vs bots").count() == 1
    cues = view.locator("td.strength-cell .n-cue").all_inner_texts()
    assert sorted(cues) == ["3p", "pooled N"]
    assert view.locator("td.strength-cell .spark-range").count() == 2
    assert view.locator("td.strength-cell svg.spark circle.end").count() == 2
    # the shared warning: a collapsed "1 note" chip, plain words, technical text behind (?)
    chip = view.locator(".caption-row details.notes-chip")
    assert chip.count() == 1 and chip.locator("summary").inner_text().strip() == "1 note"
    assert "one bucket" not in view.locator(".caption-row").inner_text()
    chip.locator("summary").click()
    li = chip.locator(".notes-list li")
    assert "only one group" in li.inner_text()
    assert "one bucket" in li.locator(".info-pop").text_content()
    # right-sized: full width only from 8 data columns on 
    _right_sized(view)


def _right_sized(view):
    t = view.locator(".runs-table table.data")
    n = t.evaluate("t => [...t.tHead.rows[0].cells].filter(c => !c.classList.contains('actions')).length")
    w = t.evaluate("t => [t.getBoundingClientRect().width, t.parentElement.getBoundingClientRect().width]")
    fit = t.evaluate("t => t.classList.contains('fit')")
    assert fit == (n < 8), n
    assert (w[0] < w[1] - 50) if fit else abs(w[0] - w[1]) < 2, (n, w)


def test_runs_sticky_first_column(dash):
    dash.page.set_viewport_size({"width": 760, "height": 900})
    dash.open("v=runs")
    dash.settle("runs")
    view = dash.view("runs")
    # make the table wider than the page: the "What differs" columns
    view.locator("label.toggle", has_text="What differs").locator("input").check()
    dash.settle("runs")
    first = view.locator(".runs-table thead th").first
    assert first.inner_text().strip() == "Run"
    assert first.evaluate("e => getComputedStyle(e).position") == "sticky"
    wrap = view.locator(".runs-table .table-wrap")
    assert wrap.evaluate("e => e.scrollWidth > e.clientWidth + 50")
    cell = view.locator("tr.run-row td.run-col").first
    x0 = cell.evaluate("e => e.getBoundingClientRect().left")
    wrap.evaluate("e => { e.scrollLeft = 400; }")
    dash.page.wait_for_timeout(150)
    assert wrap.evaluate("e => e.scrollLeft") > 100
    assert abs(cell.evaluate("e => e.getBoundingClientRect().left") - x0) < 1.5
    other = view.locator("tr.run-row td").nth(2)          # a non-sticky cell moved
    assert other.evaluate("e => e.getBoundingClientRect().left") < x0 + 200
    view.locator("label.toggle", has_text="What differs").locator("input").uncheck()


@pytest.fixture(scope="module")
def late_app(tmp_path_factory):
    from bgrl.dash import decl as D
    from bgrl.dash.scope import resolve_scope
    from bgrl.dash.server import DashApp
    from bgrl.dash.store import Store

    from fixtures.dash.undeclared import pin_undeclared
    D.clear()
    pin_undeclared()
    store = tmp_path_factory.mktemp("store_late")
    a = DashApp(RUNS, resolve_scope("hexrailway"),
                store=Store(RUNS, "hexrailway", override=store), clock=lambda: LATE)
    with a:
        yield a


def test_recent_cards_without_status(browser, late_app):
    ctx = browser.new_context(viewport={"width": 1400, "height": 900})
    d = Page(ctx.new_page(), late_app)
    try:
        d.open("v=runs")
        d.settle("runs")
        view = d.view("runs")
        assert view.locator("h2.section", has_text="Recent activity (2)").count() == 1
        cards = view.locator(".run-cards .run-card")
        assert set(cards.evaluate_all("els => els.map(e => e.dataset.run)")) == \
            {"hx_ts_mixaug", "hx_v1_3p"}
        # days after the last activity: every row listed, no state word anywhere
        assert view.locator("tr.run-row").count() == 2 and view.locator("tr.fold").count() == 0
        heads = view.locator(".runs-table thead th .th-label").all_inner_texts()
        assert "Status" not in heads and "Last update" in heads
        text = view.inner_text().lower()
        assert not [w for w in ("finished (", "stalled", "stale", "running") if w in text]
        assert "next cycle" not in d.page.locator("#asof").inner_text()
        assert d.page.locator("#autopoll").is_checked()
        _right_sized(view)
    finally:
        ctx.close()
    assert not d.errors, "console errors:\n" + "\n".join(d.errors)


def test_autorefresh_on_and_kept_in_hash(dash):
    dash.open("v=runs")
    dash.settle("runs")
    box = dash.page.locator("#autopoll")
    assert box.is_checked()
    box.uncheck()
    assert "ar=0" in dash.page.url
    dash.page.locator('#nav a[data-view="health"]').click()
    dash.settle("health")
    assert "ar=0" in dash.page.url and not box.is_checked()     # the choice travels
    box.check()
    assert "ar=1" in dash.page.url


def test_skeleton_before_figure(dash):
    """The panel title is drawn before its figure; until the figure arrives
    the chart holds a skeleton (axes and gridlines in the rule colours) and
    a centred spinner that shows only after 300 ms."""
    held, gate = [], {"open": False}

    def hold(route):
        if gate["open"]:
            route.continue_()
        else:
            held.append(route)
    dash.page.route("**/api/figure/**", hold)
    try:
        dash.open(f"v=health&r={RUN_IDS}&ha=learner")
        cell = dash.view("health").locator('section.health-cell[data-cell="learner"]')
        cell.locator(".panel-title").wait_for(timeout=15000)
        dash.page.wait_for_function("document.querySelectorAll('.health-cell .chart .skeleton').length > 0",
                                    timeout=15000)
        assert cell.locator(".panel-title").inner_text().strip() == "Learner"
        assert cell.locator(".js-plotly-plot").count() == 0
        sk = cell.locator(".chart .skeleton").first
        assert sk.locator(".sk-plot").evaluate(
            "e => getComputedStyle(e).borderLeftStyle === 'solid' && "
            "getComputedStyle(e).backgroundImage.includes('linear-gradient')")
        spin = sk.locator(".sk-spin")
        assert spin.evaluate("e => getComputedStyle(e).animationDelay").startswith("0.3s")
        dash.page.wait_for_timeout(500)
        assert spin.evaluate("e => getComputedStyle(e).opacity") == "1"
        box = spin.bounding_box()
        chart = cell.locator(".chart").first.bounding_box()
        assert abs((box["x"] + box["width"] / 2) - (chart["x"] + chart["width"] / 2)) < 3
    finally:
        gate["open"] = True
        for r in held:
            r.continue_()
    cell.locator(".js-plotly-plot").first.wait_for(timeout=30000)
    dash.settle("health")
    assert cell.locator(".chart .skeleton").count() == 0

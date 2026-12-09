"""Browser checks: the run bar on every view that takes runs with
the view's arity (Compare 2-4 and the bar is its picker; Pick / Cycling /
Gallery one focus run with the rest greyed as context; Health / Strength /
Curves / Game 1-4), the grouped nav (Monitor | Decide | Inspect), the Runs
table's grouping and filter, and the x range control in the hash."""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.browser

A, B = "hx_ts_mixaug", "hx_v1_3p"
RUNS = f"{A},{B}"
SHOTS = os.environ.get("BGRL_TEST_SHOTS")       # a directory: save screenshots there


def _shot(dash, name):
    if SHOTS:
        Path(SHOTS).mkdir(parents=True, exist_ok=True)
        dash.page.screenshot(path=str(Path(SHOTS) / f"{name}.png"))


def _bar_ready(dash, view):
    dash.page.wait_for_selector(f'section.view[data-view="{view}"]:not([hidden])', timeout=15000)
    dash.page.wait_for_selector(f'#runbar[data-view="{view}"]:not([hidden]) .run-chip-sel',
                                timeout=15000)


def _chips(dash):
    return dash.page.evaluate("""() => [...document.querySelectorAll('#runbar .run-chip-sel')]
        .map(c => ({run: c.dataset.run, focus: c.classList.contains('focus'),
                    context: c.classList.contains('context'),
                    checked: c.querySelector('.chip-main').getAttribute('aria-checked')}))""")


ARITY = {"health": "1-4", "strength": "1-4", "curves": "1-4", "game": "1-4",
         "cycling": "1-1", "pick": "1-1", "gallery": "1-1", "compare": "2-4"}


def test_runbar_on_every_run_view(dash):
    """Every view that takes runs shows the bar with its arity; Runs and
    Studies (no runs) do not; Pick has no run chips of its own."""
    dash.open(f"v=health&r={RUNS}")
    for v, arity in ARITY.items():
        dash.page.locator(f'#nav a[data-view="{v}"]').click()
        _bar_ready(dash, v)
        bar = dash.page.locator("#runbar")
        assert bar.get_attribute("data-arity") == arity, v
        assert [c["run"] for c in _chips(dash)] == [A, B], v        # one selection everywhere
        txt = bar.inner_text()
        assert "null" not in txt and "undefined" not in txt, (v, txt)
        if arity == "1-1":
            assert bar.locator('[role="radiogroup"]').count() == 1, v
    for v in ("runs", "studies"):
        dash.page.locator(f'#nav a[data-view="{v}"]').click()
        dash.page.wait_for_selector(f'section.view[data-view="{v}"]:not([hidden])', timeout=15000)
        dash.page.wait_for_timeout(300)
        assert not dash.page.locator("#runbar").is_visible(), v
    # Pick has no run chips of its own: the bar is the only run picker
    dash.open(f"v=pick&r={RUNS}")
    _bar_ready(dash, "pick")
    assert dash.view("pick").locator('.chip-group[aria-label="Run"]').count() == 0


def test_arity_enforced(dash):
    """Pick with 2 selected runs shows ONE focus run (◉, aria-checked); the
    other stays selected, greyed as context. Choosing it moves the focus
    (cr=) without changing the selection; Health shows both again."""
    dash.open(f"v=health&r={RUNS}")
    _bar_ready(dash, "health")
    assert not any(c["focus"] or c["context"] for c in _chips(dash))
    dash.page.locator('#nav a[data-view="pick"]').click()
    _bar_ready(dash, "pick")
    chips = _chips(dash)
    assert [(c["run"], c["focus"], c["context"], c["checked"]) for c in chips] == \
        [(A, True, False, "true"), (B, False, True, "false")]
    assert f"Showing {A}" in dash.view("pick").inner_text()
    _shot(dash, "pick_context")
    dash.page.locator(f'#runbar .run-chip-sel[data-run="{B}"] .chip-main').click()
    dash.page.wait_for_function(f"location.hash.includes('cr={B}')", timeout=10000)
    dash.page.wait_for_selector(f'#runbar .run-chip-sel.focus[data-run="{B}"]', timeout=10000)
    dash.page.wait_for_function(
        f"""document.querySelector('section.view[data-view="pick"]').innerText.includes('Showing {B}')""",
        timeout=15000)
    assert f"r={RUNS}" in dash.page.url                         # the selection is unchanged
    # the focus is shared by the one-run views; Health keeps every run
    dash.page.locator('#nav a[data-view="cycling"]').click()
    _bar_ready(dash, "cycling")
    assert [c["run"] for c in _chips(dash) if c["focus"]] == [B]
    dash.page.locator('#nav a[data-view="health"]').click()
    _bar_ready(dash, "health")
    assert [(c["run"], c["focus"], c["context"]) for c in _chips(dash)] == \
        [(A, False, False), (B, False, False)]


def test_compare_picks_from_runbar(dash):
    """Compare with one run: the bar says how many more it needs; adding a
    run in the bar opens the verdict matrix."""
    dash.open(f"v=compare&r={A}")
    _bar_ready(dash, "compare")
    hint = dash.page.locator("#runbar .runbar-hint")
    assert "needs 2–4 runs: add 1 more" in hint.inner_text()
    assert "Compare needs 2 to 4 runs" in dash.view("compare").inner_text()
    _shot(dash, "compare_one")
    dash.page.locator(f'#runbar .run-chip-off[data-run="{B}"]').click()
    dash.page.wait_for_selector('section.view[data-view="compare"] table.verdict-matrix', timeout=30000)
    assert f"r={RUNS}" in dash.page.url
    assert [c["run"] for c in _chips(dash)] == [A, B]
    assert "add 1 more" not in dash.page.inner_text("#runbar")


@pytest.mark.parametrize("width", [1280, 1920])
def test_nav_groups(dash, width):
    """The nav is three labelled groups with separators, in a fixed order; the
    Pick checkpoint view is "Pick" in the nav."""
    dash.page.set_viewport_size({"width": width, "height": 900})
    dash.open("v=runs")
    groups = dash.page.evaluate("""() => [...document.querySelectorAll('#nav .nav-group')]
        .map(g => [g.dataset.group, g.getAttribute('aria-label'),
                   [...g.querySelectorAll('a')].map(a => a.textContent.trim())])""")
    assert groups == [
        ["monitor", "Monitor", ["Runs", "Health", "Strength", "Cycling", "Curves"]],
        ["decide", "Decide", ["Pick", "Compare"]],
        ["inspect", "Inspect", ["Studies", "Gallery", "Game"]]]
    assert dash.page.locator("#nav .nav-sep").count() == 2
    # every link is visible and inside the viewport
    boxes = dash.page.evaluate("""() => [...document.querySelectorAll('#nav a')]
        .map(a => { const r = a.getBoundingClientRect(); return [r.left, r.right, r.height]; })""")
    assert all(left >= 0 and right <= width and hgt > 0 for left, right, hgt in boxes)
    _shot(dash, f"nav_{width}")


def test_x_range_in_hash(dash):
    """The x range chips write xr= to the hash, the charts are fetched with
    it, and a reload keeps the choice."""
    dash.open(f"v=health&r={RUNS}")
    dash.settle("health")
    head = dash.view("health").locator(".view-head")
    grp = head.locator('.chip-group[aria-label="x range"]')
    assert grp.locator(".chip").all_inner_texts() == ["All", "Last 20 cycles", "Last 50"]
    assert grp.locator('.chip[aria-pressed="true"]').inner_text() == "All"
    n0 = len(dash.figure_requests)
    grp.locator(".chip", has_text="Last 20 cycles").click()
    dash.page.wait_for_function("location.hash.includes('xr=20')", timeout=10000)
    dash.settle("health")
    assert any("xr=20" in u for u in dash.figure_requests[n0:])
    dash.page.reload()
    dash.settle("health")
    grp = dash.view("health").locator('.view-head .chip-group[aria-label="x range"]')
    assert grp.locator('.chip[aria-pressed="true"]').inner_text() == "Last 20 cycles"
    # the same control on the other shared-x pages, reading the same hash key
    for v in ("strength", "curves"):
        dash.page.locator(f'#nav a[data-view="{v}"]').click()
        dash.settle(v)
        g = dash.view(v).locator('.chip-group[aria-label="x range"]')
        assert g.locator('.chip[aria-pressed="true"]').inner_text() == "Last 20 cycles", v


def test_runs_group_and_filter(dash):
    """Runs: group by a facet (collapsible group rows, rg= in the hash) and
    a text filter over names and facet values (rf=)."""
    dash.open("v=runs")
    view = dash.view("runs")
    dash.page.wait_for_selector('section.view[data-view="runs"] table.data', timeout=15000)
    sel = view.locator(".runs-group select")
    opts = sel.locator("option").evaluate_all("os => os.map(o => o.value)")
    assert opts[0] == "" and len(opts) >= 2
    facet = next(o for o in opts if o.startswith("f:"))
    sel.select_option(facet)
    dash.page.wait_for_function(
        f"new URLSearchParams(location.hash.slice(1)).get('rg') === '{facet}'", timeout=10000)
    heads = view.locator("tr.group-head")
    assert heads.count() >= 2
    assert view.locator("tr[data-run]").count() == 2
    _shot(dash, "runs_grouped")
    heads.first.locator("button").click()               # collapse the first group
    assert view.locator("tr.group-head").first.locator("button") \
        .get_attribute("aria-expanded") == "false"
    assert view.locator("tr[data-run]").count() == 1
    view.locator("tr.group-head").first.locator("button").click()        # open again
    assert view.locator("tr[data-run]").count() == 2
    # the filter: by name
    box = view.locator("input.runs-filter")
    box.fill("v1_3p")
    assert [r for r in view.locator("tr[data-run]").evaluate_all("rs => rs.map(r => r.dataset.run)")] == [B]
    assert view.locator(".filter-count").inner_text() == "1 of 2"
    dash.page.wait_for_function("location.hash.includes('rf=v1_3p')", timeout=5000)
    box.fill("no-such-run")
    assert view.locator("tr.no-match").count() == 1
    box.fill("")
    assert view.locator("tr[data-run]").count() == 2


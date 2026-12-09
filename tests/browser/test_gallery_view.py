"""The Gallery in a browser on a real toy Goofspiel run (CPU):
gallery results for 2 of 3 checkpoints. The grid shows a board per state;
a state shows its board, the slider ticks (one hollow), moves with their
fixed colours, the viewer toggle (Goofspiel hides hands) and the A - B mode;
arrow keys step between computed checkpoints. No console errors."""

import os

import pytest

from bgrl.analysis.cpu import cpu_guard
from bgrl.dash import jobs
from bgrl.dash import states as S
from bgrl.dash.meta import run_meta
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store

from fixtures.analysis_toy import build_toy_run

pytestmark = pytest.mark.browser
SHOTS = os.environ.get("BGRL_TEST_SHOTS")          # a dir: save screenshots for review


@pytest.fixture(scope="module")
def toy_app(tmp_path_factory):
    root = tmp_path_factory.mktemp("gal_runs")
    rd = build_toy_run(root)
    store = Store(root, "bgrl", override=tmp_path_factory.mktemp("gal_store")).ensure()
    meta = run_meta(rd.path)
    S.sample(store, meta, n=6, seed=1)
    jobs.run_compute(store, meta, jobs=["gallery", "value"], steps=[0, 10],
                     guard=cpu_guard(threads=2), out=None)
    app = DashApp(root, resolve_scope("bgrl"), store=store, clock=lambda: 0.0)
    with app:
        yield app


def _shot(page, name):
    if SHOTS:
        page.screenshot(path=os.path.join(SHOTS, name), full_page=True)


def _images_loaded(page, sel):
    return page.evaluate(f"""() => [...document.querySelectorAll('{sel}')]
        .map(i => i.complete && i.naturalWidth > 0)""")


def test_gallery_grid_state_and_modes(browser, toy_app):
    ctx = browser.new_context(viewport={"width": 1400, "height": 900})
    page = ctx.new_page()
    errors = []
    page.on("console", lambda m: errors.append(f"{m.type}: {m.text}")
            if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    try:
        page.goto(toy_app.url + "#v=gallery&r=toy")
        view = page.locator('section.view[data-view="gallery"]')
        page.wait_for_selector('section.view[data-view="gallery"] .gal-thumb', timeout=20000)
        thumbs = view.locator(".gal-thumb")
        assert thumbs.count() == 6
        page.wait_for_timeout(600)
        assert all(_images_loaded(page, ".gal-thumb img.gal-board"))
        assert "Compute 1 missing" in view.inner_text()            # step 20 not computed
        _shot(page, "gallery_grid.png")
        # one state
        thumbs.first.click()
        page.wait_for_selector(".gal-col img.gal-board", timeout=15000)
        page.wait_for_timeout(600)
        assert all(_images_loaded(page, ".gal-col img.gal-board"))
        ticks = view.locator(".gal-tick")
        assert ticks.count() == 3 and view.locator(".gal-tick.hollow").count() == 1
        assert view.locator(".gal-moves .swatch").count() >= 2
        assert "step 10" in view.locator(".gal-col-head").first.inner_text()
        _shot(page, "gallery_state.png")
        # arrow keys: back to step 0, then forward again (20 is not computed: stays)
        page.keyboard.press("ArrowLeft")
        page.wait_for_function("location.hash.includes('gk=0')", timeout=5000)
        page.wait_for_function(
            "document.querySelector('.gal-col-head') && "
            "document.querySelector('.gal-col-head').textContent.includes('step 0')", timeout=10000)
        page.keyboard.press("ArrowRight")
        page.wait_for_function("location.hash.includes('gk=10')", timeout=5000)
        # the acting seat's own view (hidden hands) is a second board
        board = view.locator(".gal-col img.gal-board").first
        src0 = board.get_attribute("src")
        view.locator(".chip", has_text="as P").first.click()
        page.wait_for_function(f"document.querySelector('.gal-col img.gal-board').getAttribute('src') "
                               f"!== {src0!r}", timeout=10000)
        assert "viewer=p" in view.locator(".gal-col img.gal-board").first.get_attribute("src")
        # A - B: this checkpoint against the previous one
        view.locator(".chip", has_text="A − B").click()
        page.wait_for_selector("text=Total variation", timeout=10000)
        page.wait_for_timeout(600)
        assert all(_images_loaded(page, ".gal-card img.gal-board"))
        _shot(page, "gallery_diff.png")
        # the charts over steps drew
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(800)
        page.wait_for_function("!document.querySelector('.chart.loading')", timeout=30000)
        assert view.locator(".chart.js-plotly-plot").count() >= 3
    finally:
        ctx.close()
    assert not errors, "console errors:\n" + "\n".join(errors)

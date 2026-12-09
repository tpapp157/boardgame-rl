"""Browser checks for the bgrl-dash page.

The dashboard's JS has no unit tests of its own, so these
tests drive the real page in headless Edge through Playwright against the
fixture runs_root (tests/fixtures/dash/runs), with the store in a tmp dir.
Skipped unless BGRL_TEST_BROWSER=1 (needs `pip install playwright` and
Microsoft Edge). Every page fixture fails its test on a console error.
"""

import os
from pathlib import Path

import pytest

BROWSER_OPT_IN = os.environ.get("BGRL_TEST_BROWSER") == "1"
RUNS = Path(__file__).resolve().parents[1] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0                      # the fixture's "now" (test_server.py)
RUN_IDS = ["hx_ts_mixaug", "hx_v1_3p"]


def pytest_collection_modifyitems(config, items):
    if BROWSER_OPT_IN:
        return
    skip = pytest.mark.skip(reason="browser test; set BGRL_TEST_BROWSER=1")
    for item in items:
        if "browser" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _fixture_games_undeclared():
    """The fixture runs' game modules without GameHooks.dash unless a
    test sets one (tests/fixtures/dash/undeclared.py)."""
    from bgrl.dash import decl as D

    from fixtures.dash.undeclared import pin_undeclared
    D.clear()
    pin_undeclared()
    yield
    D.clear()


@pytest.fixture(scope="module")
def dash_app(tmp_path_factory):
    from bgrl.dash import decl as D
    from bgrl.dash.scope import resolve_scope
    from bgrl.dash.server import DashApp
    from bgrl.dash.store import Store

    from fixtures.dash.undeclared import pin_undeclared
    # the refresher reads the runs at start, before the function-
    # scoped autouse pin: pin here too, so the tables never see the real
    # game's declaration
    D.clear()
    pin_undeclared()
    store = tmp_path_factory.mktemp("store")
    a = DashApp(RUNS, resolve_scope("hexrailway"),
                store=Store(RUNS, "hexrailway", override=store), clock=lambda: NOW)
    with a:
        yield a


@pytest.fixture(scope="module")
def browser():
    pw_api = pytest.importorskip("playwright.sync_api")
    with pw_api.sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        yield b
        b.close()


class Page:
    """A Playwright page on the dashboard plus helpers. `errors` collects
    console errors / warnings and page errors; the fixture asserts none."""

    def __init__(self, page, app):
        self.page, self.app = page, app
        self.errors: list[str] = []
        self.figure_requests: list[str] = []
        page.on("console", lambda m: self.errors.append(f"{m.type}: {m.text}")
                if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: self.errors.append(f"pageerror: {e}"))
        page.on("request", lambda r: self.figure_requests.append(r.url)
                if "/api/figure/" in r.url else None)

    def open(self, hash_: str = "") -> None:
        self.page.goto(self.app.url + ("#" + hash_ if hash_ else ""))
        self.page.wait_for_selector("#nav a", timeout=15000)
        self.page.wait_for_function(
            "document.getElementById('asof').textContent.length > 0", timeout=15000)

    def view(self, v: str):
        return self.page.locator(f'section.view[data-view="{v}"]')

    def settle(self, v: str, ms: int = 400) -> None:
        """Wait until view v is shown and no chart in it is loading."""
        self.page.wait_for_selector(f'section.view[data-view="{v}"]:not([hidden])',
                                    timeout=15000)
        self.page.wait_for_timeout(ms)
        self.page.wait_for_function("!document.querySelector('.chart.loading')",
                                    timeout=30000)
        self.page.wait_for_timeout(ms)

    def scroll_y(self) -> float:
        return self.page.evaluate("window.scrollY")

    def scroll_settle(self, v: str, ms: int = 300) -> int:
        """Load every lazy chart of view v and wait until the page stops
        changing height; returns that height. Charts load as they
        enter the viewport and a skeleton is taller or shorter than its
        chart, so a single jump to the bottom misses charts and a height
        read right after it is timing-sensitive."""
        from support.browser import scroll_settle
        return scroll_settle(self.page, v, ms)


@pytest.fixture
def dash(browser, dash_app):
    ctx = browser.new_context(viewport={"width": 1400, "height": 900})
    page = ctx.new_page()
    d = Page(page, dash_app)
    yield d
    ctx.close()
    assert not d.errors, "console errors:\n" + "\n".join(d.errors)

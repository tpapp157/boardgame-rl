"""Cycling's probe panels in a browser on a real toy Goofspiel run: probe
records for 2 of 3 checkpoints -> the recurrence matrix (with the missing
checkpoint marked) and the coverage line; "Compute 1 missing" starts the
REAL detached `bgrl-dash compute` (CPU) and the page fills in by itself."""

import pytest

from bgrl.analysis.cpu import cpu_guard
from bgrl.dash import jobs
from bgrl.dash.meta import run_meta
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store

from fixtures.analysis_toy import build_toy_run

pytestmark = pytest.mark.browser


@pytest.fixture(scope="module")
def toy_app(tmp_path_factory):
    root = tmp_path_factory.mktemp("cyc_runs")
    rd = build_toy_run(root)
    store = Store(root, "bgrl", override=tmp_path_factory.mktemp("cyc_store")).ensure()
    jobs.run_compute(store, run_meta(rd.path), jobs=["probe"], steps=[0, 10],
                     guard=cpu_guard(threads=2), out=None)
    app = DashApp(root, resolve_scope("bgrl"), store=store, clock=lambda: 0.0)
    with app:
        yield app


def test_cycling_probe_and_compute_missing(browser, toy_app):
    ctx = browser.new_context(viewport={"width": 1400, "height": 900})
    page = ctx.new_page()
    errors = []
    page.on("console", lambda m: errors.append(f"{m.type}: {m.text}")
            if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    try:
        page.goto(toy_app.url + "#v=cycling&r=toy")
        sec = page.locator('section.view[data-view="cycling"]')
        page.wait_for_selector('[data-probe="coverage"]', timeout=30000)
        cov = sec.locator('[data-probe="coverage"]')
        assert "2 of 3 archived checkpoints have probe records" in cov.inner_text()
        assert "stratified by phase" in cov.inner_text()
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_selector('section.view[data-view="cycling"] .js-plotly-plot',
                               timeout=30000)           # the recurrence matrix
        assert "Recurrence matrix" in sec.inner_text()
        # two records: the return ratio says it needs three (with the command);
        # its chart loads on its own, after the recurrence matrix: wait
        page.wait_for_function("document.querySelector('section.view[data-view=\"cycling\"]')"
                               ".innerText.includes('needs three probe records at one stride')",
                               timeout=30000)
        btn = cov.get_by_role("button", name="Compute 1 missing")
        assert btn.count() == 1
        # "every 4th" picks step 0 only, which has a record: no stride button
        assert cov.locator("button[data-stride]").count() == 0
        traffic = []
        page.on("response", lambda r: traffic.append(f"{r.status} {r.request.method} "
                                                     f"{r.url.split('/api/')[-1][:60]}")
                if "/api/" in r.url else None)
        btn.click()
        # the detached CLI computes step 20 on the CPU; the page polls and updates
        try:
            page.wait_for_function(
                "(document.querySelector('[data-probe=\"coverage\"]') || {innerText: ''})"
                ".innerText.includes('3 of 3 archived checkpoints')", timeout=120000)
        except Exception:
            raise AssertionError("page did not update: " + repr(cov.inner_text()) + " | "
                                 + repr(traffic) + " | " + repr(errors))
        page.wait_for_function(
            "document.querySelectorAll('section.view[data-view=\"cycling\"] "
            ".js-plotly-plot').length >= 2", timeout=30000)     # + the return ratio
        assert "Contested states" in sec.inner_text() and "Latest" in sec.inner_text()
        assert jobs.read_status(toy_app.store)["state"] == "done"
    finally:
        ctx.close()
    assert not errors, "console errors:\n" + "\n".join(errors)

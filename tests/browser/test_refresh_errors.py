"""Browser checks: a run whose refresh fails shows a red-outlined
"collect failed" chip (hover = the message) while the other runs draw as
usual, its Run page names the error, a run-bar selection is POSTed and its
colour lands in dash.json, and a second server on the store shows the
header banner. Each test has its own app over a copy of the fixture runs."""

import json
from pathlib import Path

import pytest

from bgrl.dash import server as S
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from support.fixture_copy import copy_fixture

RUNS = Path(__file__).resolve().parents[1] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0                      # the fixture clock (conftest.NOW)

pytestmark = pytest.mark.browser

BAD, GOOD = "hx_v1_3p", "hx_ts_mixaug"


def _make(runs, store):
    return DashApp(runs, resolve_scope("hexrailway"),
                   store=Store(runs, "hexrailway", override=store), clock=lambda: NOW)


@pytest.fixture
def dash_app(tmp_path, monkeypatch, request):
    runs = tmp_path / "runs"
    copy_fixture(RUNS, runs)
    if getattr(request, "param", None) == "bad":
        orig = S.strength

        def bad(run_id, *a, **k):
            if run_id == BAD:
                raise RuntimeError("boom")
            return orig(run_id, *a, **k)
        monkeypatch.setattr(S, "strength", bad)
    a = _make(runs, tmp_path / "store")
    with a:
        yield a


@pytest.mark.parametrize("dash_app", ["bad"], indirect=True)
def test_errored_run_card(dash):
    dash.open("v=runs")
    dash.page.wait_for_selector('section.view[data-view="runs"] table.data tr.run-row',
                                timeout=15000)
    bad = dash.page.locator(f'tr.run-row[data-run="{BAD}"] .run-error')
    assert bad.count() == 1 and bad.inner_text().strip() == "collect failed"
    tip = bad.get_attribute("title")
    assert "collect failed: RuntimeError: boom" in tip and "no good read" in tip
    assert "rgb(" in bad.evaluate("e => getComputedStyle(e).borderTopColor")
    assert bad.evaluate("e => getComputedStyle(e).borderTopColor") == \
        bad.evaluate("e => getComputedStyle(e).color")                  # outline = text colour
    good = dash.page.locator(f'tr.run-row[data-run="{GOOD}"]')
    assert good.locator(".run-error").count() == 0
    assert good.locator(".strength-cell .score").inner_text().strip() not in ("", "–")
    # errored runs sort first
    first = dash.page.locator("section.view[data-view=runs] table.data tr.run-row").first
    assert first.get_attribute("data-run") == BAD
    # the Run page names the error
    dash.page.locator(f'tr.run-row[data-run="{BAD}"] a.run-link').click()
    dash.settle("run")
    # plain words shown, the technical text behind the (?) popover
    li = dash.view("run").locator("ul.warn-list li").first
    assert "could not read this run" in li.inner_text()
    tech = li.text_content().lower()                  # info() sentence-cases each line
    assert "collect failed: runtimeerror: boom" in tech and "no good read" in tech


def test_runbar_selection_posts_colour(dash):
    p = dash.app.store.settings_path
    dash.open(f"v=strength&r={GOOD}")
    dash.settle("strength")
    assert not (p.is_file() and json.loads(p.read_text("utf-8")).get("run_colours"))
    with dash.page.expect_response(lambda r: r.url.endswith("/api/selection")) as resp:
        dash.page.locator(f'#runbar .run-chip-off[data-run="{BAD}"]').click()
    assert resp.value.status == 200
    dash.settle("strength")
    saved = json.loads(p.read_text("utf-8"))["run_colours"]
    assert saved == {GOOD: 0, BAD: 1}


def test_second_server_banner(dash, tmp_path):
    other = _make(dash.app.runs_root, dash.app.store.root.parent)
    with other:
        dash.open("v=runs")
        dash.page.wait_for_selector("#banner:not([hidden])", timeout=15000)
        txt = dash.page.inner_text("#banner")
        assert f"another bgrl-dash (port {other.port}) uses this store" in txt

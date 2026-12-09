"""Browser check: a run that logged N > 2 rank scores shows them in
labelled panels under "Score vs the previous checkpoint", with an info icon;
a run with older events shows neither. With BGRL_TEST_SHOTS set, a
screenshot goes there."""

import os

import pytest

from fixtures.dash.rank_events import RUN, upgraded_runs

from .conftest import NOW, RUNS

pytestmark = pytest.mark.browser
SHOTS = os.environ.get("BGRL_TEST_SHOTS")


@pytest.fixture(scope="module")
def dash_app(tmp_path_factory):
    from bgrl.dash import decl as D
    from bgrl.dash.scope import resolve_scope
    from bgrl.dash.server import DashApp
    from bgrl.dash.store import Store

    from fixtures.dash.undeclared import pin_undeclared
    D.clear()
    pin_undeclared()
    tmp = tmp_path_factory.mktemp("rank")
    root = upgraded_runs(RUNS, tmp / "runs")
    with DashApp(root, resolve_scope("hexrailway"),
                 store=Store(root, "hexrailway", override=tmp / "store"),
                 clock=lambda: NOW) as a:
        yield a


def _section(dash, run):
    dash.open(f"v=strength&r={run}")
    dash.settle("strength", ms=600)
    dash.scroll_settle("strength")
    return dash.view("strength").locator("section.panel", has=dash.page.locator(
        "h2", has_text="Score vs the previous checkpoint"))


def test_rank_score_panels_and_icon(dash):
    sec = _section(dash, RUN)
    note = sec.locator(".note", has_text="Rank score")
    assert note.count() == 1
    note.locator(".info-btn").click()
    assert "not a win rate" in note.locator(".info").inner_text()
    dash.page.keyboard.press("Escape")
    titles = " ".join(sec.locator(".js-plotly-plot .annotation-text").all_text_contents())
    for n in (3, 4, 5):
        assert f"{n}p · rank score vs previous" in titles
    if SHOTS:
        sec.screenshot(path=os.path.join(SHOTS, "rank_vs_prev.png"))


def test_older_events_have_no_rank_note(dash):
    sec = _section(dash, "hx_v1_3p")
    assert sec.count() == 1 and sec.locator(".note").count() == 0

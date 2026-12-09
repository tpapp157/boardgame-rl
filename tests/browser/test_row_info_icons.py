"""Row headers and group names carry an info icon only where the name does
not explain itself (helptext ids listed in tests/unit/dash/test_help_texts.py):
the Studies health rows, the Curves picker groups, the Compare group rows
and the Compare matrix's Health areas and charts. Plain names (Games,
Ties, Self-play, Learner, ...) keep none."""

from pathlib import Path

import pytest
from support.fixture_copy import copy_fixture

pytestmark = pytest.mark.browser
RUNS = "hx_ts_mixaug,hx_v1_3p"
MINI = Path(__file__).resolve().parents[1] / "fixtures" / "dash" / "ledgers" / "hx_tk_mini"

ICONS = """(sel) => [...document.querySelectorAll(sel)].map(e => {
  const i = e.querySelector(".info-btn");
  const pop = i && document.getElementById(i.getAttribute("aria-describedby"));
  return [e.firstChild ? e.firstChild.textContent.trim() : "", pop ? pop.textContent.trim() : null];
})"""


def _icons(dash, sel):
    return dict(dash.page.evaluate(ICONS, sel))


def test_curves_group_icons(dash):
    from bgrl.dash import helptext as H
    dash.open(f"v=curves&r={RUNS}")
    dash.settle("curves")
    got = _icons(dash, 'section.view[data-view="curves"] details.kgroup > summary')
    assert got.get("Self-play", "x") is None and got.get("Learner", "x") is None
    assert got.get("Value"), got
    assert got["Value"].lower() == H.ui("curves.group.value").lower()
    for g in ("Seating", "Game"):
        if g in got:
            assert got[g], (g, got)
    # the icon does not open or close its group
    s = dash.page.locator('details.kgroup > summary', has_text="Value").first
    was = s.evaluate("e => e.parentElement.open")
    s.locator(".info-btn").click()
    assert s.evaluate("e => e.parentElement.open") == was
    assert not dash.page.evaluate("[...(window.__bgrlMissingHelp || [])]")


@pytest.fixture
def with_pool(dash_app, tmp_path):
    """The fixture ledger as a named pool (as test_studies_view.py)."""
    copy_fixture(MINI, tmp_path / "hx_tk_mini")
    root = str(tmp_path / "hx_tk_mini")
    old = {k: dash_app.settings.get(k) for k in ("eval_roots", "pools")}
    dash_app.prefs.update(lambda s: s.update(
        eval_roots=[root], pools={"mini": {"roots": [root], "include": ["hx_ts16_*"],
                                           "n_boot": 20}}))
    yield dash_app
    dash_app.prefs.update(lambda s: [s.pop(k, None) if v is None else s.__setitem__(k, v)
                                     for k, v in old.items()])


def test_studies_health_row_icons(dash, with_pool):
    dash.open("v=studies")
    dash.settle("studies")
    dash.view("studies").locator('tr[data-id="p:mini"]').click()
    dash.page.wait_for_selector('section.view[data-view="studies"] table.compact tbody th',
                                timeout=90000)
    dash.settle("studies")
    got = _icons(dash, 'section.view[data-view="studies"] table.compact tbody th[scope="row"]')
    assert got.get("Truncated") and got.get("Median length"), got
    assert "Games" in got and got["Games"] is None and got.get("Ties", "x") is None


def test_compare_group_and_matrix_icons(dash):
    dash.open(f"v=compare&r={RUNS}")
    dash.settle("compare")
    dash.page.wait_for_selector('section.view[data-view="compare"] tr.group-row', timeout=30000)
    got = _icons(dash, 'section.view[data-view="compare"] tr.group-row > th')
    assert got.get("Lineage and code"), got
    for g, v in got.items():
        if g in ("Module", "Encoder", "Self-play specs", "Seating", "Data", "Learner", "Value",
                 "Policy", "System"):
            assert v, (g, got)
        if g in ("Model", "Game rules", "Evaluation", "Other"):
            assert v is None, (g, got)
    assert not dash.page.evaluate("[...(window.__bgrlMissingHelp || [])]")

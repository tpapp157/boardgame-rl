"""The Studies view in a browser -- the list (pools, roots, folded
mini-evals), opening a pool starts its fit in the background, and the page
fills in (provenance, ratings, two charts) without a reload."""

from pathlib import Path

import pytest
from support.fixture_copy import copy_fixture

pytestmark = pytest.mark.browser

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "dash" / "ledgers" / "hx_tk_mini"


@pytest.fixture
def with_pool(dash_app, tmp_path):
    copy_fixture(MINI, tmp_path / "hx_tk_mini")
    root = str(tmp_path / "hx_tk_mini")
    old = {k: dash_app.settings.get(k) for k in ("eval_roots", "pools")}
    # through prefs: answers are keyed on the settings version
    dash_app.prefs.update(lambda s: s.update(
        eval_roots=[root], pools={"mini": {"roots": [root], "include": ["hx_ts16_*"],
                                           "n_boot": 20}}))
    yield dash_app
    dash_app.prefs.update(lambda s: [s.pop(k, None) if v is None else s.__setitem__(k, v)
                                     for k, v in old.items()])


def test_studies_list_then_background_fit(dash, with_pool):
    dash.open("v=studies")
    dash.settle("studies")
    sec = dash.view("studies")
    assert sec.locator("h1").first.inner_text().strip() == "Studies"
    pool = sec.locator('tr[data-id="p:mini"]')
    assert pool.count() == 1 and "not fitted yet" in pool.inner_text()
    # one table; a root's studies are rows tagged with the root
    rows = sec.locator('table.studies-all tr[data-root="hx_tk_mini"]')
    assert rows.count() == 8
    assert "typed: crossplay" in " ".join(rows.all_inner_texts())
    assert sec.locator(".studies-tools input[type=checkbox]").count() == 1   # mini-evals toggle

    pool.click()
    dash.page.wait_for_selector('section.view[data-view="studies"] .ratings-table',
                                timeout=90000)
    dash.settle("studies")
    text = sec.inner_text()
    assert "fit up to date" in text and "3 players only" in text
    assert "unique games" in sec.locator(".provenance").inner_text()
    assert sec.locator(".chart.js-plotly-plot").count() == 2          # vs step + pairwise
    assert sec.locator(".ratings-table tbody tr").count() >= 5

    sec.locator("text=← All studies").click()
    dash.settle("studies")
    assert "fit up to date" in sec.locator('tr[data-id="p:mini"]').inner_text()

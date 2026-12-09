"""Browser checks on the synthetic asymmetric fixture (tests/fixtures/
dash/asym_runs, roles side_a / side_b): Strength draws the per-role anchor
panel and table, Health's Data cell has one per-role panel per role, the
Runs cards carry the per-role row, and Studies reads the fixed-role
tournament as faction balance with its by-role table. With BGRL_TEST_SHOTS
set, 1920 px screenshots go there."""

import os
from pathlib import Path

import pytest

from bgrl.dash import studies

from fixtures.dash.asym_game import SCOPE, pin_asym

pytestmark = pytest.mark.browser
SHOTS = os.environ.get("BGRL_TEST_SHOTS")
ASYM = Path(__file__).resolve().parents[1] / "fixtures" / "dash" / "asym_runs"
NOW = 1795400000.0
RUNS = "asym_a,asym_b"
STUDY = "s:_eval/sides_rr"


@pytest.fixture(autouse=True)
def _asym_declared(_fixture_games_undeclared):
    """After conftest's pin (which clears every declaration): the fixture game
    with its torch-free role_of."""
    pin_asym()
    yield


@pytest.fixture(scope="module")
def dash_app(tmp_path_factory):
    """The dashboard on the asym runs root (overrides conftest's app), with
    the tournament fitted up front (no background worker)."""
    from bgrl.dash import decl as D
    from bgrl.dash import fitworker, views
    from bgrl.dash.scope import resolve_scope
    from bgrl.dash.server import DashApp
    from bgrl.dash.store import Store
    from bgrl.dash.views import studies as SV
    D.clear()
    pin_asym()
    views.load_all()
    store = tmp_path_factory.mktemp("store53")
    a = DashApp(ASYM, resolve_scope(SCOPE), store=Store(ASYM, SCOPE, override=store),
                clock=lambda: NOW)
    # the default options (the page compares the fit key): 60 games fit fast
    t = SV.targets(a)[1][STUDY]
    k = studies.fit_key(t)
    fitworker.start(a.store, t, k, spawn=False)
    assert fitworker.run_job(fitworker.fit_dir(a.store, k) / "job.json") == 0
    with a:
        yield a


def _wide(dash):
    dash.page.set_viewport_size({"width": 1920, "height": 1000})


def _shot(dash, name):
    if SHOTS:
        dash.page.screenshot(path=os.path.join(SHOTS, name), full_page=True)


def test_strength_per_role(dash):
    _wide(dash)
    dash.open(f"v=strength&r={RUNS}")
    dash.page.wait_for_selector('section.view[data-view="strength"] .role-table-fold',
                                timeout=30000)
    sec = dash.view("strength")
    roles = sec.locator('.chart[data-key="roles"]')
    roles.scroll_into_view_if_needed()                  # charts load when seen
    dash.settle("strength", ms=800)
    dash.page.wait_for_selector('.chart[data-key="roles"].js-plotly-plot', timeout=30000)
    assert "Anchor scores per role" in sec.inner_text()
    # no stray "null" text node when no run pools Elo over table sizes
    assert not sec.evaluate("e => [...e.childNodes].some(n => n.nodeType === 3 && "
                            "n.textContent.trim() === 'null')")
    roles_txt = roles.evaluate("e => e.textContent")
    for t in ("side_a · 2p · vs bot:greedy", "side_b · 2p · vs bot:random"):
        assert t in roles_txt
    fold = sec.locator(".role-table-fold")
    fold.locator("summary").click()
    rows = fold.locator("tbody tr")
    assert rows.count() == 4
    assert "side_a · vs bot:greedy · 2p" in fold.inner_text()
    _shot(dash, "asym_strength_1920.png")


def test_health_per_role(dash):
    _wide(dash)
    dash.open(f"v=health&r={RUNS}&ha=data")
    dash.page.wait_for_selector('section.view[data-view="health"] [data-cell="data"] '
                                '.js-plotly-plot', timeout=30000)
    dash.settle("health", ms=800)
    data = dash.view("health").locator('[data-cell="data"]')
    txt = data.evaluate("e => e.textContent")
    assert "side_a · win share × N per role" in txt
    assert "side_b · win share × N per role" in txt
    assert data.locator('[data-extra="roles"]').count() == 0          # 2 roles: no heatmap
    assert not dash.view("health").evaluate(
        "e => [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim() === 'null')")
    _shot(dash, "asym_health_1920.png")


def test_runs_card_role_row(dash):
    dash.open(f"v=runs&r={RUNS}")
    dash.settle("runs")
    rows = dash.view("runs").locator(".role-row")
    assert rows.count() == 2
    t = rows.first.inner_text()
    assert "per role · 2p · vs" in t and "side_a" in t and "side_b" in t and "fair" in t
    assert not dash.view("runs").evaluate(
        "e => [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim() === 'null')")


def test_studies_faction_balance(dash):
    _wide(dash)
    dash.open(f"v=studies&st={STUDY}")
    dash.page.wait_for_selector('section.view[data-view="studies"] .by-role', timeout=60000)
    dash.settle("studies", ms=800)
    sec = dash.view("studies")
    text = sec.inner_text()
    assert "Faction balance:" in text and "Rotation check" not in text
    assert "changed since the shown fit" not in text and "fit up to date" in text
    assert "side_a" in text and "side_b" in text
    by = sec.locator(".by-role tbody tr")
    assert by.count() == 10                                           # 2 roles x 5 entrants
    _shot(dash, "asym_studies_1920.png")

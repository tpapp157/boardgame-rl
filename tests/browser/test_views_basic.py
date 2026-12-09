"""Every built view loads on the fixture runs_root without console
errors, and lazily loaded charts below the fold fill in when scrolled to."""

import pytest

pytestmark = pytest.mark.browser

RUN_IDS = ["hx_ts_mixaug", "hx_v1_3p"]
BUILT = ["runs", "health", "cycling", "strength", "curves", "pick", "compare", "studies", "gallery",
         "game"]


@pytest.mark.parametrize("view", BUILT)
def test_every_view_loads_no_console_errors(dash, view):
    dash.open(f"v={view}&r={','.join(RUN_IDS)}")
    dash.settle(view)
    sec = dash.view(view)
    assert sec.locator("h1").first.inner_text().strip()
    # scroll to the bottom so every lazy chart loads, then nothing may be blank
    dash.scroll_settle(view)
    blank = dash.page.evaluate(f"""() => [...document.querySelectorAll(
        'section.view[data-view="{view}"] .chart')].filter(c =>
        !c.closest('details:not([open])') &&
        !c.classList.contains('js-plotly-plot') && !c.querySelector('.empty')
        && !c.classList.contains('loading')).length""")
    assert blank == 0


def test_cycling_placeholders_have_text(dash):
    dash.open(f"v=cycling&r={RUN_IDS[0]}")
    dash.settle("cycling")
    # one shared empty state for the probe panels, not one per panel
    card = dash.view("cycling").locator('[data-probe="empty"]')
    card.scroll_into_view_if_needed()
    dash.settle("cycling")
    assert card.count() == 1
    assert "recurrence" in card.inner_text().lower() and "return ratio" in card.inner_text().lower()
    assert "probe" in card.locator(".empty").inner_text()
    assert dash.view("cycling").locator(".empty", has_text="no probe records").count() == 1

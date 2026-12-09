"""Browser checks: the nav shows only built views (unbuilt ones only
with ?all=1), a selected chip is a filled chip, and the (?) popovers open."""

import pytest

pytestmark = pytest.mark.browser

BUILT = ["Runs", "Health", "Strength", "Cycling", "Curves", "Pick", "Compare",   # in nav group order
         "Studies", "Gallery", "Game"]


def test_nav_only_built_views(dash):
    dash.open("v=runs")
    labels = [t.strip() for t in dash.page.locator("#nav a").all_inner_texts()]
    assert labels == BUILT
    # the active view is a filled chip
    act = dash.page.locator("#nav a.active")
    assert act.inner_text().strip() == "Runs"
    # developer flag ?all=1 greys unbuilt views; every nav view is built,
    # so the nav is the same with it
    dash.page.goto(dash.app.base_url + "/?all=1#v=runs")   # cookie set by open()
    dash.page.wait_for_selector("#nav a", timeout=15000)
    labels = [t.strip() for t in dash.page.locator("#nav a").all_inner_texts()]
    assert labels == BUILT and dash.page.locator("#nav a.soon").count() == 0
    # an unknown view in the hash falls back to Runs
    dash.page.goto(dash.app.base_url + "/#v=nope")
    dash.page.wait_for_selector('section.view[data-view="runs"]', timeout=15000)
    # header: display name, auto-refresh label
    assert dash.page.inner_text("#game").strip() == "hexrailway"   # the fixture scope's name
    assert "Auto-refresh 60 s" in dash.page.inner_text("header.top")


def test_selected_state_contrast(dash):
    dash.open("v=health&r=hx_ts_mixaug")
    dash.settle("health")
    bar = dash.view("health").locator(".view-head")             # the x-axis toggle
    on = bar.locator('.chip[aria-pressed="true"]').first
    off = bar.locator('.chip[aria-pressed="false"]').first
    style = "el => { const s = getComputedStyle(el); return [s.backgroundColor, s.color]; }"
    bg_on, fg_on = on.evaluate(style)
    bg_off, fg_off = off.evaluate(style)
    assert bg_on != bg_off and fg_on != fg_off
    assert on.inner_text().strip() == "Step"


def test_info_popover_opens(dash):
    dash.open("v=cycling&r=hx_ts_mixaug")
    dash.settle("cycling")
    wrap = dash.view("cycling").locator(".view-head .info").first
    pop = wrap.locator(".info-pop")
    assert not pop.is_visible()
    wrap.locator(".info-btn").click()
    assert pop.is_visible() and "lag-1" in pop.inner_text()
    dash.page.keyboard.press("Escape")
    dash.page.mouse.move(5, 600)
    assert not pop.is_visible()

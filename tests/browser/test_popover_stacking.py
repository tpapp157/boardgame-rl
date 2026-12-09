"""An info popover is painted on top of every sticky element.

A sticky element with a z-index is a stacking context: a popover inside it
(the Runs table's sticky Run column, a sticky table head) would otherwise be
painted under a later sticky cell, the page header or the Curves picker.
The check: at sample points across the open popover (its centre first),
document.elementFromPoint lands inside the popover; and the popover really
lies over the sticky element (elementsFromPoint lists it underneath), so the
check is not vacuous."""

import os

import pytest

pytestmark = pytest.mark.browser
SHOTS = os.environ.get("BGRL_TEST_SHOTS")          # a dir: save screenshots for review

# (fx, fy) points across the popover; the centre first
COVER = """([pop, under]) => {
  const r = pop.getBoundingClientRect();
  const bad = [], over = [];
  for (const [fx, fy] of [[0.5, 0.5], [0.12, 0.25], [0.12, 0.75], [0.5, 0.2], [0.5, 0.8],
                          [0.88, 0.25], [0.88, 0.75]]) {
    const x = r.left + r.width * fx, y = r.top + r.height * fy;
    const top = document.elementFromPoint(x, y);
    if (!top || !pop.contains(top))
      bad.push(`${fx},${fy}: ${top ? top.tagName + "." + top.className : "none"}`);
    if (document.elementsFromPoint(x, y).some(e => e !== pop && !pop.contains(e) && e.matches(under)))
      over.push(`${fx},${fy}`);
  }
  return { bad, over };
}"""


def _open_pop(dash, btn, how):
    btn.scroll_into_view_if_needed()
    if how == "hover":
        btn.hover()
    else:                                     # keyboard focus (:focus-visible)
        btn.evaluate("b => b.focus()")
        dash.page.keyboard.press("Shift+Tab")
        dash.page.keyboard.press("Tab")
    pop = dash.page.locator("#" + btn.get_attribute("aria-describedby"))
    pop.wait_for(state="visible", timeout=3000)
    return pop


def _check(dash, btn, under, how="hover", shot=None):
    pop = _open_pop(dash, btn, how)
    res = pop.evaluate(f"(p) => ({COVER})([p, {under!r}])")
    if SHOTS and shot:
        dash.page.screenshot(path=os.path.join(SHOTS, shot))
    assert res["over"], f"the popover does not lie over {under}: the check is vacuous"
    assert not res["bad"], f"something covers the popover: {res['bad']}"


@pytest.mark.parametrize("width,how", [(1400, "hover"), (768, "focus")])
def test_pop_over_sticky_run_column(dash, width, how):
    """The Run column (sticky, z-index) header's icon: its popover drops over
    the column's own sticky cells, which would otherwise paint over it."""
    dash.page.set_viewport_size({"width": width, "height": 900})
    dash.open("v=runs")
    dash.settle("runs")
    btn = dash.view("runs").locator("thead th.run-col .info-btn").first
    assert btn.count() == 1
    _check(dash, btn, "td.run-col", how, shot=f"pop_runs_run_column_{width}.png")


def test_pop_over_sticky_table_head(dash):
    """A sticky table head (Compare's matched-budget table, scrolled inside
    its box so the head sticks): a header icon's popover lies over the rows
    and nothing covers it."""
    dash.page.set_viewport_size({"width": 1400, "height": 900})
    dash.open("v=compare&r=hx_ts_mixaug,hx_v1_3p")
    dash.settle("compare")
    box = dash.view("compare").locator(".matched-scroll")
    box.scroll_into_view_if_needed()
    box.evaluate("b => { b.scrollTop = 120; }")
    btn = box.locator("thead tr:nth-child(2) th .info-btn").nth(2)
    _check(dash, btn, ".matched-scroll tbody td", shot="pop_compare_sticky_head.png")


@pytest.mark.parametrize("where", ["runs", "compare"])
def test_pop_from_sticky_cell_over_page_header(dash, where):
    """A popover that opens upward from a sticky cell (its button low in a
    short window) reaches into the sticky page header: the header must not
    cover it."""
    if where == "runs":
        dash.open("v=runs")
        dash.settle("runs")
        btn = dash.view("runs").locator("thead th.run-col .info-btn").first
    else:
        dash.open("v=compare&r=hx_ts_mixaug,hx_v1_3p")
        dash.settle("compare")
        btn = dash.view("compare").locator(
            ".matched-scroll thead tr:nth-child(2) th .info-btn").nth(2)
    pop = _open_pop(dash, btn, "hover")
    ht = pop.bounding_box()["height"]
    dash.page.mouse.move(1, 1)
    pop.wait_for(state="hidden", timeout=3000)
    # a window too short for the popover below its button; the button's top
    # ht + 24 px from the top: the popover opens upward into the header
    dash.page.set_viewport_size({"width": 1400, "height": int(2 * ht + 40)})
    dash.page.evaluate("""([b, y]) => window.scrollBy(0, b.getBoundingClientRect().top - y)""",
                       [btn.element_handle(), ht + 24])
    btn.hover()
    pop.wait_for(state="visible", timeout=3000)
    res = pop.evaluate(f"(p) => ({COVER})([p, 'header.top, header.top *'])")
    if SHOTS:
        dash.page.screenshot(path=os.path.join(SHOTS, f"pop_{where}_up_into_header.png"))
    assert res["over"], "the popover does not reach the page header: the check is vacuous"
    assert not res["bad"], f"something covers the popover: {res['bad']}"

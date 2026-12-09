"""Browser checks: on every view each table header, card title,
card section head and Health area head carries the info icon (or opts out
with data-nohelp: run names, empty corners, a game function's own columns),
no page names a help id the registry lacks, and the icon opens on hover and
on keyboard focus with an aria-describedby link to its text, inside the
window, also at 768 px."""

import pytest

pytestmark = pytest.mark.browser
RUNS = "hx_ts_mixaug,hx_v1_3p"

VIEWS = [
    ("runs", ""),
    ("run", "run=hx_v1_3p"),
    ("health", f"r={RUNS}"),
    ("strength", f"r={RUNS}"),
    ("curves", f"r={RUNS}"),
    ("cycling", "r=hx_v1_3p"),
    ("studies", ""),
    ("pick", "r=hx_v1_3p"),
    ("compare", f"r={RUNS}"),
    ("gallery", "r=hx_v1_3p"),
    ("game", f"r={RUNS}"),
]

# names on the page without an info icon (JS: one entry per element)
UNEXPLAINED = """(v) => {
  const root = document.querySelector(`section.view[data-view="${v}"]`);
  const out = [];
  const need = (el, what) => {
    if (el.closest("details.chart-data") || el.closest("[data-nohelp]")) return;
    if (!el.textContent.trim()) return;
    if (!el.querySelector(".info")) out.push(what + ": " + el.textContent.trim().slice(0, 60));
  };
  root.querySelectorAll("thead th").forEach(th => need(th, "th"));
  root.querySelectorAll(".sec-h").forEach(s => need(s, "section head"));
  root.querySelectorAll(".panel-head").forEach(p => {
    const t = p.querySelector(".panel-title");
    if (t && !p.querySelector(".info") && !p.closest("[data-nohelp]"))
      out.push("card: " + t.textContent.trim().slice(0, 60));
  });
  return out;
}"""


def _open(dash, view, q, monkeypatch):
    if view == "pick":
        from bgrl.dash import studies
        monkeypatch.setitem(studies.DEFAULT_OPTIONS, "n_boot", 20)    # a fast background fit
    dash.open(f"v={view}" + (f"&{q}" if q else ""))
    dash.settle(view)
    if view == "pick":
        dash.page.wait_for_selector('section.view[data-view="pick"] .pick-table', timeout=90000)
        dash.settle(view)


def _check_pop(dash, btn, w, hgt):
    pid = btn.get_attribute("aria-describedby")
    assert pid, "an info button names its text with aria-describedby"
    pop = dash.page.locator(f"#{pid}")
    assert pop.get_attribute("role") == "tooltip"
    pop.wait_for(state="visible", timeout=3000)
    assert pop.inner_text().strip()
    b = pop.bounding_box()
    assert b and b["x"] >= 0 and b["x"] + b["width"] <= w + 1, b       # inside the window
    assert b["y"] >= 0 and b["y"] + b["height"] <= hgt + 1, b
    return pop


@pytest.mark.parametrize("view,q", VIEWS, ids=[v for v, _ in VIEWS])
def test_info_icon_hover_and_focus(dash, view, q, monkeypatch):
    _open(dash, view, q, monkeypatch)
    page = dash.page
    # every visible name has its icon, and every id a page used has a text
    missing = page.evaluate(UNEXPLAINED, view)
    assert not missing, f"{view}: names without an info icon: {missing}"
    unknown = page.evaluate("[...(window.__bgrlMissingHelp || [])]")
    assert not unknown, f"{view}: help ids with no text: {unknown}"
    btns = dash.view(view).locator(".info-btn")
    assert btns.count() > 0
    btn = btns.first
    btn.scroll_into_view_if_needed()
    # hover
    btn.hover()
    pop = _check_pop(dash, btn, 1400, 900)
    page.mouse.move(1, 1)
    pop.wait_for(state="hidden", timeout=3000)
    # keyboard focus: Tab onto the button (a keyboard focus is :focus-visible)
    btn.evaluate("b => b.focus()")
    page.keyboard.press("Shift+Tab")
    page.keyboard.press("Tab")
    assert btn.evaluate("b => document.activeElement === b")
    _check_pop(dash, btn, 1400, 900)
    page.keyboard.press("Escape")


def test_info_pop_fits_at_768(dash):
    dash.page.set_viewport_size({"width": 768, "height": 900})
    dash.open(f"v=runs")
    dash.settle("runs")
    heads = dash.view("runs").locator("thead th .info-btn")
    assert heads.count() > 3
    last = heads.nth(heads.count() - 1)            # the right-most column's icon
    last.scroll_into_view_if_needed()
    last.hover()
    _check_pop(dash, last, 768, 900)

"""One info icon per Health chart. Each sub-panel's title is HTML
above its plot area (lib.js panelTitles, meta.panel_titles) with its own
icon, whose text is its sub-panel's (health.sub.<id>); the area's own icon
keeps only the area text. Also at 768 px (one column, no horizontal
scroll)."""

import pytest

pytestmark = pytest.mark.browser
RUNS = "hx_ts_mixaug,hx_v1_3p"
AREAS = ("strength", "data", "learner", "value", "policy", "system", "more")

# per HTML title: its text, its popover text, and where it sits vs its plot area
TITLES = """(v) => {
  const root = document.querySelector(`section.view[data-view="${v}"] section.health-cell`);
  const gd = root.querySelector(":scope > .chart .js-plotly-plot, :scope > .js-plotly-plot");
  if (!gd) return null;
  const fl = gd._fullLayout, g = gd.getBoundingClientRect();
  return [...gd.querySelectorAll(":scope > .ptitles > .ptitle")].map(n => {
    const ya = fl["yaxis" + n.dataset.y.slice(1)], xa = fl["xaxis" + n.dataset.x.slice(1)];
    const r = n.getBoundingClientRect();
    const btn = n.querySelector(".info-btn");
    const pop = btn && document.getElementById(btn.getAttribute("aria-describedby"));
    return { text: n.querySelector(".ptitle-text").innerText.replace(/\\n/g, " "),
             pop: pop ? pop.textContent : null, x: n.dataset.x,
             foot: r.bottom - g.top, plotTop: ya._offset, left: r.left - g.left,
             plotLeft: xa._offset, top: r.top - g.top, right: r.right - g.left, w: g.width };
  });
}"""


def _figure(dash, area):
    return dash.page.evaluate(
        "async (u) => (await (await fetch(u)).json()).meta.panel_titles",
        f"/api/figure/health/{area}?runs={RUNS}")


def _check_area(dash, area):
    from bgrl.dash import helptext as H
    from bgrl.dash.views import health as HV
    dash.open(f"v=health&r={RUNS}&ha={area}")
    dash.settle("health")
    cell = dash.view("health").locator("section.health-cell")
    if cell.locator(".area-ok").count():          # collapsed to one OK line: no charts
        return 0
    got = dash.page.evaluate(TITLES, "health")
    pts = _figure(dash, area)
    assert got is not None and pts and len(got) == len(pts), (area, got, pts)
    by_x = {p["x"]: p for p in pts}
    for t in got:
        p = by_x[t["x"]]
        sid = p["help"][len("@health.sub."):]
        # the icon's id is its own sub-panel's (a per-level copy: "<level> · <title>";
        # a 2-line title broke at " · " or at a space)
        names = {p["full"] or "", p["text"].replace("<br>", " · "), p["text"].replace("<br>", " ")}
        assert sid in {HV.sub_help_id(s) for n in names for s in (n, n.split(" · ", 1)[-1])}, \
            (area, t)
        want = H.ui(f"health.sub.{sid}")
        assert want and t["pop"] and t["pop"].strip().lower() == want.strip().lower(), \
            (area, t, want)
        # above its own plot area, inside the chart, never on another title
        assert t["foot"] <= t["plotTop"] + 1 and t["top"] >= -1, (area, t)
        assert abs(t["left"] - t["plotLeft"]) <= 1 and t["right"] <= t["w"] + 1, (area, t)
    boxes = sorted((t["top"], t["foot"], t["left"], t["right"]) for t in got)
    for a, b in zip(boxes, boxes[1:]):
        assert not (a[1] > b[0] + 1 and a[2] < b[3] and b[2] < a[3]), (area, a, b)
    # the area's own icon: its text only, no list of charts
    head = cell.locator(".panel-head .info-pop").first
    assert head.locator("dl").count() == 0
    assert H.ui(f"health.area.{area}")[1:] in head.text_content()
    return len(got)


def test_health_chart_icons(dash):
    n = sum(_check_area(dash, a) for a in AREAS)
    assert n >= 15                                # Learner alone has 6
    assert not dash.page.evaluate("[...(window.__bgrlMissingHelp || [])]")


def test_health_chart_icons_hover_and_768(dash):
    dash.page.set_viewport_size({"width": 768, "height": 900})
    n = _check_area(dash, "learner")
    assert n >= 6
    assert dash.page.evaluate(
        "document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1")
    btn = dash.view("health").locator("section.health-cell .ptitle .info-btn").nth(1)
    btn.scroll_into_view_if_needed()
    btn.hover()
    pop = dash.page.locator("#" + btn.get_attribute("aria-describedby"))
    pop.wait_for(state="visible", timeout=3000)
    b = pop.bounding_box()
    assert b["x"] >= 0 and b["x"] + b["width"] <= 769 and b["y"] >= 0 and b["y"] + b["height"] <= 901
    # nothing covers the popover
    assert dash.page.evaluate("""(id) => { const p = document.getElementById(id).getBoundingClientRect();
      const e = document.elementFromPoint(p.left + p.width / 2, p.top + p.height / 2);
      return !!(e && e.closest("#" + id)); }""", btn.get_attribute("aria-describedby"))

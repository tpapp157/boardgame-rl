"""Browser check: the event lane row sits on the panels' x axis.
The fork glyph in the lane and the fork guide drawn through every panel are
at the same pixel x (+/- 1 px), at 1280 and 1920 px; the lane keeps its
px height as the chart grows (lib.js laneDomains)."""

import pytest

pytestmark = pytest.mark.browser

RUNS = "hx_ts_mixaug,hx_v1_3p"

PROBE = """(sel) => {
  const gd = document.querySelector(sel);
  const out = {glyph: [], guides: [], lane_px: [], panels: 0};
  for (const g of gd.querySelectorAll('.scatterlayer g.trace')) {
    const d = g.__data__ && g.__data__[0] && g.__data__[0].trace;
    if (!d || d.name !== 'lane: fork') continue;
    for (const p of g.querySelectorAll('path.point')) {
      const r = p.getBoundingClientRect();
      out.glyph.push(r.left + r.width / 2);
    }
  }
  const shapes = gd._fullLayout.shapes || [];
  shapes.forEach((s, i) => {
    if (!String(s.name || '').startsWith('guide:fork:')) return;
    for (const p of gd.querySelectorAll(`.shapelayer path[data-index="${i}"]`)) {
      const r = p.getBoundingClientRect();
      out.guides.push(r.left + r.width / 2);
    }
  });
  const fl = gd._fullLayout;
  for (const k of Object.keys(fl)) {
    if (!/^yaxis\\d*$/.test(k)) continue;
    if (fl[k].range && fl[k].range[0] === -0.5 && fl[k].fixedrange) out.lane_px.push(fl[k]._length);
    else out.panels++;
  }
  return out;
}"""


@pytest.mark.parametrize("width", [1280, 1920])
@pytest.mark.parametrize("area", ["learner", "system"])
def test_lane_aligned_with_panels(dash, width, area):
    dash.page.set_viewport_size({"width": width, "height": 1000})
    dash.open(f"v=health&r={RUNS}&ha={area}")
    dash.settle("health")
    sel = "section.health-cell .js-plotly-plot"
    dash.page.locator(sel).first.scroll_into_view_if_needed()
    dash.settle("health", ms=600)
    got = dash.page.evaluate(PROBE, sel)
    # the mixaug fork: one glyph per lane strip (one strip per grid column)
    assert len(got["glyph"]) == len(got["lane_px"]) >= 1, got
    # the guide runs through the lane and every panel of the grid ...
    assert len(got["guides"]) == got["panels"] + len(got["lane_px"]), got
    # ... at the lane glyph's pixel x in its column
    for gx in got["guides"]:
        assert min(abs(gx - x) for x in got["glyph"]) <= 1.0, got
    for x in got["glyph"]:
        assert sum(abs(gx - x) <= 1.0 for gx in got["guides"]) >= 2, got
    # the lane keeps its px height (2 runs: 2 x 14 + 6) at any chart height
    assert got["lane_px"] and all(abs(px - 34) <= 1.5 for px in got["lane_px"]), got


def test_lane_on_strength_and_curves(dash):
    dash.open(f"v=strength&r={RUNS}")
    dash.settle("strength", ms=600)
    n = dash.page.evaluate("""() => [...document.querySelectorAll(
        'section.view[data-view="strength"] .js-plotly-plot')]
        .filter(gd => (gd._fullData || []).some(t => String(t.name).startsWith('lane: '))).length""")
    assert n >= 1
    dash.open(f"v=curves&r={RUNS}&k=ratio.p95")
    dash.settle("curves", ms=600)
    n = dash.page.evaluate("""() => [...document.querySelectorAll(
        'section.view[data-view="curves"] .js-plotly-plot')]
        .filter(gd => (gd._fullData || []).some(t => String(t.name).startsWith('lane: '))).length""")
    assert n >= 1

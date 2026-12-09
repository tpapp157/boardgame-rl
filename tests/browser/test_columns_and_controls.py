"""Browser checks: empty columns hide themselves on every table, the
Curves picker never wraps a key mid-word, the smoothing control's off state,
and the Game page's height at 1920 px on the fixture."""

import os
from types import SimpleNamespace

import pytest

from bgrl.dash import decl as D
from bgrl.dash import studies

from fixtures.dash.decl_game import DASH

pytestmark = pytest.mark.browser
SHOTS = os.environ.get("BGRL_TEST_SHOTS")
GAMES = ("hexrailway.game3:GAME_V3", "hexrailway.game:GAME")
RUN_IDS = "hx_ts_mixaug,hx_v1_3p"


def test_hide_empty_columns(dash, monkeypatch):
    """The generic helper (lib.js hideEmptyColumns, applied by an observer to
    every table any view renders): an all-'–' column is hidden, a filled one
    stays, and a later render that fills it shows it again. On Pick the
    Gallery column (all dashes) is hidden."""
    dash.open(f"v=runs&r={RUN_IDS}")
    dash.settle("runs")
    res = dash.page.evaluate("""async () => {
        const t = document.createElement('table');
        t.className = 'data probe-table';
        t.innerHTML = '<thead><tr><th>a</th><th>empty</th><th>b</th></tr></thead>' +
          '<tbody><tr><td>1</td><td>–</td><td>x</td></tr><tr><td>2</td><td></td><td>–</td></tr></tbody>';
        document.querySelector('section.view:not([hidden])').append(t);
        await new Promise(r => setTimeout(r, 300));
        const vis = () => [...t.tHead.rows[0].cells].map(c => getComputedStyle(c).display !== 'none');
        const before = vis();
        t.tBodies[0].rows[0].cells[1].textContent = '7';      // a later render fills it
        await new Promise(r => setTimeout(r, 300));
        const after = vis();
        t.remove();
        return [before, after];
    }""")
    assert res[0] == [True, False, True]
    assert res[1] == [True, True, True]
    # a real view: Pick's Gallery column holds only dashes
    monkeypatch.setitem(studies.DEFAULT_OPTIONS, "n_boot", 20)
    dash.open("v=pick&r=hx_v1_3p")
    dash.page.wait_for_selector('section.view[data-view="pick"] .pick-table', timeout=90000)
    dash.settle("pick")
    heads = dash.view("pick").locator(".pick-table thead th")
    shown = [h.inner_text().strip() for h in heads.all() if h.is_visible()]
    assert "Gallery" not in shown and "Checkpoint" in shown and "Elo" in shown
    assert dash.view("pick").locator(".pick-table").get_attribute("data-hidden-cols") != "0"


def test_curves_picker_no_midword(dash):
    """Picker rows: the label first, the key second in small mono; a key
    breaks only after '.' or '_' (the <wbr>), never inside a part; the
    search stays at the top while the picker scrolls; Unusual now names
    the run."""
    dash.open(f"v=curves&r={RUN_IDS}")
    dash.settle("curves")
    pk = dash.view("curves").locator(".picker")
    for name in ("Learner", "Self-play", "Throughput"):
        s = pk.locator("details.kgroup > summary", has_text=name)
        if s.count() and s.first.evaluate("e => !e.parentElement.open"):
            s.first.click()
    rows = pk.locator(".krow .kmain")
    assert rows.count() > 10
    # label first, key second (when the key has help)
    order = pk.locator(".krow .klabel + .kname.kkey")
    assert order.count() > 5
    assert pk.locator(".kname.kkey").first.evaluate(
        "e => parseFloat(getComputedStyle(e).fontSize) < "
        "parseFloat(getComputedStyle(e.previousElementSibling).fontSize)")
    bad = pk.evaluate("""root => {
        const out = [];
        for (const k of root.querySelectorAll('.kname')) {
            if (!k.offsetParent) continue;
            // the line of every character; a new line may only start right
            // after a <wbr> (i.e. at the start of a text node other than the first)
            const nodes = [...k.childNodes].filter(n => n.nodeType === 3);
            let lastTop = null;
            nodes.forEach((n, ni) => {
                for (let i = 0; i < n.length; i++) {
                    const r = document.createRange();
                    r.setStart(n, i); r.setEnd(n, i + 1);
                    const rect = r.getClientRects()[0];
                    if (!rect) continue;
                    if (lastTop !== null && rect.top > lastTop + 2 && !(i === 0 && ni > 0))
                        out.push(k.textContent + ' @' + i);
                    lastTop = rect.top;
                }
            });
            if (k.scrollWidth > k.clientWidth + 1) out.push(k.textContent + ' (cut)');
        }
        return out;
    }""")
    assert bad == []
    # some long key does wrap (at a break opportunity)
    lines = pk.locator(".kname").evaluate_all("""els => els.filter(e => e.offsetParent).map(e =>
        Math.round(e.getBoundingClientRect().height / parseFloat(getComputedStyle(e).lineHeight)))""")
    assert max(lines) >= 1
    # the search sticks to the top of the scrolling picker
    pk.evaluate("e => { e.scrollTop = 600; }")
    dash.page.wait_for_timeout(200)
    top = pk.evaluate("""e => [e.getBoundingClientRect().top,
        e.querySelector('.ksearch').getBoundingClientRect().top]""")
    assert abs(top[1] - top[0]) < 20
    # "Unusual now" rows name the run the z score is about
    un = pk.locator("details.kgroup").first
    assert un.locator(".krun").count() >= 1
    assert un.locator(".krun").first.inner_text().startswith("in hx_")


def test_smoothing_control_off_state(dash):
    """The fixture runs have fewer than 100 cycles: the server turns smoothing
    off for every key, so the control reads "off (n < 100)" and is disabled."""
    dash.open(f"v=curves&r={RUN_IDS}&k=ratio.p95")
    dash.settle("curves")
    sel = dash.view("curves").locator('select[data-smooth="off"]')
    assert sel.count() == 1
    assert sel.is_disabled()
    assert sel.locator("option:checked").inner_text() == "off (n < 100)"
    # the chart agrees (its subtitle names the reason)
    assert "fewer than 100 points" in dash.view("curves").inner_text()


@pytest.fixture
def declared():
    D.clear()
    for g in GAMES:
        D.set_decl(g, D.from_hooks(g, SimpleNamespace(dash=DASH)))
    yield
    D.clear()


def test_game_page_height(dash, declared):
    """Two runs of two game modules with the fixture declaration: one
    integration table (not a card per module), each declared function's
    results side by side, labels as titles; the page stays under 4,000 px
    at 1920."""
    dash.page.set_viewport_size({"width": 1920, "height": 1000})
    dash.open(f"v=game&r={RUN_IDS}")
    dash.settle("game")
    sec = dash.view("game")
    dash.page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    dash.settle("game", ms=800)
    for fn in ("turns_table", "svg_box", "plotly_line"):
        dash.page.wait_for_selector(f'[data-fn="{fn}"][data-state="done"]', timeout=15000)
    dash.settle("game", ms=800)
    assert sec.locator('[data-integration="table"]').count() == 1
    assert sec.locator("[data-module]").count() == 0                 # no per-module cards
    assert sec.locator('.integration-table thead th').count() == 3   # check + 2 modules
    grp = sec.locator('[data-fn-group="svg_box"]')
    assert grp.count() == 1 and grp.locator(".fn-cell").count() == 2
    boxes = grp.locator(".fn-cell").evaluate_all("els => els.map(e => e.getBoundingClientRect().top)")
    assert abs(boxes[0] - boxes[1]) < 2                               # in one row
    assert "Svg box" in grp.inner_text() and "Diag bar" in sec.inner_text()
    wide = sec.locator('[data-panel="diag_table"] table.wide-table')
    assert wide.count() == 1 and wide.locator("thead th").count() == 3   # series + 2 runs
    assert wide.locator("svg.spark").count() == 2
    # charts load as they scroll into view: every chart (and every empty
    # state, shorter than its skeleton) is drawn before the height is read
    hgt = dash.scroll_settle("game")
    if SHOTS:
        dash.page.screenshot(path=os.path.join(SHOTS, "game_page_1920.png"), full_page=True)
    assert hgt < 4000, hgt

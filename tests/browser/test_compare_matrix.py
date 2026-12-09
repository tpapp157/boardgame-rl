"""The Compare verdict as ONE runs x runs matrix in a browser.
Four runs (the fixture's two plus two renamed copies of hx_v1_3p with a
changed learning rate): 6 cells, page height < 2,500 px at 1920, a click
opens the pair's tables; an unfitted study that seats two runs is counted
on their cell and its Fit button fits it in the background."""

import json
from pathlib import Path

import pytest

from bgrl.eval.ledger import LEDGER_NAME, make_row

from support.browser import scroll_settle
from support.fixture_copy import copy_fixture

pytestmark = pytest.mark.browser
RUNS = Path(__file__).resolve().parents[1] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0


class Page:
    """The conftest Page helper's subset (conftest is not importable under
    --import-mode=importlib): console errors fail the test."""

    def __init__(self, page, app):
        self.page, self.app = page, app
        self.errors: list[str] = []
        page.on("console", lambda m: self.errors.append(f"{m.type}: {m.text}")
                if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: self.errors.append(f"pageerror: {e}"))

    def open(self, hash_: str) -> None:
        self.page.goto(self.app.url + "#" + hash_)
        self.page.wait_for_selector("#nav a", timeout=15000)

    def view(self, v: str):
        return self.page.locator(f'section.view[data-view="{v}"]')

    def settle(self, v: str, ms: int = 400) -> None:
        self.page.wait_for_selector(f'section.view[data-view="{v}"]:not([hidden])',
                                    timeout=15000)
        self.page.wait_for_timeout(ms)
        self.page.wait_for_function("!document.querySelector('.chart.loading')",
                                    timeout=60000)
        self.page.wait_for_timeout(ms)
COPIES = {"hx_v1_lr": 0.001, "hx_v1_lr2": 0.002}
FOUR = ["hx_v1_3p", "hx_v1_lr", "hx_v1_lr2", "hx_ts_mixaug"]


def _copy_run(src: Path, dst: Path, lr: float) -> None:
    copy_fixture(src, dst)
    for f in list(dst.rglob("*.json")) + list(dst.rglob("*.jsonl")):
        t = f.read_text(encoding="utf-8")
        f.write_text(t.replace("hx_v1_3p", dst.name), encoding="utf-8")
    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))

    def walk(d):
        for k, v in d.items():
            if k == "lr" and isinstance(v, float):
                d[k] = lr
            elif isinstance(v, dict):
                walk(v)
    walk(cfg)
    (dst / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")


def _study(d: Path, a: str, b: str) -> None:
    d.mkdir(parents=True)
    with open(d / LEDGER_NAME, "w", encoding="utf-8") as f:
        for i in range(60):
            third = "bot:x" if i % 2 else "bot:y"
            ranks = [0, 1, 2] if i % 3 else [1, 0, 2]
            win = [1.0 if r == 0 else 0.0 for r in ranks]
            f.write(json.dumps(make_row(
                study=d.name, game="toy.g:GAME", game_idx=i, cell=0,
                slots=[{"seat": s, "entrant": e} for s, e in enumerate([a, b, third])],
                returns={"win": win}, finished=True, rank_key=[[float(-r)] for r in ranks],
                seed_key=[i], moves_hash=f"m{i}", turns=30, decisions=90,
                game_in_cell=i)) + "\n")
    (d / "plan.json").write_text(json.dumps({"study": d.name, "entrants": ["bot:x", "bot:y", a, b]}),
                                 encoding="utf-8")


@pytest.fixture(scope="module")
def app4(tmp_path_factory):
    from bgrl.dash import decl as D
    from bgrl.dash.scope import resolve_scope
    from bgrl.dash.server import DashApp
    from bgrl.dash.store import Store

    from fixtures.dash.undeclared import pin_undeclared
    D.clear()
    pin_undeclared()
    root = tmp_path_factory.mktemp("runs4")
    for name in ("hx_v1_3p", "hx_ts_mixaug", "_tournaments"):
        copy_fixture(RUNS / name, root / name)
    for name, lr in COPIES.items():
        _copy_run(RUNS / "hx_v1_3p", root / name, lr)
    trees = tmp_path_factory.mktemp("trees") / "tk"
    _study(trees / "tk_pair", "hx_v1_3p/102000", "hx_v1_lr/102000")
    store = tmp_path_factory.mktemp("store4")
    a = DashApp(root, resolve_scope("hexrailway"),
                store=Store(root, "hexrailway", override=store), clock=lambda: NOW)
    a.settings["eval_roots"] = [str(trees)]
    with a:
        yield a


@pytest.fixture
def wide(browser, app4):
    ctx = browser.new_context(viewport={"width": 1920, "height": 1000})
    d = Page(ctx.new_page(), app4)
    yield d
    ctx.close()
    assert not d.errors, "console errors:\n" + "\n".join(d.errors)


def test_compare_matrix_4_runs(wide):
    dash = wide
    dash.open("v=compare&r=" + ",".join(FOUR))
    dash.page.wait_for_selector(".verdict-matrix td.cell", timeout=60000)
    dash.settle("compare")
    sec = dash.view("compare")
    cells = sec.locator(".verdict-matrix td.cell")
    assert cells.count() == 6                                   # n(n-1)/2, no pair blocks
    assert sec.locator(".verdict-matrix td.blank").count() == 3
    assert sec.locator(".verdict-pair").count() == 0            # nothing open by default
    # classes: the three hx_v1 copies play each other; mixaug is another module
    cls = {c.get_attribute("data-pair"): c.get_attribute("data-cls")
           for c in cells.all()}
    assert cls["hx_v1_3p|hx_v1_lr"] == "H2H" and cls["hx_v1_3p|hx_ts_mixaug"] == "ANCHOR"
    legend = sec.locator(".matrix-legend").inner_text()
    assert "head to head" in legend and "excludes 0" in legend
    # the page height as it opens (Health charts folded, nothing expanded)
    height = scroll_settle(dash.page, "compare")
    assert height < 2500, f"Compare is {height} px tall at 1920"
    assert sec.locator(".health-chart.js-plotly-plot").count() == 0      # not fetched yet
    # unfolded, the five Health charts load and the state is kept (hs=1)
    sec.locator("details.cmp-health > summary").click()
    for i in range(5):                                          # lazy: each one in view
        sec.locator(".health-chart").nth(i).scroll_into_view_if_needed()
        dash.page.wait_for_timeout(150)
    dash.page.wait_for_function(
        "document.querySelectorAll('section.view[data-view=\"compare\"] "
        ".health-chart.js-plotly-plot').length === 5", timeout=60000)
    assert "hs=1" in dash.page.url
    sec.locator("details.cmp-health > summary").click()
    # a click opens the pair's tables (and the state survives a reload)
    pair = sec.locator('.verdict-matrix td.cell[data-pair="hx_v1_3p|hx_ts_mixaug"]')
    pair.click()
    det = sec.locator(".pair-detail")
    assert det.count() == 1 and det.get_attribute("data-pair") == "hx_v1_3p|hx_ts_mixaug"
    assert det.locator("tbody tr").count() >= 3                 # the shared-bot rows
    assert "cp=hx_v1_3p" in dash.page.url
    pair.click()                                                # a second click closes it
    assert sec.locator(".pair-detail").count() == 0
    # an H2H pair with no study: every composition, the 2:1 contexts named
    sec.locator('.verdict-matrix td.cell[data-pair="hx_v1_lr|hx_v1_lr2"]').click()
    det = sec.locator(".pair-detail")
    cmd = det.locator("pre.cmd").inner_text()
    assert cmd.count("bgrl-eval match") == 2
    assert "2:1 context" in det.inner_text()
    # matched budget: median + IQR of 5, value at B, best so far
    head = sec.locator(".matched-table thead").inner_text()
    assert "median of 5" in head and "best so far" in head and "value at B" in head


def test_compare_matrix_unfitted_fit(wide):
    """The unfitted study that seats hx_v1_3p and hx_v1_lr is named on their
    cell; Fit starts its background fit and the cell turns into a d(Elo)."""
    dash = wide
    dash.open("v=compare&r=" + ",".join(FOUR))
    dash.page.wait_for_selector(".verdict-matrix td.cell", timeout=60000)
    dash.settle("compare")
    cell = dash.view("compare").locator('.verdict-matrix td.cell[data-pair="hx_v1_3p|hx_v1_lr"]')
    assert "1 unfitted study contains both" in cell.inner_text()
    cell.locator("button.fit-unfitted").click()
    dash.page.wait_for_function(
        "() => { const c = document.querySelector("
        "'.verdict-matrix td.cell[data-pair=\"hx_v1_3p|hx_v1_lr\"]');"
        " return c && /d\\(Elo\\)/.test(c.textContent); }", timeout=120000)
    assert "unfitted" not in cell.inner_text()

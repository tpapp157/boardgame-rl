"""Browser check: first load with the background refresher. A run
the server has not read yet is listed at once as a "collecting" row; the
page fills it in by itself (quiet refresh) once the run is read, and the
other run draws as usual meanwhile. ready_s=0 as `bgrl-dash serve` uses."""

import threading
from pathlib import Path

import pytest

from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store

RUNS = Path(__file__).resolve().parents[1] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0                      # the fixture clock (conftest.NOW)
SLOW, FAST = "hx_v1_3p", "hx_ts_mixaug"

pytestmark = pytest.mark.browser


@pytest.fixture
def gate():
    g = threading.Event()
    yield g
    g.set()


@pytest.fixture
def dash_app(tmp_path, gate):
    a = DashApp(RUNS, resolve_scope("hexrailway"),
                store=Store(RUNS, "hexrailway", override=tmp_path / "store"),
                clock=lambda: NOW, ready_s=0)
    orig = a.collector.collect_run

    def slow(meta, *args, **kw):
        if getattr(meta, "run_id", meta) == SLOW:
            gate.wait(60)
        return orig(meta, *args, **kw)
    a.collector.collect_run = slow
    with a:
        yield a


def test_first_load_collecting_row_fills_in(dash, gate):
    dash.open("v=runs")
    row = 'section.view[data-view="runs"] table.data tr.run-row[data-run="{}"]'
    dash.page.wait_for_selector(row.format(SLOW), timeout=15000)
    st = dash.page.locator(row.format(SLOW) + " .collecting")
    assert st.inner_text().strip() == "collecting"
    # the run that is read draws as usual meanwhile
    dash.page.wait_for_selector(row.format(FAST), timeout=15000)
    assert dash.page.locator(row.format(FAST) + " .collecting").count() == 0
    # the server finishes reading: the row fills in without a click
    gate.set()
    dash.page.wait_for_function(
        f"""() => !document.querySelector('{row.format(SLOW)} .collecting')""", timeout=30000)
    assert not dash.app.views[SLOW].collecting
    dash.page.locator('section.view[data-view="runs"] input[type=checkbox]').first.wait_for()
    assert "collecting" not in dash.view("runs").inner_text()

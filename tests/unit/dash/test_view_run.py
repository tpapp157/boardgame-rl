"""The Run page payload on the fixture runs_root: every block present, a
six-cell health strip with reasons, lifecycle changes with config diffs, checkpoints with their refit Elo."""

from pathlib import Path

import pytest

from bgrl.dash import panels, views
from bgrl.dash.figures import base
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.play.httpcore import HttpError

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    views.load_all()
    yield DashApp(RUNS, resolve_scope("hexrailway"),
                  store=Store(RUNS, "hexrailway", override=tmp_path_factory.mktemp("store")),
                  clock=lambda: NOW)


def _page(app, runs):
    vs = {r: app.refresh(r) for r in runs}
    ctx = panels.PanelCtx(app, runs, vs, {}, base.run_styles(runs, runs))
    return views.PAYLOADS[("run", "page")](ctx)


def test_run_page_payload_fixture(app):
    p = _page(app, ["hx_ts_mixaug"])
    assert set(p) >= {"header", "segments", "strength", "headline", "health", "alarms",
                      "checkpoints", "warnings", "since"}
    hd = p["header"]
    assert hd["run"] == "hx_ts_mixaug" and "status" not in hd and hd["cycle"] == 90
    assert hd["parent"] == "hx_ts_3p/130000" and hd["fork_step"] == 130000 and hd["module"]
    # the health strip: six areas, each with a level and a one-line reason
    hs = p["health"]
    assert [c["area"] for c in hs] == ["strength", "data", "learner", "value", "policy",
                                       "system"]
    assert all(c["level"] in ("ok", "warn", "bad", "muted") and c["reason"] for c in hs)
    # probe KL chronic at ~10x its threshold: a standing violation; the
    # cell's one fact names the sub-metric and its limit
    lrn = next(c for c in hs if c["area"] == "learner")
    assert lrn["reason"].startswith("probe_kl_max ") and "(limit " in lrn["reason"]
    assert "standing violation, not noise" in lrn["detail"]
    # lifecycle changes, newest first, config changes name their keys
    seg = p["segments"]
    assert seg and [s["ts"] for s in seg] == sorted((s["ts"] for s in seg), reverse=True)
    cc = [s for s in seg if s["kind"] == "config_change"]
    assert cc and any("learner.ratio_tol" in s["detail"] for s in cc)
    assert any(s["kind"] == "fork" and "hx_ts_3p" in s["detail"] for s in seg)
    assert any(s["kind"] == "stage_fail" and s["cls"] == "bad" for s in seg)
    # recent checkpoints, newest first, with hash, presence and the refit Elo
    ck = p["checkpoints"]
    assert 1 <= len(ck) <= 8 and [c["step"] for c in ck] == sorted((c["step"] for c in ck),
                                                                   reverse=True)
    assert all(len(c["hash"]) == 12 for c in ck)
    assert any(c["elo"] for c in ck)
    # strength, alarms with hints, warnings, since-last-look
    assert p["strength"]["rows"] and p["strength"]["elo"]
    assert p["alarms"]["items"] and all("line" in i and "hint" in i for i in p["alarms"]["items"])
    assert p["warnings"] and p["since"]["text"]


def test_run_page_needs_one_run(app):
    with pytest.raises(HttpError):
        _page(app, ["hx_ts_mixaug", "hx_v1_3p"])

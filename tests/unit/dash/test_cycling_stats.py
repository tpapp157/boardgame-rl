"""Oscillation statistics from logged data (bgrl.dash.cycling) and
the Cycling view payload / panels on the fixture runs_root. CPU only."""

import http.client
import json
from pathlib import Path

import numpy as np
import pytest

from bgrl.dash import cycling as C
from bgrl.dash import tables as T
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.runtime.report import CycleFold, read_events

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash"


@pytest.fixture
def app(tmp_path):
    a = DashApp(FIX / "runs", resolve_scope("hexrailway"),
                store=Store(FIX / "runs", "hexrailway", override=tmp_path / "store"),
                clock=lambda: 1795400000.0)
    with a:
        yield a


def _get(app, path):
    c = http.client.HTTPConnection("127.0.0.1", app.port, timeout=30)
    c.request("GET", path, headers={"Host": f"127.0.0.1:{app.port}",
                                    "X-BGRL-Secret": app.secret})
    r = c.getresponse()
    body = json.loads(r.read())
    c.close()
    return r.status, None, body


def test_lag1_negative_on_alternating_series():
    rng = np.random.default_rng(1)
    y = 0.5 + 0.1 * (-1.0) ** np.arange(60) + rng.normal(0, 0.02, 60)
    s = C.series_stats(y)
    assert s["lag1"] < -0.8
    assert s["lag1_hi"] is not None and s["lag1_hi"] < 0
    assert s["verdict"] == "oscillating"
    assert s["volatility"] < 0 and s["swing"] > 0
    assert all(C.alternating(y)[1:-1])                     # every inner point turns


def test_lag1_near_zero_on_noise():
    y = np.random.default_rng(2).normal(1.0, 0.1, 300)
    s = C.series_stats(y)
    assert abs(s["lag1"]) < 0.15
    assert s["lag1_lo"] < 0 < s["lag1_hi"]
    assert s["verdict"] == "noise-like"


def test_lag1_positive_on_drift_and_short_series():
    y = np.cumsum(np.random.default_rng(3).normal(0, 1, 200))
    assert C.series_stats(y)["verdict"] == "drifting"
    assert C.lag1([1, 2, 1]) is None and C.lag1([1, 1, 1, 1]) is None
    assert C.lag1_ci([1, 2, 1, 2, 1]) == (None, None)
    assert C.series_stats([0.4, 0.6, 0.4, 0.6, 0.4])["lag1"] < 0


def test_alternating_needs_moves_beyond_se():
    y = [1.0, 1.2, 1.0, 1.2]
    assert C.alternating(y, [0.01] * 4) == [False, True, True, False]
    assert not any(C.alternating(y, [0.5] * 4))            # inside the noise
    assert C.alternating([1.0, None, 1.2, 1.0]) == [False, False, True, False]


def test_ranking_hx_fixture():
    f = CycleFold()
    f.feed(read_events(FIX / "metrics" / "hx_v1_3p_trim.jsonl"))
    tb = T.TableBuilder()
    tb.update(f)
    s = C.cycling_stats(tb.tables(f), None)
    top = [r["key"] for r in s["ranking"] if r["source"] == "game_diag" and not r["split"]]
    assert top.index("game_diag.first_seat_win") < 3, top[:5]
    # constant keys (never-hit counters) rank last, splits named 'None' are skipped
    assert top[-1] in ("game_diag.bid_cap_hits", "game_diag.truncated")
    assert not any("None" in r["split"] for r in s["ranking"])
    assert any(r["split"] == "family=3p" for r in s["ranking"])
    assert [r["rank"] for r in s["ranking"]] == list(range(1, len(s["ranking"]) + 1))


def test_cycling_view_payload_and_panels(app):
    st, _, body = _get(app, "/api/view/cycling/stats?runs=hx_ts_mixaug")
    assert st == 200
    run = body["runs"][0]
    assert run["run"] == "hx_ts_mixaug" and run["ranking"] and run["anchors"]
    a = run["anchors"][0]
    assert a["source"] == "anchor" and "instability_note" in a and a["spark"]
    assert body["lookback"]["available"] is False and "lag1" in body["interpret"]
    st, _, fig = _get(app, "/api/figure/cycling/anchors?runs=hx_ts_mixaug")
    assert st == 200 and fig["data"] and not fig["meta"].get("empty")
    assert all(sc.startswith("anchor_score:") for sc in fig["meta"]["scale"].values())
    for name in ("recurrence", "return_ratio"):
        st, _, fig = _get(app, f"/api/figure/cycling/{name}?runs=hx_ts_mixaug")
        # no probe records in the fixture: the empty state names the command
        assert st == 200 and fig["meta"]["empty"]["command"] == (
            "bgrl-dash compute hx_ts_mixaug --game hexrailway --jobs probe --missing")


# ---- findings first, contiguous ranks, formats ---------------------------------
def test_cycling_findings_first(app):
    from bgrl.dash.views import cycling as VC
    st, _, body = _get(app, "/api/view/cycling/stats?runs=hx_ts_mixaug")
    rows = body["runs"][0]["ranking"]
    flags = [r["finding"] for r in rows]
    assert any(flags) and not all(flags)
    assert flags == sorted(flags, reverse=True)                  # all findings, then the rest
    found = [r for r in rows if r["finding"]]
    assert all(r["verdict"] in VC.FINDINGS for r in found)
    # confirmed before tentative; within confirmed, stronger evidence first
    tent = [r["verdict"].endswith("?") for r in found]
    assert tent == sorted(tent)
    ev = [VC.evidence(r) for r in found if not r["verdict"].endswith("?")]
    assert ev == sorted(ev, reverse=True)
    # a noise-like row never outranks an oscillating one
    first_noise = next(i for i, r in enumerate(rows) if r["verdict"] == "noise-like")
    assert all(r["verdict"] != "oscillating" for r in rows[first_noise:])
    # formats: swing 2 significant digits, 0 as a dash; one precision per range;
    # volatility only in the lag-1 tooltip
    for r in rows:
        if r["swing"] == 0:
            assert r["f_swing"] == "–"
        if r["f_range"]:
            lo, hi = r["f_range"].split(" .. ")
            assert len(lo.split(".")[-1]) == len(hi.split(".")[-1]) or "." not in lo + hi
        if r["volatility"] is not None:
            assert "volatility index" in r["lag1_title"]


def test_rank_numbers_contiguous(app):
    st, _, body = _get(app, "/api/view/cycling/stats?runs=hx_ts_mixaug")
    rows = body["runs"][0]["ranking"]
    assert [r["rank_all"] for r in rows] == list(range(1, len(rows) + 1))
    main = [r["rank_main"] for r in rows if not r["split"]]
    assert main == list(range(1, len(main) + 1))
    assert all(r["rank_main"] is None for r in rows if r["split"])

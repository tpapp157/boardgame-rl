"""The bgrl-dash server and API on the fixture runs_root
(tests/fixtures/dash/runs), with the store in a tmp dir."""

import http.client
import json
import threading
from pathlib import Path

import pytest

from bgrl.dash import cli
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0


@pytest.fixture
def app(tmp_path):
    a = DashApp(RUNS, resolve_scope("hexrailway"),
                store=Store(RUNS, "hexrailway", override=tmp_path / "store"),
                clock=lambda: NOW)
    with a:
        yield a


def _get(app, path, *, headers=None, auth=True, method="GET", body=None):
    c = http.client.HTTPConnection("127.0.0.1", app.port, timeout=30)
    h = {"Host": f"127.0.0.1:{app.port}"}
    if auth:
        h["X-BGRL-Secret"] = app.secret
    h.update(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h["Content-Type"] = "application/json"
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    raw = r.read()
    c.close()
    return r.status, dict(r.getheaders()), (json.loads(raw) if raw and
                                           r.getheader("Content-Type", "").startswith(
                                               "application/json") else raw)


def test_api_runs_and_figure(app, tmp_path):
    st, _, s = _get(app, "/api/status")
    assert st == 200 and s["runs"] == ["hx_ts_mixaug", "hx_v1_3p"] and s["store_overridden"]
    st, hd, body = _get(app, "/api/runs")
    assert st == 200 and "ETag" in hd
    cards = {c["run_id"]: c for c in body["runs"]}
    mix = cards["hx_ts_mixaug"]
    assert mix["light"]["text"] == "0 new · 2 chronic" or mix["light"]["light"] in \
        ("ok", "warn")
    assert mix["parent"] == "hx_ts_3p/130000" and mix["abr_runs"]
    assert set(mix["activity"]) == {"age_s", "cadence_s"} and mix["activity"]["cadence_s"] > 0
    assert any(sid.endswith("learner_vs_bots") for sid in mix["strength"]["anchors"])
    assert mix["warnings"][0]["code"] == "degenerate_split"
    # listing runs assigns no colour; a colour is remembered only when a run is
    # first selected -- by the run bar's POST /api/selection, never by a GET
    st_ = Store(RUNS, "hexrailway", override=tmp_path / "store").load_settings()
    assert not st_.get("run_colours")
    st, _, b = _get(app, "/api/view/runs/bar?sel=hx_v1_3p")
    assert st == 200 and b["selected"] == ["hx_v1_3p"]
    st_ = Store(RUNS, "hexrailway", override=tmp_path / "store").load_settings()
    assert not st_.get("run_colours")
    st, _, out = _get(app, "/api/selection", method="POST", body={"runs": ["hx_v1_3p"]})
    assert st == 200 and out["slots"] == {"hx_v1_3p": 0}
    st_ = Store(RUNS, "hexrailway", override=tmp_path / "store").load_settings()
    assert st_["run_colours"] == {"hx_v1_3p": 0}
    assert _get(app, "/api/selection", method="POST", body={"runs": "x"})[0] == 400
    assert _get(app, "/api/selection", method="POST", body={"runs": ["nope"]})[0] == 404
    # keys and a curves figure
    st, _, k = _get(app, "/api/keys?runs=hx_ts_mixaug,hx_v1_3p")
    entry = next(e for e in k["keys"] if e["key"] == "ratio.p95")
    assert entry["group"] == "Learner" and set(entry["runs"]) == {"hx_ts_mixaug", "hx_v1_3p"}
    st, _, fig = _get(app, "/api/figure/curves/key?runs=hx_ts_mixaug,hx_v1_3p&key=ratio.p95")
    assert st == 200 and fig["data"] and fig["meta"]["x"] == "step"
    assert {tr["meta"]["run"] for tr in fig["data"]} == {"hx_ts_mixaug", "hx_v1_3p"}
    assert fig["layout"]["uirevision"] == "curves/key/ratio.p95"
    st, _, fig = _get(app, "/api/figure/curves/key?runs=hx_ts_mixaug&key=per_family.games"
                           "&split=family&value=3p")
    assert st == 200 and fig["data"]
    st, _, fig = _get(app, "/api/figure/curves/key?runs=hx_v1_3p&key=nope")
    assert st == 200 and "nope" in fig["meta"]["empty"]["why"]
    st, _, fig = _get(app, "/api/figure/strength/refit?runs=hx_ts_mixaug,hx_v1_3p")
    assert st == 200 and set(fig["meta"]["scale"]) == {"y", "y2"}       # two refit scales
    st, _, fig = _get(app, "/api/figure/strength/asof?runs=hx_v1_3p")
    assert st == 200 and fig["meta"]["scale"]["y"] == "elo_mini:hx_v1_3p:asof"
    st, _, fig = _get(app, "/api/figure/events/lane?runs=hx_v1_3p")
    assert st == 200 and any(tr["name"] == "rollback" for tr in fig["data"])
    st, _, ev = _get(app, "/api/events?runs=hx_v1_3p")
    assert "rollback" in ev["hx_v1_3p"]["name"]
    st, _, ck = _get(app, "/api/ckpts?run=hx_ts_mixaug")
    assert st == 200 and "130000" in ck["ckpts"]
    # notes and compute validate their bodies over HTTP
    assert _get(app, "/api/notes", method="POST", body={})[0] == 400
    assert _get(app, "/api/compute", method="POST", body={})[0] == 400
    st, _, cs = _get(app, "/api/compute")
    assert st == 200 and cs["status"]["state"] == "none" and cs["lock"] is None
    # bad parameters
    assert _get(app, "/api/figure/curves/key?runs=hx_v1_3p")[0] == 400
    assert _get(app, "/api/figure/curves/key?runs=hx_v1_3p&key=games&x=wall")[0] == 400
    assert _get(app, "/api/figure/nope/nope?runs=hx_v1_3p")[0] == 404
    # the generated theme
    st, hd, css = _get(app, "/theme.css", auth=False)
    assert st == 200 and hd["Content-Type"].startswith("text/css") and b"--surface" in css


def test_unknown_run_404(app):
    st, _, body = _get(app, "/api/figure/curves/key?runs=lt_v4&key=games")
    assert st == 404 and body["error"]["details"] == {"what": "run"}    # other package
    assert _get(app, "/api/ckpts?run=..%2Fetc")[0] == 404
    assert _get(app, "/api/keys?runs=abr_hx_ts_mixaug_132000")[0] == 404  # hidden ABR run


def test_security_inherited(app):
    st, _, body = _get(app, "/api/runs", auth=False)
    assert st == 403 and body["error"]["code"] == "unauthorized"
    assert _get(app, "/api/runs", headers={"Host": "evil.example"})[0] == 403


def test_etag_304(app):
    st, hd, _ = _get(app, "/api/figure/curves/key?runs=hx_v1_3p&key=games")
    tag = hd["ETag"]
    st, hd2, raw = _get(app, "/api/figure/curves/key?runs=hx_v1_3p&key=games",
                        headers={"If-None-Match": tag})
    assert st == 304 and raw == b""
    # another query, another tag
    st, hd3, _ = _get(app, "/api/figure/curves/key?runs=hx_v1_3p&key=issued",
                      headers={"If-None-Match": tag})
    assert st == 200 and hd3["ETag"] != tag
    # refresh deltas: nothing new since the version the client holds
    st, _, rs = _get(app, "/api/runs")
    vers = ",".join(f"{c['run_id']}:{c['version']}" for c in rs["runs"])
    st, _, d = _get(app, f"/api/refresh?since={vers}")
    assert all(v["known"] and v["new_cycles"] == 0 and v["new_ckpts"] == 0
               for v in d["runs"].values())
    st, _, d = _get(app, "/api/refresh?since=hx_v1_3p:999")
    assert d["runs"]["hx_v1_3p"]["known"] is False


def test_concurrent_requests_one_collect(tmp_path):
    # the synchronous path (no refresher: DashCore for the CLI / export) keeps
    # one collect per run under concurrent requests; with the refresher the
    # handlers never collect (test_series_and_requests.py)
    app = DashApp(RUNS, resolve_scope("hexrailway"),
                  store=Store(RUNS, "hexrailway", override=tmp_path / "store"),
                  clock=lambda: NOW, refresher=False)
    with app:
        _concurrent_one_collect(app)


def _concurrent_one_collect(app):
    calls = []
    orig = app.collector.collect_run

    def counting(meta, *a, **k):
        cs = orig(meta, *a, **k)
        calls.append(cs.changed)
        return cs
    app.collector.collect_run = counting
    res = []

    def hit():
        res.append(_get(app, "/api/figure/curves/key?runs=hx_ts_mixaug&key=games")[0])
    ts = [threading.Thread(target=hit) for _ in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert res == [200] * 6
    assert calls.count(True) == 1                 # one real read; the rest found nothing new


def test_cli_serve_needs_game(capsys):
    with pytest.raises(SystemExit) as ex:            # argparse: --game is required
        cli.main(["serve", "--no-browser"])
    assert ex.value.code == 2 and "--game" in capsys.readouterr().err
    assert cli.main(["serve", "--game", "bad game", "--no-browser"]) == 2

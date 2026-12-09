"""`bgrl-dash export` writes one self-contained, read-only HTML
snapshot (theme CSS, plotly.js, page modules and the view's API answers
inlined; banner; no external URLs). Fixture runs_root, store in tmp. CPU only."""

import base64
import json
import re
from pathlib import Path

import pytest

from bgrl.dash import cli, export, vendor
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import STATIC_DIR, DashCore
from bgrl.dash.store import Store

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0


@pytest.fixture
def core(tmp_path):
    return DashCore(RUNS, resolve_scope("hexrailway"),
                    store=Store(RUNS, "hexrailway", override=tmp_path / "store"),
                    clock=lambda: NOW)


def _snapshot_json(html):
    m = re.search(r'<script type="application/json" id="bgrl-snapshot">(.*?)</script>',
                  html, re.S)
    assert m
    return json.loads(m.group(1))


def test_export_self_contained(core, tmp_path):
    snap = export.snapshot(core, "health")
    assert snap.runs == ["hx_ts_mixaug", "hx_v1_3p"]          # the most recently active
    html = export.render_html(snap)
    # no external script / stylesheet / fetch target: everything is inline
    assert not re.search(r'<(script|link)[^>]+(src|href)=', html)
    js = vendor.plotly_js().decode("utf-8")
    assert js in html                                  # plotly.js inlined as is
    page = html.replace(js, "")                        # (its own link strings aside)
    assert not re.search(r'(src|href)=["\']https?://|@import|url\(\s*["\']?https?:', page)
    assert "/static/" not in html.split("<script>", 1)[0]     # head before plotly
    # theme CSS, plotly.js, the page modules
    assert "--runs-1" in html or "--text" in html
    assert vendor.plotly_js_version() in html
    imap = json.loads(re.search(r'<script type="importmap">(.*?)</script>', html, re.S)
                      .group(1))["imports"]
    for p in [*STATIC_DIR.glob("*.js"), *(STATIC_DIR / "views").glob("*.js")]:
        name = "bgrl-dash/" + p.relative_to(STATIC_DIR).as_posix()
        assert base64.b64decode(imap[name].split(",", 1)[1]) == p.read_bytes()
    # banner
    assert re.search(r"Snapshot of hexrailway · \d{4}-\d\d-\d\d \d\d:\d\d · 2 runs · "
                     r"read-only", html)
    # the view's payloads and every grid cell's figures (both x axes) are embedded
    meta = _snapshot_json(html)
    assert meta["hash"] == "#v=health&r=hx_ts_mixaug,hx_v1_3p" and meta["views"] == ["health"]
    ans = meta["answers"]
    assert "/api/status" in ans and "/api/runs" in ans
    grid = ans["/api/view/health/grid?runs=hx_ts_mixaug,hx_v1_3p"]
    for cell in grid["cells"]:
        for x in ("step", "cycle"):
            fig = ans[f"/api/figure/health/{cell['id']}?runs=hx_ts_mixaug,hx_v1_3p&x={x}"]
            assert "data" in fig and "layout" in fig
    assert any(f.get("data") for k, f in ans.items() if k.startswith("/api/figure/"))


def test_snap_key_order_free():
    a = export.snap_key("/api/figure/curves/chart?runs=a,b&key=k.x&x=step&sm=0.6")
    b = export.snap_key("/api/figure/curves/chart?sm=0.6&x=step&key=k.x&runs=a,b")
    assert a == b == "/api/figure/curves/chart?key=k.x&runs=a,b&sm=0.6&x=step"
    assert export._js_str(0.6) == "0.6" and export._js_str(1.0) == "1"


def test_page_modules_use_bare_names():
    """Relative imports would break the export's import map (data: URLs have
    no base): every module import is "bgrl-dash/..."."""
    for p in [*STATIC_DIR.glob("*.js"), *(STATIC_DIR / "views").glob("*.js")]:
        src = p.read_text(encoding="utf-8")
        for spec in re.findall(r'\bfrom\s+"([^"]+)"', src):
            assert spec.startswith("bgrl-dash/"), f"{p.name}: {spec}"
        for spec in re.findall(r'module:\s*"([^"]+)"', src):
            assert spec.startswith("bgrl-dash/"), f"{p.name}: {spec}"


@pytest.mark.parametrize("view", ["runs", "strength", "curves", "cycling"])
def test_export_other_views(core, view):
    snap = export.snapshot(core, view, ["hx_v1_3p"])
    keys = list(snap.answers)
    if view == "runs":
        assert "/api/view/runs/table" in keys
    else:
        assert snap.runs == ["hx_v1_3p"]
        assert any(k.startswith(f"/api/view/{view}/") for k in keys)
        assert any(k.startswith(f"/api/figure/{view}/") for k in keys)
    if view == "curves":
        p = snap.answers["/api/view/curves/keys?runs=hx_v1_3p"]
        n = sum(len(g["keys"]) for g in p["groups"])
        assert sum(k.startswith("/api/figure/curves/chart?") for k in keys) == n


def test_export_cli_default_name_and_size(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BGRL_DASH_STORE", str(tmp_path / "store"))
    out = tmp_path / "out"
    out.mkdir()
    assert cli.main(["export", "--game", "hexrailway", "--runs-root", str(RUNS),
                     "--view", "cycling", "--runs", "hx_v1_3p", "--out", str(out)]) == 0
    files = list(out.iterdir())
    assert len(files) == 1 and re.fullmatch(r"hexrailway_\d{4}-\d\d-\d\d_cycling\.html",
                                            files[0].name)
    text = capsys.readouterr().out
    assert "writing" in text and "MB)" in text
    # the Gallery is not exportable (SVG boards); every other built view is
    from bgrl.dash import export as X
    from bgrl.dash import views as V
    assert set(X.VIEWS) == set(V.BUILT) - {"gallery"}
    with pytest.raises(SystemExit):
        cli.main(["export", "--game", "hexrailway", "--runs-root", str(RUNS),
                  "--view", "gallery"])
    assert cli.main(["export", "--game", "hexrailway", "--runs-root", str(RUNS),
                     "--runs", "nope", "--out", str(out)]) == 2
    assert not (RUNS / "_dash").exists()

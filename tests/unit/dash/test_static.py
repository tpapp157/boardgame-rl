"""The page shell is served (index, JS modules, theme.css, plotly.js) with the
right content types, and the page's own CSS / JS never
hard-codes a colour (every colour comes from /theme.css)."""

import http.client
import re
from pathlib import Path

import pytest

from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import STATIC_DIR, DashApp
from bgrl.dash.store import Store

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "tests" / "fixtures" / "dash" / "runs"


@pytest.fixture
def app(tmp_path):
    a = DashApp(RUNS, resolve_scope("hexrailway"),
                store=Store(RUNS, "hexrailway", override=tmp_path / "store"))
    with a:
        yield a


def _get(app, path, *, cookie=True):
    c = http.client.HTTPConnection("127.0.0.1", app.port, timeout=30)
    h = {"Host": f"127.0.0.1:{app.port}"}
    if cookie:
        h["Cookie"] = f"bgrl_k={app.secret}"
    c.request("GET", path, headers=h)
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, r.getheader("Content-Type", ""), body


def test_static_served(app):
    st, ct, body = _get(app, "/")
    assert st == 200 and ct.startswith("text/html")
    html = body.decode()
    for ref in ("/theme.css", "/static/style.css", "/static/vendor/plotly.min.js",
                "/static/app.js"):
        assert ref in html
    for path, kind in (("/static/app.js", "text/javascript"),
                       ("/static/lib.js", "text/javascript"),
                       ("/static/style.css", "text/css"),
                       ("/theme.css", "text/css"),
                       ("/static/vendor/plotly.min.js", "text/javascript")):
        st, ct, body = _get(app, path)
        assert st == 200 and ct.startswith(kind), path
        assert body
    # every built view's module (app.js loads bgrl-dash/views/<id>.js) is served
    from bgrl.dash.views import BUILT
    mods = [f"views/{v}.js" for v in BUILT]
    assert mods
    # the import map sends the bare names bgrl-dash/... to /static/
    assert '"bgrl-dash/": "/static/"' in html
    for mod in mods:
        st, ct, _ = _get(app, "/static/" + mod)
        assert st == 200 and ct.startswith("text/javascript"), mod
    # the launch secret still guards the page itself
    st, _, _ = _get(app, "/", cookie=False)
    assert st == 403


def test_plotly_from_pinned_package(app):
    from bgrl.dash import vendor
    assert int(vendor.plotly_js_version().split(".")[0]) == vendor.PLOTLY_JS_MAJOR
    st, _, body = _get(app, "/static/vendor/plotly.min.js")
    assert st == 200 and body == vendor.plotly_js()
    assert not (STATIC_DIR / "vendor").exists()           # no copy in the repo


def test_view_payload_route(app):
    from bgrl.dash import views
    views.PAYLOADS[("t13", "echo")] = lambda ctx: {"runs": ctx.runs}
    try:
        c = http.client.HTTPConnection("127.0.0.1", app.port, timeout=30)
        c.request("GET", "/api/view/t13/echo", headers={
            "Host": f"127.0.0.1:{app.port}", "X-BGRL-Secret": app.secret})
        r = c.getresponse()
        import json
        assert r.status == 200 and json.loads(r.read())["runs"] == ["hx_ts_mixaug",
                                                                    "hx_v1_3p"]
        c.request("GET", "/api/view/t13/nope", headers={
            "Host": f"127.0.0.1:{app.port}", "X-BGRL-Secret": app.secret})
        r = c.getresponse()
        r.read()
        assert r.status == 404
        c.close()
    finally:
        del views.PAYLOADS[("t13", "echo")]


HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")
FUNC = re.compile(r"\b(?:rgba?|hsla?)\s*\(")


def test_no_hardcoded_colours():
    files = [p for p in STATIC_DIR.rglob("*") if p.suffix in (".css", ".js", ".html")
             and "vendor" not in p.parts]
    assert files
    bad = []
    for p in files:
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("//", 1)[0] if p.suffix == ".js" else line
            bad += [f"{p.name}:{n}: {m.group(0)}" for m in HEX.finditer(code)]
            if FUNC.search(code):
                bad.append(f"{p.name}:{n}: colour function")
    assert not bad, bad

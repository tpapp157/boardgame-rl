"""The shared local-HTTP core (play.httpcore): security checks,
ETag / 304, Raw results, id checks and KeyedLock. bgrl-serve's own
behaviour is covered by tests/integration/test_http*.py."""

import http.client
import json
import threading
import time

import pytest

from bgrl.play import httpcore as H


class App(H.HttpApp):
    name = "bgrl-test"


def _app(tmp_path):
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("<html>hi</html>")
    (tmp_path / "web" / "app.js").write_text("// js")
    (tmp_path / "secret.txt").write_text("nope")
    r = H.Router()
    state = {"version": 1}

    @r.get("/api/v1/ping")
    def ping(ctx, body):
        return {"pong": True, "n": ctx.q_int("n", 0)}

    @r.post("/api/v1/echo")
    def echo(ctx, body):
        return {"echo": body}

    @r.get("/api/v1/runs/{rid}")
    def run(ctx, body):
        rid = H.check_id(ctx.groups["rid"], {"r1", "r2"}, "run", ctx.server.error)
        return H.Cached({"run": rid, "v": state["version"]}, H.etag_of(rid, state["version"]))

    @r.get("/api/v1/svg")
    def svg(ctx, body):
        return H.Raw(b"<svg/>", "image/svg+xml")

    @r.get("/api/v1/boom")
    def boom(ctx, body):
        raise RuntimeError("kaput")

    app = App(r, index_dir=tmp_path / "web", static=[("/web/", tmp_path / "web")])
    return app, state


@pytest.fixture
def served(tmp_path):
    app, state = _app(tmp_path)
    with app:
        yield app, state


def _req(app, method, path, *, body=None, headers=None, host=None, auth=True):
    c = http.client.HTTPConnection("127.0.0.1", app.port, timeout=10)
    h = {"Host": host or f"127.0.0.1:{app.port}"}
    if auth:
        h["X-BGRL-Secret"] = app.secret
    h.update(headers or {})
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        h.setdefault("Content-Type", "application/json")
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    raw = r.read()
    c.close()
    return r.status, dict(r.getheaders()), raw


def _json(raw):
    return json.loads(raw.decode()) if raw else None


def test_httpcore_security(served):
    app, _ = served
    st, hd, raw = _req(app, "GET", "/api/v1/ping?n=3")
    assert st == 200 and _json(raw) == {"pong": True, "n": 3}
    assert hd["Cache-Control"] == "no-store"
    # wrong Host (DNS rebinding) -> 403, also for static files
    st, _, raw = _req(app, "GET", "/api/v1/ping", host="evil.example:80")
    assert st == 403 and _json(raw)["error"]["code"] == "unauthorized"
    assert _req(app, "GET", "/web/app.js", host="evil.example")[0] == 403
    # missing secret -> 403; the cookie from /?k= works
    st, _, raw = _req(app, "GET", "/api/v1/ping", auth=False)
    assert st == 403 and "launch secret" in _json(raw)["error"]["message"]
    st, hd, _ = _req(app, "GET", f"/?k={app.secret}", auth=False)
    assert st == 303 and "HttpOnly" in hd["Set-Cookie"]
    cookie = hd["Set-Cookie"].split(";")[0]
    assert _req(app, "GET", "/api/v1/ping", auth=False, headers={"Cookie": cookie})[0] == 200
    assert _req(app, "GET", "/?k=wrong", auth=False)[0] == 403
    st, _, raw = _req(app, "GET", "/", auth=False)
    assert st == 403 and b"bgrl-test" in raw
    # JSON POST rules
    st, _, raw = _req(app, "POST", "/api/v1/echo", body={"a": 1})
    assert st == 200 and _json(raw) == {"echo": {"a": 1}}
    st, _, raw = _req(app, "POST", "/api/v1/echo", body=b"a=1",
                      headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert st == 415 and _json(raw)["error"]["code"] == "bad_request"
    st, _, _ = _req(app, "POST", "/api/v1/echo", body={"a": 1},
                    headers={"Origin": "http://evil.example"})
    assert st == 403
    big = b"[" + b"0," * (H.MAX_BODY // 2) + b"0]"
    assert _req(app, "POST", "/api/v1/echo", body=big)[0] == 413
    assert _req(app, "PUT", "/api/v1/echo", body={})[0] == 405
    st, _, raw = _req(app, "POST", "/api/v1/ping", body={})
    assert st == 400 and "not allowed" in _json(raw)["error"]["message"]
    # unknown endpoint, handler crash -> envelope, the server keeps serving
    assert _req(app, "GET", "/api/v1/nothing")[0] == 404
    st, _, raw = _req(app, "GET", "/api/v1/boom")
    assert st == 500 and "kaput" in _json(raw)["error"]["message"]
    assert _req(app, "GET", "/api/v1/ping")[0] == 200
    # static: index, files, no escape
    st, hd, raw = _req(app, "GET", "/")
    assert st == 200 and raw == b"<html>hi</html>"
    assert _req(app, "GET", "/web/app.js")[0] == 200
    assert _req(app, "GET", "/web/../secret.txt")[0] == 404
    assert _req(app, "GET", "/web/%2e%2e%2fsecret.txt")[0] == 404
    assert _req(app, "GET", "/web/.hidden")[0] == 404


def test_etag_304(served):
    app, state = served
    st, hd, raw = _req(app, "GET", "/api/v1/runs/r1")
    assert st == 200 and _json(raw) == {"run": "r1", "v": 1}
    tag = hd["ETag"]
    assert hd["Cache-Control"] == "no-cache" and tag.startswith('"')
    st, hd2, raw = _req(app, "GET", "/api/v1/runs/r1", headers={"If-None-Match": tag})
    assert st == 304 and raw == b"" and hd2["ETag"] == tag
    state["version"] = 2                                 # new data -> new tag, 200
    st, hd3, raw = _req(app, "GET", "/api/v1/runs/r1", headers={"If-None-Match": tag})
    assert st == 200 and _json(raw)["v"] == 2 and hd3["ETag"] != tag
    assert H.etag_matches(f'"x", {hd3["ETag"]}', hd3["ETag"]) and H.etag_matches("*", "y")
    # ids come from a known set
    st, _, raw = _req(app, "GET", "/api/v1/runs/r9")
    assert st == 404 and _json(raw)["error"]["details"] == {"what": "run"}
    st, hd, raw = _req(app, "GET", "/api/v1/svg")
    assert st == 200 and hd["Content-Type"] == "image/svg+xml" and raw == b"<svg/>"


def test_keyed_lock_serialises():
    locks = H.KeyedLock()
    inside = {"a": 0, "b": 0}
    peak = {"a": 0, "b": 0}
    both = threading.Event()
    guard = threading.Lock()

    def work(key):
        with locks.hold(key):
            with guard:
                inside[key] += 1
                peak[key] = max(peak[key], inside[key])
                if inside["a"] and inside["b"]:
                    both.set()
            time.sleep(0.02)
            with guard:
                inside[key] -= 1

    ts = [threading.Thread(target=work, args=(k,)) for k in "abababab"]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert peak == {"a": 1, "b": 1}                # one at a time per key
    assert both.is_set()                           # different keys in parallel
    assert len(locks) == 0                         # unused locks are dropped
    with locks.hold("a"):
        assert locks.busy("a")
        got = []
        t = threading.Thread(target=lambda: got.append(
            pytest.raises(TimeoutError, lambda: locks.hold("a", timeout=0.05).__enter__())))
        t.start()
        t.join()
    assert not locks.busy("a") and len(locks) == 0


def test_http_error_envelope():
    e = H.HttpError("not_found", "no run", {"what": "run"})
    assert e.http_status == 404
    assert e.to_json() == {"error": {"code": "not_found", "message": "no run",
                                     "details": {"what": "run"}}}
    with pytest.raises(ValueError):
        H.HttpError("teapot")

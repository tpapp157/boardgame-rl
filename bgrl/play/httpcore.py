"""Shared local-HTTP core: router, request context, the security checks,
JSON / static responses, ETags and per-key locks. bgrl-serve
(play.http.PlayServer) and bgrl-dash (bgrl.dash) are both HttpApp
subclasses. stdlib only.

TRANSPORT. ThreadingHTTPServer bound to 127.0.0.1 (port 0 = a free one)
behind a Router (method, regex) -> handler(ctx, body). start() runs
serve_forever in a daemon thread. The printed URL carries the launch
secret: http://127.0.0.1:<port>/?k=<secret>.

SECURITY (localhost is not a boundary):
  * Host must be 127.0.0.1:PORT or localhost:PORT (DNS rebinding) -> 403;
  * GET /?k=SECRET sets cookie bgrl_k (HttpOnly; SameSite=Strict) and
    303-redirects to /; every /api request needs that cookie or the header
    X-BGRL-Secret -> else 403;
  * POST: Content-Type application/json (415), body <= MAX_BODY (413),
    Origin (when present) http://127.0.0.1:PORT or http://localhost:PORT
    (403); other methods 405;
  * static files: names [A-Za-z0-9_.-]{1,80} inside the app's static dirs
    only (resolve().is_relative_to); no path is ever taken from a request.
  * the bearer token (Authorization: Bearer ...) is passed to handlers raw.
Errors use the envelope {error: {code, message, details}}. The app chooses
the error type (HttpApp.error_cls: needs .http_status and .to_json()); /api
responses carry Cache-Control: no-store unless they carry an ETag.

HELPERS (used by the dashboard):
  * Cached(obj, etag): a handler result answered 304 when If-None-Match
    matches, else 200 with ETag and Cache-Control: no-cache; etag_of(...)
  * Raw(body, ctype): a non-JSON handler result (SVG, CSS, HTML)
  * KeyedLock: serialise work per key (one refresh per run at a time)
  * check_id(value, allowed, what): an id from a known set, else not_found
  * HttpApp.generated {path: () -> (bytes, ctype)}: generated static files
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import secrets
import threading
import time
from collections.abc import Callable, Container, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

log = logging.getLogger("bgrl.play.http")

MAX_BODY = 1 << 20
LINGER_S = 1.0                # reading on after refusing an oversized body
SHUTDOWN_POLL_S = 0.05        # how long stopping a server may wait for its loop (stdlib: 0.5)
STATIC_NAME = re.compile(r"[A-Za-z0-9_.-]{1,80}")
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8",
        ".svg": "image/svg+xml", ".ttf": "font/ttf", ".png": "image/png",
        ".txt": "text/plain; charset=utf-8"}
COOKIE = "bgrl_k"
JSON_CT = "application/json; charset=utf-8"


# ----------------------------------------------------------------------------
# errors
# ----------------------------------------------------------------------------
class HttpError(Exception):
    """The default error type of an HttpApp (bgrl-serve uses PlayError)."""
    STATUS = {"bad_request": 400, "unauthorized": 403, "not_found": 404, "conflict": 409,
              "unavailable": 503, "engine_error": 500, "not_implemented": 501}

    def __init__(self, code: str, message: str = "", details: Mapping[str, Any] | None = None):
        if code not in self.STATUS:
            raise ValueError(f"unknown HttpError code {code!r}")
        super().__init__(message or code)
        self.code = code
        self.message = message or code
        self.details = dict(details or {})

    @property
    def http_status(self) -> int:
        return self.STATUS[self.code]

    def to_json(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message,
                          "details": self.details}}


class MethodNotAllowed(Exception):
    """Router.match: the path exists for another method."""


# ----------------------------------------------------------------------------
# router
# ----------------------------------------------------------------------------
@dataclass
class Ctx:
    """What a handler gets: the app, path match groups, query, the bearer
    token (raw; the app resolves principals)."""
    server: Any
    groups: dict[str, str]
    query: dict[str, str]
    token: str | None
    headers: Mapping[str, str] = field(default_factory=dict)

    def q(self, name: str, default: Any = None) -> Any:
        return self.query.get(name, default)

    def q_int(self, name: str, default: int | None = None) -> int | None:
        v = self.query.get(name)
        if v is None or v == "":
            return default
        try:
            return int(v)
        except ValueError:
            raise self.server.error("bad_request", f"query {name}={v!r} is not an int",
                                    {"field": name}) from None


Handler = Callable[[Ctx, Any], Any]


class Router:
    def __init__(self) -> None:
        self.routes: list[tuple[str, re.Pattern, Handler]] = []

    def add(self, method: str, pattern: str, fn: Handler) -> None:
        rx = "^" + re.sub(r"\{(\w+)\}", r"(?P<\1>[A-Za-z0-9_-]{1,64})", pattern) + "$"
        self.routes.append((method, re.compile(rx), fn))

    def get(self, pattern: str) -> Callable[[Handler], Handler]:
        def deco(fn: Handler) -> Handler:
            self.add("GET", pattern, fn)
            return fn
        return deco

    def post(self, pattern: str) -> Callable[[Handler], Handler]:
        def deco(fn: Handler) -> Handler:
            self.add("POST", pattern, fn)
            return fn
        return deco

    def match(self, method: str, path: str) -> tuple[Handler, dict[str, str]] | None:
        """(handler, groups); None when no route; MethodNotAllowed when the
        path exists for another method."""
        allowed = False
        for m, rx, fn in self.routes:
            g = rx.match(path)
            if g:
                if m == method:
                    return fn, g.groupdict()
                allowed = True
        if allowed:
            raise MethodNotAllowed(method)
        return None


# ----------------------------------------------------------------------------
# handler results and helpers
# ----------------------------------------------------------------------------
@dataclass
class Cached:
    """A JSON result with an ETag: 304 when the client already has it.
    body: the JSON already encoded (a memoised answer; obj may then be
    None). A handler that knows the client holds `etag` may return
    Cached(None, etag) without building anything: that is always a 304."""
    obj: Any
    etag: str
    body: bytes | None = None


@dataclass
class Raw:
    """A non-JSON result (SVG, HTML, CSS, text)."""
    body: bytes
    ctype: str
    headers: Mapping[str, str] = field(default_factory=dict)
    status: int = 200


def etag_of(*parts: Any) -> str:
    """A strong ETag ('"<hex>"') over the parts' text."""
    h = hashlib.blake2b(digest_size=12)
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x00")
    return f'"{h.hexdigest()}"'


def etag_matches(header: str | None, etag: str) -> bool:
    """If-None-Match (a list or '*') against one strong ETag."""
    if not header:
        return False
    tags = [t.strip() for t in header.split(",")]
    return "*" in tags or etag in tags or f"W/{etag}" in tags


def check_id(value: str, allowed: Container[str], what: str,
             error: Callable[..., Exception] = HttpError) -> str:
    """value when it is one of `allowed`, else a not_found error: request
    ids are looked up, never used as paths."""
    if value not in allowed:
        raise error("not_found", f"no {what} {value!r}", {"what": what})
    return value


class KeyedLock:
    """One lock per key, created on demand and dropped when unused:
    `with locks.hold(run_id): refresh(run_id)` serialises work per key while
    different keys proceed in parallel."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[Any, list] = {}           # key -> [Lock, users]

    @contextmanager
    def hold(self, key: Any, timeout: float | None = None) -> Iterator[None]:
        with self._guard:
            ent = self._locks.setdefault(key, [threading.Lock(), 0])
            ent[1] += 1
        try:
            ok = ent[0].acquire(timeout=-1 if timeout is None else max(0.0, timeout))
            if not ok:
                raise TimeoutError(f"lock {key!r} busy")
            try:
                yield
            finally:
                ent[0].release()
        finally:
            with self._guard:
                ent[1] -= 1
                if ent[1] == 0 and self._locks.get(key) is ent:
                    del self._locks[key]

    def busy(self, key: Any) -> bool:
        with self._guard:
            ent = self._locks.get(key)
            return bool(ent and ent[0].locked())

    def __len__(self) -> int:
        with self._guard:
            return len(self._locks)


# ----------------------------------------------------------------------------
# the app
# ----------------------------------------------------------------------------
class HttpApp:
    """A local HTTP app: 127.0.0.1 only, launch-secret cookie, a Router for
    /api, static files from fixed dirs. Subclasses set name / error_cls,
    may override map_exception and on_shutdown."""
    name = "bgrl"
    error_cls: Callable[..., Exception] = HttpError
    max_body = MAX_BODY

    def __init__(self, router: Router, *, port: int = 0, secret: str | None = None,
                 index_dir: Path | None = None,
                 static: Sequence[tuple[str, Path]] = ()) -> None:
        self.secret = secret or secrets.token_urlsafe(24)
        self.router = router
        self.index_dir = None if index_dir is None else Path(index_dir)
        self.static = [(p, Path(b)) for p, b in static]
        # exact path -> () -> (bytes, content type): generated files such as
        # bgrl-dash's /theme.css (served like static files, no secret)
        self.generated: dict[str, Callable[[], tuple[bytes, str]]] = {}
        self.httpd = ThreadingHTTPServer(("127.0.0.1", int(port)), make_handler(self))
        self.httpd.daemon_threads = True
        self.port = int(self.httpd.server_address[1])
        self._thread: threading.Thread | None = None

    # ---- addressing -------------------------------------------------------------
    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def url(self) -> str:
        return f"{self.base_url}/?k={self.secret}"

    def allowed_hosts(self) -> set[str]:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    def allowed_origins(self) -> set[str]:
        return {f"http://{h}" for h in self.allowed_hosts()}

    # ---- errors -------------------------------------------------------------------
    def error(self, code: str, message: str = "", details: Mapping[str, Any] | None = None
              ) -> Exception:
        return self.error_cls(code, message, dict(details or {}))

    def map_exception(self, e: Exception) -> Exception | None:
        """An app-specific translation of a handler exception (None: the
        generic 'engine_error' with a logged traceback)."""
        return None

    # ---- lifecycle ----------------------------------------------------------------
    def start(self) -> "HttpApp":
        self._thread = threading.Thread(target=self.httpd.serve_forever, args=(SHUTDOWN_POLL_S,),
                                        name=f"{self.name}-http", daemon=True)
        self._thread.start()
        return self

    def on_shutdown(self) -> None:
        pass

    def shutdown(self) -> None:
        try:
            self.httpd.shutdown()
        finally:
            self.httpd.server_close()
            self.on_shutdown()

    def __enter__(self) -> "HttpApp":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.shutdown()


def _is_http_error(e: BaseException) -> bool:
    return hasattr(e, "http_status") and callable(getattr(e, "to_json", None))


def make_handler(server: HttpApp) -> type[BaseHTTPRequestHandler]:
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "bgrl"
        sys_version = ""

        def log_message(self, fmt: str, *args: Any) -> None:     # quiet; logging at DEBUG
            log.debug("http %s - " + fmt, self.address_string(), *args)

        # ---- responses ------------------------------------------------------
        def _send(self, status: int, body: bytes, ctype: str, extra: Mapping[str, str] = {},
                  api: bool = True) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if api:
                self.send_header("Cache-Control", "no-store")
            for k, v in extra.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, obj: Any, extra: Mapping[str, str] = {},
                  api: bool = True) -> None:
            self._send(status, json.dumps(obj, separators=(",", ":"), default=str).encode("utf-8"),
                       JSON_CT, extra, api)

        def _err(self, e: Any, status: int | None = None) -> None:
            self._json(status or e.http_status, e.to_json())

        def _result(self, out: Any) -> None:
            if out is None:
                return self._send(204, b"", JSON_CT)
            if isinstance(out, Cached):
                hdr = {"ETag": out.etag, "Cache-Control": "no-cache"}
                if etag_matches(self.headers.get("If-None-Match"), out.etag):
                    return self._send(304, b"", JSON_CT, hdr, api=False)
                if out.body is not None:
                    return self._send(200, out.body, JSON_CT, hdr, api=False)
                return self._json(200, out.obj, hdr, api=False)
            if isinstance(out, Raw):
                return self._send(out.status, out.body, out.ctype, out.headers)
            return self._json(200, out)

        # ---- checks ---------------------------------------------------------
        def _host_ok(self) -> bool:
            return (self.headers.get("Host") or "") in server.allowed_hosts()

        def _secret_ok(self) -> bool:
            h = self.headers.get("X-BGRL-Secret")
            if h and secrets.compare_digest(h, server.secret):
                return True
            c = SimpleCookie()
            try:
                c.load(self.headers.get("Cookie") or "")
            except Exception:   # noqa: BLE001 - a malformed cookie is no cookie
                return False
            v = c.get(COOKIE)
            return bool(v and secrets.compare_digest(v.value, server.secret))

        def _token(self) -> str | None:
            a = self.headers.get("Authorization") or ""
            return a[7:].strip() or None if a.startswith("Bearer ") else None

        # ---- dispatch -------------------------------------------------------
        def do_GET(self) -> None:          # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:         # noqa: N802
            self._dispatch("POST")

        def do_PUT(self) -> None:          # noqa: N802
            self._dispatch("PUT")

        do_DELETE = do_PATCH = do_PUT     # noqa: N815

        def _dispatch(self, method: str) -> None:
            E = server.error
            try:
                if not self._host_ok():
                    self._drain()
                    return self._err(E("unauthorized", "bad Host header", {}))
                url = urlsplit(self.path)
                path = url.path
                query = {k: v[-1] for k, v in parse_qs(url.query).items()}
                if not path.startswith("/api/"):
                    return self._static(method, path, query)
                if not self._secret_ok():
                    self._drain()
                    return self._err(E("unauthorized", "missing or wrong launch secret "
                                       "(open the printed URL)", {}))
                body: Any = None
                if method == "POST":
                    origin = self.headers.get("Origin")
                    if origin is not None and origin not in server.allowed_origins():
                        self._drain()
                        return self._err(E("unauthorized", "cross-origin request", {}))
                    ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip()
                    if ctype != "application/json":
                        self._drain()
                        return self._err(E("bad_request", "Content-Type must be "
                                           "application/json", {"field": "body"}), 415)
                    n = self._length()
                    if n > server.max_body:
                        self.close_connection = True
                        self._err(E("bad_request", f"body exceeds {server.max_body} "
                                    "bytes", {"field": "body"}), 413)
                        return self._linger(n)
                    raw = self.rfile.read(n) if n else b""
                    try:
                        body = json.loads(raw.decode("utf-8")) if raw else {}
                    except (UnicodeDecodeError, json.JSONDecodeError) as e:
                        return self._err(E("bad_request", f"body is not JSON: {e}",
                                           {"field": "body"}))
                elif method != "GET":
                    self._drain()
                    return self._err(E("bad_request", f"method {method} not allowed",
                                       {"field": "method"}), 405)
                try:
                    hit = server.router.match(method, path)
                except MethodNotAllowed:
                    return self._err(E("bad_request", f"{method} not allowed on {path}",
                                       {"field": "method"}))
                if hit is None:
                    return self._err(E("not_found", f"no endpoint {path}",
                                       {"what": "endpoint"}))
                fn, groups = hit
                out = fn(Ctx(server, groups, query, self._token(), self.headers), body)
                return self._result(out)
            except ConnectionError:            # client went away (incl. WinError 10053)
                return None
            except Exception as e:  # noqa: BLE001 - the server never dies on a request
                if _is_http_error(e):
                    return self._err(e)
                mapped = server.map_exception(e)
                if mapped is None:
                    log.exception("http %s %s failed", method, self.path)
                    mapped = E("engine_error", f"{type(e).__name__}: {e}", {})
                return self._err(mapped)

        def _length(self) -> int:
            try:
                return max(0, int(self.headers.get("Content-Length") or 0))
            except ValueError:
                return 0

        def _drain(self) -> None:
            n = self._length()
            if 0 < n <= server.max_body:
                self.rfile.read(n)
            elif n > server.max_body:
                self.close_connection = True

        def _linger(self, n: int) -> None:
            """After an early refusal: drop what the client is still sending, for
            at most LINGER_S and 8 x max_body. Closing with unread data resets
            the connection (WinError 10053) and the client loses the answer."""
            end = time.monotonic() + LINGER_S
            n = min(n, 8 * server.max_body)
            try:
                while n > 0 and (left := end - time.monotonic()) > 0:
                    self.connection.settimeout(left)
                    chunk = self.rfile.read1(min(n, 1 << 16))
                    if not chunk:
                        return
                    n -= len(chunk)
            except OSError:                    # timed out, or the client went away
                return

        # ---- static ---------------------------------------------------------
        def _static(self, method: str, path: str, query: Mapping[str, str]) -> None:
            E = server.error
            if method != "GET":
                self._drain()
                return self._err(E("bad_request", "static files are GET only",
                                   {"field": "method"}), 405)
            if path == "/":
                k = query.get("k")
                if k is not None:
                    if not secrets.compare_digest(k, server.secret):
                        return self._err(E("unauthorized", "wrong launch secret", {}))
                    return self._send(303, b"", "text/plain; charset=utf-8", {
                        "Location": "/",
                        "Set-Cookie": f"{COOKIE}={server.secret}; HttpOnly; SameSite=Strict; "
                                      f"Path=/"}, api=False)
                if not self._secret_ok():
                    return self._send(403, f"open the URL printed by {server.name} (it "
                                      f"carries the launch secret)\n".encode("utf-8"),
                                      "text/plain; charset=utf-8", api=False)
                if server.index_dir is None:
                    return self._err(E("not_found", "no index page", {"what": "file"}))
                return self._file(server.index_dir, "index.html")
            gen = server.generated.get(path)
            if gen is not None:
                body, ctype = gen()
                return self._send(200, body, ctype, {"Cache-Control": "no-cache"}, api=False)
            for prefix, base in server.static:
                if path.startswith(prefix):
                    return self._file(base, path[len(prefix):])
            if path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon", api=False)
            return self._err(E("not_found", f"no file {path}", {"what": "file"}))

        def _file(self, base: Path, name: str) -> None:
            E = server.error
            if not STATIC_NAME.fullmatch(name) or name.startswith("."):
                return self._err(E("not_found", f"no file {name!r}", {"what": "file"}))
            root = base.resolve()
            p = (root / name).resolve()
            if not p.is_relative_to(root) or not p.is_file():
                return self._err(E("not_found", f"no file {name!r}", {"what": "file"}))
            ctype = MIME.get(p.suffix.lower(), "application/octet-stream")
            self._send(200, p.read_bytes(), ctype, {"Cache-Control": "no-cache"}, api=False)

    return H


__all__ = ["HttpApp", "HttpError", "Router", "Ctx", "Handler", "Cached", "Raw", "KeyedLock",
           "MethodNotAllowed", "etag_of", "etag_matches", "check_id", "make_handler",
           "MAX_BODY", "MIME", "COOKIE", "STATIC_NAME"]

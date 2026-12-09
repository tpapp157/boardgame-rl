"""HTTP server for interactive play: router, local security, endpoints,
static web client.

    bgrl-serve --game mod:GAME [--port 0] [--device cpu|cuda]
               [--runs-root PATH] [--py-controllers mod:DICT] [--programs FILE]

TRANSPORT. stdlib ThreadingHTTPServer bound to 127.0.0.1 behind a small
Router (method, regex) -> handler(ctx, body). serve_forever runs in a daemon
thread; the main thread waits on an Event, so Ctrl+C / CTRL_BREAK stop the
server on Windows. The printed URL uses 127.0.0.1 and carries the launch
secret: http://127.0.0.1:<port>/?k=<secret>.

SECURITY (localhost is not a boundary):
  * Host must be 127.0.0.1:PORT or localhost:PORT (DNS rebinding) -> 403;
  * GET /?k=SECRET sets cookie bgrl_k (HttpOnly; SameSite=Strict) and
    303-redirects to /; every /api request needs that cookie or header
    X-BGRL-Secret -> else 403;
  * the principal is Authorization: Bearer <token> (host / slot tokens from
    session creation); no token -> spectator (when allowed);
  * POST: Content-Type application/json (415), body <= 1 MB (413), Origin
    (when present) http://127.0.0.1:PORT or http://localhost:PORT (403);
  * no command line, module or filesystem path is accepted: controllers are
    ids from GET /api/v1/meta; saves are names [A-Za-z0-9_.-]{1,64} under
    runs_root/saves (resolve().is_relative_to); session settings <= 64 KB.
Errors use the envelope {error: {code, message, details}} with the status
of the one error table (types.CODES); transport refusals 413 / 415 carry
code bad_request. /api responses: Cache-Control: no-store.

The transport, the Host / secret / Origin / Content-Type checks and static
file serving live in play.httpcore (shared with bgrl-dash); this module is
the play app on top: its routes, sessions and the bgrl-serve command.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import bgrl
from bgrl.core.errors import BgrlError, ConfigError
from bgrl.core.io import atomic_write_json, ensure_dir, read_json
from bgrl.core.records import move_from_json
from bgrl.play.httpcore import (COOKIE, MAX_BODY, MIME, STATIC_NAME, Ctx, HttpApp,  # noqa: F401
                                Router)
from bgrl.play.inference import PER_RUN, AgentBackend
from bgrl.play.manager import SessionManager
from bgrl.play.types import Observation, PlayError, SessionSettings, Snapshot
from bgrl.render.svg import FONT_DIR
from bgrl.render.theme import HEAT_STYLES, set_heat_style

log = logging.getLogger(__name__)

PROTOCOL = 1
MAX_SETTINGS = 64 << 10
LONG_POLL_S = 25.0
SAVE_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
WEB_DIR = Path(__file__).resolve().parent / "web"


Handler = Callable[[Ctx, Any], Any]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _version(body: Mapping[str, Any]) -> int:
    v = body.get("version")
    if isinstance(v, bool) or not isinstance(v, int):
        raise PlayError("bad_request", "body.version (int) is required", {"field": "version"})
    return v


def _obj(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise PlayError("bad_request", "the body must be a JSON object", {"field": "body"})
    return body


def _snap(s: Snapshot) -> dict[str, Any]:
    return {"snapshot": s.to_json()}


def _save_path(root: Path, name: Any) -> Path:
    if not isinstance(name, str) or not SAVE_NAME.fullmatch(name):
        raise PlayError("bad_request", f"save name {name!r}: use [A-Za-z0-9_.-], at most 64 "
                        f"characters", {"field": "name"})
    base = (root / "saves").resolve()
    p = (base / f"{name}.json").resolve()
    if not p.is_relative_to(base):
        raise PlayError("bad_request", f"save name {name!r} escapes the saves dir",
                        {"field": "name"})
    return p


def build_router() -> Router:
    r = Router()

    # ---- meta and sessions --------------------------------------------------
    @r.get("/api/v1/meta")
    def meta(ctx: Ctx, _b: Any) -> Any:
        return ctx.server.meta()

    @r.post("/api/v1/sessions")
    def create(ctx: Ctx, body: Any) -> Any:
        body = _obj(body)
        if len(json.dumps(body)) > MAX_SETTINGS:
            raise PlayError("bad_request", "session settings exceed 64 KB", {"field": "body"})
        try:
            settings = SessionSettings.from_json(body)
        except (PlayError, BgrlError, TypeError, ValueError, KeyError) as e:
            raise PlayError("bad_request", f"bad SessionSettings: {e}", {"field": "body"}) from None
        ctx.server.check_controllers(settings)
        c = ctx.server.manager.create(settings)
        return {"sid": c.sid, "tokens": c.tokens,
                "snapshot": c.session.observe(c.session.host).snapshot.to_json()}

    @r.get("/api/v1/sessions")
    def sessions(ctx: Ctx, _b: Any) -> Any:
        return ctx.server.manager.list()

    def sess(ctx: Ctx) -> Any:
        m = ctx.server.manager
        s = m.get(ctx.groups["sid"])
        return s, m.principal_for(ctx.groups["sid"], ctx.token)

    # ---- reads ---------------------------------------------------------------
    @r.get("/api/v1/sessions/{sid}/state")
    def state(ctx: Ctx, _b: Any) -> Any:
        s, p = sess(ctx)
        forms = tuple(f for f in (ctx.q("forms") or "json").split(",") if f)
        obs = s.observe(p, forms=forms, at_ply=ctx.q_int("at_ply"),
                        since_version=ctx.q_int("since_version"),
                        timeout_s=ctx.server.long_poll_s)
        return None if obs is None else obs.to_json()

    @r.get("/api/v1/sessions/{sid}/log")
    def log_(ctx: Ctx, _b: Any) -> Any:
        s, p = sess(ctx)
        d = s.log(p, after_seq=ctx.q_int("after_seq"))
        return {"history_epoch": d["history_epoch"], "events": [e.to_json() for e in d["events"]]}

    @r.get("/api/v1/sessions/{sid}/history")
    def history(ctx: Ctx, _b: Any) -> Any:
        s, p = sess(ctx)
        return s.history_view(p)

    @r.get("/api/v1/sessions/{sid}/render")
    def render(ctx: Ctx, _b: Any) -> Any:
        """?layer=&at_ply=&overlays=a,b&seat=S&orientation=&chrome=&box=WxH&
        format=&scale= -> RenderOutput. seat: whose analysis the mass /
        saliency heat shows, under the rules of /diagnostics."""
        s, p = sess(ctx)
        view: dict[str, Any] = {}
        if ctx.q("orientation"):
            view["orientation"] = ctx.q("orientation")
        if ctx.q("chrome"):
            view["chrome"] = ctx.q("chrome")
        box = ctx.q("box")
        if box:
            m = re.fullmatch(r"(\d{1,5})x(\d{1,5})", box)
            if not m:
                raise PlayError("bad_request", "box must be WxH", {"field": "box"})
            view["box"] = [int(m.group(1)), int(m.group(2))]
        ov = ctx.q("overlays")
        overlays = tuple(o for o in ov.split(",") if o) if ov is not None else ("last_move",)
        try:
            scale = float(ctx.q("scale", "1"))
        except ValueError:
            raise PlayError("bad_request", "scale must be a number", {"field": "scale"}) from None
        out = s.render(p, view, layer=ctx.q("layer", "full"), at_ply=ctx.q_int("at_ply"),
                       overlays=overlays, format=ctx.q("format", "svg"), scale=scale,
                       seat=ctx.q_int("seat"))
        return out.to_json()

    @r.get("/api/v1/sessions/{sid}/describe_anchor")
    def describe_anchor(ctx: Ctx, _b: Any) -> Any:
        s, p = sess(ctx)
        return {"text": s.describe_anchor(p, ctx.q("anchor", ""), at_ply=ctx.q_int("at_ply"))}

    @r.get("/api/v1/sessions/{sid}/macros")
    def macros(ctx: Ctx, _b: Any) -> Any:
        s, p = sess(ctx)
        return {"macros": s.macros(p, ctx.q("anchor", ""))}

    @r.get("/api/v1/sessions/{sid}/diagnostics")
    def diagnostics(ctx: Ctx, _b: Any) -> Any:
        """?seat=S&models=a,b&at_ply=K[&saliency=1] -> Analysis. Models are
        ids from GET /meta's agent listing (resolved server-side, never
        paths)."""
        s, p = sess(ctx)
        ms = ctx.q("models")
        models = [m for m in ms.split(",") if m] if ms else None
        if models:
            listed = ctx.server.agent_ids() | {sl.label for sl in s._slots if sl.kind == "agent"}
            bad = [m for m in models if m not in listed and f"agent:{m}" not in listed]
            if bad:
                raise PlayError("bad_request", f"unknown models {bad} (pick from /meta agents)",
                                {"field": "models"})
        sal = ctx.q("saliency", "0")
        if sal not in ("0", "1"):
            raise PlayError("bad_request", "saliency must be 0 or 1", {"field": "saliency"})
        return s.diagnostics(p, seat=ctx.q_int("seat"), models=models,
                             at_ply=ctx.q_int("at_ply"), saliency=sal == "1")

    @r.get("/api/v1/sessions/{sid}/query")
    def query(ctx: Ctx, _b: Any) -> Any:
        """?name=&anchor=&ctx=<JSON object>&at_ply= -> QueryResult {name,
        anchor, ply, text, overlay}."""
        s, p = sess(ctx)
        return s.query(p, ctx.q("name", ""), ctx.q("anchor", ""), ctx=ctx.q("ctx"),
                       at_ply=ctx.q_int("at_ply"))

    @r.get("/api/v1/sessions/{sid}/save")
    def get_save(ctx: Ctx, _b: Any) -> Any:
        s, p = sess(ctx)
        g = s.save(p)
        return g.to_json() if hasattr(g, "to_json") else g

    @r.get("/api/v1/saves")
    def saves(ctx: Ctx, _b: Any) -> Any:
        d = ctx.server.manager.runs_root / "saves"
        out = []
        for f in sorted(d.glob("*.json")) if d.is_dir() else ():
            try:
                g = read_json(f)
            except (OSError, ValueError):
                continue
            out.append({"name": f.stem, "created": g.get("created"), "game": g.get("game"),
                        "plies": len(g.get("plies") or ())})
        return out

    # ---- mutators ------------------------------------------------------------
    @r.post("/api/v1/sessions/{sid}/move")
    def move(ctx: Ctx, body: Any) -> Any:
        s, p = sess(ctx)
        body = _obj(body)
        if "move_ref" not in body:
            raise PlayError("bad_request", "body.move_ref is required", {"field": "move_ref"})
        return _snap(s.submit(p, body["move_ref"], _version(body)))

    @r.post("/api/v1/sessions/{sid}/withdraw")
    def withdraw(ctx: Ctx, body: Any) -> Any:
        """{version, seat?}: take back a buffered simultaneous submission."""
        s, p = sess(ctx)
        body = _obj(body)
        seat = body.get("seat")
        if seat is not None and (isinstance(seat, bool) or not isinstance(seat, int)):
            raise PlayError("bad_request", "body.seat must be an int", {"field": "seat"})
        return _snap(s.withdraw(p, _version(body), seat=seat))

    @r.post("/api/v1/sessions/{sid}/select")
    def select(ctx: Ctx, body: Any) -> Any:
        s, p = sess(ctx)
        body = _obj(body)
        return _snap(s.submit_selection(p, body.get("group"), body.get("members"),
                                        _version(body)))

    @r.post("/api/v1/sessions/{sid}/macro")
    def macro(ctx: Ctx, body: Any) -> Any:
        s, p = sess(ctx)
        body = _obj(body)
        res = s.submit_macro(p, str(body.get("macro_id", "")), _version(body))
        return {**res, "snapshot": res["snapshot"].to_json()}

    @r.post("/api/v1/sessions/{sid}/step")
    def step(ctx: Ctx, body: Any) -> Any:
        s, p = sess(ctx)
        body = _obj(body)
        n = body.get("n", 1)
        until = body.get("until")
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 100_000:
            raise PlayError("bad_request", "n must be an int in [1, 100000]", {"field": "n"})
        return s.step_agent(p, _version(body), n=n, until=until).to_json()

    @r.post("/api/v1/sessions/{sid}/undo")
    def undo(ctx: Ctx, body: Any) -> Any:
        s, p = sess(ctx)
        return _snap(s.undo(p, _version(_obj(body))))

    @r.post("/api/v1/sessions/{sid}/branch")
    def branch(ctx: Ctx, body: Any) -> Any:
        s, p = sess(ctx)
        body = _obj(body)
        ply = body.get("ply")
        if isinstance(ply, bool) or not isinstance(ply, int):
            raise PlayError("bad_request", "body.ply (int) is required", {"field": "ply"})
        return _snap(s.branch(p, ply, _version(body)))

    @r.post("/api/v1/sessions/{sid}/variation")
    def variation(ctx: Ctx, body: Any) -> Any:
        s, p = sess(ctx)
        body = _obj(body)
        path = body.get("path")
        if not isinstance(path, list) or not path or not all(
                isinstance(x, list) and len(x) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in x)
                for x in path):
            raise PlayError("bad_request", "body.path ([[at_ply, index], ...]) is required",
                            {"field": "path"})
        return _snap(s.switch_variation(p, path, _version(body)))

    @r.post("/api/v1/sessions/{sid}/resign")
    def resign(ctx: Ctx, body: Any) -> Any:
        s, p = sess(ctx)
        return _snap(s.resign(p, _version(_obj(body))))

    @r.post("/api/v1/sessions/{sid}/restart")
    def restart(ctx: Ctx, body: Any) -> Any:
        s, p = sess(ctx)
        body = _obj(body)
        return _snap(s.restart(p, bool(body.get("same_seed", False)), _version(body)))

    @r.post("/api/v1/sessions/{sid}/settings")
    def settings(ctx: Ctx, body: Any) -> Any:
        s, p = sess(ctx)
        body = _obj(body)
        kw = {k: body[k] for k in ("playback", "play_mode", "reveal", "curtain_confirm")
              if k in body}
        unknown = sorted(set(body) - set(kw) - {"version"})
        if unknown:
            raise PlayError("bad_request", f"unknown settings {unknown}", {"field": unknown[0]})
        return _snap(s.set(p, _version(body), **kw))

    @r.post("/api/v1/sessions/{sid}/save")
    def save(ctx: Ctx, body: Any) -> Any:
        s, p = sess(ctx)
        body = _obj(body)
        path = _save_path(ctx.server.manager.runs_root, body.get("name"))
        g = s.save(p)
        ensure_dir(path.parent)
        atomic_write_json(path, g.to_json() if hasattr(g, "to_json") else g)
        return {"name": body["name"]}

    @r.post("/api/v1/sessions/{sid}/load")
    def load(ctx: Ctx, body: Any) -> Any:
        s, p = sess(ctx)
        body = _obj(body)
        if ("name" in body) == ("gamelog" in body):
            raise PlayError("bad_request", "give exactly one of name / gamelog",
                            {"field": "name"})
        if "name" in body:
            path = _save_path(ctx.server.manager.runs_root, body["name"])
            if not path.exists():
                raise PlayError("not_found", f"no save named {body['name']!r}", {"what": "save"})
            data = read_json(path)
        else:
            data = body["gamelog"]
        res = s.load(p, data, ply=body.get("ply"), expect_error=bool(body.get("expect_error")),
                     version=_version(body))
        if isinstance(res, Snapshot):
            return _snap(res)
        return {"report": res.to_json() if hasattr(res, "to_json") else res,
                "snapshot": s.observe(p).snapshot.to_json()}

    @r.post("/api/v1/sessions/{sid}/close")
    def close(ctx: Ctx, body: Any) -> Any:
        s, p = sess(ctx)
        if p.kind != "host":
            raise PlayError("unauthorized", "only the host may close a session", {})
        ctx.server.manager.close(ctx.groups["sid"])
        return {"closed": ctx.groups["sid"]}

    return r


# ----------------------------------------------------------------------------
# server
# ----------------------------------------------------------------------------
class PlayServer(HttpApp):
    """One game's sessions over HTTP on 127.0.0.1 (port 0 = a free port)."""
    name = "bgrl-serve"
    error_cls = PlayError

    def __init__(self, manager: SessionManager, *, port: int = 0, secret: str | None = None,
                 long_poll_s: float = LONG_POLL_S,
                 agents: list[dict[str, str]] | Callable[[], list] | None = None,
                 programs: list[str] | None = None, web_dir: Path = WEB_DIR):
        self.manager = manager
        self.long_poll_s = float(long_poll_s)
        self.agents = agents if callable(agents) else list(agents or [])
        self.programs = list(programs or [])
        self.web_dir = Path(web_dir)
        super().__init__(build_router(), port=port, secret=secret, index_dir=self.web_dir,
                         static=[("/web/", self.web_dir), ("/fonts/", Path(FONT_DIR))])

    def map_exception(self, e: Exception) -> Exception | None:
        """A framework error from a handler is the caller's bad request."""
        if isinstance(e, BgrlError):
            return PlayError("bad_request", f"{type(e).__name__}: {e}", {})
        return None

    # ---- meta -----------------------------------------------------------------
    def meta(self) -> dict[str, Any]:
        gm = self.manager.gm
        hooks = self.manager.hooks
        opts = hooks.spec_options()
        bots = sorted({"random", "greedy1", *(getattr(gm, "bots", None) or {})})
        py = sorted(self.manager._session_kw.get("py_controllers") or {})
        return {"framework_version": bgrl.__version__, "protocol": PROTOCOL,
                "game": gm.name, "game_path": self.manager.game,
                "max_seats": gm.max_seats, "spec_options": opts,
                "presets": sorted((opts.get("presets") or {})),
                "render": hooks.has_render,
                "queries": [q.to_json() for _, q in sorted(hooks.query_registry.items())],
                "orientations": [str(o) for o in hooks.orientations],
                "controllers": {"bots": [f"bot:{b}" for b in bots],
                                "agents": list(self.agents() if callable(self.agents)
                                               else self.agents),
                                "programs": list(self.programs),
                                "py": [f"py:{n}" for n in py],
                                "external": ["external:human"]},
                "defaults": SessionSettings().to_json()}

    def agent_ids(self) -> set[str]:
        """'agent:<id>' for every listed checkpoint (refreshed per call)."""
        lst = self.agents() if callable(self.agents) else self.agents
        return {a["id"] if a["id"].startswith("agent:") else f"agent:{a['id']}" for a in lst}

    def check_controllers(self, settings: SessionSettings) -> None:
        """Only ids the server lists (no paths / module names over HTTP)."""
        from bgrl.play.controllers import parse_controller
        m = self.meta()["controllers"]
        known = set(m["bots"]) | set(m["py"]) | \
            {a["id"] if a["id"].startswith("agent:") else f"agent:{a['id']}" for a in m["agents"]}
        for slot in settings.slots or ():
            c = parse_controller(str(slot))
            if c.kind == "external":
                # humans / scripts by any short name; programs only by registry name
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", c.name):
                    raise PlayError("bad_request", f"bad external name {c.name!r}",
                                    {"field": "slots"})
                continue
            if c.text not in known:
                raise PlayError("bad_request", f"unknown controller {c.text!r}; choose from GET "
                                f"/api/v1/meta", {"field": "slots"})

    # ---- lifecycle ------------------------------------------------------------
    def on_shutdown(self) -> None:
        self.manager.shutdown()


# ----------------------------------------------------------------------------
# bgrl-serve
# ----------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    from bgrl.play.cli import _Parser
    ap = _Parser(prog="bgrl-serve", description="serve one game for browser / HTTP play")
    ap.add_argument("--game", required=True, help="'module:attr' of the GameModule")
    ap.add_argument("--port", type=int, default=0, help="0 = a free port")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                    help="LocalInference device for agent: seats (cpu default)")
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--per-run", type=int, default=PER_RUN, metavar="N",
                    help="checkpoints listed per run, newest first (default %(default)s)")
    ap.add_argument("--agents", default="", metavar="RUN/STEP,...",
                    help="checkpoints pinned at the top of the list, whatever their age")
    ap.add_argument("--heat-style", choices=HEAT_STYLES, default=HEAT_STYLES[0],
                    help="board heat: 'fade' = opacity follows the mass, 'flat' = "
                         "constant opacity")
    ap.add_argument("--py-controllers", default=None,
                    help="'module:attr' of a dict {name: agent factory} (server side only)")
    ap.add_argument("--programs", default=None, help="program registry JSON")
    ap.add_argument("--no-spectators", action="store_true")
    ap.add_argument("--long-poll-s", type=float, default=LONG_POLL_S)
    return ap


def make_server(a: argparse.Namespace) -> PlayServer:
    import importlib

    from bgrl.core.game import load_game
    gm = load_game(a.game)
    py = None
    if a.py_controllers:                       # trusted: the server's own command line
        mod, _, attr = a.py_controllers.partition(":")
        py = getattr(importlib.import_module(mod), attr)
    backend = AgentBackend(gm, a.runs_root, device=a.device, per_run=a.per_run,
                           pinned=[x.strip() for x in a.agents.split(",") if x.strip()])
    # program registry: --programs FILE, else runs_root/agents.json (server side only)
    from bgrl.play.external import ExternalDispatcher, load_registry
    registry = load_registry(a.programs, a.runs_root)
    programs: list[str] = sorted(registry)
    dispatcher = ExternalDispatcher(gm, registry, game=a.game, runs_root=a.runs_root) \
        if registry else None
    mgr = SessionManager(gm, game=a.game, runs_root=a.runs_root, device=a.device,
                         py_controllers=py, allow_spectators=not a.no_spectators,
                         agent_factory=backend, forward=backend.forward, programs=dispatcher)
    return PlayServer(mgr, port=a.port, long_poll_s=a.long_poll_s, agents=backend.listing,
                      programs=programs)


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [serve] %(message)s")
    try:
        srv = make_server(a)
    except ConfigError as e:                   # e.g. an unknown --agents id
        ap.error(str(e))
    set_heat_style(a.heat_style)
    srv.start()
    stop = threading.Event()

    def _stop(*_: Any) -> None:
        stop.set()

    signal.signal(signal.SIGINT, _stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _stop)            # CTRL_BREAK_EVENT on Windows
    print(f"bgrl-serve {srv.manager.game}: {srv.url}", flush=True)
    try:
        while not stop.wait(0.25):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        print("bgrl-serve: stopped", flush=True)
    return 0


__all__ = ["PlayServer", "Router", "Ctx", "build_router", "main", "make_server", "PROTOCOL",
           "MAX_BODY"]


if __name__ == "__main__":
    sys.exit(main())

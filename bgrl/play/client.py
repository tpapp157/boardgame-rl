"""The client abstraction the CLI drives.

SessionClient is the command surface of `bgrl-play`: one method per CLI
command, each returning plain JSON-ready data or a Snapshot. It tracks the
last snapshot version, so a caller never passes one; `version=` pins it
explicitly (a script's `@<n>` suffix), which is how stale_version shows up.
LocalClient wraps an in-process Session (a SessionManager's, so autosave
works); HttpClient drives the same commands over bgrl-serve.

Saves are named files under <session dir>/saves/<name>.json, names
[A-Za-z0-9_.-] only.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from bgrl.core.io import atomic_write_json, ensure_dir, read_json
from bgrl.play.session import Session, StepResult
from bgrl.play.types import Observation, Playback, PlayError, Principal, Snapshot

SAVE_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
SAVES_DIR = "saves"


class SessionClient(ABC):
    """The `bgrl-play` commands over one session, as one principal."""

    version: int = 0

    def _v(self, version: int | None) -> int:
        return self.version if version is None else int(version)

    def _seen(self, snap: Snapshot) -> Snapshot:
        self.version = snap.version
        return snap

    @abstractmethod
    def observe(self, forms: tuple[str, ...] = ("json",)) -> Observation: ...
    @abstractmethod
    def move(self, ref: Any, version: int | None = None) -> Snapshot: ...
    @abstractmethod
    def ai(self, n: int | None = 1, version: int | None = None) -> StepResult: ...
    @abstractmethod
    def undo(self, version: int | None = None) -> Snapshot: ...
    @abstractmethod
    def resign(self, version: int | None = None) -> Snapshot: ...
    @abstractmethod
    def branch(self, ply: int, version: int | None = None) -> Snapshot: ...
    @abstractmethod
    def switch_variation(self, path: Any, version: int | None = None) -> Snapshot: ...
    @abstractmethod
    def restart(self, same_seed: bool, version: int | None = None) -> Snapshot: ...
    @abstractmethod
    def set(self, version: int | None = None, **kw: Any) -> Snapshot: ...
    @abstractmethod
    def history(self) -> dict[str, Any]: ...
    @abstractmethod
    def save(self, name: str) -> Path: ...
    @abstractmethod
    def load(self, name: str, ply: int | None = None) -> Snapshot: ...
    @abstractmethod
    def saves(self) -> list[str]: ...
    @abstractmethod
    def macros(self, anchor: str) -> list[dict[str, Any]]: ...
    @abstractmethod
    def macro(self, macro_id: str, version: int | None = None) -> dict[str, Any]: ...
    @abstractmethod
    def select(self, group: str, members: list[Any], version: int | None = None
               ) -> Snapshot: ...

    def state(self) -> Snapshot:
        return self._seen(self.observe().snapshot)


class LocalClient(SessionClient):
    """In-process client: a Session and the principal it acts as (the CLI's
    local user is the host, so load / same-seed restart are allowed)."""

    def __init__(self, session: Session, principal: Principal, session_dir: Path):
        self.session = session
        self.principal = principal
        self.session_dir = Path(session_dir)
        self.version = session.version

    # ---- reads -------------------------------------------------------------
    def observe(self, forms: tuple[str, ...] = ("json",), at_ply: int | None = None
                ) -> Observation:
        obs = self.session.observe(self.principal, forms=forms, at_ply=at_ply)
        if at_ply is None:
            self._seen(obs.snapshot)
        return obs

    def history(self) -> dict[str, Any]:
        return self.session.history_view(self.principal)

    # ---- mutators ----------------------------------------------------------
    def move(self, ref: Any, version: int | None = None) -> Snapshot:
        return self._seen(self.session.submit(self.principal, ref, self._v(version)))

    def queries(self) -> list[dict[str, Any]]:
        return self.session.query_list()

    def query(self, name: str, anchor: str, ctx: Any = None, at_ply: int | None = None
              ) -> dict[str, Any]:
        """Run a game query."""
        return self.session.query(self.principal, name, anchor, ctx=ctx, at_ply=at_ply)

    def withdraw(self, seat: int | None = None, version: int | None = None) -> Snapshot:
        """Take back a buffered simultaneous submission."""
        return self._seen(self.session.withdraw(self.principal, self._v(version), seat=seat))

    def ai(self, n: int | None = 1, version: int | None = None) -> StepResult:
        """n decisions, or (n=None) until an external seat is awaited."""
        r = self.session.step_agent(self.principal, self._v(version),
                                    n=1 if n is None else int(n),
                                    until="external" if n is None else None)
        self._seen(r.snapshot)
        return r

    def undo(self, version: int | None = None) -> Snapshot:
        return self._seen(self.session.undo(self.principal, self._v(version)))

    def resign(self, version: int | None = None) -> Snapshot:
        return self._seen(self.session.resign(self.principal, self._v(version)))

    def branch(self, ply: int, version: int | None = None) -> Snapshot:
        return self._seen(self.session.branch(self.principal, int(ply), self._v(version)))

    def switch_variation(self, path: Any, version: int | None = None) -> Snapshot:
        return self._seen(self.session.switch_variation(self.principal, path,
                                                        self._v(version)))

    def restart(self, same_seed: bool, version: int | None = None) -> Snapshot:
        return self._seen(self.session.restart(self.principal, bool(same_seed),
                                               self._v(version)))

    def set(self, version: int | None = None, **kw: Any) -> Snapshot:
        return self._seen(self.session.set(self.principal, self._v(version), **kw))

    # ---- macros / selection ------------------------------------------------
    def macros(self, anchor: str) -> list[dict[str, Any]]:
        return self.session.macros(self.principal, anchor)

    def macro(self, macro_id: str, version: int | None = None) -> dict[str, Any]:
        r = self.session.submit_macro(self.principal, macro_id, self._v(version))
        self._seen(r["snapshot"])
        return r

    def select(self, group: str, members: list[Any], version: int | None = None
               ) -> Snapshot:
        return self._seen(self.session.submit_selection(self.principal, group, list(members),
                                                        self._v(version)))

    # ---- saves -------------------------------------------------------------
    @property
    def saves_dir(self) -> Path:
        return self.session_dir / SAVES_DIR

    def _save_path(self, name: str) -> Path:
        if not SAVE_NAME.fullmatch(name or ""):
            raise PlayError("bad_request", f"save name {name!r}: use [A-Za-z0-9_.-], at most "
                            f"64 characters", {"field": "name"})
        p = (self.saves_dir / f"{name}.json").resolve()
        if not p.is_relative_to(self.saves_dir.resolve()):
            raise PlayError("bad_request", f"save name {name!r} escapes the saves dir",
                            {"field": "name"})
        return p

    def save(self, name: str) -> Path:
        log = self.session.save(self.principal)
        data = log.to_json() if hasattr(log, "to_json") else log
        path = self._save_path(name)
        ensure_dir(path.parent)
        atomic_write_json(path, data)
        self.version = self.session.version      # a host save of a hidden game spoils it
        return path

    def load(self, name: str, ply: int | None = None) -> Snapshot:
        path = self._save_path(name)
        if not path.exists():
            raise PlayError("not_found", f"no save named {name!r}", {"what": "save"})
        try:
            data = read_json(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise PlayError("bad_request", f"save {name!r} is not readable: {exc}",
                            {"field": "name"}) from exc
        res = self.session.load(self.principal, data, ply=ply, version=self.version)
        return self._seen(res if isinstance(res, Snapshot) else self.observe().snapshot)

    def saves(self) -> list[str]:
        if not self.saves_dir.is_dir():
            return []
        return sorted(p.stem for p in self.saves_dir.glob("*.json"))


def parse_url(url: str) -> tuple[str, str | None]:
    """'http://127.0.0.1:PORT/?k=SECRET' -> (base URL, secret or None)."""
    from urllib.parse import parse_qs, urlsplit
    u = urlsplit(url)
    if u.scheme != "http" or not u.netloc:
        raise PlayError("bad_request", f"--url must be an http:// URL, got {url!r}",
                        {"field": "url"})
    k = parse_qs(u.query).get("k")
    return f"http://{u.netloc}", (k[-1] if k else None)


class HttpClient(SessionClient):
    """The same commands over the HTTP API: urllib only. Errors come back
    as PlayError from the envelope (stale_version carries the current
    snapshot)."""

    def __init__(self, base_url: str, secret: str, sid: str, token: str | None = None,
                 timeout_s: float = 60.0):
        self.base = base_url.rstrip("/")
        self.secret = secret
        self.sid = sid
        self.token = token
        self.timeout_s = float(timeout_s)
        self.version = 0

    # ---- transport ---------------------------------------------------------
    @staticmethod
    def request(base: str, secret: str | None, method: str, path: str,
                query: dict[str, Any] | None = None, body: Any = None,
                token: str | None = None, timeout_s: float = 60.0) -> Any:
        import urllib.error
        import urllib.request
        from urllib.parse import urlencode
        q = {k: v for k, v in (query or {}).items() if v is not None}
        url = base + path + (("?" + urlencode(q)) if q else "")
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, method=method)
        if secret:
            req.add_header("X-BGRL-Secret", secret)
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                raw = r.read()
                if r.status == 204 or not raw:
                    return None
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                env = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise PlayError("bad_request", f"HTTP {e.code}: {raw[:200]!r}", {}) from None
            raise PlayError.from_json(env) from None
        except urllib.error.URLError as e:
            raise PlayError("not_found", f"server unreachable at {base}: {e.reason}",
                            {"what": "server"}) from None

    def _call(self, method: str, tail: str, query: dict | None = None, body: Any = None,
              timeout_s: float | None = None) -> Any:
        return self.request(self.base, self.secret, method,
                            f"/api/v1/sessions/{self.sid}{tail}", query, body, self.token,
                            self.timeout_s if timeout_s is None else timeout_s)

    def _post_snap(self, tail: str, body: dict[str, Any]) -> Snapshot:
        return self._seen(Snapshot.from_json(self._call("POST", tail, body=body)["snapshot"]))

    @classmethod
    def create(cls, base_url: str, secret: str, settings: dict[str, Any]) -> dict[str, Any]:
        """POST /api/v1/sessions -> {sid, tokens, snapshot}."""
        return cls.request(base_url.rstrip("/"), secret, "POST", "/api/v1/sessions",
                           body=settings)

    # ---- reads -------------------------------------------------------------
    def observe(self, forms: tuple[str, ...] = ("json",), at_ply: int | None = None
                ) -> Observation:
        d = self._call("GET", "/state", {"forms": ",".join(forms), "at_ply": at_ply})
        obs = Observation.from_json(d)
        if at_ply is None:
            self._seen(obs.snapshot)
        return obs

    def wait(self, since_version: int, forms: tuple[str, ...] = ("json",)
             ) -> Observation | None:
        """Long-poll: the next observation after since_version, or None (204)."""
        d = self._call("GET", "/state", {"forms": ",".join(forms),
                                         "since_version": int(since_version)},
                       timeout_s=self.timeout_s + 30)
        if d is None:
            return None
        obs = Observation.from_json(d)
        self._seen(obs.snapshot)
        return obs

    def history(self) -> dict[str, Any]:
        return self._call("GET", "/history")

    def log(self, after_seq: int | None = None) -> dict[str, Any]:
        return self._call("GET", "/log", {"after_seq": after_seq})

    def render(self, **query: Any) -> dict[str, Any]:
        return self._call("GET", "/render", query)

    def describe_anchor(self, anchor: str) -> str:
        return self._call("GET", "/describe_anchor", {"anchor": anchor})["text"]

    def gamelog(self) -> dict[str, Any]:
        return self._call("GET", "/save")

    # ---- mutators ----------------------------------------------------------
    def move(self, ref: Any, version: int | None = None) -> Snapshot:
        return self._post_snap("/move", {"version": self._v(version), "move_ref": ref})

    def queries(self) -> list[dict[str, Any]]:
        meta = self.request(self.base, self.secret, "GET", "/api/v1/meta",
                            timeout_s=self.timeout_s)
        return list(meta.get("queries") or [])

    def query(self, name: str, anchor: str, ctx: Any = None, at_ply: int | None = None
              ) -> dict[str, Any]:
        c = ctx if ctx is None or isinstance(ctx, str) else json.dumps(ctx)
        return self._call("GET", "/query", {"name": name, "anchor": anchor, "ctx": c,
                                            "at_ply": at_ply})

    def withdraw(self, seat: int | None = None, version: int | None = None) -> Snapshot:
        body: dict[str, Any] = {"version": self._v(version)}
        if seat is not None:
            body["seat"] = int(seat)
        return self._post_snap("/withdraw", body)

    def ai(self, n: int | None = 1, version: int | None = None) -> StepResult:
        body: dict[str, Any] = {"version": self._v(version), "n": 1 if n is None else int(n)}
        if n is None:
            body["until"] = "external"
        d = self._call("POST", "/step", body=body)
        snap = self._seen(Snapshot.from_json(d["snapshot"]))
        return StepResult(snapshot=snap, decisions=int(d["decisions"]), stopped=d["stopped"])

    def undo(self, version: int | None = None) -> Snapshot:
        return self._post_snap("/undo", {"version": self._v(version)})

    def resign(self, version: int | None = None) -> Snapshot:
        return self._post_snap("/resign", {"version": self._v(version)})

    def branch(self, ply: int, version: int | None = None) -> Snapshot:
        return self._post_snap("/branch", {"version": self._v(version), "ply": int(ply)})

    def switch_variation(self, path: Any, version: int | None = None) -> Snapshot:
        return self._post_snap("/variation", {"version": self._v(version),
                                              "path": [[int(k), int(i)] for k, i in path]})

    def restart(self, same_seed: bool, version: int | None = None) -> Snapshot:
        return self._post_snap("/restart", {"version": self._v(version),
                                            "same_seed": bool(same_seed)})

    def set(self, version: int | None = None, **kw: Any) -> Snapshot:
        if isinstance(kw.get("playback"), Playback):
            kw["playback"] = kw["playback"].to_json()
        return self._post_snap("/settings", {"version": self._v(version), **kw})

    def macros(self, anchor: str) -> list[dict[str, Any]]:
        return self._call("GET", "/macros", {"anchor": anchor})["macros"]

    def macro(self, macro_id: str, version: int | None = None) -> dict[str, Any]:
        d = self._call("POST", "/macro", body={"version": self._v(version),
                                                "macro_id": macro_id})
        d["snapshot"] = self._seen(Snapshot.from_json(d["snapshot"]))
        return d

    def select(self, group: str, members: list[Any], version: int | None = None
               ) -> Snapshot:
        return self._post_snap("/select", {"version": self._v(version), "group": group,
                                           "members": list(members)})

    def close(self) -> None:
        self._call("POST", "/close", body={})

    # ---- saves (server side: runs_root/saves) ------------------------------
    def save(self, name: str) -> str:
        if not SAVE_NAME.fullmatch(name or ""):
            raise PlayError("bad_request", f"save name {name!r}: use [A-Za-z0-9_.-], at most "
                            f"64 characters", {"field": "name"})
        self._call("POST", "/save", body={"name": name})
        self.state()
        return f"server:saves/{name}.json"

    def load(self, name: str, ply: int | None = None) -> Snapshot:
        body: dict[str, Any] = {"version": self.version, "name": name}
        if ply is not None:
            body["ply"] = int(ply)
        return self._post_snap("/load", body)

    def saves(self) -> list[str]:
        d = self.request(self.base, self.secret, "GET", "/api/v1/saves", token=self.token,
                         timeout_s=self.timeout_s)
        return [s["name"] for s in d]


__all__ = ["SessionClient", "LocalClient", "HttpClient", "parse_url", "SAVE_NAME"]

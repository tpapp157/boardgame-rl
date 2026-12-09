"""Notes, saved views and replay links on the page. The rules live in
dash.notes / dash.replays; this module serves them.

  POST /api/notes {run, text, [step], [cycle], [view_url], [supersedes | tombstone]}
                   -> {note: the stored record}
  GET  /api/view/notes/list?runs=a[,b]    live notes per run (newest first)
  GET  /api/view/notes/views              saved views {name: {hash, ts}}
  POST /api/action/views/save   {name, hash}  a named saved view (user/dash.json)
  POST /api/action/views/delete {name}
  GET  /api/view/notes/replays?runs=a     replay links of one run (dash.replays)

A saved view is opened with #view=<name>: the page swaps in its hash.
Torch-free.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

from bgrl.core.errors import ConfigError
from bgrl.dash import fmt, helptext, replays
from bgrl.dash.panels import PanelCtx
from bgrl.dash.settings import update_or_unavailable
from bgrl.dash.views import action, payload
from bgrl.play.httpcore import HttpError

VIEW_NAME = re.compile(r"^[A-Za-z0-9 _.-]{1,40}$")
MAX_HASH = 2000
MAX_VIEWS = 200

HELP = helptext.ui("run.notes")                  # text: bgrl.dash.helptext


def post_note(app: Any, body: Any) -> dict[str, Any]:
    if not isinstance(body, Mapping):
        raise HttpError("bad_request", "POST /api/notes needs a JSON object", {"field": "body"})
    run = body.get("run")
    if not isinstance(run, str):
        raise HttpError("bad_request", "a note needs its run", {"field": "run"})
    app.check_runs([run])
    try:
        rec = app.notebook.add(body, ts=app.clock(), runs=app.run_ids())
    except ConfigError as exc:
        raise HttpError("bad_request", str(exc), {"field": (exc.context or {}).get("field")}) \
            from None
    except OSError as exc:
        raise HttpError("unavailable", f"could not write notes: {exc}", {}) from exc
    return {"note": rec, "version": app.notebook.version}


def note_json(n: Mapping[str, Any]) -> dict[str, Any]:
    """A live note for the page: the record + display fields."""
    when = fmt.datetime(float(n.get("ts") or 0))
    where = []
    if n.get("step") is not None:
        where.append(f"checkpoint {fmt.step(n['step'])}")
    if n.get("cycle") is not None:
        where.append(f"cycle {n['cycle']}")
    return {**{k: n.get(k) for k in ("id", "root", "run", "text", "step", "cycle", "view_url",
                                     "versions")},
            "when": when, "where": " · ".join(where) or "the run",
            "edited": int(n.get("versions") or 1) > 1}


@payload("notes", "list")
def notes_list(ctx: PanelCtx) -> dict[str, Any]:
    nb = ctx.app.notebook
    live = nb.live()
    out = {run: [note_json(n) for n in live if n["run"] == run] for run in ctx.runs}
    return {"runs": out, "help": HELP, "skipped": nb.skipped, "_etag": nb.version}


# ---- saved views ---------------------------------------------------------------------
def check_view(name: Any, hash_: Any = None) -> None:
    if not isinstance(name, str) or not VIEW_NAME.match(name):
        raise HttpError("bad_request", "a view name is 1-40 letters, digits, spaces and _ . -",
                        {"field": "name"})
    if hash_ is None:
        return
    if not isinstance(hash_, str) or not hash_.startswith("#") or len(hash_) > MAX_HASH:
        raise HttpError("bad_request", f"a view is a '#...' link of at most {MAX_HASH} characters",
                        {"field": "hash"})
    if re.search(r"(^#|&)view=", hash_):
        raise HttpError("bad_request", "a saved view cannot point at another saved view",
                        {"field": "hash"})


@payload("notes", "views")
def saved_views(ctx: PanelCtx) -> dict[str, Any]:
    sv = ctx.app.settings.get("saved_views") or {}
    return {"views": {k: sv[k] for k in sorted(sv)}}


# writes go through app.prefs (dash.settings.Settings); a check
# that fails inside update() raises before anything is written
@action("views", "save")
def save_view(app: Any, body: Any) -> dict[str, Any]:
    b = body if isinstance(body, Mapping) else {}
    check_view(b.get("name"), b.get("hash"))
    rec = {"hash": b["hash"], "ts": app.clock()}

    def apply(s: dict) -> None:
        sv = s.setdefault("saved_views", {})
        if b["name"] not in sv and len(sv) >= MAX_VIEWS:
            raise HttpError("bad_request", f"at most {MAX_VIEWS} saved views", {"field": "name"})
        sv[b["name"]] = rec
    update_or_unavailable(app, apply)
    return {"name": b["name"], "view": rec, "link": "#view=" + b["name"]}


@action("views", "delete")
def delete_view(app: Any, body: Any) -> dict[str, Any]:
    b = body if isinstance(body, Mapping) else {}
    check_view(b.get("name"))

    def apply(s: dict) -> None:
        sv = s.setdefault("saved_views", {})
        if b["name"] not in sv:
            raise HttpError("not_found", f"no saved view {b['name']!r}", {"what": "view"})
        del sv[b["name"]]
    update_or_unavailable(app, apply)
    return {"deleted": b["name"]}


# ---- replay links ----------------------------------------------------------------------
@payload("notes", "replays")
def replay_links(ctx: PanelCtx) -> dict[str, Any]:
    if len(ctx.runs) != 1:
        raise HttpError("bad_request", "replay links take exactly one run (?runs=<id>)",
                        {"field": "runs"})
    app, run = ctx.app, ctx.runs[0]
    m = ctx.views[run].meta
    cp = replays.cache_path(app.store, run)
    out = replays.listing(m.path, m.game, run=run, pkg=app.scope.pkg,
                          cache=replays.read_cache(cp))
    try:                                   # a scan written by the CLI changes the answer
        mt = cp.stat().st_mtime_ns
    except OSError:
        mt = 0
    # crash dumps arrive between collector versions: key on the listing too
    out["_etag"] = f"{mt}:{out['n_crashes']}:{len(out['truncated'])}"
    return out


__all__ = ["post_note", "note_json", "notes_list", "saved_views", "save_view", "delete_view",
           "replay_links", "check_view", "HELP"]

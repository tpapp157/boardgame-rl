"""`bgrl-dash export`: one self-contained, read-only HTML snapshot of a view.

The file is the live page with everything inlined:
  * /theme.css and static/style.css as <style>;
  * plotly.js from the pinned plotly package (vendor.plotly_js()) as a
    classic <script>;
  * the page's ES modules (app.js, lib.js, views/*.js) as data: URLs in an
    import map (the source imports them by the bare names "bgrl-dash/...",
    which index.html maps to /static/ when served), so module loading works
    under file:// where sibling files cannot be fetched;
  * a JSON map {snapshot key -> API answer} in
    <script type="application/json" id="bgrl-snapshot">. lib.js's api()
    answers from it when present; a request that is not in the snapshot
    gets an empty-state figure or a "not in this snapshot" error, and any
    POST is refused (read-only).
The URLs are the ones the view's JS asks for in its default state with the
exported runs (hash #v=<view>&r=a,b, which the page starts from), plus the
toggles that cost little (health / strength x = step | cycle, strength Elo
refit | asof, every curves key at the default x and smoothing).
snap_key() and lib.js's snapKey() normalise a URL the same way (path + the
decoded query pairs sorted), so parameter order never matters.

A banner "Snapshot of <game> · <date> · <n> runs · read-only" sits under
the header; Refresh, auto-poll and Save view are disabled with a tooltip,
as are the runs view's pin / mark-seen buttons. Views outside the snapshot
stay in the nav, greyed, and say how to export them.

The Gallery is not exportable: its boards are SVG answers of
/api/gallery/board, and a snapshot holds JSON answers only. VIEWS lists the
views that are. Torch-free; CPU only.
"""

from __future__ import annotations

import base64
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qsl, urlencode, urlsplit

from bgrl.core.errors import ConfigError
from bgrl.core.io import atomic_write_bytes
from bgrl.dash import fmt, theme, vendor
from bgrl.dash import views as dash_views
from bgrl.dash.server import STATIC_DIR, DashCore

DEFAULT_VIEW = "runs"                          # the landing view
DEFAULT_RUNS = 2                               # runbar.js DEFAULT_RUNS
MAX_RUNS = 4
MODULE_PREFIX = "bgrl-dash/"                   # bare module names (index.html import map)
SNAPSHOT_ID = "bgrl-snapshot"


def snap_key(url: str) -> str:
    """path?k=v&k2=v2 with the decoded pairs sorted (lib.js snapKey)."""
    u = urlsplit(url)
    pairs = sorted(parse_qsl(u.query))
    return u.path + ("?" + "&".join(f"{k}={v}" for k, v in pairs) if pairs else "")


def _url(path: str, **params: Any) -> str:
    q = {k: (",".join(v) if isinstance(v, (list, tuple)) else _js_str(v))
         for k, v in params.items() if v not in (None, "", [], ())}
    return path + ("?" + urlencode(q, safe=",") if q else "")


def _js_str(v: Any) -> str:
    """String(v) as JavaScript writes it (0.6 -> '0.6', 1.0 -> '1')."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


# ---- what each view asks for ----------------------------------------------------------
def _health(get: Callable[[str], Any], runs: list[str]) -> None:
    grid = get(_url("/api/view/health/grid", runs=runs))
    for cell in grid["cells"]:
        for x in ("step", "cycle"):
            get(_url(f"/api/figure/health/{cell['id']}", runs=runs, x=x))
            for e in cell.get("extras") or []:          # figures under a cell
                get(_url(f"/api/figure/health/{e['id']}", runs=runs, x=x))


def _strength(get: Callable[[str], Any], runs: list[str]) -> None:
    s = get(_url("/api/view/strength/summary", runs=runs))
    pans = s.get("panels") or []
    for x in ("step", "cycle"):
        for mode in ("refit", "asof"):
            get(_url("/api/figure/strength/elo", runs=runs, x=x, mode=mode))
        if "anchors" in pans or not pans:
            get(_url("/api/figure/strength/anchors", runs=runs, x=x))
        for p in ("context_gap", "vs_prev", "coop"):
            if p in pans:
                get(_url(f"/api/figure/strength/{p}", runs=runs, x=x))


def _curves(get: Callable[[str], Any], runs: list[str]) -> None:
    p = get(_url("/api/view/curves/keys", runs=runs))
    sm = p.get("default_smooth")
    for g in p.get("groups") or []:
        for e in g["keys"]:
            get(_url("/api/figure/curves/chart", runs=runs, key=e["key"], x="step", sm=sm))
    if p.get("schedules"):
        get(_url("/api/figure/curves/schedules", runs=runs, x="step"))


def _cycling(get: Callable[[str], Any], runs: list[str]) -> None:
    hl = runs if len(runs) > 1 else None          # cycling.js: the selection's colours
    for r in runs:
        get(_url("/api/view/cycling/stats", runs=[r]))
        for name in ("anchors", "recurrence", "return_ratio"):
            get(_url(f"/api/figure/cycling/{name}", runs=[r], hl=hl))


def _runs(get: Callable[[str], Any], runs: list[str]) -> None:
    get("/api/view/runs/cards")                   # nothing selected: every run grey
    get("/api/view/runs/table")


def _bar(get: Callable[[str], Any], runs: list[str]) -> None:
    get(_url("/api/view/runs/bar", sel=runs))     # runbar.js: the shared run bar


def _run(get: Callable[[str], Any], runs: list[str]) -> None:
    for r in runs[:1]:                            # run.js: one run (#v=run&run=<id>)
        get(_url("/api/view/run/page", runs=[r]))
        get(_url("/api/figure/events/lane", runs=[r]))
        get(_url("/api/view/notes/list", runs=[r]))         # notes.js
        get(_url("/api/view/notes/replays", runs=[r]))


def _studies(get: Callable[[str], Any], runs: list[str]) -> None:
    # studies.js: the list, and every named pool that has a fit (a snapshot
    # never starts one); single studies are reached from the live server
    p = get("/api/view/studies/list")
    for pool in p.get("pools") or []:
        if pool.get("state") in ("fresh", "stale", "fitting"):
            get(_url("/api/view/studies/study", id=pool["id"]))


def _pick(get: Callable[[str], Any], runs: list[str]) -> None:
    # pick.js: each selected run on its default scale (the run-local refit),
    # every table size of the shown fit (a snapshot never starts a fit)
    for r in runs:
        p = get(_url("/api/view/pick/table", runs=[r], scale="", n=""))
        for n in ((p.get("fit") or {}).get("ns") or [])[1:]:
            get(_url("/api/view/pick/table", runs=[r], scale="", n=str(n)))


def _compare(get: Callable[[str], Any], runs: list[str]) -> None:
    # compare.js: the page at every budget, and the Health cells it embeds
    if len(runs) < 2:
        return
    for b in ("", "games", "hours"):
        get(_url("/api/view/compare/page", runs=runs, b=b))
    for cell in ("data", "learner", "value", "policy", "system"):
        get(_url(f"/api/figure/health/{cell}", runs=runs, x="step"))


def _game(get: Callable[[str], Any], runs: list[str]) -> None:
    # game.js: the page, then every declared panel's figure for its runs and
    # every declared function's card (no refresher here: waited for)
    p = get(_url("/api/view/game/page", runs=runs))
    for pan in p.get("panels") or []:
        get(_url("/api/figure/game/panel", runs=pan["runs"], id=pan["id"], x="step"))
    for m in p.get("modules") or []:
        for kind in ("metrics", "figures"):
            for f in m.get(kind) or []:
                get(_url("/api/view/game/declared", runs=[f["run"]], kind=kind, name=f["name"]))


FETCHERS: dict[str, Callable[[Callable[[str], Any], list[str]], None]] = {
    "runs": _runs, "health": _health, "strength": _strength, "curves": _curves,
    "cycling": _cycling, "run": _run, "studies": _studies, "pick": _pick,
    "compare": _compare, "game": _game}
NO_RUN_BAR = ("runs", "run", "studies")
# every built view with a fetcher (the Gallery has none: see the docstring)
VIEWS = tuple(v for v in dash_views.BUILT if v in FETCHERS)


# ---- the snapshot -----------------------------------------------------------------------
@dataclass
class Snapshot:
    view: str
    runs: list[str]
    game: str
    pkg: str
    taken: float
    answers: dict[str, Any]
    display: str = ""            # the header's game name (DashDecl display_name)

    @property
    def hash(self) -> str:
        if self.view == "run":
            return f"#v=run&run={self.runs[0]}" if self.runs else "#v=run"
        return f"#v={self.view}" + (f"&r={','.join(self.runs)}"
                                    if self.view not in ("runs", "studies") else "")


def default_runs(core: DashCore) -> list[str]:
    """runbar.js normalizeSelection: the most recently active runs."""
    def age(c: dict) -> float:
        a = (c.get("activity") or {}).get("age_s")
        return float("inf") if a is None else a
    cards = sorted(core.get("/api/runs")["runs"], key=lambda c: (age(c), c["run_id"]))
    return [c["run_id"] for c in cards][:DEFAULT_RUNS]


def snapshot(core: DashCore, view: str = DEFAULT_VIEW,
             runs: list[str] | None = None) -> Snapshot:
    if view not in FETCHERS:
        raise ConfigError(f"--view {view!r}: one of {', '.join(VIEWS)}")
    answers: dict[str, Any] = {}

    def get(url: str) -> Any:
        k = snap_key(url)
        if k not in answers:
            answers[k] = core.get(url)
        return answers[k]

    status = get("/api/status")
    get("/api/runs")
    get("/api/help")                     # the info-icon texts
    if runs:
        runs = core.check_runs(list(dict.fromkeys(runs)))
    else:
        runs = list(status["runs"]) if view == "runs" else default_runs(core)
    if view == "run":
        runs = runs[:1]                            # the Run page shows one run
    if view != "runs" and len(runs) > MAX_RUNS:
        raise ConfigError(f"--runs: at most {MAX_RUNS} runs per exported view")
    if runs or view in ("runs", "studies"):
        FETCHERS[view](get, runs)
    if runs and view not in NO_RUN_BAR:
        _bar(get, runs)
    return Snapshot(view, runs, status["game"], status["pkg"], status["now"], answers,
                    display=status.get("display") or status["game"])


# ---- the HTML ---------------------------------------------------------------------------
def _js_inline(text: str) -> str:
    return text.replace("</script", "<\\/script").replace("</SCRIPT", "<\\/SCRIPT")


def _finite(x: Any) -> Any:
    """NaN / inf -> None (JSON.parse rejects them; the page treats None as missing)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def _json_inline(obj: Any) -> str:
    try:
        s = json.dumps(obj, separators=(",", ":"), default=str, allow_nan=False)
    except ValueError:
        s = json.dumps(_finite(obj), separators=(",", ":"), default=str)
    return s.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _modules() -> dict[str, str]:
    """bare module name -> data: URL for every page module."""
    out = {}
    for p in sorted([*STATIC_DIR.glob("*.js"), *(STATIC_DIR / "views").glob("*.js")]):
        name = MODULE_PREFIX + p.relative_to(STATIC_DIR).as_posix()
        out[name] = "data:text/javascript;base64," + base64.b64encode(p.read_bytes()).decode()
    return out


def _sub(html: str, old: str, new: str) -> str:
    if html.count(old) != 1:
        raise ConfigError(f"export: index.html changed; cannot find {old!r} exactly once")
    return html.replace(old, new)


def banner_text(s: Snapshot) -> str:
    n = len(s.runs) if s.view != "runs" else len(s.answers.get("/api/runs", {}).get("runs", []))
    return (f"Snapshot of {s.display or s.game} · {fmt.datetime(s.taken)} · "
            f"{n} run{'s' if n != 1 else ''} · read-only")


def render_html(s: Snapshot) -> str:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    html = _sub(html, '<link rel="stylesheet" href="/theme.css">',
                "<style>\n" + theme.css() + "\n</style>")
    html = _sub(html, '<link rel="stylesheet" href="/static/style.css">',
                "<style>\n" + (STATIC_DIR / "style.css").read_text(encoding="utf-8")
                + "\n</style>")
    html = _sub(html, '<script src="/static/vendor/plotly.min.js"></script>',
                "<script>" + _js_inline(vendor.plotly_js().decode("utf-8")) + "</script>")
    m = re.search(r'<script type="importmap">.*?</script>', html, re.S)
    if not m:
        raise ConfigError("export: index.html has no import map")
    imap = json.dumps({"imports": _modules()}, separators=(",", ":"))
    html = html.replace(m.group(0), f'<script type="importmap">{imap}</script>')
    meta = {"view": s.view, "views": [s.view], "runs": s.runs, "hash": s.hash,
            "game": s.game, "pkg": s.pkg, "taken": s.taken, "banner": banner_text(s),
            "answers": s.answers}
    html = _sub(html, '<script type="module" src="/static/app.js"></script>',
                f'<script type="application/json" id="{SNAPSHOT_ID}">{_json_inline(meta)}'
                f'</script>\n<script type="module">import "{MODULE_PREFIX}app.js";</script>')
    html = _sub(html, '<div id="banner" class="banner" hidden></div>',
                '<div id="snapshot-banner" class="banner snapshot" title="A static export: '
                'Refresh, polling and saving need the live server (bgrl-dash serve).">'
                + _esc(banner_text(s)) + '</div>\n<div id="banner" class="banner" hidden></div>')
    html = _sub(html, "<title>bgrl-dash</title>",
                f"<title>{_esc(s.display or s.game)} · snapshot · bgrl-dash</title>")
    return html


def _esc(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def default_name(s: Snapshot) -> str:
    return f"{s.pkg}_{datetime.fromtimestamp(s.taken).strftime('%Y-%m-%d')}_{s.view}.html"


def out_path(s: Snapshot, out: str | Path | None) -> Path:
    if out is None:
        return Path.cwd() / default_name(s)
    p = Path(out)
    # an existing directory, or a path without a suffix, is a directory
    return p / default_name(s) if p.is_dir() or not p.suffix else p


def human_size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.0f} kB"


def write(html: str, path: Path, *, say: Callable[[str], None] = print) -> int:
    data = html.encode("utf-8")
    say(f"bgrl-dash export: writing {path} ({human_size(len(data))})")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, data)
    return len(data)


__all__ = ["snapshot", "Snapshot", "render_html", "snap_key", "default_runs", "default_name",
           "out_path", "write", "banner_text", "VIEWS", "DEFAULT_VIEW"]

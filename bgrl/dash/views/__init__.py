"""View payloads and view panels.

One module per view (runs.py, health.py, strength.py, curves.py,
cycling.py, ...). A module registers
  * figure panels with bgrl.dash.panels.panel(view, name), served at
    /api/figure/<view>/<panel>, and
  * non-figure payloads (cards, tables, picker trees) with
    payload(view, name), served at GET /api/view/<view>/<name>?runs=...
    as fn(ctx: PanelCtx) -> JSON-able dict, ETagged like figures.
Every submodule is imported by load_all() (called from dash.api), so a
new view only adds its file here. Torch-free.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import asdict, dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class ViewInfo:
    """One page of the dashboard. `built` views are in the nav; the page loads
    static/views/<id>.js for them. Unbuilt views are hidden (the page shows
    them greyed only with ?all=1, a developer flag)."""
    id: str
    label: str
    built: bool
    nav: bool = True              # False: reached from links only (the Run page)
    # the nav group: "monitor" | "decide" | "inspect"; None for a view outside
    # the nav
    group: str | None = None
    # how many runs of the shared run bar the view takes, (min, max); None =
    # the view takes no runs and shows no run bar. (1, 1): one FOCUS run
    # (cr=), the other selected runs stay as greyed context
    arity: tuple[int, int] | None = None


GROUPS: tuple[tuple[str, str], ...] = (("monitor", "Monitor"), ("decide", "Decide"),
                                       ("inspect", "Inspect"))
ONE: tuple[int, int] = (1, 1)
SOME: tuple[int, int] = (1, 4)

# Nav order, grouped Monitor | Decide | Inspect. A view appears once it has
# built=True.
VIEWS: tuple[ViewInfo, ...] = (
    ViewInfo("runs", "Runs", True, group="monitor"),
    ViewInfo("health", "Health", True, group="monitor", arity=SOME),
    ViewInfo("strength", "Strength", True, group="monitor", arity=SOME),
    ViewInfo("cycling", "Cycling", True, group="monitor", arity=ONE),
    ViewInfo("curves", "Curves", True, group="monitor", arity=SOME),
    ViewInfo("run", "Run", True, nav=False),       # opened from any run name
    ViewInfo("pick", "Pick", True, group="decide", arity=ONE),
    ViewInfo("compare", "Compare", True, group="decide", arity=(2, 4)),
    ViewInfo("studies", "Studies", True, group="inspect"),
    ViewInfo("gallery", "Gallery", True, group="inspect", arity=ONE),
    ViewInfo("game", "Game", True, group="inspect", arity=SOME),
)
BUILT: tuple[str, ...] = tuple(v.id for v in VIEWS if v.built)


def nav() -> list[dict]:
    """The registry as JSON for /api/status (arity as [min, max] or null)."""
    out = []
    for v in VIEWS:
        d = asdict(v)
        d["arity"] = list(v.arity) if v.arity else None
        out.append(d)
    return out


def groups() -> list[dict]:
    """The nav groups in order, as JSON for /api/status."""
    return [{"id": g, "label": label} for g, label in GROUPS]


PAYLOADS: dict[tuple[str, str], Callable[[Any], dict]] = {}
# user actions that write user/dash.json (mark seen, pin, ...):
# POST /api/action/<view>/<name> -> fn(app: DashApp, body: JSON) -> dict
ACTIONS: dict[tuple[str, str], Callable[[Any, Any], dict]] = {}
_loaded = False


def payload(view: str, name: str):
    def deco(fn):
        PAYLOADS[(view, name)] = fn
        return fn
    return deco


def action(view: str, name: str):
    def deco(fn):
        ACTIONS[(view, name)] = fn
        return fn
    return deco


def load_all() -> None:
    global _loaded
    if _loaded:
        return
    for m in pkgutil.iter_modules(__path__):
        if not m.name.startswith("_"):
            importlib.import_module(f"{__name__}.{m.name}")
    _loaded = True


__all__ = ["ViewInfo", "VIEWS", "BUILT", "GROUPS", "nav", "groups", "PAYLOADS", "ACTIONS", "payload", "action",
           "load_all"]

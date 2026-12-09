"""Gallery boards: rendered ONCE per (state, viewer), overlays on request.

A board depends on the position and the viewer only, never on a
checkpoint, so it is rendered once and cached by the state set's content
hash:

    computed/boards/<set_hash>/<name>__<viewer>.svg   (or .png: raster games)
    computed/boards/<set_hash>/<name>__<viewer>.json  {format, width, height,
                                                       anchors, viewer, text}

The .json is written last: its presence means the board is complete.
viewer: None = the omniscient principal (every seat, revealed; the
gallery's default, stated in the UI), else a seat list (that infoset's
view, nothing revealed). A game without `render` gets a text board
(hooks.text_view, else the view_json fallback), so every game has one.

overlay_board() draws a heat map ({anchor: v}: a checkpoint's policy mass,
or an A-B difference with scale 'diverging') over the cached board,
server-side, cached in derived/overlays/<set_hash>/ by a caller key (the
weights hash, or a pair of them). Raster boards carry no overlay (the
board is returned as it is, `overlay: false`).
Torch-free; bgrl.render / bgrl.play are imported lazily.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from bgrl.core.io import atomic_write_bytes, atomic_write_json, ensure_dir, read_json

BOARDS_DIR = "boards"
OVERLAYS_DIR = "overlays"
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe(s: Any) -> str:
    return _SAFE.sub("_", str(s)).strip("_") or "x"


def viewer_key(viewer: Sequence[int] | None) -> str:
    """'omni' for the omniscient principal, else 'p0-2' (sorted seats)."""
    if viewer is None:
        return "omni"
    return "p" + "-".join(str(int(s)) for s in sorted(set(int(v) for v in viewer)))


def board_dir(store: Any, set_hash: str) -> Path:
    return Path(store.computed) / BOARDS_DIR / _safe(set_hash)


def board_base(store: Any, set_hash: str, name: str, viewer: Sequence[int] | None) -> Path:
    """computed/boards/<set_hash>/<name>__<viewer> (add .json / .svg / .png)."""
    return board_dir(store, set_hash) / f"{_safe(name)}__{viewer_key(viewer)}"


# ---- rendering --------------------------------------------------------------------------
def principal_of(viewer: Sequence[int] | None, n: int) -> tuple[Any, bool]:
    """(play Principal, reveal) for an entry viewer."""
    from bgrl.play.types import Principal
    if viewer is None:
        return Principal("dash", "host", frozenset(range(n)), True), True
    seats = frozenset(int(s) for s in viewer)
    bad = [s for s in seats if not 0 <= s < n]
    if bad:
        from bgrl.core.errors import ConfigError
        raise ConfigError(f"viewer seats {sorted(bad)} out of range for {n} players")
    kind = "spectator_seat" if len(seats) == 1 else "host"
    return Principal("dash", kind, seats, False), False


def render_board(gm: Any, state: Any, spec: Mapping[str, Any], viewer: Sequence[int] | None,
                 *, hooks: Any = None) -> tuple[Any, str | None]:
    """(RenderOutput, text) of one position: the game's render (+ static
    layer), or a text board (text is the board's text then, else None)."""
    from bgrl.core.game import CHANCE_PLAYER
    from bgrl.play.events import hook_viewer
    from bgrl.play.hooks import Hooks
    from bgrl.play.textview import render_board as text_lines
    from bgrl.render.frame import board_from_layers, text_board
    from bgrl.render.output import ViewSpec
    hooks = hooks or Hooks(gm)
    n = gm.num_players(dict(spec))
    principal, reveal = principal_of(viewer, n)
    mover = None if state.is_terminal() or int(state.current_player) == CHANCE_PLAYER \
        else int(state.current_player)
    hv = hook_viewer(principal, mover)
    vs = ViewSpec(viewer={"kind": principal.kind, "seats": sorted(principal.seats)},
                  reveal=reveal, chrome="board",
                  options=dict(hooks.default_view(dict(spec), hv).get("options") or {}))
    if hooks.has_render:
        dyn = hooks.render(state, vs)
        if dyn.format != "svg":
            return dyn, None
        static = hooks.render_static(dict(spec), vs) if hooks.render_static is not None \
            else None
        return board_from_layers(static, dyn), None
    t = hooks.text_view(state, hv, vs)
    if t is None:
        lines = text_lines(hooks.view_json(state, hv))
        t = "\n".join(lines) if lines else f"phase {state.phase}"
    return text_board(t), t


def ensure_board(store: Any, gm: Any, set_hash: str, entry: Mapping[str, Any], *,
                 state: Any = None, hooks: Any = None) -> dict[str, Any]:
    """The cached board of an entry, rendered now when missing. Returns the
    board record {format, width, height, anchors, viewer, text, path,
    rendered: bool (True only when this call rendered it)}."""
    viewer = entry.get("viewer")
    base = board_base(store, set_hash, entry["name"], viewer)
    meta = base.with_suffix(".json")
    if meta.is_file():
        try:
            rec = dict(read_json(meta))
            return {**rec, "rendered": False}
        except (OSError, ValueError):
            pass                                         # torn: render again
    if state is None:
        from bgrl.dash.states import state_of
        state = state_of(gm, entry)
    out, text = render_board(gm, state, entry["spec"], viewer, hooks=hooks)
    ensure_dir(base.parent)
    ext = ".svg" if out.format == "svg" else ".png"
    data = out.data.encode("utf-8") if out.format == "svg" else bytes(out.data)
    atomic_write_bytes(base.with_suffix(ext), data)
    rec = {"format": out.format, "width": int(out.width), "height": int(out.height),
           "anchors": {k: a.to_json() for k, a in sorted(out.anchors.items())},
           "viewer": None if viewer is None else [int(v) for v in viewer],
           "viewer_key": viewer_key(viewer), "text": text,
           "path": str(base.with_suffix(ext))}
    atomic_write_json(meta, rec, indent=None)
    return {**rec, "rendered": True}


def load_board(store: Any, set_hash: str, name: str, viewer: Sequence[int] | None
               ) -> tuple[dict, bytes] | None:
    """(board record, the board's bytes) or None when not rendered."""
    base = board_base(store, set_hash, name, viewer)
    try:
        rec = dict(read_json(base.with_suffix(".json")))
        data = Path(rec["path"]).read_bytes()
    except (OSError, ValueError, KeyError):
        return None
    return rec, data


# ---- overlays ----------------------------------------------------------------------------
def overlay_path(store: Any, set_hash: str, name: str, viewer: Sequence[int] | None,
                 key: str) -> Path:
    k = hashlib.sha256(str(key).encode()).hexdigest()[:16]
    return (Path(store.derived) / OVERLAYS_DIR / _safe(set_hash)
            / f"{_safe(name)}__{viewer_key(viewer)}__{k}.svg")


def overlay_board(store: Any, set_hash: str, name: str, viewer: Sequence[int] | None,
                  heat: Mapping[str, float], *, key: str, scale: str = "seq01",
                  legend: str | None = None) -> dict[str, Any] | None:
    """The cached board with `heat` drawn on its anchors: {svg | png, path,
    overlay: bool, drawn, missed, cached}. key names the heat's source (a
    weights hash, 'a|b' for a diff) and keys the cache together with the
    scale and the heat style. None when the board was never rendered."""
    got = load_board(store, set_hash, name, viewer)
    if got is None:
        return None
    rec, data = got
    if rec.get("format") != "svg":
        return {"png": data, "path": rec["path"], "overlay": False, "drawn": 0, "missed": 0,
                "cached": True}
    from bgrl.render.theme import heat_style
    p = overlay_path(store, set_hash, name, viewer, f"{key}|{scale}|{legend}|{heat_style()}")
    if p.is_file():
        try:
            return {"svg": p.read_text(encoding="utf-8"), "path": str(p), "overlay": True,
                    "cached": True, **_stats_of(p)}
        except OSError:
            pass
    from bgrl.render.frame import board_from_layers
    from bgrl.render.output import Anchor, RenderOutput
    from bgrl.render.overlay import Overlay, draw_overlay
    from bgrl.render.svg import Svg
    w, h = int(rec["width"]), int(rec["height"])
    anchors = {k: Anchor.from_json(a) for k, a in (rec.get("anchors") or {}).items()}
    board = RenderOutput("svg", data.decode("utf-8"), w, h, anchors)
    lo, hi = (0.0, 1.0)
    ov = Overlay(heat={str(a): min(hi, max(lo, float(v))) for a, v in heat.items()},
                 scale=scale, legend=legend)
    s = Svg(w, h)
    with s.layer("overlay"):
        st = draw_overlay(s, anchors, ov)
    out = board_from_layers(None, board, s.tostring()).data
    ensure_dir(p.parent)
    atomic_write_bytes(p, out.encode("utf-8"))
    stats = {"drawn": int(st.drawn), "missed": int(st.skipped)}
    atomic_write_json(p.with_suffix(".json"), stats, indent=None)
    return {"svg": out, "path": str(p), "overlay": True, "cached": False, **stats}


def _stats_of(p: Path) -> dict[str, int]:
    try:
        d = read_json(p.with_suffix(".json"))
        return {"drawn": int(d.get("drawn", 0)), "missed": int(d.get("missed", 0))}
    except (OSError, ValueError):
        return {"drawn": 0, "missed": 0}


def diff_heat(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, float]:
    """A-B mass difference on the anchors of either, mapped to the diverging
    scale: 0.5 + (a - b) / 2 (1 = all of A's mass and none of B's)."""
    keys = sorted(set(a) | set(b))
    return {k: 0.5 + 0.5 * (float(a.get(k, 0.0)) - float(b.get(k, 0.0))) for k in keys}


__all__ = ["viewer_key", "board_dir", "board_base", "principal_of", "render_board",
           "ensure_board", "load_board", "overlay_path", "overlay_board", "diff_heat",
           "BOARDS_DIR", "OVERLAYS_DIR"]

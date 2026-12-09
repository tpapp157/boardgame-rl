"""Golden SVG cases: policy heat on a Goofspiel board in both heat
styles of render.theme. Used by tests/unit/play/test_seat_overlay.py and by
`python -I tools/update_golden.py [--update]`, which writes
tests/golden/svg/<game>/<case>.svg."""

from __future__ import annotations

from pathlib import Path

from bgrl.games import goofspiel as G
from bgrl.play.hooks import Hooks
from bgrl.render import theme as T
from bgrl.render.output import ViewSpec
from bgrl.render.overlay import Overlay, draw_overlay
from bgrl.render.svg import Svg, compose, svg_body

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "golden" / "svg"
SPEC = {"num_players": 3, "n_cards": 6}
# a spread policy over the hand: one favourite, a tail, two cards under 1%
MASS = {1: 0.002, 2: 0.008, 3: 0.03, 4: 0.09, 5: 0.25, 6: 0.62}
SALIENCY = {1: 0.5, 2: 0.504, 3: 0.45, 4: 0.7, 5: 0.0, 6: 1.0}


def board(values: dict[int, float], scale: str, style: str) -> str:
    """Seat 0's full board with `values` as heat on its hand."""
    hooks = Hooks(G.GOOFSPIEL)
    st = G.GOOFSPIEL.new_state(SPEC, 7, None)
    vs = ViewSpec(viewer={"kind": "seat", "seats": [0]})
    static, dyn = hooks.render_static(dict(SPEC), vs), hooks.render(st, vs)
    s = Svg(dyn.width, dyn.height)
    with s.layer("overlay"):
        draw_overlay(s, dyn.anchors, Overlay(heat={f"hand:me:{c}": v for c, v in values.items()},
                                             scale=scale), heat_style=style)
    return compose(dyn.width, dyn.height, svg_body(static.data), svg_body(dyn.data),
                   svg_body(s.tostring()))


def cases() -> dict[str, str]:
    """{case name: svg text} for game 'goofspiel'."""
    out = {}
    for style in T.HEAT_STYLES:
        out[f"mass_{style}"] = board(MASS, "seq01", style)
        out[f"saliency_{style}"] = board(SALIENCY, "diverging", style)
    return out


def path(case: str, game: str = "goofspiel") -> Path:
    return GOLDEN_DIR / game / f"{case}.svg"

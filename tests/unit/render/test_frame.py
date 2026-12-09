"""Panels and the frame composer (constant size per GameLog)."""

import io

import numpy as np
import pytest

from bgrl.games import goofspiel as G
from bgrl.render.frame import (FrameComposer, board_from_layers, compose, layout_for,
                               text_board, text_grid)
from bgrl.render.output import RenderOutput, ViewSpec
from bgrl.render.panels import (HEADER_H, EventLine, EventsVM, ExtrasVM, HeaderVM, PlayerRow,
                                PlayersVM, PolicyVM, ValueSeries, ValueVM, capacity_key,
                                panel_height, panel_svg, policy_vm)
from bgrl.render.svg import ELEMENTS, Svg

SPEC = {"num_players": 2, "n_cards": 5}
SPECTATOR = ViewSpec(viewer={"kind": "spectator", "seats": []})


def _game(seed=3):
    """(state, move, legal) per decision of a random Goofspiel game, + the
    terminal state."""
    st = G.GOOFSPIEL.new_state(SPEC, seed, None)
    rng = np.random.default_rng(seed)
    out = []
    while not st.is_terminal():
        legal = list(st.legal_moves())
        mv = legal[int(rng.integers(len(legal)))]
        out.append((st.clone(), mv, legal))
        st.apply(mv)
    out.append((st, None, []))
    return out


def _panels(k, legal, mv, values):
    lab = [f"bid {m}" for m in legal]
    p = np.linspace(1, 2, len(legal)) if legal else np.zeros(0)
    p = p / p.sum() if len(p) else p
    return [PlayersVM((PlayerRow(0, "you", (str(k),), k % 2 == 0), PlayerRow(1, "bot", ("0",))),
                      ("score",)),
            policy_vm([(a, float(q), m == mv) for a, q, m in zip(lab, p, legal)], seat=k % 2,
                      max_rows=6),
            ValueVM((ValueSeries("win P0", tuple(values), 0, values[-1]),
                     ValueSeries("win P1", tuple(1 - v for v in values), 1, 1 - values[-1])),
                    current_ply=k, total=12, chance=0.5),
            EventsVM(tuple(EventLine(f"event {i}", (("P0", 0),)) for i in range(k % 11))),
            ExtrasVM((("heuristic", f"{k / 10:.2f}"),))]


def _board(state):
    h = G.GOOFSPIEL.hooks
    return board_from_layers(h.render_static(SPEC, SPECTATOR), h.render(state, SPECTATOR))


def test_frames_of_one_game_share_size():
    comp = FrameComposer()
    sizes, vals = set(), []
    for k, (st, mv, legal) in enumerate(_game()):
        vals.append(0.5 + 0.04 * k)
        fr = comp.compose(HeaderVM("goofspiel", st.turn, str(st.phase), k, ("PAST",) * (k % 2)),
                          _board(st), _panels(k, legal, mv, vals))
        sizes.add((fr.width, fr.height))
        assert f'width="{fr.width}" height="{fr.height}"' in fr.svg
    assert len(sizes) == 1


def test_frame_png_size_and_subset():
    st, mv, legal = _game()[0]
    fr = compose(HeaderVM("goofspiel"), _board(st), _panels(0, legal, mv, [0.5]))
    import re
    tags = set(re.findall(r"<([a-z]+)\b", fr.svg))
    assert tags <= ELEMENTS
    pytest.importorskip("fitz")
    from bgrl.render.raster import png_size
    assert png_size(fr.png()) == (fr.width, fr.height)


def test_layout_constancy_is_enforced():
    st, mv, legal = _game()[0]
    comp = FrameComposer()
    comp.compose(HeaderVM("g"), _board(st), _panels(0, legal, mv, [0.5]))
    big = RenderOutput("svg", Svg(5000, 50).tostring(), 5000, 50)
    with pytest.raises(ValueError, match="does not fit"):
        comp.compose(HeaderVM("g"), big, _panels(0, legal, mv, [0.5]))
    other = _panels(0, legal, mv, [0.5])
    other[1] = policy_vm([("a", 1.0, True)], max_rows=9)
    with pytest.raises(ValueError, match="capacities"):
        comp.compose(HeaderVM("g"), _board(st), other)


def test_panel_height_depends_on_capacity_only():
    a = PolicyVM(moves=(("x", 1.0, True),), max_rows=5)
    b = PolicyVM(moves=tuple((f"m{i}", 0.1, False) for i in range(40)), max_rows=5)
    assert panel_height(a) == panel_height(b) and capacity_key(a) == capacity_key(b)
    e1, e2 = EventsVM(()), EventsVM(tuple(EventLine(str(i)) for i in range(30)))
    assert panel_height(e1) == panel_height(e2)


def test_policy_panel_keeps_chosen_and_folds_rest():
    moves = [(f"move {i}", 0.5 / (i + 1), i == 17) for i in range(20)]
    s = panel_svg(policy_vm(moves, max_rows=5))
    assert "move 17" in s and "+ 16 more" in s and "&gt;" in s
    vm = policy_vm([("a", 0.25, False), ("b", 0.75, True)])
    assert vm.top1 == 0.75 and 0.0 < vm.entropy < 1.0
    assert policy_vm([("a", 1.0, True)]).entropy == 0.0


def test_value_panel_is_pinned_and_draws_gaps():
    vm = ValueVM((ValueSeries("v", (0.2, None, 1.7, -3.0), 0, None),), current_ply=1, total=4)
    s = panel_svg(vm)
    assert "<polyline" in s and "--" in s          # clamped points; missing current
    with pytest.raises(ValueError):
        panel_svg(ValueVM((), lo=1.0, hi=1.0))


def test_header_shows_flags_and_mover():
    s = panel_svg(HeaderVM("cardgame", 4, "draw", 9, ("PAST", "SPOILED"), "replay", 60, 1))
    for t in ("cardgame", "ply 9 / 60", "PAST", "SPOILED", "P1"):
        assert t in s
    assert 'height="%d"' % HEADER_H in s


def test_text_board_fixed_grid_and_board_less_frame():
    t1 = "Kuhn  ply 1\nP0: J\nP1: ?"
    t2 = "Kuhn  ply 2\nP0: J  bets\nP1: ?\npot 3"
    cols = max(text_grid(t1)[0], text_grid(t2)[0])
    rows = max(text_grid(t1)[1], text_grid(t2)[1])
    a, b = text_board(t1, cols, rows), text_board(t2, cols, rows)
    assert (a.width, a.height) == (b.width, b.height)
    assert a.data.count("<text") == sum(1 for ch in t1 if ch not in " \n")
    fr = compose(HeaderVM("kuhn"), None, [ExtrasVM(())])
    assert "(no board)" in fr.svg
    assert layout_for(None, []).width > 0


def test_png_board_is_pasted():
    pytest.importorskip("fitz")
    Image = pytest.importorskip("PIL.Image")
    im = Image.new("RGB", (120, 80), (255, 0, 0))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    board = RenderOutput("png", buf.getvalue(), 120, 80)
    fr = compose(HeaderVM("hexmap"), board, [ExtrasVM((("k", "v"),))])
    got = np.asarray(Image.open(io.BytesIO(fr.png())).convert("RGB"))
    x, y = fr.board_xy
    assert tuple(got[y + 40, x + 60]) == (255, 0, 0)
    assert tuple(got[y + 40, x + 125]) != (255, 0, 0)


def test_board_anchors_move_into_frame_coordinates():
    st = _game()[0][0]
    b = _board(st)
    fr = compose(HeaderVM("g"), b, [])
    a = next(iter(sorted(b.anchors)))
    bx, by = fr.board_xy
    assert fr.anchors[a].bbox[0] == pytest.approx(b.anchors[a].bbox[0] + bx)
    assert fr.anchors[a].bbox[1] == pytest.approx(b.anchors[a].bbox[1] + by)

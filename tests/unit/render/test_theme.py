"""Theme colours, colour-blind seat check, heat scales."""

import itertools

import pytest

from bgrl.render import theme as T


def test_ciede2000_reference_pairs():
    assert T.ciede2000("#336699", "#336699") == 0.0
    # black vs white is ~100 in CIEDE2000
    assert T.ciede2000("#000000", "#ffffff") == pytest.approx(100.0, abs=0.5)
    # symmetric
    assert T.ciede2000("#d55e00", "#0072b2") == pytest.approx(T.ciede2000("#0072b2", "#d55e00"))


def test_seat_colors_pass_cvd_check():
    cols = T.seat_colors(T.CVD_SAFE_SEATS)
    for kind in (None, "deutan", "protan"):
        sim = cols if kind is None else [T.cvd_simulate(c, kind) for c in cols]
        for a, b in itertools.combinations(sim, 2):
            assert T.ciede2000(a, b) >= 20, (kind, a, b)
    allc = T.seat_colors(T.MAX_SEATS)
    assert len(set(allc)) == T.MAX_SEATS
    for a, b in itertools.combinations(allc, 2):            # normal vision: all 8
        assert T.ciede2000(a, b) >= 20
    for c in allc:
        assert T.ciede2000(c, T.PAPER) >= 20
    with pytest.raises(ValueError):
        T.seat_colors(9)


def test_heat_scales_documented_stops():
    for scale, stops in (("seq01", T.SEQ01), ("diverging", T.DIVERGING)):
        assert [T.heat_color(v, scale) for v in (0, 0.5, 1)] == list(stops)
    assert T.heat_color(-3, "seq01") == T.SEQ01[0]
    assert T.heat_color(7, "diverging") == T.DIVERGING[2]
    with pytest.raises(ValueError):
        T.heat_color(0.5, "rainbow")


def test_heat_fill_styles():
    """'fade': sqrt opacity, a floor, nothing under 1%; 'flat': one opacity."""
    assert T.heat_style() == "fade"
    for v in (0.0, 0.004, 0.3, 1.0):
        assert T.heat_fill(v, style="flat") == (T.heat_color(v), T.HEAT_ALPHA)
    assert T.heat_fill(0.0) is None and T.heat_fill(0.0099) is None
    assert T.heat_fill(0.01)[1] == T.HEAT_FLOOR
    assert T.heat_fill(0.25)[1] == pytest.approx(T.HEAT_ALPHA / 2, abs=1e-3)
    assert T.heat_fill(1.0) == (T.SEQ01[-1], T.HEAT_ALPHA)
    al = [T.heat_fill(v / 100)[1] for v in range(1, 101)]
    assert al == sorted(al)
    # diverging: strength is the distance from the neutral middle, both ways
    assert T.heat_fill(0.5, "diverging") is None and T.heat_fill(0.504, "diverging") is None
    assert T.heat_fill(0.0, "diverging") == (T.DIVERGING[0], T.HEAT_ALPHA)
    assert T.heat_fill(0.375, "diverging")[1] == T.heat_fill(0.625, "diverging")[1]
    with pytest.raises(ValueError):
        T.set_heat_style("glow")
    with pytest.raises(ValueError):
        T.heat_fill(0.5, style="glow")
    prev = T.set_heat_style("flat")
    try:
        assert prev == "fade" and T.heat_fill(0.0) == (T.SEQ01[0], T.HEAT_ALPHA)
    finally:
        T.set_heat_style(prev)

"""bgrl.core.hexgrid: layouts, the axial-array convention, tap masks,
lattice transforms and HexBoard.

The neighbour rule is checked against an INDEPENDENT oracle: hex centres
computed straight from each offset layout's drawing rule (no axial maths).
Two hexes are neighbours iff their centres are sqrt(3) apart (unit size)."""

import math
from collections import deque

import numpy as np
import pytest

from bgrl.core.errors import ConfigError
from bgrl.core import hexgrid as H

S3 = math.sqrt(3.0)


def centre(cell, layout):
    """Pixel centre of a unit hex, from the layout's own drawing rule."""
    a, b = cell
    if layout == "axial":                    # pointy-top axial (r, q)
        return S3 * (b + a / 2), 1.5 * a
    row, col = a, b
    if layout == "odd-r":
        return S3 * (col + 0.5 * (row & 1)), 1.5 * row
    if layout == "even-r":
        return S3 * (col - 0.5 * (row & 1)), 1.5 * row
    if layout == "odd-q":
        return 1.5 * col, S3 * (row + 0.5 * (col & 1))
    if layout == "even-q":
        return 1.5 * col, S3 * (row - 0.5 * (col & 1))
    if layout == "doubled-r":
        return S3 / 2 * col, 1.5 * row
    if layout == "doubled-q":
        return 1.5 * col, S3 / 2 * row
    raise AssertionError(layout)


def cells_of(layout, n=7):
    out = [(r, c) for r in range(-n, n) for c in range(-n, n)]
    if layout.startswith("doubled"):
        out = [x for x in out if (x[0] + x[1]) % 2 == 0]
    return out


@pytest.mark.parametrize("layout", H.LAYOUTS)
def test_round_trip_and_neighbours_match_geometry(layout):
    cells = cells_of(layout)
    for c in cells:
        assert H.from_axial(H.to_axial(c, layout), layout) == c
    ax = {c: H.to_axial(c, layout) for c in cells}
    assert len(set(ax.values())) == len(cells)
    for a in cells[::5]:
        xa, ya = centre(a, layout)
        for b in cells:
            xb, yb = centre(b, layout)
            geo = abs(math.hypot(xa - xb, ya - yb) - S3) < 1e-9
            assert geo == (ax[b] in H.neighbors(ax[a])), (layout, a, b)
            assert geo == (H.distance(ax[a], ax[b]) == 1)


def test_doubled_parity_is_checked():
    with pytest.raises(ConfigError, match="row \\+ col must be even"):
        H.to_axial((0, 1), "doubled-q")
    with pytest.raises(ConfigError, match="unknown hex layout"):
        H.to_axial((0, 0), "hexagonal")


def test_distance_is_bfs_distance():
    start = (0, 0)
    seen = {start: 0}
    todo = deque([start])
    while todo:
        h = todo.popleft()
        if seen[h] >= 5:
            continue
        for n in H.neighbors(h):
            if n not in seen:
                seen[n] = seen[h] + 1
                todo.append(n)
    for h, d in seen.items():
        assert H.distance(start, h) == d
    assert len(seen) == 3 * 5 * 6 + 1


def test_tap_mask_is_the_hex_disk():
    assert H.tap_mask(1).tolist() == [[True]]
    m3 = H.tap_mask(3)
    assert m3.sum() == 7 and not m3[0, 0] and not m3[2, 2] and m3[0, 2] and m3[2, 0]
    # k = 3 taps are exactly the cell and its six neighbours
    taps = {(i - 1, j - 1) for i, j in zip(*np.nonzero(m3))}
    assert taps == {(0, 0), *H.DIRECTIONS}
    for k in (3, 5, 7, 9):
        m, c = H.tap_mask(k), (k - 1) // 2
        assert m.sum() == 3 * c * c + 3 * c + 1
        for i in range(k):
            for j in range(k):
                assert m[i, j] == (H.distance((0, 0), (i - c, j - c)) <= c)
        assert (m == m[::-1, ::-1]).all()              # centrally symmetric


@pytest.mark.parametrize("bad", [(3, 3), [3, 3], (3,), 2, 0, -1, True, 3.0, "3"])
def test_tap_mask_takes_one_odd_int(bad):
    with pytest.raises(ConfigError):
        H.tap_mask(bad)


def test_transforms_are_the_12_lattice_symmetries():
    pts = [(r, q) for r in range(-3, 4) for q in range(-3, 4)]
    images = set()
    for rot, flip in H.TRANSFORMS:
        img = tuple(H.transform(p, rot, flip) for p in pts)
        images.add(img)
        for a in pts[::3]:
            for b in pts[::4]:
                assert H.distance(H.transform(a, rot, flip), H.transform(b, rot, flip)) \
                    == H.distance(a, b)
    assert len(images) == 12
    p = (2, -1)
    assert H.transform(p, 6) == p and H.transform(H.transform(p, 0, True), 0, True) == p
    # one rotation step moves each direction to the next one
    for i, d in enumerate(H.DIRECTIONS):
        assert H.transform(d, 1) == H.DIRECTIONS[(i + 1) % 6]


def memoir_board():
    return H.HexBoard([(r, c) for r in range(9) for c in range(13 if r % 2 == 0 else 12)],
                      "odd-r")


def test_board_with_alternating_row_lengths():
    b = memoir_board()
    assert len(b) == 113 and b.shape == (9, 17) and b.on_board_mask().sum() == 113
    # a 180-degree turn (the other side's view) maps the board onto itself
    autos = {(rot, flip) for rot, flip, _ in b.automorphisms()}
    assert (0, False) in autos and (3, False) in autos
    # neighbours agree with the offset geometry oracle
    for i, c in enumerate(b.cells):
        geo = {j for j, d in enumerate(b.cells)
               if abs(math.dist(centre(c, "odd-r"), centre(d, "odd-r")) - S3) < 1e-9}
        assert set(b.neighbors(i)) == geo


def test_hexagon_board_has_all_12_symmetries_and_maps_are_consistent():
    b = H.HexBoard(H.disk(2))
    assert len(b) == 19 and b.shape == (5, 5)
    autos = b.automorphisms()
    assert len(autos) == 12 and autos[0][0:2] == (0, False)
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(19, 3))
    arr = b.to_array(rows)
    assert np.array_equal(b.from_array(arr), rows)
    assert (arr[~b.on_board_mask()] == 0).all()
    adj = b.adjacency()
    assert (adj == adj.T).all() and adj.sum() == 2 * 42
    for _, _, perm in autos:
        assert np.array_equal(adj[np.ix_(perm, perm)], adj)    # adjacency preserved
        moved = b.permute_array(arr, perm)
        fmap = b.flat_map(perm)
        flat_src, flat_dst = arr.reshape(25, 3), moved.reshape(25, 3)
        on = fmap >= 0
        assert np.array_equal(flat_dst[fmap[on]], flat_src[on])
        assert (fmap[~b.on_board_mask().reshape(-1)] == -1).all()


def test_transformed_board_keeps_ids_and_adjacency():
    b = memoir_board()
    for rot, flip in H.TRANSFORMS:
        t = b.transformed(rot, flip)
        assert len(t) == len(b) and t.layout == "odd-r"
        assert np.array_equal(t.adjacency(), b.adjacency())
        assert t.on_board_mask().sum() == 113
    # one fixed array for several orientations
    big = max(max(b.transformed(r, f).shape) for r, f in H.TRANSFORMS)
    for rot, flip in H.TRANSFORMS:
        assert b.transformed(rot, flip, shape=(big, big)).shape == (big, big)


def test_board_errors_and_lookups():
    with pytest.raises(ConfigError, match="duplicates"):
        H.HexBoard([(0, 0), (0, 0)])
    with pytest.raises(ConfigError, match="at least"):
        H.HexBoard([(0, 0), (2, 3)], shape=(2, 2))
    b = H.HexBoard([(0, 0), (0, 1), (1, 0)], "odd-q")
    assert b.index((0, 1)) == tuple(b.rc[1]) and b.id_of((1, 0)) == 2
    i, j = b.index((1, 0))
    assert b.id_at(i, j) == 2
    assert sum(b.id_at(i, j) is None for i in range(b.shape[0])
               for j in range(b.shape[1])) == b.shape[0] * b.shape[1] - 3
    assert list(b.flat_index()) == [int(i) * b.shape[1] + int(j) for i, j in b.rc]

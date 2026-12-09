"""Hex-grid helpers (numpy only).

ONE CONVENTION, SHARED WITH THE MODEL. Every hex board is stored for the
network in an AXIAL ARRAY: a 2-D array indexed (i, j) = (r - r0, q - q0) in
which the six neighbours of every cell are the same six offsets, with no
row or column parity:

        (0, +1)  (+1, 0)  (+1, -1)  (0, -1)  (-1, 0)  (-1, +1)

So the two corners (+1, +1) and (-1, -1) of a 3 x 3 window are NOT
neighbours. `tap_mask(k)` is the hex disk of radius (k - 1) // 2 in this
frame, and `bgrl.nn.builders.HexConv2d` imports it from here, so the
coordinate system and the kernel can never disagree. Pointy-top and flat-top boards both map onto it:
pick the layout your coordinates are in and convert with `to_axial`.

COORDINATES. Axial (r, q); cube (x, y, z) = (q, -q - r, r). Offset layouts
(names as on redblobgames.com, coordinates given as (row, col)):

    "axial"      already (r, q)
    "odd-r"      pointy-top, odd rows shoved right
    "even-r"     pointy-top, even rows shoved right
    "odd-q"      flat-top, odd columns shoved down
    "even-q"     flat-top, even columns shoved down
    "doubled-r"  pointy-top, doubled columns, row + col even
    "doubled-q"  flat-top, doubled rows, row + col even
                 (a transcription with row + col ODD: add 1 to row first)

BOARDS. `HexBoard(cells, layout)` places a set of hexes in the smallest
axial array that holds them (or a given larger shape, e.g. one array for
several mirrored or different maps). Cell ids are the order you passed.
It gives the array index of each hex, the on-board mask (feed it to the
trunk as a `cellmask:<grid>` tensor), neighbours and adjacency, scatter /
gather between per-hex rows and the array, the 12 lattice transforms
(rotations and reflections) as new boards with the SAME cell ids, and the
transforms that map the board onto itself (exact symmetries for
`encoder.symmetries`).

Ragged batches: arrays of different boards can share a batch when their
grid axes are named (AxisSpec); collate pads at the bottom / right and the
trunk masks the padding, the cell mask covers off-board cells inside each
item's array.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from bgrl.core.errors import ConfigError

Hex = tuple[int, int]

DIRECTIONS: tuple[Hex, ...] = ((0, 1), (1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1))
"""The six axial (dr, dq) neighbour offsets in angular order (60 degrees
apart; rotate(d, 1) is the next one)."""

LAYOUTS = ("axial", "odd-r", "even-r", "odd-q", "even-q", "doubled-r", "doubled-q")

TRANSFORMS: tuple[tuple[int, bool], ...] = tuple((rot, flip) for flip in (False, True)
                                                 for rot in range(6))
"""All 12 lattice symmetries as (rot, flip): rotate by rot * 60 degrees
after an optional reflection. (0, False) is the identity."""


# --------------------------------------------------------------------------
# coordinates

def _pair(cell: Sequence[int]) -> Hex:
    a, b = cell
    return int(a), int(b)


def to_axial(cell: Sequence[int], layout: str = "axial") -> Hex:
    """A hex in `layout` coordinates -> axial (r, q). Offset layouts take
    (row, col)."""
    a, b = _pair(cell)
    if layout == "axial":
        return a, b
    row, col = a, b
    if layout == "odd-r":
        return row, col - (row - (row & 1)) // 2
    if layout == "even-r":
        return row, col - (row + (row & 1)) // 2
    if layout == "odd-q":
        return row - (col - (col & 1)) // 2, col
    if layout == "even-q":
        return row - (col + (col & 1)) // 2, col
    if layout in ("doubled-r", "doubled-q"):
        if (row + col) % 2:
            raise ConfigError(f"{layout} hex {cell}: row + col must be even (for an odd-"
                              f"parity transcription add 1 to the row first)")
        return (row, (col - row) // 2) if layout == "doubled-r" else ((row - col) // 2, col)
    raise ConfigError(f"unknown hex layout {layout!r}; one of {LAYOUTS}")


def from_axial(rq: Sequence[int], layout: str = "axial") -> Hex:
    """Axial (r, q) -> `layout` coordinates (inverse of to_axial)."""
    r, q = _pair(rq)
    if layout == "axial":
        return r, q
    if layout == "odd-r":
        return r, q + (r - (r & 1)) // 2
    if layout == "even-r":
        return r, q + (r + (r & 1)) // 2
    if layout == "odd-q":
        return r + (q - (q & 1)) // 2, q
    if layout == "even-q":
        return r + (q + (q & 1)) // 2, q
    if layout == "doubled-r":
        return r, 2 * q + r
    if layout == "doubled-q":
        return 2 * r + q, q
    raise ConfigError(f"unknown hex layout {layout!r}; one of {LAYOUTS}")


def to_cube(rq: Sequence[int]) -> tuple[int, int, int]:
    r, q = _pair(rq)
    return q, -q - r, r


def from_cube(xyz: Sequence[int]) -> Hex:
    x, y, z = (int(v) for v in xyz)
    if x + y + z:
        raise ConfigError(f"cube coordinates {tuple(xyz)} do not sum to 0")
    return z, x


def distance(a: Sequence[int], b: Sequence[int]) -> int:
    """Hex (straight-line) distance between two AXIAL hexes."""
    (r1, q1), (r2, q2) = _pair(a), _pair(b)
    dr, dq = r1 - r2, q1 - q2
    return (abs(dr) + abs(dq) + abs(dr + dq)) // 2


def neighbors(rq: Sequence[int]) -> list[Hex]:
    """The six axial neighbours (unclipped), in DIRECTIONS order."""
    r, q = _pair(rq)
    return [(r + dr, q + dq) for dr, dq in DIRECTIONS]


def disk(radius: int) -> list[Hex]:
    """Axial offsets (dr, dq) within `radius` of the origin, row-major."""
    k = int(radius)
    if k < 0:
        raise ConfigError(f"disk radius must be >= 0, got {radius!r}")
    return [(dr, dq) for dr in range(-k, k + 1) for dq in range(-k, k + 1)
            if abs(dr + dq) <= k]


def tap_mask(kernel_size: int) -> np.ndarray:
    """(k, k) bool: True on the taps of a hex convolution with kernel size k,
    i.e. the hex disk of radius (k - 1) // 2 in the axial array (k = 3:
    7 of 9 taps, corners (+1, +1) and (-1, -1) dead; k = 5: 19 of 25).

    Takes ONE odd int. A rectangular (kh, kw) kernel has no hex meaning,
    so a tuple / list is refused rather than silently squared."""
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, (int, np.integer)):
        raise ConfigError(f"a hex kernel size is a single odd int (the hex disk of radius "
                          f"(k - 1) // 2), got {kernel_size!r}; rectangular (kh, kw) "
                          f"kernels have no hex meaning")
    k = int(kernel_size)
    if k < 1 or k % 2 != 1:
        raise ConfigError(f"a hex kernel size must be odd and >= 1, got {k}")
    c = (k - 1) // 2
    m = np.zeros((k, k), dtype=bool)
    for dr, dq in disk(c):
        m[dr + c, dq + c] = True
    return m


def transform(rq: Sequence[int], rot: int = 0, flip: bool = False) -> Hex:
    """Apply a lattice symmetry to an AXIAL hex about the origin: reflect
    (swap cube x and z, i.e. (r, q) -> (q, r)) if `flip`, then rotate by
    rot * 60 degrees (cube (x, y, z) -> (-z, -x, -y) per step)."""
    x, y, z = to_cube(rq)
    if flip:
        x, z = z, x
    for _ in range(int(rot) % 6):
        x, y, z = -z, -x, -y
    return z, x


# --------------------------------------------------------------------------
# boards

class HexBoard:
    """A set of hexes placed in an axial array (see the module docstring).

    cells: hexes in `layout` coordinates; cell id = position in this list.
    shape: (H, W) of the array; default the bounding box. A larger shape
    leaves padding at the bottom / right (several boards in one array).
    origin: the axial (r0, q0) at array index (0, 0); default the minimum
    r and q over the cells."""

    def __init__(self, cells: Iterable[Sequence[int]], layout: str = "axial",
                 shape: Sequence[int] | None = None, origin: Sequence[int] | None = None):
        if layout not in LAYOUTS:
            raise ConfigError(f"unknown hex layout {layout!r}; one of {LAYOUTS}")
        self.layout = layout
        self.cells: tuple[Hex, ...] = tuple(_pair(c) for c in cells)
        if not self.cells:
            raise ConfigError("a HexBoard needs at least one hex")
        self.axial: tuple[Hex, ...] = tuple(to_axial(c, layout) for c in self.cells)
        if len(set(self.axial)) != len(self.axial):
            raise ConfigError("HexBoard cells contain duplicates")
        ax = np.asarray(self.axial, dtype=np.int64)
        lo = ax.min(axis=0)
        self.origin: Hex = _pair(origin) if origin is not None else (int(lo[0]), int(lo[1]))
        rc = ax - np.asarray(self.origin)
        need = rc.max(axis=0) + 1
        if shape is None:
            shape = (int(need[0]), int(need[1]))
        self.shape: tuple[int, int] = _pair(shape)
        if (rc < 0).any() or need[0] > self.shape[0] or need[1] > self.shape[1]:
            raise ConfigError(f"HexBoard needs an axial array of at least "
                              f"{(int(need[0]), int(need[1]))} from origin {self.origin}, "
                              f"got shape {self.shape}")
        self.rc = rc                                          # (n, 2) array index per id
        self._id_of_axial = {a: i for i, a in enumerate(self.axial)}
        self._id_of_cell = {c: i for i, c in enumerate(self.cells)}

    def __len__(self) -> int:
        return len(self.cells)

    def __repr__(self) -> str:
        return f"HexBoard({len(self)} hexes, layout={self.layout!r}, shape={self.shape})"

    # ---- lookup
    def id_of(self, cell: Sequence[int]) -> int:
        """Cell id of a hex given in the board's layout (KeyError if off-board)."""
        return self._id_of_cell[_pair(cell)]

    def index(self, cell: Sequence[int]) -> Hex:
        """Array index (i, j) of an on-board hex given in the board's layout."""
        i, j = self.rc[self.id_of(cell)]
        return int(i), int(j)

    def id_at(self, i: int, j: int) -> int | None:
        """Cell id at array index (i, j), or None for padding."""
        return self._id_of_axial.get((int(i) + self.origin[0], int(j) + self.origin[1]))

    def flat_index(self) -> np.ndarray:
        """(n,) int: i * W + j per cell id (grid-head flat cell of each hex)."""
        return self.rc[:, 0] * self.shape[1] + self.rc[:, 1]

    def on_board_mask(self) -> np.ndarray:
        """(H, W) bool, True on the board's hexes."""
        m = np.zeros(self.shape, dtype=bool)
        m[self.rc[:, 0], self.rc[:, 1]] = True
        return m

    # ---- geometry
    def neighbors(self, cell_id: int) -> list[int]:
        """On-board neighbour ids of a cell id, in DIRECTIONS order."""
        return [n for n in (self._id_of_axial.get(a) for a in neighbors(self.axial[cell_id]))
                if n is not None]

    def adjacency(self) -> np.ndarray:
        """(n, n) bool hex adjacency (e.g. a relation:<hex>-><hex> tensor)."""
        a = np.zeros((len(self), len(self)), dtype=bool)
        for i in range(len(self)):
            a[i, self.neighbors(i)] = True
        return a

    def distance(self, a: int, b: int) -> int:
        """Hex distance between two cell ids (straight line, not path)."""
        return distance(self.axial[a], self.axial[b])

    # ---- data
    def to_array(self, values: np.ndarray, fill: float = 0) -> np.ndarray:
        """(n, ...) per-hex rows -> (H, W, ...) array, `fill` off-board."""
        v = np.asarray(values)
        if v.shape[:1] != (len(self),):
            raise ConfigError(f"to_array: values have {v.shape[:1]} rows, the board "
                              f"{len(self)} hexes")
        out = np.full(self.shape + v.shape[1:], fill, dtype=v.dtype)
        out[self.rc[:, 0], self.rc[:, 1]] = v
        return out

    def from_array(self, arr: np.ndarray) -> np.ndarray:
        """(H, W, ...) array -> (n, ...) per-hex rows (inverse of to_array)."""
        a = np.asarray(arr)
        if a.shape[:2] != self.shape:
            raise ConfigError(f"from_array: array is {a.shape[:2]}, the board {self.shape}")
        return a[self.rc[:, 0], self.rc[:, 1]]

    # ---- symmetries
    def transformed(self, rot: int = 0, flip: bool = False,
                    shape: Sequence[int] | None = None) -> HexBoard:
        """The board under a lattice transform, re-placed at the top-left
        of its array (or of `shape`). Cell id k of the result is the image
        of cell id k here, so per-hex data carries over unchanged:
        `new.to_array(rows)` is the transformed array. Coordinates stay in
        the board's layout."""
        img = [transform(a, rot, flip) for a in self.axial]
        return HexBoard((from_axial(a, self.layout) for a in img), self.layout, shape=shape)

    def automorphisms(self) -> list[tuple[int, bool, np.ndarray]]:
        """Lattice transforms that map the board onto ITSELF (up to
        translation): [(rot, flip, perm)], identity first, with perm[k] =
        the id of the image of cell k. These are exact symmetries of the
        geometry; whether they are symmetries of the GAME (terrain,
        directional features, seats) is the game's call."""
        out = []
        base = min(self.axial)
        for rot, flip in TRANSFORMS:
            img = [transform(a, rot, flip) for a in self.axial]
            lo = min(img)
            t = (base[0] - lo[0], base[1] - lo[1])
            ids = [self._id_of_axial.get((r + t[0], q + t[1])) for r, q in img]
            if all(i is not None for i in ids):
                out.append((rot, flip, np.asarray(ids, dtype=np.int64)))
        return out

    def permute_array(self, arr: np.ndarray, perm: np.ndarray, fill: float = 0) -> np.ndarray:
        """Move each hex's data to its image under an automorphism: out at
        hex perm[k] = arr at hex k. (H, W, ...) in, (H, W, ...) out; off-board
        cells get `fill`."""
        rows = self.from_array(arr)
        moved = np.empty_like(rows)
        moved[np.asarray(perm)] = rows
        return self.to_array(moved, fill=fill)

    def flat_map(self, perm: np.ndarray) -> np.ndarray:
        """(H * W,) int: the array-flat index of each cell's image under an
        automorphism, -1 off-board (for a grid head's cell_fn)."""
        out = np.full(self.shape[0] * self.shape[1], -1, dtype=np.int64)
        flat = self.flat_index()
        out[flat] = flat[np.asarray(perm)]
        return out


__all__ = ["DIRECTIONS", "LAYOUTS", "TRANSFORMS", "HexBoard", "disk", "distance",
           "from_axial", "from_cube", "neighbors", "tap_mask", "to_axial", "to_cube",
           "transform"]

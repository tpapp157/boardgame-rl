"""Tournament designs: ladder + chords + anchors, N-player tables, multiset
compositions and balanced rotations, design diagnostics, and the plan.
Entrants are CANONICAL ids ("run/<step>", "bot:<name>", "external:...").

WHY SPARSE. The cost of a tournament is
dominated by placing a pairing or table, not by the games inside it, so the
design is an incremental scaffold: a LOCAL LADDER (each checkpoint vs its k
step-order predecessors -- the near-parity contrast the strength plot is
read for), LONG-RANGE CHORDS (random older opponents keep the graph an
expander, so contrast error does not grow with the archive), and ANCHOR
COVERAGE (each anchor plays every `anchor_every`-th spine entrant). Every
spine entrant's edges point backward in step order and its rng is seeded by
(seed, run, index), so a longer archive only ADDS edges.

N-player tables (build_tables) generalise the SHAPE of build_pairs; they are
a coverage heuristic, not a Fisher-information optimum. resistance_se is
exact for 2-player designs and an optimistic heuristic for table edges.
The ratings' connectivity and null audits certify a played tournament.

numpy only.
"""

from __future__ import annotations

import math
import zlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations, permutations
from typing import Any

import numpy as np

from bgrl.core.errors import ConfigError
from bgrl.core.io import atomic_write_json
from bgrl.eval.ratings import ELO_PER_NAT, step_of

ANCHOR_EVERY = 4
PLAN_VERSION = 1

__all__ = [
    "ANCHOR_EVERY", "spine_and_anchors", "canonical_pair", "build_pairs",
    "build_tables", "edges_from_tables", "components", "resistance_se",
    "triangles", "games_to_match", "report", "Composition", "n_arrangements",
    "rotations", "Plan", "plan",
]


# =============================================================================
# SPINE AND ANCHORS
# =============================================================================
def _id_key(e: str) -> tuple:
    rs = step_of(e)
    return (1, rs[0], rs[1], "") if rs is not None else (0, "", 0, e)


def spine_and_anchors(entrants: Iterable[str], anchors: Iterable[str] = ()
                      ) -> tuple[dict[str, list[str]], list[str]]:
    """({run: [checkpoint ids in step order]}, sorted anchors).

    An entrant is a spine checkpoint when it parses as 'run/<step>' and is
    not named an anchor; everything else (bots, external, pinned
    checkpoints listed in `anchors`) is an anchor. Every listed anchor is
    included, whether or not it is also in `entrants`."""
    anchor_set = {str(a) for a in anchors}
    spines: dict[str, list[tuple[int, str]]] = {}
    out_anchors = set()
    for e in sorted({str(x) for x in entrants} | anchor_set):
        rs = step_of(e)
        if rs is None or e in anchor_set:
            out_anchors.add(e)
        else:
            spines.setdefault(rs[0], []).append((rs[1], e))
    spine = {run: [e for _s, e in sorted(v)] for run, v in sorted(spines.items())}
    return spine, sorted(out_anchors, key=_id_key)


def canonical_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if _id_key(a) <= _id_key(b) else (b, a)


def _every(anchor: str, anchor_every: int | Mapping[str, int]) -> int:
    if isinstance(anchor_every, Mapping):
        return int(anchor_every.get(anchor, anchor_every.get("*", ANCHOR_EVERY)))
    return int(anchor_every)


# =============================================================================
# PAIRS AND TABLES
# =============================================================================
def build_pairs(entrants: Iterable[str], anchors: Iterable[str] = (), *, k: int = 2,
                chords: int = 1, anchor_every: int | Mapping[str, int] = ANCHOR_EVERY,
                band: Sequence[str] = (), seed: int = 0,
                existing: Iterable[tuple[str, str]] = ()) -> list[tuple[str, str]]:
    """2-player pairings (canonical, sorted) still to play.

    Per run spine: each checkpoint vs its k predecessors, `chords` random
    older ones, and every `band` checkpoint of that run older than it.
    Anchors play each other and every `anchor_every`-th checkpoint of every
    spine (int, or {anchor: n, '*': default}; 0 disables). `existing` pairs
    are subtracted."""
    entrants = list(entrants)
    spines, anchor_list = spine_and_anchors(entrants, anchors)
    band = set(band)
    pairs: set[tuple[str, str]] = set()

    def add(a: str, b: str) -> None:
        if a != b:
            pairs.add(canonical_pair(a, b))

    for run, spine in spines.items():
        run_key = zlib.crc32(run.encode())
        for t, agent in enumerate(spine):
            rng = np.random.default_rng([seed, run_key, t])
            for o in range(1, k + 1):
                if t - o >= 0:
                    add(agent, spine[t - o])
            older = list(range(max(0, t - k)))
            if older and chords > 0:
                for j in rng.choice(older, size=min(chords, len(older)), replace=False):
                    add(agent, spine[int(j)])
            for h in spine[:t]:
                if h in band:
                    add(agent, h)

    for ai, anc in enumerate(anchor_list):
        for other in anchor_list[ai + 1:]:
            add(anc, other)
        every = _every(anc, anchor_every)
        if every > 0:
            for spine in spines.values():
                for j in range(0, len(spine), every):
                    add(anc, spine[j])

    have = {canonical_pair(a, b) for a, b in existing}
    return sorted(pairs - have, key=lambda e: (_id_key(e[0]), _id_key(e[1])))


def build_tables(entrants: Iterable[str], n: int, anchors: Iterable[str] = (), *,
                 k: int = 2, anchor_every: int = ANCHOR_EVERY, seed: int = 0,
                 existing: Iterable[Iterable[str]] = ()) -> list[tuple[str, ...]]:
    """N-player tables (n >= 3) of DISTINCT entrants, one per spine checkpoint:
    the checkpoint, up to k predecessors, random older chords to fill, an
    anchor substituted every `anchor_every`-th checkpoint (cycling through the
    anchors), topped up with anchors if still short; skipped if it cannot
    seat n distinct entrants (multi-copy tables are named explicitly as
    compositions, never produced as padding). Tables already in `existing`
    (as sets) are skipped."""
    if n < 3:
        raise ConfigError("build_tables is for n >= 3 (use build_pairs)",
                          context={"n": n})
    entrants = list(entrants)
    spines, anchor_list = spine_and_anchors(entrants, anchors)
    seen = {frozenset(e) for e in existing}
    tables = []
    for run, spine in spines.items():
        run_key = zlib.crc32(run.encode())
        for t, agent in enumerate(spine):
            rng = np.random.default_rng([seed, n, run_key, t])
            seats = [agent] + [spine[t - o] for o in range(1, k + 1) if t - o >= 0][:n - 1]
            older = [spine[j] for j in range(max(0, t - k)) if spine[j] not in seats]
            need = n - len(seats)
            if need > 0 and older:
                take = rng.choice(len(older), size=min(need, len(older)), replace=False)
                seats += [older[int(i)] for i in take]
            if anchor_every and anchor_list and t % anchor_every == 0:
                anc = anchor_list[(t // anchor_every) % len(anchor_list)]
                if anc not in seats:
                    if len(seats) >= n:
                        seats[-1] = anc
                    else:
                        seats.append(anc)
            for anc in anchor_list:
                if len(seats) >= n:
                    break
                if anc not in seats:
                    seats.append(anc)
            if len(seats) < n or len(set(seats)) < n:
                continue
            tb = tuple(seats[:n])
            if frozenset(tb) in seen:
                continue
            seen.add(frozenset(tb))
            tables.append(tb)
    return sorted(tables, key=lambda tb: tuple(_id_key(x) for x in tb))


# =============================================================================
# DIAGNOSTICS (run before spending compute on a design)
# =============================================================================
def edges_from_tables(tables: Iterable[Iterable[str]]) -> list[tuple[str, str]]:
    """Pairwise co-occurrence edges of N-player tables (identity on pairs)."""
    edges = set()
    for tb in tables:
        for a, b in combinations(sorted(set(tb)), 2):
            edges.add(canonical_pair(a, b))
    return sorted(edges, key=lambda e: (_id_key(e[0]), _id_key(e[1])))


def components(ids: Sequence[str], pairs: Iterable[tuple[str, str]]) -> list[int]:
    idx = {e: i for i, e in enumerate(ids)}
    parent = list(range(len(ids)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        if a in idx and b in idx and a != b:
            ra, rb = find(idx[a]), find(idx[b])
            if ra != rb:
                parent[ra] = rb
    return [find(i) for i in range(len(ids))]


def resistance_se(ids: Sequence[str], pairs: Iterable[tuple[str, str]],
                  n_games: int | Mapping[tuple[str, str], int],
                  win_rate: Mapping[tuple[str, str], float] | None = None,
                  draw_rate: Mapping[tuple[str, str], float] | None = None
                  ) -> np.ndarray:
    """Predicted SE (Elo) of every pairwise rating difference under
    Bradley-Terry: its Fisher information is a weighted graph Laplacian, and
    a contrast's variance is the effective resistance between its nodes.
    Exact for 2-player designs; for table edges an optimistic heuristic.
    win_rate[(a, b)] = a's score rate vs b (default 0.5);
    inf across components, 0 on the diagonal."""
    ids = list(ids)
    pairs = list(pairs)
    idx = {e: i for i, e in enumerate(ids)}
    n = len(ids)
    L = np.zeros((n, n))
    for a, b in pairs:
        if a not in idx or b not in idx or a == b:
            continue
        i, j = idx[a], idx[b]
        p = 0.5
        if win_rate is not None:
            v = win_rate.get((a, b))
            if v is None and (b, a) in win_rate:
                v = 1.0 - win_rate[(b, a)]
            if v is not None and np.isfinite(v):
                p = float(np.clip(v, 1e-3, 1 - 1e-3))
        d = 0.0
        if draw_rate is not None:
            v = draw_rate.get((a, b), draw_rate.get((b, a)))
            if v is not None and np.isfinite(v):
                d = float(np.clip(v, 0.0, 2.0 * min(p, 1.0 - p)))
        g = (n_games.get((a, b), n_games.get((b, a), 0))
             if isinstance(n_games, Mapping) else n_games)
        pq = p * (1.0 - p)
        w = g * pq * pq / max(pq - d / 4.0, 1e-12)
        L[i, i] += w
        L[j, j] += w
        L[i, j] -= w
        L[j, i] -= w
    Lp = np.linalg.pinv(L)
    dg = np.diag(Lp)
    se = ELO_PER_NAT * np.sqrt(np.maximum(dg[:, None] + dg[None, :] - 2 * Lp, 0.0))
    comp = components(ids, pairs)
    se[~np.equal.outer(comp, comp)] = np.inf
    np.fill_diagonal(se, 0.0)
    return se


def triangles(ids: Sequence[str], pairs: Iterable[tuple[str, str]]) -> int:
    """Closed triangles in the comparison graph (the 3-cycle audit population)."""
    idx = {e: i for i, e in enumerate(ids)}
    adj: dict[int, set[int]] = {i: set() for i in range(len(ids))}
    for a, b in pairs:
        if a in idx and b in idx and a != b:
            adj[idx[a]].add(idx[b])
            adj[idx[b]].add(idx[a])
    return sum(len(adj[i] & adj[j]) for i in adj for j in adj[i] if i < j) // 3


def _adjacent(ids: Sequence[str], anchors: Iterable[str]) -> list[tuple[str, str]]:
    spines, _ = spine_and_anchors(ids, anchors)
    return [(s[t], s[t + 1]) for s in spines.values() for t in range(len(s) - 1)]


def games_to_match(ids: Sequence[str], pairs: Sequence[tuple[str, str]],
                   reference_pairs: Sequence[tuple[str, str]], n_games: int = 100,
                   *, anchors: Iterable[str] = (), contrast: str = "adjacent",
                   win_rate: Mapping[tuple[str, str], float] | None = None) -> float:
    """Games per pairing for `pairs` to match `reference_pairs` (usually the
    round robin at n_games) on the median SE of the contrast ('adjacent'
    spine pairs, or 'all')."""
    ids = list(ids)
    idx = {e: i for i, e in enumerate(ids)}
    adj = _adjacent(ids, anchors) if contrast == "adjacent" else []

    def stat(pp: Sequence[tuple[str, str]]) -> float:
        se = resistance_se(ids, pp, n_games, win_rate)
        if adj:
            v = np.array([se[idx[a], idx[b]] for a, b in adj])
        else:
            v = se[np.triu_indices(len(ids), 1)]
        v = v[np.isfinite(v)]
        return float(np.median(v)) if len(v) else math.inf

    s_d, s_r = stat(pairs), stat(reference_pairs)
    if not math.isfinite(s_d):
        return math.inf
    return n_games * (s_d / s_r) ** 2 if s_r > 0 else math.inf


def report(ids: Sequence[str], design: Sequence[Sequence[str]], n_games: int,
           anchors: Iterable[str] = ()) -> dict[str, Any]:
    """Design verdict as a dict: cost, connectivity, degrees, triangles,
    contrast SEs (pairwise heuristic when any unit has > 2 seats)."""
    ids = list(ids)
    anchors = list(anchors)
    units = [tuple(u) for u in design]
    is_tables = any(len(u) > 2 for u in units)
    pairs = edges_from_tables(units)
    se = resistance_se(ids, pairs, n_games)
    comp = components(ids, pairs)
    deg = Counter()
    for a, b in pairs:
        deg[a] += 1
        deg[b] += 1
    degs = [deg[e] for e in ids]
    fin = se[np.triu_indices(len(ids), 1)]
    fin = fin[np.isfinite(fin)]
    adj = [se[ids.index(a), ids.index(b)] for a, b in _adjacent(ids, anchors)]
    spines, anchor_list = spine_and_anchors(ids, anchors)
    return {
        "entrants": len(ids), "spine": sum(len(s) for s in spines.values()),
        "anchors": anchor_list, "units": len(units),
        "unit": "tables" if is_tables else "pairings",
        "round_robin_pairs": len(ids) * (len(ids) - 1) // 2,
        "components": len(set(comp)), "connected": len(set(comp)) == 1,
        "degree": {"min": min(degs, default=0), "median": float(np.median(degs)) if degs else 0.0,
                   "max": max(degs, default=0)},
        "triangles": triangles(ids, pairs),
        "se_heuristic": is_tables,
        "contrast_se": {"median": float(np.median(fin)) if len(fin) else None,
                        "worst": float(fin.max()) if len(fin) else None},
        "adjacent_se": {"median": float(np.median(adj)) if adj else None,
                        "worst": float(np.max(adj)) if adj else None},
    }


# =============================================================================
# COMPOSITIONS AND ROTATIONS
# =============================================================================
@dataclass(frozen=True)
class Composition:
    """A table multiset: ((entrant, copies), ...) sorted by entrant id."""

    counts: tuple[tuple[str, int], ...]

    @classmethod
    def of(cls, spec: Mapping[str, int] | Iterable[str]) -> "Composition":
        c = Counter(spec) if not isinstance(spec, Mapping) else Counter(dict(spec))
        if any(v <= 0 for v in c.values()) or not c:
            raise ConfigError("composition counts must be positive",
                              context={"counts": dict(c)})
        return cls(tuple(sorted(((str(k), int(v)) for k, v in c.items()),
                                key=lambda kv: _id_key(kv[0]))))

    @property
    def n_seats(self) -> int:
        return sum(c for _e, c in self.counts)

    @property
    def multi_copy(self) -> bool:
        return any(c > 1 for _e, c in self.counts)

    def as_dict(self) -> dict[str, int]:
        return dict(self.counts)

    def canonical(self) -> tuple[str, ...]:
        return tuple(e for e, c in self.counts for _ in range(c))


def n_arrangements(comp: Composition) -> int:
    """Distinct seat arrangements: N! / prod(c_i!)."""
    out = math.factorial(comp.n_seats)
    for _e, c in comp.counts:
        out //= math.factorial(c)
    return out


def _cyclic(arr: tuple[str, ...]) -> list[tuple[str, ...]]:
    """seat i <- arr[(i - rot) % n], rot = 0..n-1."""
    n = len(arr)
    return [tuple(arr[(i - rot) % n] for i in range(n)) for rot in range(n)]


def rotations(comp: Composition, n_seats: int | None = None,
              max_rotations: int = 120) -> list[tuple[str, ...]]:
    """Seat arrangements (seat -> entrant) to play for one composition.

    All distinct arrangements (lexicographic) when there are at most
    max_rotations of them; otherwise a BALANCED subset: blocks of the N
    cyclic rotations of canonical orders, so each entrant sits in each seat
    exactly copies times per block. Blocks = max(1, max_rotations // N) --
    a max_rotations below N is raised to one full block, since a partial
    block would break the seat balance."""
    n = comp.n_seats
    if n_seats is not None and n_seats != n:
        raise ConfigError("composition does not fill the table",
                          context={"n_seats": n_seats, "copies": n})
    if n_arrangements(comp) <= max_rotations:
        return sorted(set(permutations(comp.canonical())), key=lambda a: [_id_key(x) for x in a])
    want = max(1, max_rotations // n)
    out: list[tuple[str, ...]] = []
    used: set[tuple[str, ...]] = set()
    base = comp.canonical()
    for arr in _ordered_arrangements(base):
        if len(out) >= want * n:
            break
        if arr in used:
            continue
        block = _cyclic(arr)
        if any(b in used for b in block):
            continue
        used.update(block)
        out.extend(block)
    return out


def _ordered_arrangements(base: tuple[str, ...]):
    """Distinct arrangements of a multiset, lexicographic, lazily."""
    items = sorted(Counter(base).items(), key=lambda kv: _id_key(kv[0]))
    n = len(base)
    names = [k for k, _ in items]
    left = [c for _, c in items]
    cur: list[str] = []

    def rec():
        if len(cur) == n:
            yield tuple(cur)
            return
        for i, nm in enumerate(names):
            if left[i]:
                left[i] -= 1
                cur.append(nm)
                yield from rec()
                cur.pop()
                left[i] += 1

    yield from rec()


# =============================================================================
# PLAN (written to eval/<study>/plan.json)
# =============================================================================
@dataclass(frozen=True)
class Plan:
    """A JSON-serialisable tournament design. cells[i] = {cell, composition,
    spec, spec_family, num_players, games_per_cell, rotations, seed_key}:
    every rotation x games_per_cell is played; seed_key = [crc32(study),
    cell] is extended by game_in_cell (eval.tournament, SEEDING)."""

    study: str
    entrants: tuple[str, ...]
    anchors: tuple[str, ...]
    cells: tuple[dict, ...]
    params: dict = field(default_factory=dict)
    v: int = PLAN_VERSION

    def to_json(self) -> dict[str, Any]:
        return {"v": self.v, "study": self.study, "entrants": list(self.entrants),
                "anchors": list(self.anchors), "params": dict(self.params),
                "cells": [dict(c) for c in self.cells]}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "Plan":
        if d.get("v") != PLAN_VERSION:
            raise ConfigError("unknown plan version", context={"v": d.get("v")})
        return cls(study=d["study"], entrants=tuple(d["entrants"]),
                   anchors=tuple(d["anchors"]), cells=tuple(d["cells"]),
                   params=dict(d.get("params", {})))

    def write(self, path) -> None:
        atomic_write_json(path, self.to_json())

    @property
    def n_games(self) -> int:
        return sum(len(c["rotations"]) * c["games_per_cell"] for c in self.cells)


def _spec_players(spec: Mapping[str, Any]) -> int:
    return int(spec.get("num_players", 2))


def plan(entrants: Sequence[str], anchors: Sequence[str],
         specs_by_family: Mapping[str, Sequence[Mapping[str, Any]]],
         games_per_cell: int | Mapping[int, int],
         family_weights: Mapping[str, float] | None = None,
         table_sizes: Sequence[int] = (2,), *, study: str = "ladder",
         families: Sequence[str] | None = None,
         compositions: Sequence[Mapping[str, int]] = (),
         max_rotations: int = 120, k: int = 2, chords: int = 1,
         anchor_every: int | Mapping[str, int] = ANCHOR_EVERY, seed: int = 0,
         existing: Iterable[Iterable[str]] = ()) -> Plan:
    """Ladder design -> cells. For each table size n: build_pairs (n = 2) or
    build_tables (n >= 3) over the entrants, plus any explicit multiset
    `compositions` of that size; each composition x each spec of size n
    (spec['num_players'], default 2) in each selected family becomes one
    cell with games_per_cell scaled by family_weights[family] (rounded,
    at least 1 when the weight is > 0; weight 0 drops the family)."""
    entrants = [str(e) for e in entrants]
    anchors = [str(a) for a in anchors]
    weights = dict(family_weights or {})
    fams = list(specs_by_family) if families is None else list(families)
    unknown = [f for f in fams if f not in specs_by_family]
    if unknown:
        raise ConfigError("eval.families names unknown spec families",
                          context={"families": unknown})
    pool = sorted(set(entrants) | set(anchors), key=_id_key)
    existing = list(existing)
    comps: list[Composition] = []
    for n in sorted(set(int(x) for x in table_sizes)):
        units = (build_pairs(pool, anchors, k=k, chords=chords, anchor_every=anchor_every,
                             seed=seed, existing=[e for e in existing if len(e) == 2])
                 if n == 2 else
                 build_tables(pool, n, anchors, k=k,
                              anchor_every=anchor_every if isinstance(anchor_every, int)
                              else ANCHOR_EVERY,
                              seed=seed, existing=[e for e in existing if len(e) == n]))
        comps += [Composition.of(u) for u in units]
    for c in compositions:
        comp = Composition.of(c)
        if comp not in comps:
            comps.append(comp)
    study_key = zlib.crc32(study.encode())
    cells = []
    for comp in comps:
        n = comp.n_seats
        rots = [list(r) for r in rotations(comp, n, max_rotations)]
        for fam in fams:
            w = float(weights.get(fam, 1.0))
            if w <= 0:
                continue
            base = games_per_cell.get(n) if isinstance(games_per_cell, Mapping) else games_per_cell
            if base is None:
                raise ConfigError("games_per_cell has no entry for this table size",
                                  context={"n": n})
            g = max(1, int(round(base * w)))
            for spec in specs_by_family[fam]:
                if _spec_players(spec) != n:
                    continue
                idx = len(cells)
                cells.append({"cell": idx, "composition": comp.as_dict(),
                              "spec": dict(spec), "spec_family": fam,
                              "num_players": n, "games_per_cell": g,
                              "rotations": rots, "seed_key": [study_key, idx]})
    params = {"games_per_cell": (dict(games_per_cell) if isinstance(games_per_cell, Mapping)
                                 else games_per_cell),
              "family_weights": weights, "families": fams,
              "table_sizes": sorted(set(int(x) for x in table_sizes)),
              "max_rotations": max_rotations, "k": k, "chords": chords,
              "anchor_every": (dict(anchor_every) if isinstance(anchor_every, Mapping)
                               else anchor_every), "seed": seed}
    if isinstance(params["games_per_cell"], dict):
        params["games_per_cell"] = {str(k_): v for k_, v in params["games_per_cell"].items()}
    return Plan(study=study, entrants=tuple(pool), anchors=tuple(sorted(anchors, key=_id_key)),
                cells=tuple(cells), params=params)

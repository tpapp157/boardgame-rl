"""Simulated ledger rows from a known Plackett-Luce population.

Each row has the shape of an eval ledger row (the fields the ratings read):
slots, composition, returns {'win': ffa}, raw_outcome {'score'}, rank_key
(negated finishing place: higher is better), finished, num_players,
spec_family, duplicate_of.
"""

from __future__ import annotations

from collections import Counter

import numpy as np


def make_row(seat_entrants, finish_order, *, game_idx=0, family="std",
             finished=True, duplicate_of=None, scores=None):
    """finish_order: seat indices best first (strict)."""
    n = len(seat_entrants)
    place = [0] * n
    for r, s in enumerate(finish_order):
        place[s] = r
    win = [1.0 if place[s] == 0 else 0.0 for s in range(n)]
    if scores is None:
        scores = [float(10 * (n - place[s])) for s in range(n)]
    return {
        "v": 1, "study": "sim", "game_idx": game_idx, "cell": 0, "rotation": 0,
        "spec": {}, "spec_family": family, "num_players": n,
        "slots": [{"seat": s, "entrant": e, "weights_hash": None}
                  for s, e in enumerate(seat_entrants)],
        "composition": dict(Counter(seat_entrants)),
        "returns": {"win": win},
        "raw_outcome": {"score": list(scores)},
        "rank_key": [[-place[s]] for s in range(n)],
        "finished": finished, "truncation_reason": None if finished else "turn_cap",
        "duplicate_of": duplicate_of,
    }


def sample_order(strengths, rng):
    """Strict PL order of seats (Gumbel-max), best first."""
    key = np.log(np.asarray(strengths, float)) + rng.gumbel(size=len(strengths))
    return [int(i) for i in np.argsort(-key)]


def simulate(ids, p, n_games, rng, *, sizes=(2, 3, 4, 5), copies_frac=0.0,
             family="std"):
    """Rows over random tables; with prob copies_frac a table seats two
    entrants in multiset form (e.g. 2x A + 3x B)."""
    rows = []
    n = len(ids)
    for g in range(n_games):
        k = int(rng.choice(sizes))
        if k > n or (k >= 3 and rng.random() < copies_frac):
            a, b = (int(x) for x in rng.choice(n, size=2, replace=False))
            ca = int(rng.integers(1, k))
            members = [a] * ca + [b] * (k - ca)
            members = [members[i] for i in rng.permutation(k)]
        else:
            members = [int(x) for x in rng.choice(n, size=k, replace=False)]
        order = sample_order([p[m] for m in members], rng)
        rows.append(make_row([ids[m] for m in members], order, game_idx=g,
                             family=family))
    return rows

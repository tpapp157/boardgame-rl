"""Ratings from ledger rows: Plackett-Luce / Bradley-Terry fits, bootstrap
CIs, connectivity, transitive-null audit, ladder lookback.

Rankings come from returns[primary] plus rank_key tie-breaks, entrants are
canonical ids, and a table may seat several copies of one entrant -- each
copy's finishing place enters the PL (Plackett-Luce) likelihood as that
entrant, and a copy-only pool carries no information.

A "game" here is a ranking with ties: a tuple of tie blocks, best first, each
block a tuple of ENTRANT indices (repeats allowed for copies).

TIES ARE MARGINALISED EXACTLY. A tied
ranking is an incomplete observation of a hidden strict order: its
likelihood is the sum of the PL probabilities of every strict order
consistent with it. The fit is generalised EM: each outer iteration weights
the candidate orders by their posterior under the current strengths
(E-step), then takes one Hunter (2004) MM step on the weighted orders
(M-step). The fixed point is a stationary point of the MARGINAL likelihood;
untied games have one candidate at weight 1, so they pay nothing. A game
whose ranking is a single block (an all-tied game) has marginal likelihood
1 for every strength vector -- it carries no information and is dropped
from the fit (it still counts toward games played and pairwise score rates).
Bradley-Terry is the N=2 case of the same update (bt_fit is the matrix form,
kept for the cross-check).

PRIOR (optional, default 0 = maximum likelihood). An entrant that won (or
lost) every game is SEPARATED: its MLE strength is infinite and the fit
does not converge (Elo +1e5 after 8/8 wins). prior > 0 puts an independent
Gamma(1 + prior, prior * n) prior on every strength (Caron & Doucet 2012,
Bayesian PL): the MM step becomes p = (wins + prior) / (den + prior * n),
which is worth about `prior` virtual games of each entrant against an
average one. The MAP is finite and pulled towards equal strength by a
little; with a few hundred games the effect is a few Elo. Entrants that
never lost / never won a point are also flagged 'bound': 'lower' / 'upper'
(their true Elo is beyond the reported one, at least without a prior).

numpy only (layering: no scipy / torch at module scope).
"""

from __future__ import annotations

import logging
import math
import zlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations, permutations, product
from typing import Any

import numpy as np

from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.ranking import tie_blocks

ELO_PER_NAT = 400.0 / math.log(10.0)   # Elo = ELO_PER_NAT * log-strength
PL_ITERS = 5000
BOOT_ITERS = 1000      # warm-started; a finite MLE converges in < 100
PL_TOL = 1e-12
BT_ITERS = 50000
BT_TOL = 1e-12
_TINY = 1e-300

Game = tuple[tuple[int, ...], ...]
_log = logging.getLogger("bgrl.eval.ratings")

__all__ = [
    "ELO_PER_NAT", "ranking_of", "pl_fit", "pl_loglik", "bt_fit",
    "bootstrap_pl_ci", "bootstrap_bt_ci", "components", "pairwise_scores",
    "count_cycles", "transitive_null", "pl_fit_check", "lookback_series",
    "reference_score", "step_of", "to_elo", "fit",
]


# =============================================================================
# RANKINGS FROM LEDGER ROWS
# =============================================================================
def ranking_of(row: Mapping[str, Any], primary_stream: str = "win",
               rank_key: Sequence[Sequence[Any]] | None = None
               ) -> list[tuple[int, ...]]:
    """Tie blocks of SEAT indices, best first.

    Seats are ordered by returns[primary_stream] (higher is better), then by
    the per-seat rank_key tuple (lexicographic, higher is better; defaults
    to row['rank_key'], may be None). Seats equal on both form one block.
    No game knowledge: the game's hooks.rank_key already encodes its
    rulebook tie-break chain.
    """
    returns = row.get("returns") or {}
    if primary_stream not in returns:
        raise SchemaError("ledger row has no returns for the primary stream",
                          context={"stream": primary_stream,
                                   "game_idx": row.get("game_idx")})
    prim = returns[primary_stream]
    rk = row.get("rank_key") if rank_key is None else rank_key
    if rk is not None and len(rk) != len(prim):
        raise SchemaError("rank_key length differs from the seat count",
                          context={"game_idx": row.get("game_idx")})
    return tie_blocks(prim, rk)


# =============================================================================
# PLACKETT-LUCE (MM with exact EM over tie blocks)
# =============================================================================
def _enumerate_orders(game: Game) -> list[tuple[int, ...]]:
    per = [sorted(set(permutations(b))) for b in game]
    return [tuple(x for blk in combo for x in blk) for combo in product(*per)]


def _informative(game: Game) -> bool:
    return len(game) >= 2 and len({m for b in game for m in b}) >= 2


class _Packed:
    """Candidate orders packed by table size into (m, L) index arrays.

    untied[L] = (O, game_index); tied[L] = (O, game_index, gid) where gid
    numbers tied games consecutively so the E-step softmax runs per game.
    """

    def __init__(self, games: Sequence[Game]):
        self.n_games = len(games)
        untied: dict[int, tuple[list, list]] = {}
        tied: dict[int, tuple[list, list, list]] = {}
        self.n_tied = 0
        for gi, g in enumerate(games):
            if not _informative(g):
                continue
            orders = _enumerate_orders(g)
            L = len(orders[0])
            if len(orders) == 1:
                o, ix = untied.setdefault(L, ([], []))
                o.append(orders[0])
                ix.append(gi)
            else:
                o, ix, gid = tied.setdefault(L, ([], [], []))
                o.extend(orders)
                ix.extend([gi] * len(orders))
                gid.extend([self.n_tied] * len(orders))
                self.n_tied += 1
        self.untied = [(np.asarray(o, np.int64), np.asarray(ix, np.int64))
                       for o, ix in untied.values()]
        self.tied = [(np.asarray(o, np.int64), np.asarray(ix, np.int64),
                      np.asarray(gid, np.int64)) for o, ix, gid in tied.values()]


def _stage_sums(O: np.ndarray, w: np.ndarray) -> np.ndarray:
    L = O.shape[1]
    return np.cumsum(w[O][:, ::-1], axis=1)[:, ::-1][:, :L - 1]


def _accumulate(O: np.ndarray, w: np.ndarray, wt: np.ndarray,
                num: np.ndarray, den: np.ndarray) -> None:
    """Hunter MM sufficient statistics for weighted strict orders: at each
    stage the chosen item gets num += wt and every item still in the pool
    gets den += wt / (pool strength)."""
    L = O.shape[1]
    n = len(num)
    S = _stage_sums(O, w)
    ok = S > 0
    num += np.bincount(O[:, :L - 1][ok],
                       weights=np.broadcast_to(wt[:, None], ok.shape)[ok],
                       minlength=n)
    inv = np.where(ok, wt[:, None] / np.where(ok, S, 1.0), 0.0)
    cum = np.cumsum(inv, axis=1)
    C = cum[:, np.minimum(np.arange(L), L - 2)]
    den += np.bincount(O.ravel(), weights=C.ravel(), minlength=n)


def _order_loglik(O: np.ndarray, w: np.ndarray) -> np.ndarray:
    L = O.shape[1]
    S = _stage_sums(O, w)
    return (np.log(np.maximum(w[O[:, :L - 1]], _TINY))
            - np.log(np.maximum(S, _TINY))).sum(axis=1)


def _posterior(lls: np.ndarray, gid: np.ndarray, n_groups: int) -> np.ndarray:
    m = np.full(n_groups, -np.inf)
    np.maximum.at(m, gid, lls)
    post = np.exp(lls - m[gid])
    return post / np.bincount(gid, weights=post, minlength=n_groups)[gid]


def _pl_fit_packed(pk: _Packed, n: int, gw: np.ndarray | None,
                   p0: np.ndarray | None, iters: int, tol: float,
                   info: dict | None = None, prior: float = 0.0) -> np.ndarray:
    gw = np.ones(pk.n_games) if gw is None else np.asarray(gw, float)
    p = (np.ones(n) / n) if p0 is None else np.asarray(p0, float).copy()
    p = p / p.sum()
    if info is not None:
        info["converged"] = False
    for it in range(iters):
        num = np.zeros(n)
        den = np.zeros(n)
        for O, ix in pk.untied:
            _accumulate(O, p, gw[ix], num, den)
        for O, ix, gid in pk.tied:
            post = _posterior(_order_loglik(O, p), gid, pk.n_tied)
            _accumulate(O, p, gw[ix] * post, num, den)
        if prior > 0:                      # Gamma(1 + prior, prior * n) MAP step
            p_new = (num + prior) / (den + prior * n)
        else:
            p_new = np.where(den > 0, num / np.where(den > 0, den, 1.0), p)
        s = p_new.sum()
        if s <= 0:
            break
        p_new = p_new / s
        if np.max(np.abs(p_new - p)) < tol:
            if info is not None:
                info.update(converged=True, iters=it + 1)
            return p_new
        p = p_new
    if info is not None:
        info["iters"] = iters
    return p


def pl_fit(games: Sequence[Game], n_entrants: int, *,
           weights: Sequence[float] | None = None,
           p0: Sequence[float] | None = None,
           iters: int = PL_ITERS, tol: float = PL_TOL,
           info: dict | None = None, prior: float = 0.0) -> np.ndarray:
    """MM fit of Plackett-Luce strengths (sum 1) from rankings with ties.
    prior > 0: MAP under the module's Gamma prior (finite under separation).

    `weights` multiplies each game's contribution (bootstrap multiplicity).
    Entrants that appear in no informative game keep their initial value;
    the caller checks coverage and connectivity.
    `info`, if given, receives {'converged', 'iters'}: no convergence
    usually means separation (an entrant that never / always wins), whose
    MLE is at infinity -- its Elo is then a lower / upper bound.
    """
    return _pl_fit_packed(_Packed(games), n_entrants,
                          None if weights is None else np.asarray(weights, float),
                          None if p0 is None else np.asarray(p0, float),
                          iters, tol, info, float(prior))


def pl_loglik(games: Sequence[Game], p: Sequence[float]) -> float:
    """Marginal PL log-likelihood (ties summed over consistent orders)."""
    w = np.asarray(p, float)
    pk = _Packed(games)
    total = 0.0
    for O, _ix in pk.untied:
        total += float(_order_loglik(O, w).sum())
    for O, _ix, gid in pk.tied:
        lls = _order_loglik(O, w)
        m = np.full(pk.n_tied, -np.inf)
        np.maximum.at(m, gid, lls)
        s = np.bincount(gid, weights=np.exp(lls - m[gid]), minlength=pk.n_tied)
        present = np.isfinite(m)
        total += float((m[present] + np.log(s[present])).sum())
    return total


def to_elo(p: np.ndarray, anchor: int) -> np.ndarray:
    """Elo-scaled log-strength relative to entrant index `anchor`."""
    p = np.asarray(p, float)
    return ELO_PER_NAT * (np.log(np.maximum(p, _TINY)) - math.log(max(p[anchor], _TINY)))


def bootstrap_pl_ci(games: Sequence[Game], n_entrants: int, anchor: int, *,
                    rng: np.random.Generator, n_boot: int = 200,
                    p_hat: np.ndarray | None = None, level: float = 0.95,
                    prior: float = 0.0, clusters: Sequence[Any] | None = None,
                    return_draws: bool = False) -> Any:
    """Percentile CI of anchored Elo by resampling GAMES with replacement
    (multiplicity weights, warm-started at p_hat). (None, None) if no games.
    return_draws: also return the (n_boot, n_entrants) anchored Elo draws
    as a third element (None when there are no games), e.g. for P(best).

    clusters: one label per game (e.g. its tournament cell). Then whole
    CLUSTERS are resampled (a cluster bootstrap): every game of a drawn
    cluster gets the cluster's draw count as its weight. Use it when games
    within a cell share seeds or an opponent mix (common random numbers):
    their errors are correlated and the game bootstrap is too narrow."""
    m = len(games)
    if m == 0 or n_boot <= 0:
        return (None, None, None) if return_draws else (None, None)
    cl_idx = None
    if clusters is not None:
        if len(clusters) != m:
            raise ConfigError("bootstrap_pl_ci: one cluster label per game",
                              context={"games": m, "labels": len(clusters)})
        _labels, cl_idx = np.unique(np.asarray([str(c) for c in clusters]),
                                    return_inverse=True)
        n_cl = int(cl_idx.max()) + 1
    pk = _Packed(games)
    p0 = p_hat if p_hat is not None else _pl_fit_packed(pk, n_entrants, None, None,
                                                        PL_ITERS, PL_TOL, prior=prior)
    boot = np.empty((n_boot, n_entrants))
    for b in range(n_boot):
        if cl_idx is None:
            gw = np.bincount(rng.integers(0, m, size=m), minlength=m).astype(float)
        else:
            cw = np.bincount(rng.integers(0, n_cl, size=n_cl), minlength=n_cl)
            gw = cw[cl_idx].astype(float)
        pb = _pl_fit_packed(pk, n_entrants, gw, p0, BOOT_ITERS, 1e-10, prior=prior)
        boot[b] = to_elo(pb, anchor)
    a = 100.0 * (1.0 - level) / 2.0
    lo, hi = np.percentile(boot, [a, 100.0 - a], axis=0)
    return (lo, hi, boot) if return_draws else (lo, hi)


# =============================================================================
# BRADLEY-TERRY (matrix form, the N=2 cross-check)
# =============================================================================
def bt_fit(wins: np.ndarray, *, iters: int = BT_ITERS, tol: float = BT_TOL) -> np.ndarray:
    """MM fit from a score-count matrix: wins[i, j] = points i took off j
    (1 per win, 0.5 per draw). Unplayed pairs are 0 (zero weight). Returns
    strengths summing to 1. The caller has checked connectivity."""
    W = np.nan_to_num(np.asarray(wins, float), nan=0.0).copy()
    np.fill_diagonal(W, 0.0)
    S = W + W.T
    num = W.sum(axis=1)
    n = len(W)
    p = np.ones(n) / n
    for _ in range(iters):
        with np.errstate(divide="ignore", invalid="ignore"):
            den = np.where(S > 0, S / (p[:, None] + p[None, :]), 0.0).sum(axis=1)
        p_new = np.where(den > 0, num / np.where(den > 0, den, 1.0), p)
        p_new = p_new / p_new.sum()
        if np.max(np.abs(p_new - p)) < tol:
            return p_new
        p = p_new
    return p


def bootstrap_bt_ci(wins: np.ndarray, draws: np.ndarray | None, anchor: int, *,
                    rng: np.random.Generator, n_boot: int = 1000, level: float = 0.95
                    ) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Parametric multinomial bootstrap per played pair. wins as in
    bt_fit; draws[i, j] = draw count of the pair."""
    W = np.nan_to_num(np.asarray(wins, float), nan=0.0)
    D = np.zeros_like(W) if draws is None else np.nan_to_num(np.asarray(draws, float))
    n = len(W)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if W[i, j] + W[j, i] > 0]
    if not pairs or n_boot <= 0:
        return None, None
    boot = np.empty((n_boot, n))
    for b in range(n_boot):
        A = np.zeros((n, n))
        for i, j in pairs:
            g = W[i, j] + W[j, i]
            m = int(round(g))
            d = D[i, j]
            q = np.clip([W[i, j] - d / 2, d, W[j, i] - d / 2], 0.0, None)
            if q.sum() <= 0 or m <= 0:
                continue
            w, dr, l = rng.multinomial(m, q / q.sum())
            A[i, j] = w + 0.5 * dr
            A[j, i] = l + 0.5 * dr
        boot[b] = to_elo(bt_fit(A), anchor)
    a = 100.0 * (1.0 - level) / 2.0
    lo, hi = np.percentile(boot, [a, 100.0 - a], axis=0)
    return lo, hi


# =============================================================================
# DIAGNOSTICS: connectivity, pairwise scores, cycles, transitive null
# =============================================================================
def components(n_entrants: int, games: Iterable[Game]) -> list[int]:
    """Component label per entrant (the smallest index in its component).
    An informative game connects all its entrants."""
    parent = list(range(n_entrants))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g in games:
        if not _informative(g):
            continue
        members = sorted({m for b in g for m in b})
        for a in members[1:]:
            ra, rb = find(a), find(members[0])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return [find(i) for i in range(n_entrants)]


def _rank_arrays(games: Sequence[Game]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per table size L: E (m, L) entrant per position, R (m, L) block rank."""
    out: dict[int, tuple[list, list]] = {}
    for g in games:
        ents = [m for b in g for m in b]
        ranks = [r for r, b in enumerate(g) for _ in b]
        e, r = out.setdefault(len(ents), ([], []))
        e.append(ents)
        r.append(ranks)
    return {L: (np.asarray(e, np.int64), np.asarray(r, np.int64))
            for L, (e, r) in out.items() if L >= 2}


def _scores_from_arrays(n: int, arrays: Mapping[int, tuple[np.ndarray, np.ndarray]]
                        ) -> tuple[np.ndarray, np.ndarray]:
    W = np.zeros((n, n))
    Nc = np.zeros((n, n))
    for L, (E, R) in arrays.items():
        iu, iv = np.triu_indices(L, 1)
        cnt = (E[:, :, None] == E[:, None, :]).sum(axis=2).astype(float)
        a, b = E[:, iu], E[:, iv]
        s = 0.5 * (1.0 + np.sign(R[:, iv] - R[:, iu]))     # a's score vs b
        w = 1.0 / (cnt[:, iu] * cnt[:, iv])                  # one unit per game
        keep = a != b
        a, b, s, w = a[keep], b[keep], s[keep], w[keep]
        np.add.at(W, (a, b), s * w)
        np.add.at(W, (b, a), (1.0 - s) * w)
        np.add.at(Nc, (a, b), w)
        np.add.at(Nc, (b, a), w)
    return W, Nc


def pairwise_scores(n_entrants: int, games: Sequence[Game]
                    ) -> tuple[np.ndarray, np.ndarray]:
    """(A, N): A[a, b] = a's mean pairwise score vs b (1 ahead, 0.5 level,
    0 behind) over the games they shared; NaN where never co-seated. With
    copies, each game contributes one unit per entrant pair, split evenly
    over the copies' seat pairs. N is the co-occurrence count."""
    W, Nc = _scores_from_arrays(n_entrants, _rank_arrays(games))
    with np.errstate(invalid="ignore", divide="ignore"):
        A = np.where(Nc > 0, W / np.where(Nc > 0, Nc, 1.0), np.nan)
    np.fill_diagonal(A, np.nan)
    return A, Nc


def _triangles(A: np.ndarray) -> np.ndarray:
    n = len(A)
    if n < 3:
        return np.zeros((0, 3), np.int64)
    T = np.asarray(list(combinations(range(n), 3)), np.int64)
    f = np.isfinite(A)
    keep = f[T[:, 0], T[:, 1]] & f[T[:, 1], T[:, 2]] & f[T[:, 0], T[:, 2]]
    return T[keep]


def _cycle_mask(A: np.ndarray, T: np.ndarray) -> np.ndarray:
    x, y, z = T[:, 0], T[:, 1], T[:, 2]
    with np.errstate(invalid="ignore"):
        c1 = (A[x, y] > 0.5) & (A[y, z] > 0.5) & (A[z, x] > 0.5)
        c2 = (A[x, z] > 0.5) & (A[z, y] > 0.5) & (A[y, x] > 0.5)
    return c1 | c2


def count_cycles(A: np.ndarray) -> tuple[int, list[tuple[int, int, int]]]:
    """(closed triangles, 3-cycles) in a score-rate matrix: a triple with
    all pairs compared where one cyclic orientation has every edge > 0.5."""
    T = _triangles(A)
    mask = _cycle_mask(A, T)
    return len(T), [tuple(int(v) for v in t) for t in T[mask]]


def transitive_null(games: Sequence[Game], n_entrants: int, *,
                    rng: np.random.Generator, p: np.ndarray | None = None,
                    n_sim: int = 200) -> dict[str, Any]:
    """Parametric-bootstrap transitive null of the 3-cycle count. Hold every
    table fixed, redraw its full order from the fitted PL model
    (Gumbel-max sampling), recount 3-cycles; the observed count is judged
    against that spread, not against zero.
    p_value = (1 + #sims >= observed) / (1 + n_sim); None without triangles."""
    if p is None:
        p = pl_fit(games, n_entrants)
    A_obs, _ = pairwise_scores(n_entrants, games)
    T = _triangles(A_obs)
    obs_cycles = T[_cycle_mask(A_obs, T)]
    base = {"observed": int(len(obs_cycles)), "triangles": int(len(T)),
            "cycles": [tuple(int(v) for v in t) for t in obs_cycles]}
    if len(T) == 0 or n_sim <= 0:
        return {**base, "null_mean": None, "null_sd": None, "z": None, "p_value": None}
    arrays = _rank_arrays(games)
    logp = np.log(np.maximum(np.asarray(p, float), _TINY))
    counts = np.empty(n_sim)
    for k in range(n_sim):
        sim = {}
        for L, (E, _R) in arrays.items():
            key = logp[E] + rng.gumbel(size=E.shape)
            order = np.argsort(-key, axis=1)
            Es = np.take_along_axis(E, order, axis=1)
            sim[L] = (Es, np.broadcast_to(np.arange(L), Es.shape))
        W, Nc = _scores_from_arrays(n_entrants, sim)
        with np.errstate(invalid="ignore", divide="ignore"):
            A = np.where(Nc > 0, W / np.where(Nc > 0, Nc, 1.0), np.nan)
        counts[k] = _cycle_mask(A, T).sum()
    mu, sd = float(counts.mean()), float(counts.std())
    z = (len(obs_cycles) - mu) / sd if sd > 0 else 0.0
    pv = (1.0 + float((counts >= len(obs_cycles)).sum())) / (1.0 + n_sim)
    return {**base, "null_mean": mu, "null_sd": sd, "z": z, "p_value": pv}


def pl_fit_check(A_obs: np.ndarray, p: np.ndarray) -> tuple[float | None, float | None]:
    """Mean / max |observed pairwise score - p_i / (p_i + p_j)| over
    co-seated pairs."""
    p = np.asarray(p, float)
    Q = p[:, None] / np.maximum(p[:, None] + p[None, :], _TINY)
    iu = np.triu_indices(len(p), 1)
    d = np.abs(A_obs[iu] - Q[iu])
    d = d[np.isfinite(d)]
    return (float(d.mean()), float(d.max())) if d.size else (None, None)


def step_of(entrant: str) -> tuple[str, int] | None:
    """('run', step) for a checkpoint id 'run/<step>', else None."""
    if ":" in entrant.split("/", 1)[0] or "/" not in entrant:
        return None
    run, _, step = entrant.rpartition("/")
    try:
        return run, int(step)
    except ValueError:
        return None


def lookback_series(A: np.ndarray, ids: Sequence[str], lags: Sequence[int] = (1, 2)
                    ) -> dict[int, list[tuple[str, str, float]]]:
    """Per run, each checkpoint's pairwise score against the one `lag`
    places earlier in step order, played pairings only."""
    runs: dict[str, list[tuple[int, int]]] = {}
    for i, e in enumerate(ids):
        rs = step_of(e)
        if rs is not None:
            runs.setdefault(rs[0], []).append((rs[1], i))
    out: dict[int, list[tuple[str, str, float]]] = {}
    for lag in lags:
        rows = []
        for spine in runs.values():
            spine.sort()
            for t in range(lag, len(spine)):
                i, j = spine[t][1], spine[t - lag][1]
                if np.isfinite(A[i, j]):
                    rows.append((ids[i], ids[j], float(A[i, j])))
        out[int(lag)] = rows
    return out


def reference_score(A: np.ndarray, ids: Sequence[str], band: Sequence[str],
                    D: np.ndarray | None = None, Nc: np.ndarray | None = None
                    ) -> list[dict[str, Any]] | None:
    """Anchor-relative headroom score: mean score vs the reference
    band (played opponents only, self excluded), as % of headroom
    (score - 0.5) / (ceiling - 0.5), ceiling = 1 - draw/2, with a per-row SE.
    D = draw rate matrix, Nc = games per pair."""
    idx = {e: i for i, e in enumerate(ids)}
    bix = [idx[b] for b in band if b in idx]
    if not bix:
        return None
    out = []
    for i, e in enumerate(ids):
        opp = [j for j in bix if j != i and np.isfinite(A[i, j])]
        if not opp:
            continue
        s = float(np.mean([A[i, j] for j in opp]))
        d = float(np.mean([D[i, j] for j in opp])) if D is not None else 0.0
        ceil = 1.0 - d / 2.0
        games = float(sum(Nc[i, j] for j in opp)) if Nc is not None else float(len(opp))
        se = math.sqrt(max(0.25 - d / 4.0, 0.0) / max(games, 1.0))
        out.append({"entrant": e, "score": s, "draw": d,
                    "headroom": 100.0 * (s - 0.5) / (ceil - 0.5),
                    "headroom_se": 100.0 * se / (ceil - 0.5), "n_opp": len(opp)})
    return out


# =============================================================================
# fit(rows): THE LEDGER -> RATINGS ENTRY POINT
# =============================================================================
_SPLIT_FIELDS = {"num_players", "spec_family", "study", "game"}


def _row_entrants(row: Mapping[str, Any]) -> list[str]:
    slots = row.get("slots")
    if not slots:
        raise SchemaError("ledger row has no slots", context={"game_idx": row.get("game_idx")})
    by_seat = {int(s["seat"]): str(s["entrant"]) for s in slots}
    return [by_seat[s] for s in range(len(by_seat))]


def _pattern(row: Mapping[str, Any], seats: Sequence[str]) -> str:
    comp = row.get("composition") or Counter(seats)
    return "+".join(str(c) for c in sorted(comp.values(), reverse=True))


def _split_key(row: Mapping[str, Any], split_by: Sequence[str]) -> str:
    if not split_by:
        return "all"
    return "|".join(f"{f}={row.get(f)}" for f in split_by)


def _margins(rows_games: Sequence[tuple[Mapping[str, Any], list[str]]],
             margin_stream: str | None) -> dict[tuple[str, str], tuple]:
    per: dict[tuple[str, str], list[float]] = {}
    for row, seats in rows_games:
        if not row.get("finished", True):
            continue     # a truncated game's raw outcome is not a result
        raw = row.get("raw_outcome") or {}
        name = margin_stream if margin_stream is not None else next(iter(raw), None)
        if name is None or name not in raw:
            continue
        vals = [float(v) for v in raw[name]]
        acc: dict[tuple[str, str], list[float]] = {}
        for u, v in combinations(range(len(seats)), 2):
            a, b = seats[u], seats[v]
            if a == b:
                continue
            if a < b:
                acc.setdefault((a, b), []).append(vals[u] - vals[v])
            else:
                acc.setdefault((b, a), []).append(vals[v] - vals[u])
        for k, ms in acc.items():
            per.setdefault(k, []).append(float(np.mean(ms)))
    out = {}
    for k, ms in sorted(per.items()):
        x = np.asarray(ms)
        mean = float(x.mean())
        half = 1.96 * float(x.std(ddof=1)) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
        out[k] = (mean, mean - half, mean + half)
    return out


def _fit_split(rows_games: list[tuple[Mapping[str, Any], list[str], Game]],
               anchor: str | None, n_boot: int, n_sim: int,
               rng: np.random.Generator, margin_stream: str | None,
               lookback_lags: Sequence[int], prior: float = 0.0,
               cluster_by: Sequence[str] = (), keep_draws: bool = False) -> dict[str, Any]:
    ids = sorted({e for _r, seats, _g in rows_games for e in seats})
    ix = {e: i for i, e in enumerate(ids)}
    n = len(ids)
    games: list[Game] = [tuple(tuple(ix[seats[s]] for s in blk) for blk in g)
                         for _r, seats, g in rows_games]
    played = Counter(e for _r, seats, _g in rows_games for e in set(seats))
    comp = components(n, games)
    labels = sorted(set(comp))
    res: dict[str, Any] = {"components": len(labels), "games": len(games),
                           "not_converged": []}
    entrants: dict[str, dict[str, Any]] = {}
    boot: list[dict[str, Any]] = []
    for ci, root in enumerate(labels):
        members = [i for i in range(n) if comp[i] == root]
        local = {g: k for k, g in enumerate(members)}
        keep = [k for k, g in enumerate(games) if _informative(g) and comp[g[0][0]] == root]
        sub = [tuple(tuple(local[m] for m in b) for b in games[k]) for k in keep]
        labels_k = ([_split_key(rows_games[k][0], cluster_by) for k in keep]
                    if cluster_by else None)
        a_ent = anchor if anchor in ix and comp[ix[anchor]] == root else ids[members[0]]
        a_loc = local[ix[a_ent]]
        info: dict = {"converged": True}
        if sub:
            p = pl_fit(sub, len(members), info=info, prior=prior)
            if not info["converged"]:
                res["not_converged"].append(ci)
            lo, hi, draws = bootstrap_pl_ci(sub, len(members), a_loc, rng=rng,
                                            n_boot=n_boot, p_hat=p, prior=prior,
                                            clusters=labels_k, return_draws=True)
            elo = to_elo(p, a_loc)
            if keep_draws and draws is not None:
                boot.append({"component": ci, "ids": [ids[i] for i in members],
                             "elo": draws})
        else:
            p, lo, hi, elo = np.ones(len(members)), None, None, np.zeros(len(members))
        for k, i in enumerate(members):
            entrants[ids[i]] = {
                "elo": float(elo[k]),
                "lo": None if lo is None else float(lo[k]),
                "hi": None if hi is None else float(hi[k]),
                "games": int(played[ids[i]]), "component": ci, "anchor": a_ent,
                "strength": float(p[k] / p.sum()) if sub else None}
    res["entrants"] = entrants
    if keep_draws:
        res["boot"] = boot
    A_raw, _ = pairwise_scores(n, games)
    for e, d in entrants.items():
        i = ix[e]
        others = [j for j in range(n) if j != i and comp[j] == comp[i]]
        row = [A_raw[i, j] for j in others if np.isfinite(A_raw[i, j])]
        d["bound"] = ("lower" if row and all(x >= 1.0 for x in row) else
                      "upper" if row and all(x <= 0.0 for x in row) else None)
    # null audit / fit check over the whole split, using per-component fits
    p_all = np.full(n, 1.0 / max(n, 1))
    for e, d in entrants.items():
        p_all[ix[e]] = math.exp(d["elo"] / ELO_PER_NAT)
    null = transitive_null([g for g in games if _informative(g)], n, rng=rng,
                           p=p_all, n_sim=n_sim)
    res["null_p"] = null["p_value"]
    res["null"] = {k: null[k] for k in ("observed", "triangles", "null_mean",
                                        "null_sd", "z")}
    res["null"]["cycles"] = [tuple(ids[i] for i in c) for c in null["cycles"]]
    A, Nc = pairwise_scores(n, games)
    mad, mx = pl_fit_check(np.where(_same_comp(comp), A, np.nan), p_all)
    res["fit_check"] = {"mean_abs": mad, "max_abs": mx}
    res["lookback"] = lookback_series(A, ids, lookback_lags)
    res["margins"] = _margins([(r, seats) for r, seats, _g in rows_games], margin_stream)
    return res


def _same_comp(comp: Sequence[int]) -> np.ndarray:
    c = np.asarray(comp)
    return c[:, None] == c[None, :]


def fit(rows: Iterable[Mapping[str, Any]], *,
        split_by: Sequence[str] = ("num_players", "spec_family"),
        anchor: str | None = None, truncated_as: str = "tie",
        n_boot: int = 200, n_sim: int = 200, primary_stream: str = "win",
        margin_stream: str | None = None, seed: int = 0,
        lookback_lags: Sequence[int] = (1, 2), prior: float = 0.0,
        cluster_by: Sequence[str] = (), keep_draws: bool = False,
        by_composition: bool = True) -> dict[str, Any]:
    """Ratings from ledger rows.

    Returns {split: {'entrants': {id: {elo, lo, hi, games, component,
    anchor, strength, bound}}, 'components': n, 'null_p': float|None, 'null': {...},
    'margins': {(a, b): (mean, lo, hi)}, 'games': n, 'lookback': {...},
    'fit_check': {...}}, '_counts': {...}}. Split keys are strings like
    'num_players=3|spec_family=std'; multi-copy tables also get
    '<split>|composition=3+2' splits (by_composition=False skips those
    fits, the other splits are the same). truncated_as: 'tie' (default)
    scores a truncated game as one tie block; 'exclude' drops it.
    Duplicate games (duplicate_of set) are dropped. Each split's bootstrap
    / null uses its own Generator from SeedSequence([seed, crc32(split)]).
    Elo is anchored per component. prior: see the module doc (0 = maximum
    likelihood). cluster_by: row fields whose values
    together label a bootstrap cluster (e.g. ('study', 'cell')); the CIs
    then resample whole clusters (bootstrap_pl_ci clusters=). () = resample
    games, the default. keep_draws: each split also gets 'boot', one
    {component, ids, elo: (n_boot, len(ids)) array} per fitted component --
    the bootstrap draws behind lo / hi (e.g. for P(best)); same
    results otherwise.
    """
    if truncated_as not in ("tie", "exclude"):
        raise ConfigError("eval.truncated_as must be 'tie' or 'exclude'",
                          context={"value": truncated_as})
    bad = [f for f in split_by if f not in _SPLIT_FIELDS]
    if bad:
        raise ConfigError("unknown split_by field", context={"fields": bad})
    counts = Counter()
    groups: dict[str, list] = {}
    for row in rows:
        counts["rows"] += 1
        if row.get("duplicate_of") is not None:
            counts["duplicate"] += 1
            continue
        seats = _row_entrants(row)
        if not row.get("finished", True):
            counts["truncated"] += 1
            if truncated_as == "exclude":
                counts["truncated_excluded"] += 1
                continue
            g = (tuple(range(len(seats))),)
        else:
            g = tuple(ranking_of(row, primary_stream))
        counts["used"] += 1
        key = _split_key(row, split_by)
        groups.setdefault(key, []).append((row, seats, g))
        if by_composition and len(set(seats)) < len(seats):
            groups.setdefault(f"{key}|composition={_pattern(row, seats)}", []).append(
                (row, seats, g))
    out: dict[str, Any] = {}
    for key in sorted(groups):
        ss = np.random.SeedSequence([int(seed), zlib.crc32(key.encode())])
        out[key] = _fit_split(groups[key], anchor, n_boot, n_sim,
                              np.random.default_rng(ss), margin_stream, lookback_lags,
                              prior=float(prior), cluster_by=tuple(cluster_by),
                              keep_draws=keep_draws)
    out["_counts"] = {k: int(counts[k]) for k in ("rows", "used", "duplicate",
                                                  "truncated", "truncated_excluded")}
    _log.info("ratings: %(rows)d rows, %(used)d used, %(duplicate)d duplicate excluded, "
              "%(truncated)d truncated (%(truncated_excluded)d excluded)", out["_counts"])
    return out

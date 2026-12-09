"""Evaluation statistics: power / games-needed, SPRT for head-to-head
questions, rank and fair-share scores, held-out re-evaluation of a "best"
checkpoint, trends and drawdown of a per-cycle series.

Elo here is the LOGISTIC Elo of the ratings (eval.ratings.to_elo): the
expected score of A against B is 1 / (1 + 10 ** (-(elo_A - elo_B) / 400)),
a draw counting 1/2.

POWER / GAMES NEEDED. A one-sample z-test of the mean per-game score
against 1/2, with the trinomial variance under each hypothesis: for draw
rate d and expected score s the per-game variance is s - d/4 - s^2
(win w = s - d/2, draw d), so under H0 (s = 1/2) it is (1 - d)/4. Draws
LOWER the variance and so the games needed. Paired (rotated) games are not
modelled here; pairing removes the seat and seed variance, so these numbers
are conservative for duplicate designs. Cross-check against a design's
predicted SE: eval.design.games_to_match.

SPRT. Wald's sequential test of H0: elo = elo0 vs H1: elo = elo1 as a
GENERALISED SPRT on the outcome distribution (the Fishtest / Van den Bergh
form): the LLR is the log ratio of the multinomial likelihoods of the
observed outcome counts under the maximum-likelihood distributions whose
mean score is s0 resp. s1. Single games are trinomial (scores 0, 1/2, 1);
paired games (two games sharing a seed with the seats swapped) are
pentanomial over the pair's mean score (0, 1/4, ..., 1), which keeps the
test valid when the two games of a pair are correlated. A small prior
count on every category keeps the MLE defined while some outcome has not
been seen yet. Bounds: accept H1 when LLR >= log((1 - beta) / alpha),
accept H0 when LLR <= log(beta / (1 - alpha)).

numpy only (plus the stdlib NormalDist); run_study is imported lazily by
held_out.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

import numpy as np

from bgrl.core.errors import ConfigError, SchemaError
from bgrl.eval.ratings import ranking_of

_N01 = NormalDist()
TRINOMIAL = np.array([0.0, 0.5, 1.0])
PENTANOMIAL = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
PRIOR_COUNT = 1e-3          # per category (Fishtest regularisation idea)


# =============================================================================
# ELO <-> SCORE
# =============================================================================
def elo_to_score(elo: float) -> float:
    """Expected score of a player `elo` points stronger (logistic Elo)."""
    return 1.0 / (1.0 + 10.0 ** (-float(elo) / 400.0))


def score_to_elo(score: float) -> float:
    """Inverse of elo_to_score; +-inf at 1 / 0."""
    s = float(score)
    if not 0.0 <= s <= 1.0:
        raise ConfigError(f"score {s} outside [0, 1]")
    if s in (0.0, 1.0):
        return math.copysign(math.inf, s - 0.5)
    return -400.0 * math.log10(1.0 / s - 1.0)


def wilson(score: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval (lo, hi) for a mean score in [0, 1] over n games
    (a draw counts as half a win: the usual approximation for win rates
    with ties). Stays inside [0, 1] and is sensible at 0 / 1 and small n --
    32 games at 0.5 give about [0.34, 0.66]. n = 0 -> (0, 1)."""
    n = int(n)
    if n <= 0:
        return 0.0, 1.0
    p = min(max(float(score), 0.0), 1.0)
    z2 = z * z
    den = 1.0 + z2 / n
    mid = (p + z2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def mean_ci(values: Iterable[float], z: float = 1.96, *,
            bounds: tuple[float, float] | None = None
            ) -> tuple[float | None, float | None, float | None, int]:
    """(mean, lo, hi, n) with a normal-approximation interval; (None, None,
    None, 0) for no values, lo = hi = mean for one value.
    bounds=(a, b): the values are a bounded score (a 'prob' stream: per-game
    win shares in [0, 1]). The interval is then boundary-safe: clamped
    to [a, b], and a sample with no spread or at a bound (every
    game lost / won, or one game) gets the Wilson interval of the rescaled
    mean instead -- never the zero-width [0, 0] that reads as certainty."""
    a = np.asarray(list(values), dtype=np.float64)
    if a.size == 0:
        return None, None, None, 0
    m = float(a.mean())
    if bounds is not None:
        lo_b, hi_b = float(bounds[0]), float(bounds[1])
        sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
        if hi_b > lo_b and (sd == 0.0 or m <= lo_b or m >= hi_b):
            w_lo, w_hi = wilson((m - lo_b) / (hi_b - lo_b), int(a.size), z)
            return m, lo_b + w_lo * (hi_b - lo_b), lo_b + w_hi * (hi_b - lo_b), int(a.size)
        h = z * sd / math.sqrt(a.size)
        return m, max(lo_b, m - h), min(hi_b, m + h), int(a.size)
    if a.size == 1:
        return m, m, m, 1
    h = z * float(a.std(ddof=1)) / math.sqrt(a.size)
    return m, m - h, m + h, int(a.size)


def clamp_ci(lo: float | None, hi: float | None, floor: float | None = 0.0,
             ceiling: float | None = None) -> tuple[float | None, float | None]:
    """Displayed bounds clamped to [floor, ceiling] (None leaves that side
    open); None bounds stay None (so a share never shows a negative
    lower bound)."""
    def c(v: float | None) -> float | None:
        if v is None or not math.isfinite(float(v)):
            return None
        v = float(v)
        if floor is not None:
            v = max(float(floor), v)
        if ceiling is not None:
            v = min(float(ceiling), v)
        return v
    return c(lo), c(hi)


def diff_interval(a: float, a_lo: float | None, a_hi: float | None,
                  b: float, b_lo: float | None, b_hi: float | None) -> dict[str, Any]:
    """CI of a - b from each arm's own (possibly asymmetric) 95% interval:
    the MOVER / Newcombe hybrid-score construction (Newcombe 1998 method
    10; Zou & Donner 2008):
        lo = d - sqrt((a - a_lo)^2 + (b_hi - b)^2)
        hi = d + sqrt((a_hi - a)^2 + (b - b_lo)^2)
    With Wilson arms this IS Newcombe's interval for a difference of
    proportions; with boundary-safe arms it never needs an SE of 0.
    An arm with a missing or zero-width interval carries no information
    about its spread, so the result is 'insufficient' (no CI, no verdict):
    SE = 0 is never used as information.
    Returns {d, lo, hi, sig, insufficient (None or the reason)}."""
    d = float(a) - float(b)
    out: dict[str, Any] = {"d": d, "lo": None, "hi": None, "sig": False, "insufficient": None}
    vals = (a_lo, a_hi, b_lo, b_hi)
    if any(v is None or not math.isfinite(float(v)) for v in vals):
        out["insufficient"] = "insufficient: an arm has no interval"
        return out
    a_lo, a_hi, b_lo, b_hi = (float(v) for v in vals)
    if a_hi - a_lo <= 0.0 or b_hi - b_lo <= 0.0:
        out["insufficient"] = "insufficient: one arm at the boundary"
        return out
    lo = d - math.sqrt(max(0.0, a - a_lo) ** 2 + max(0.0, b_hi - b) ** 2)
    hi = d + math.sqrt(max(0.0, a_hi - a) ** 2 + max(0.0, b - b_lo) ** 2)
    out.update(lo=lo, hi=hi, sig=bool(lo > 0 or hi < 0))
    return out


def newcombe_diff(p1: float, n1: int, p2: float, n2: int, z: float = 1.96) -> dict[str, Any]:
    """Newcombe's hybrid-score interval for p1 - p2 (two independent
    proportions over n1 / n2 games; Wilson arms). Also valid when an arm
    won none or all of its games. Returns diff_interval's dict."""
    l1, u1 = wilson(p1, n1, z)
    l2, u2 = wilson(p2, n2, z)
    return diff_interval(p1, l1, u1, p2, l2, u2)


# =============================================================================
# POWER AND GAMES NEEDED
# =============================================================================
def _check_rates(alpha: float, draw_rate: float, s: float, power: float | None = None) -> None:
    if not 0.0 < alpha < 1.0:
        raise ConfigError(f"alpha must lie in (0, 1), got {alpha}")
    if power is not None and not 0.0 < power < 1.0:
        raise ConfigError(f"power must lie in (0, 1), got {power}")
    if not 0.0 <= draw_rate < 1.0:
        raise ConfigError(f"draw_rate must lie in [0, 1), got {draw_rate}")
    # a draw rate d needs s - d/2 >= 0 and 1 - s - d/2 >= 0
    if draw_rate / 2.0 > min(s, 1.0 - s) + 1e-12:
        raise ConfigError(f"draw_rate {draw_rate} is impossible at expected score {s:.4f} "
                          f"(needs draw_rate <= 2 min(s, 1 - s))")


def score_variance(score: float, draw_rate: float = 0.0) -> float:
    """Per-game variance of the score at expected score `score` and the
    given draw rate (trinomial): s - d/4 - s^2."""
    return float(score - draw_rate / 4.0 - score * score)


def _z_alpha(alpha: float, two_sided: bool) -> float:
    return _N01.inv_cdf(1.0 - (alpha / 2.0 if two_sided else alpha))


def power(n: int, delta_elo: float, alpha: float = 0.05, draw_rate: float = 0.0, *,
          two_sided: bool = True) -> float:
    """Probability that n games reject 'equal strength' (z-test on the mean
    score at level alpha) when the true difference is delta_elo."""
    if n < 1:
        raise ConfigError(f"n must be >= 1, got {n}")
    s1 = elo_to_score(delta_elo)
    _check_rates(alpha, draw_rate, s1)
    sd0 = math.sqrt((1.0 - draw_rate) / 4.0)
    sd1 = math.sqrt(max(score_variance(s1, draw_rate), 1e-300))
    z = _z_alpha(alpha, two_sided)
    shift = (s1 - 0.5) * math.sqrt(n)
    up = 1.0 - _N01.cdf((z * sd0 - shift) / sd1)
    if not two_sided:
        return float(up)
    return float(up + _N01.cdf((-z * sd0 - shift) / sd1))


def games_needed(delta_elo: float, alpha: float = 0.05, power: float = 0.8,
                 draw_rate: float = 0.0, *, two_sided: bool = True) -> int:
    """Games for a z-test at level alpha to detect delta_elo with the given
    power (normal approximation on the mean score; the negligible opposite
    tail of a two-sided test is ignored, so power(games_needed(...)) >=
    the target)."""
    if delta_elo == 0:
        raise ConfigError("delta_elo must be non-zero (no finite n detects 0 Elo)")
    s1 = elo_to_score(abs(delta_elo))
    _check_rates(alpha, draw_rate, s1, power)
    sd0 = math.sqrt((1.0 - draw_rate) / 4.0)
    sd1 = math.sqrt(max(score_variance(s1, draw_rate), 0.0))
    za, zb = _z_alpha(alpha, two_sided), _N01.inv_cdf(power)
    n = ((za * sd0 + zb * sd1) / (s1 - 0.5)) ** 2
    return max(1, int(math.ceil(n - 1e-9)))


# =============================================================================
# SPRT
# =============================================================================
@dataclass(frozen=True)
class SPRTResult:
    """decision: 'accept0' | 'accept1' | 'continue'. n = games (or pairs
    when paired). counts: outcome counts over `support`."""
    decision: str
    llr: float
    lower: float
    upper: float
    n: int
    paired: bool
    elo0: float
    elo1: float
    counts: tuple[int, ...] = field(default=())
    score: float = math.nan


def sprt_bounds(alpha: float = 0.05, beta: float = 0.05) -> tuple[float, float]:
    """Wald's (lower, upper) LLR bounds."""
    if not (0.0 < alpha < 1.0 and 0.0 < beta < 1.0) or alpha + beta >= 1.0:
        raise ConfigError(f"SPRT needs alpha, beta in (0, 1) with alpha + beta < 1, "
                          f"got {alpha}, {beta}")
    return math.log(beta / (1.0 - alpha)), math.log((1.0 - beta) / alpha)


BISECT_ITERS = 64           # float64 bisection on an O(1) interval converges by ~55


def mle_with_mean(p_hat: np.ndarray, x: np.ndarray, s: float) -> np.ndarray:
    """The distribution on support x maximising sum p_hat log p subject to
    mean s: p_i = p_hat_i / (1 + theta (x_i - s)), theta by bisection on
    the open interval keeping every denominator positive. p_hat > 0
    everywhere and min x < s < max x are required. p_hat may be batched
    (..., K); every row is solved at once."""
    p_hat = np.asarray(p_hat, dtype=np.float64)
    d = np.asarray(x, dtype=np.float64) - float(s)
    if not (d.min() < 0.0 < d.max()):
        raise ConfigError(f"mean {s} is not inside the support [{x.min()}, {x.max()}]")
    lo, hi = -1.0 / d.max(), -1.0 / d.min()
    # g(theta) = sum p_hat d / (1 + theta d) decreases strictly on (lo, hi)
    span = hi - lo
    shape = p_hat.shape[:-1] + (1,)
    a = np.full(shape, lo + span * 1e-12)
    b = np.full(shape, hi - span * 1e-12)
    for _ in range(BISECT_ITERS):
        m = 0.5 * (a + b)
        g = np.sum(p_hat * d / (1.0 + m * d), axis=-1, keepdims=True)
        pos = g > 0.0
        a = np.where(pos, m, a)
        b = np.where(pos, b, m)
    theta = 0.5 * (a + b)
    p = p_hat / (1.0 + theta * d)
    return p / p.sum(axis=-1, keepdims=True)


def _counts(results: Any, paired: bool) -> tuple[np.ndarray, np.ndarray]:
    """Outcome counts over the support: per-game scores in {0, 1/2, 1}, or
    (paired) per-pair (a, b) game scores / pair totals in {0, 1/2, ..., 2}."""
    r = np.asarray(results, dtype=np.float64)
    if paired:
        if r.ndim == 2:
            if r.shape[1] != 2:
                raise SchemaError(f"paired results must be (n, 2), got {r.shape}")
            r = r.sum(axis=1)
        elif r.ndim != 1:
            raise SchemaError(f"paired results must be (n, 2) or (n,), got {r.shape}")
        x, idx = PENTANOMIAL, np.rint(r * 2.0)
        ok = np.isclose(r * 2.0, idx) & (idx >= 0) & (idx <= 4)
    else:
        r = r.reshape(-1)
        x, idx = TRINOMIAL, np.rint(r * 2.0)
        ok = np.isclose(r * 2.0, idx) & (idx >= 0) & (idx <= 2)
    if r.size and not ok.all():
        bad = r[~ok][0]
        raise SchemaError(f"SPRT result {bad} is not a game score (0, 1/2, 1"
                          f"{'; pair totals 0..2 in halves' if paired else ''})")
    counts = np.bincount(idx.astype(np.int64), minlength=x.size)[: x.size]
    return x, counts


def sprt_llr(counts: np.ndarray, x: np.ndarray, elo0: float, elo1: float,
             prior: float = PRIOR_COUNT) -> float | np.ndarray:
    """Generalised SPRT log-likelihood ratio of H1 (elo1) over H0 (elo0)
    for outcome `counts` on support `x` (module docstring). counts (K,)
    -> float; batched (..., K) -> array (0 where no games)."""
    counts = np.asarray(counts, dtype=np.float64)
    reg = counts + prior
    p_hat = reg / reg.sum(axis=-1, keepdims=True)
    p0 = mle_with_mean(p_hat, x, elo_to_score(elo0))
    p1 = mle_with_mean(p_hat, x, elo_to_score(elo1))
    llr = np.sum(counts * (np.log(p1) - np.log(p0)), axis=-1)
    return float(llr) if llr.ndim == 0 else llr


def sprt(results: Any, elo0: float = 0.0, elo1: float = 10.0, alpha: float = 0.05,
         beta: float = 0.05, *, paired: bool = False) -> SPRTResult:
    """Sequential test of H0: elo = elo0 vs H1: elo = elo1 (elo1 > elo0)
    on the results so far, from the first entrant's point of view.
    results: per-game scores (0 / 0.5 / 1), or with paired=True per-pair
    (score_a, score_b) rows or pair totals. Call again as games arrive; the
    decision is 'accept0' | 'accept1' | 'continue'."""
    if not elo1 > elo0:
        raise ConfigError(f"SPRT needs elo1 > elo0, got {elo0}, {elo1}")
    lower, upper = sprt_bounds(alpha, beta)
    x, counts = _counts(results, paired)
    llr = sprt_llr(counts, x, elo0, elo1)
    decision = "accept1" if llr >= upper else "accept0" if llr <= lower else "continue"
    n = int(counts.sum())
    score = float(np.dot(counts, x) / n) if n else math.nan
    return SPRTResult(decision, llr, lower, upper, n, bool(paired), float(elo0),
                      float(elo1), tuple(int(c) for c in counts), score)


# =============================================================================
# HEAD-TO-HEAD SCORES FROM LEDGER ROWS
# =============================================================================
def head_to_head(rows: Iterable[Mapping[str, Any]], a: str, b: str, *,
                 primary_stream: str = "win", truncated_as: str = "tie",
                 paired: bool = False) -> np.ndarray:
    """A's scores against B from 2-seat ledger rows seating exactly {a, b}
    (duplicates dropped; truncated games score 1/2 under 'tie' or
    are dropped under 'exclude'). paired=True groups the rotations of one
    (cell, game_in_cell) -- the games sharing a seed -- into (n, 2) rows;
    incomplete pairs are dropped."""
    if truncated_as not in ("tie", "exclude"):
        raise ConfigError("truncated_as must be 'tie' or 'exclude'")
    games: list[tuple[Any, float]] = []
    for r in rows:
        if r.get("duplicate_of") is not None or int(r.get("num_players", 0)) != 2:
            continue
        seats = {str(s["entrant"]): int(s["seat"]) for s in r["slots"]}
        if set(seats) != {a, b} or len(r["slots"]) != 2:
            continue
        if not r.get("finished", True):
            if truncated_as == "exclude":
                continue
            v = 0.5
        else:
            v = float(r["returns"][primary_stream][seats[a]])
            if not 0.0 <= v <= 1.0:
                raise SchemaError(f"stream {primary_stream!r} gives {v} outside [0, 1]; "
                                  f"head-to-head needs a prob primary stream")
        key = (r.get("study"), r.get("cell"), r.get("game_in_cell", r.get("game_idx")),
               tuple(r.get("seed_key") or ()))
        games.append((key, v))
    if not paired:
        return np.asarray([v for _, v in games], dtype=np.float64)
    by: dict[Any, list[float]] = {}
    for k, v in games:
        by.setdefault(k, []).append(v)
    pairs = [vs[:2] for vs in by.values() if len(vs) >= 2]
    return np.asarray(pairs, dtype=np.float64).reshape(-1, 2)


# =============================================================================
# RANK SCORE: A VS B AT TABLES OF ANY SIZE
# =============================================================================
RANK_MIN_GROUPS = 5         # fewer independent deals: no interval ("n too small")
N_TOO_SMALL = "n too small"


def _t975(df: int) -> float:
    """97.5% quantile of Student's t, Cornish-Fisher expansion around the
    normal one (within 0.3% for df >= 4; numpy has no t quantile)."""
    z = _N01.inv_cdf(0.975)
    return (z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3))


def seat_rank_scores(row: Mapping[str, Any], primary_stream: str = "win") -> np.ndarray:
    """Per seat the normalised finishing place, 1 = first, 0 = last, tied
    seats sharing the mean of their places (ratings.ranking_of: the primary
    return, then rank_key)."""
    blocks = ranking_of(row, primary_stream)
    n = sum(len(b) for b in blocks)
    out, ahead = np.empty(n), 0
    for b in blocks:
        out[list(b)] = (n - 1 - ahead - (len(b) - 1) / 2) / (n - 1)
        ahead += len(b)
    return out


def rank_score(rows: Iterable[Mapping[str, Any]], a: str, b: str, *, n: int | None = None,
               primary_stream: str = "win") -> dict[str, Any]:
    """A's score against B, 0.5 = even, at tables seating exactly {a, b} in
    any split of the N seats (n=None: every N; duplicates dropped).

    Per game: D = mean seat_rank_scores of A's seats - the same of B's, and
    score = 1/2 + (N - 1)/N * D. The factor makes 1 / 0 "every A seat
    finished ahead of / behind every B seat" at any N and any split; the
    score then equals the share of (A seat, B seat) pairs that A won, ties
    1/2, and at N = 2 the win share. A truncated game is one tie: 1/2, as in
    head_to_head and the ratings.

    Interval (95%): the rotations of one deal share a seed, so the
    independent unit is the group (study, cell, game_in_cell). Cluster-robust
    SE of the mean over games, Student t with groups - 1 degrees of freedom,
    clamped to [0, 1]; Wilson over the groups when they do not vary (never
    zero width). Below RANK_MIN_GROUPS groups lo / hi are None and note is
    N_TOO_SMALL. Returns {score, lo, hi, n_games, n_groups, note}; score None
    without games."""
    groups: dict[tuple, list[float]] = {}
    for r in rows:
        k = int(r["num_players"])
        if r.get("duplicate_of") is not None or (n is not None and k != int(n)):
            continue
        sa = [int(s["seat"]) for s in r["slots"] if str(s["entrant"]) == a]
        sb = [int(s["seat"]) for s in r["slots"] if str(s["entrant"]) == b]
        if not sa or not sb or len(sa) + len(sb) != k:
            continue
        v = 0.5
        if r.get("finished", True):
            q = seat_rank_scores(r, primary_stream)
            v = 0.5 + (k - 1) / k * float(q[sa].mean() - q[sb].mean())
        groups.setdefault(_clusters([r])[0], []).append(v)
    g = len(groups)
    if not g:
        return {"score": None, "lo": None, "hi": None, "n_games": 0, "n_groups": 0,
                "note": None}
    sums = np.array([math.fsum(v) for v in groups.values()])
    cnts = np.array([len(v) for v in groups.values()], np.float64)
    m = min(max(float(sums.sum() / cnts.sum()), 0.0), 1.0)
    out = {"score": m, "lo": None, "hi": None, "n_games": int(cnts.sum()), "n_groups": g,
           "note": None}
    if g < RANK_MIN_GROUPS:
        out["note"] = N_TOO_SMALL
        return out
    resid = sums - m * cnts
    se = math.sqrt(g / (g - 1) * float(resid @ resid)) / float(cnts.sum())
    if se < 1e-9:
        out["lo"], out["hi"] = wilson(m, g)
    else:
        h = _t975(g - 1) * se
        out["lo"], out["hi"] = max(0.0, m - h), min(1.0, m + h)
    return out


# =============================================================================
# HELD-OUT RE-EVALUATION
# =============================================================================
@dataclass
class HeldOut:
    """original / held_out: {split: entrant dict of eval.ratings.fit} for
    best_id (elo, lo, hi, games, ...). result: the new study's StudyResult."""
    study_from: str
    study: str
    best_id: str
    original: dict
    held_out: dict
    result: Any = None
    plan: Any = None

    def shrinkage(self) -> dict[str, float]:
        """original minus held-out Elo per split present in both (the
        winner's-curse estimate)."""
        return {k: float(self.original[k]["elo"] - self.held_out[k]["elo"])
                for k in self.original if k in self.held_out}


def held_out_plan(plan: Any, best_id: str, study: str, *, cells: str = "involving") -> Any:
    """A copy of `plan` for a fresh study: new seed keys [crc32(study),
    cell] (so every game gets new seeds), keeping the
    cells that seat best_id (cells='involving', default) or all of them."""
    import zlib

    from bgrl.eval.design import Plan
    if cells not in ("involving", "all"):
        raise ConfigError(f"held_out cells must be 'involving' or 'all', got {cells!r}")
    if study == plan.study:
        raise ConfigError("held-out study must differ from the original (new seeds)")
    keep = [c for c in plan.cells if cells == "all" or best_id in c["composition"]]
    if not keep:
        raise ConfigError(f"no cell of study {plan.study!r} seats {best_id!r}")
    key = zlib.crc32(study.encode())
    new_cells = []
    for i, c in enumerate(keep):
        d = dict(c)
        d["cell"] = i
        d["seed_key"] = [key, i]
        new_cells.append(d)
    params = dict(plan.params)
    params["held_out_of"] = {"study": plan.study, "best_id": best_id, "cells": cells}
    return Plan(study=study, entrants=tuple(plan.entrants), anchors=tuple(plan.anchors),
                cells=tuple(new_cells), params=params)


def _estimates(rows: Sequence[Mapping[str, Any]], best_id: str, anchor: str | None,
               fit_kw: Mapping[str, Any]) -> dict:
    from bgrl.eval import ratings as R
    res = R.fit(rows, anchor=anchor, **fit_kw)
    return {k: dict(v["entrants"][best_id]) for k, v in res.items()
            if not k.startswith("_") and best_id in v.get("entrants", {})}


def held_out(study_from: str, best_id: str, cfg: Any = None, *, game: str,
             eval_root: str | os.PathLike, runs_root: str | os.PathLike | None = None,
             study: str | None = None, cells: str = "involving",
             anchor: str | None = None, n_boot: int = 200, seed: int = 0) -> HeldOut:
    """Re-evaluate best_id (picked as the best of study_from) in a FRESH
    study with new seeds: reads eval_root/study_from/plan.json, runs
    held_out_plan(...) through eval.tournament.run_study and returns
    best_id's rating in both studies. anchor defaults to the plan's first
    anchor. Truncation handling follows cfg.truncated_as."""
    from pathlib import Path

    from bgrl.core.io import read_json
    from bgrl.eval import ledger as L
    from bgrl.eval import tournament as T
    from bgrl.eval.design import Plan
    cfg = cfg or T.TournamentConfig()
    src = Path(eval_root) / study_from
    plan_path = src / T.PLAN_NAME
    if not plan_path.exists():
        raise ConfigError(f"study {study_from!r} has no plan ({plan_path})")
    plan = Plan.from_json(read_json(plan_path))
    study = study or f"{study_from}.heldout"
    new_plan = held_out_plan(plan, best_id, study, cells=cells)
    anchor = anchor if anchor is not None else (plan.anchors[0] if plan.anchors else None)
    res = T.run_study(study, new_plan, cfg, game=game, eval_root=eval_root,
                      runs_root=runs_root)
    gm_stream = _primary_stream(game)
    fit_kw = {"truncated_as": cfg.truncated_as, "n_boot": n_boot, "seed": seed,
              "primary_stream": gm_stream}
    orig = _estimates(L.read(src / L.LEDGER_NAME), best_id, anchor, fit_kw)
    new = _estimates(L.read(res.ledger_path), best_id, anchor, fit_kw)
    return HeldOut(study_from, study, best_id, orig, new, res, new_plan)


def _primary_stream(game: str) -> str:
    from bgrl.core.game import load_game
    return str(getattr(load_game(game), "primary_stream", "win"))


# =============================================================================
# FAIR-SHARE ANCHOR SCORES, TRENDS, INSTABILITY
# =============================================================================
def _seat_shares(row: Mapping[str, Any], primary: str) -> np.ndarray:
    """Per-seat share of the game's primary result (sums to 1 when the
    primary stream is a win share; ties already split by the game)."""
    r = np.asarray(row["returns"][primary], np.float64)
    tot = r.sum()
    return r / tot if tot > 0 else np.full(len(r), 1.0 / len(r))


def _clusters(rows: Sequence[Mapping[str, Any]]) -> list[tuple]:
    """Cluster key per row: (study, cell, game_in_cell) -- the rotations of
    one deal are not independent games."""
    return [(r.get("study"), r.get("cell"), r.get("game_in_cell", r.get("game_idx")))
            for r in rows]


def _cluster_boot(values: np.ndarray, keys: Sequence[tuple], n_boot: int, seed: int
                  ) -> tuple[float | None, float | None]:
    if len(values) < 2 or n_boot <= 0:
        return None, None
    uniq: dict[tuple, list[int]] = {}
    for i, k in enumerate(keys):
        uniq.setdefault(k, []).append(i)
    groups = list(uniq.values())
    sums = np.array([values[g].sum() for g in groups])
    cnts = np.array([len(g) for g in groups], np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    est = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(est, [0.025, 0.975])
    return float(lo), float(hi)


def fair_share_score(rows: Iterable[Mapping[str, Any]], entrant: str, *, n: int | None = None,
                     primary_stream: str = "win", n_boot: int = 200, seed: int = 0
                     ) -> dict[str, Any]:
    """The entrant's mean per-seat share of the primary result times N (the
    table size): 1.0 is a fair share at any N, 2.0 twice it. Rows are the
    finished, non-duplicate games with N seats (n=None: every N, each game
    scaled by its own N) in which the entrant holds at least one seat; a
    game counts once (the mean over the entrant's seats in it).
    CI: cluster bootstrap over (study, cell, game_in_cell). BOUNDARY:
    when every game is lost (or every game won, or the
    bootstrap has no spread) the percentile bootstrap returns [0, 0], which
    reads as certainty; the CI is then the Wilson interval of the per-game
    share (score / the game's best possible score N / seats held) over the
    number of independent clusters, scaled back (method 'wilson').
    Returns {score, lo, hi, n_games, n, method}."""
    vals, keys, caps = [], [], []
    for r in rows:
        if r.get("duplicate_of") is not None or not r.get("finished", True):
            continue
        k = int(r["num_players"])
        if n is not None and k != int(n):
            continue
        seats = [int(s["seat"]) for s in r["slots"] if str(s["entrant"]) == entrant]
        if not seats:
            continue
        sh = _seat_shares(r, primary_stream)
        vals.append(float(sh[seats].mean()) * k)
        caps.append(k / len(seats))
        keys.append(_clusters([r])[0])
    v = np.asarray(vals, np.float64)
    if v.size == 0:
        return {"score": None, "lo": None, "hi": None, "n_games": 0, "n": n, "method": None}
    lo, hi = _cluster_boot(v, keys, n_boot, seed)
    method = "cluster_bootstrap"
    u = v / np.asarray(caps, np.float64)
    if n_boot > 0 and (lo is None or hi is None or hi - lo <= 0.0
                       or bool(np.all(u <= 0.0)) or bool(np.all(u >= 1.0))):
        cap = float(np.mean(caps))
        w_lo, w_hi = wilson(float(u.mean()), len(set(keys)))
        lo, hi, method = w_lo * cap, w_hi * cap, "wilson"
    return {"score": float(v.mean()), "lo": lo, "hi": hi, "n_games": int(v.size), "n": n,
            "method": method}


def finished_ahead(rows: Iterable[Mapping[str, Any]], entrant: str, other: str, *,
                   primary_stream: str = "win", n_boot: int = 200, seed: int = 0
                   ) -> dict[str, Any]:
    """Rank-based variant: over games seating both, the share of (entrant
    seat, other seat) pairs in which the entrant's seat finished ahead
    (ranked by the primary return; ties count 1/2). 0.5 = even."""
    vals, keys = [], []
    for r in rows:
        if r.get("duplicate_of") is not None or not r.get("finished", True):
            continue
        a = [int(s["seat"]) for s in r["slots"] if str(s["entrant"]) == entrant]
        b = [int(s["seat"]) for s in r["slots"] if str(s["entrant"]) == other]
        if not a or not b:
            continue
        ret = np.asarray(r["returns"][primary_stream], np.float64)
        pair = [1.0 if ret[i] > ret[j] else 0.5 if ret[i] == ret[j] else 0.0
                for i in a for j in b]
        vals.append(float(np.mean(pair)))
        keys.append(_clusters([r])[0])
    v = np.asarray(vals, np.float64)
    if v.size == 0:
        return {"score": None, "lo": None, "hi": None, "n_games": 0}
    lo, hi = _cluster_boot(v, keys, n_boot, seed)
    return {"score": float(v.mean()), "lo": lo, "hi": hi, "n_games": int(v.size)}


def theil_sen_trend(x: Sequence[float], y: Sequence[float]) -> tuple[float | None, float | None]:
    """(slope, intercept): the median of pairwise slopes (robust to
    outliers); None when fewer than 2 distinct x."""
    xa, ya = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[ok], ya[ok]
    if len(np.unique(xa)) < 2:
        return None, None
    i, j = np.triu_indices(len(xa), k=1)
    dx = xa[j] - xa[i]
    keep = dx != 0
    slope = float(np.median((ya[j] - ya[i])[keep] / dx[keep]))
    return slope, float(np.median(ya - slope * xa))


_BOOT_CELLS = 2_000_000       # pairwise slopes per chunk (16 MB)


def _theil_sen_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """theil_sen_trend's slope for every row of x, y (rows, n), finite input;
    NaN for a row with fewer than 2 distinct x. Same values bit for bit."""
    i, j = np.triu_indices(x.shape[1], k=1)
    step = max(1, _BOOT_CELLS // max(1, len(i)))
    out = []
    for a in range(0, len(x), step):
        dx = x[a:a + step, j] - x[a:a + step, i]
        dy = y[a:a + step, j] - y[a:a + step, i]
        keep = dx != 0
        s = np.full(dx.shape, np.inf)            # dropped pairs sort last
        np.divide(dy, dx, out=s, where=keep)
        s.sort(axis=1)
        n = keep.sum(axis=1)
        r = np.arange(len(s))
        lo, hi = s[r, np.maximum(n - 1, 0) // 2], s[r, np.minimum(n // 2, s.shape[1] - 1)]
        with np.errstate(invalid="ignore"):
            out.append(np.where(n > 0, np.where(n % 2 == 1, lo, (lo + hi) / 2), np.nan))
    return np.concatenate(out)


def block_bootstrap_ci(x: Sequence[float], y: Sequence[float], fn: Any = None, *,
                       block: int | None = None, n_boot: int = 400, seed: int = 0,
                       level: float = 0.95) -> tuple[float | None, float | None]:
    """CI of fn(x, y) (default: the Theil-Sen slope) under a moving-block
    bootstrap of consecutive points (keeps autocorrelation; block default
    ~ n ** (1/3), at least 2)."""
    xa, ya = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[ok], ya[ok]
    n = len(xa)
    if n < 4:
        return None, None
    b = block or max(2, int(round(n ** (1 / 3))))
    b = min(b, n)
    rng = np.random.default_rng(seed)
    k = int(math.ceil(n / b))
    if n_boot < 1:
        return None, None
    first = np.stack([rng.integers(0, n - b + 1, size=k) for _ in range(n_boot)])
    idx = (first[:, :, None] + np.arange(b)).reshape(n_boot, -1)[:, :n]
    idx.sort(axis=1)
    if fn is None:
        vals = _theil_sen_slopes(xa[idx], ya[idx])
        est = vals[np.isfinite(vals)]
    else:
        est = [v for v in (fn(xa[i], ya[i]) for i in idx) if v is not None and np.isfinite(v)]
    if len(est) < max(10, n_boot // 4):
        return None, None
    a = (1 - level) / 2
    lo, hi = np.quantile(est, [a, 1 - a])
    return float(lo), float(hi)


def trend(x: Sequence[float], y: Sequence[float], *, n_boot: int = 400, seed: int = 0
          ) -> dict[str, Any]:
    """{'slope', 'lo', 'hi', 'verdict'}: verdict 'up' / 'down' only when the
    block-bootstrap CI of the Theil-Sen slope excludes 0, else 'flat'
    ('unknown' with too few points)."""
    slope, _ = theil_sen_trend(x, y)
    lo, hi = block_bootstrap_ci(x, y, n_boot=n_boot, seed=seed)
    if slope is None or lo is None or hi is None:
        verdict = "unknown"
    elif lo > 0:
        verdict = "up"
    elif hi < 0:
        verdict = "down"
    else:
        verdict = "flat"
    return {"slope": slope, "lo": lo, "hi": hi, "verdict": verdict}


INSTABILITY_METHODS = ("diff", "residual", "raw")


def instability_ratio(scores: Sequence[float], se: Sequence[float], *,
                      method: str = "diff", x: Sequence[float] | None = None
                      ) -> float | None:
    """Cycle-to-cycle movement of a per-cycle score divided by its median
    within-cycle standard error: ~1 means the movement is measurement
    noise; well above 1 means the policy itself moves (oscillates) between
    cycles. Points with SE <= 0 or non-finite values are skipped.
    method:
      'diff'      (default) SD of first differences / sqrt(2). A trend
                  moves consecutive points by about slope x spacing only,
                  so a learning curve does not inflate the ratio.
      'residual'  SD of the residuals around the Theil-Sen line over x
                  (default: the point index). Kept for comparison: it
                  removes a LINEAR trend only, so a curved learning curve
                  (rise then plateau) still inflates it, while 'diff'
                  removes any slow drift; with a straight-line trend the two
                  agree.
      'raw'       the SD of the scores; counts a whole rise as movement."""
    if method not in INSTABILITY_METHODS:
        raise ConfigError(f"instability method must be one of {INSTABILITY_METHODS}",
                          context={"method": method})
    s = np.asarray(scores, np.float64)
    e = np.asarray(se, np.float64)
    xs = np.arange(len(s), dtype=np.float64) if x is None else np.asarray(x, np.float64)
    ok = np.isfinite(s) & np.isfinite(e) & (e > 0) & np.isfinite(xs)
    if ok.sum() < 3:
        return None
    s, e, xs = s[ok], e[ok], xs[ok]
    if method == "raw":
        sd = float(np.std(s, ddof=1))
    elif method == "diff":
        sd = float(np.std(np.diff(s), ddof=1)) / math.sqrt(2.0)
    else:
        slope, icpt = theil_sen_trend(xs, s)
        if slope is None:
            return None
        sd = float(np.std(s - (slope * xs + icpt), ddof=2))
    return float(sd / np.median(e))


# =============================================================================
# RECENT TREND AND DRAWDOWN
# =============================================================================
RECENT_MIN_POINTS = 10        # the recent-trend window holds at least 10 cycles ...
RECENT_FRAC = 0.25            # ... or the last 25% of the run's steps, whichever is more
DRAWDOWN_WINDOW = 3           # rolling median of the last 3 cycles
DRAWDOWN_Z = 3.0              # flag when the gap exceeds 3 combined SE
# SD of the median of w iid normal draws, in units of one draw's SD (exact
# small-sample values; 1.2533 / sqrt(w) asymptotically)
_MEDIAN_SD = {1: 1.0, 2: 0.7071, 3: 0.6698, 4: 0.5460, 5: 0.5356}


def recent_window(x: Sequence[float], *, min_points: int = RECENT_MIN_POINTS,
                  frac: float = RECENT_FRAC) -> int:
    """Index of the first point of the trailing 'recent' window over
    sorted x: the points in the last `frac` of the x range, but at least
    the last `min_points` (all of them when there are fewer)."""
    xa = np.asarray(x, np.float64)
    n = len(xa)
    if n == 0:
        return 0
    first = max(0, n - int(min_points))
    lo = xa[-1] - float(frac) * (xa[-1] - xa[0])
    by_x = int(np.searchsorted(xa, lo, side="left"))
    return min(first, by_x)


def recent_trend(x: Sequence[float], y: Sequence[float], *, min_points: int = RECENT_MIN_POINTS,
                 frac: float = RECENT_FRAC, n_boot: int = 400, seed: int = 0) -> dict[str, Any]:
    """stats.trend over the trailing window (recent_window): 'is it still
    improving / has it turned?', which the whole-run slope cannot answer --
    a run that rose and then collapsed still has a positive whole-run
    slope. Points are sorted by x; non-finite points dropped. Returns
    trend's dict + {'from_x', 'n'} (the window's first x and size)."""
    xa, ya = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[ok], ya[ok]
    o = np.argsort(xa, kind="stable")
    xa, ya = xa[o], ya[o]
    i = recent_window(xa, min_points=min_points, frac=frac)
    xw, yw = xa[i:], ya[i:]
    t = trend(xw, yw, n_boot=n_boot, seed=seed) if len(xw) >= 4 else \
        {"slope": None, "lo": None, "hi": None, "verdict": "unknown"}
    return {**t, "from_x": float(xw[0]) if len(xw) else None, "n": int(len(xw))}


def rolling_median(y: Sequence[float], window: int = DRAWDOWN_WINDOW) -> np.ndarray:
    """Trailing rolling median: element i is the median of y[i-w+1 .. i]
    (fewer at the start)."""
    ya = np.asarray(y, np.float64)
    return np.array([float(np.median(ya[max(0, i - window + 1):i + 1]))
                     for i in range(len(ya))])


def _median_se(se: np.ndarray, i: int, window: int) -> float:
    s = se[max(0, i - window + 1):i + 1]
    k = len(s)
    f = _MEDIAN_SD.get(k, 1.2533 / math.sqrt(k))
    return float(f * math.sqrt(float(np.mean(s ** 2))))


def between_cycle_sd(y: Sequence[float], se: Sequence[float]) -> float:
    """tau: the SD of the true per-cycle level around its slow drift, beyond
    measurement noise. Robust: 1.4826 x MAD of the first differences /
    sqrt(2) gives the total cycle-to-cycle SD (a trend, a few big jumps or
    one collapse barely move it); tau^2 = that^2 - median(se)^2, floored at
    0. Fewer than 4 points -> 0."""
    ya, ea = np.asarray(y, np.float64), np.asarray(se, np.float64)
    if len(ya) < 4:
        return 0.0
    d = np.diff(ya)
    tot = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(2.0)
    pos = ea[np.isfinite(ea) & (ea > 0)]
    m = float(np.median(pos)) if pos.size else 0.0
    return math.sqrt(max(0.0, tot * tot - m * m))


def drawdown(x: Sequence[float], y: Sequence[float], se: Sequence[float], *,
             window: int = DRAWDOWN_WINDOW, z: float = DRAWDOWN_Z,
             level: float = 0.95) -> dict[str, Any]:
    """Is the series down from its peak? Over points sorted by x:
      level     the trailing rolling median of `window` cycles (one bad
                cycle never moves a median of 3: at least 2 of the last 3
                cycles must be low -- the persistence rule);
      peak      the running max of the level, over full windows;
      now       the current level; gap = now - peak (<= 0).
    UNCERTAINTY. Each point's SE combines its measurement SE (`se`, from
    its CI; SE <= 0 / missing counts as 0) with tau, the series' own
    between-cycle SD (between_cycle_sd): the question is whether the
    policy's LEVEL dropped, and cycle-to-cycle policy oscillation is noise
    for that question (a series that swings 0.5 <-> 1.6 every cycle is not
    'down' because its last median is below its luckiest one). The SE of a
    median of w points is the exact small-sample factor x their RMS SE;
    the gap's SE is the two levels' SEs combined (independent windows).
    flagged = the gap is more than z combined SE below 0 (z = 3; with the
    max over many windows this keeps a flat series unflagged in >= 97% of
    runs, see the unit test). Fewer than 2 x window points -> not flagged
    (reason 'too few cycles').
    Returns {peak_x, peak, now_x, now, gap, se, lo, hi, z, flagged, tau,
    window, n, reason}; lo / hi = the gap's `level` CI."""
    xa, ya = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ea = np.asarray(se, np.float64)
    ok = np.isfinite(xa) & np.isfinite(ya)
    xa, ya, ea = xa[ok], ya[ok], ea[ok]
    o = np.argsort(xa, kind="stable")
    xa, ya, ea = xa[o], ya[o], np.where(np.isfinite(ea[o]) & (ea[o] > 0), ea[o], 0.0)
    n = len(ya)
    out: dict[str, Any] = {"peak_x": None, "peak": None, "now_x": None, "now": None,
                           "gap": None, "se": None, "lo": None, "hi": None, "z": None,
                           "flagged": False, "tau": None, "window": int(window), "n": int(n),
                           "reason": None}
    if n < 2 * window:
        out["reason"] = "too few cycles"
        return out
    tau = between_cycle_sd(ya, ea)
    eff = np.sqrt(ea ** 2 + tau ** 2)
    med = rolling_median(ya, window)
    start = window - 1
    ip = start + int(np.argmax(med[start:]))
    now = float(med[-1])
    peak = float(med[ip])
    gap = now - peak
    s = math.hypot(_median_se(eff, ip, window), _median_se(eff, n - 1, window))
    q = _N01.inv_cdf(0.5 + level / 2)
    # the peak's x: the point of the peak window that holds the median
    # value (the checkpoint a rollback would go to), not the window's end
    win = np.arange(ip - window + 1, ip + 1)
    jp = int(win[np.argmin(np.abs(ya[win] - peak))])
    out.update(peak_x=float(xa[jp]), peak=peak, now_x=float(xa[-1]), now=now, gap=gap,
               se=s, lo=gap - q * s if s > 0 else None, hi=gap + q * s if s > 0 else None,
               tau=tau)
    if s <= 0.0:
        out["reason"] = "no spread: every point at the boundary"
        return out
    out["z"] = gap / s
    out["flagged"] = bool(gap < 0 and gap / s < -float(z))
    return out


# =============================================================================
# MULTIPLICITY AND A PERMUTATION NULL
# =============================================================================
def bh_qvalues(p: Sequence[float | None]) -> list[float | None]:
    """Benjamini-Hochberg q-values (step-up, monotone, capped at 1) over the
    finite p-values of one family; None / non-finite entries stay None and
    do not count in the family size. q_i <= alpha <=> rejected by BH at
    FDR alpha."""
    idx = [i for i, v in enumerate(p) if v is not None and np.isfinite(v)]
    out: list[float | None] = [None] * len(p)
    m = len(idx)
    if not m:
        return out
    pv = np.clip(np.asarray([float(p[i]) for i in idx]), 0.0, 1.0)
    o = np.argsort(pv, kind="stable")
    q = pv[o] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.minimum(q, 1.0)
    for k, j in enumerate(o):
        out[idx[j]] = float(q[k])
    return out


def _lag1_rows(a: np.ndarray) -> np.ndarray:
    """Lag-1 autocorrelation of each row (the dash.cycling.lag1 formula)."""
    d = a - a.mean(axis=-1, keepdims=True)
    den = (d * d).sum(axis=-1)
    num = (d[..., :-1] * d[..., 1:]).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-300, num / np.where(den > 1e-300, den, 1.0), np.nan)


def lag1_perm_null(series: Sequence[float | None], n_perm: int = 999, *, seed: int = 0
                   ) -> dict[str, Any]:
    """Permutation null of the lag-1 autocorrelation: shuffle
    the order of the cycles n_perm times (exchangeable under 'no serial
    dependence'), recompute lag-1 each time. Over the finite values in
    order. Returns {lag1, p (two-sided), p_neg (P[null <= lag1]), p_pos
    (P[null >= lag1]), lo, hi (the null's central 95%), n, n_perm}; p-values
    use the (k + 1) / (n_perm + 1) rule, so never 0. Fewer than 4 points or
    a constant series -> every field None except n."""
    a = np.asarray([np.nan if v is None else v for v in series], np.float64)
    a = a[np.isfinite(a)]
    n = int(a.size)
    out: dict[str, Any] = {"lag1": None, "p": None, "p_neg": None, "p_pos": None,
                           "lo": None, "hi": None, "n": n, "n_perm": int(n_perm)}
    if n < 4:
        return out
    r = float(_lag1_rows(a[None, :])[0])
    if not np.isfinite(r):
        return out
    rng = np.random.default_rng(seed)
    perm = np.argsort(rng.random((int(n_perm), n)), axis=1)
    null = _lag1_rows(a[perm])
    null = null[np.isfinite(null)]
    k = null.size
    eps = 1e-12
    p_neg = (1 + int((null <= r + eps).sum())) / (k + 1)
    p_pos = (1 + int((null >= r - eps).sum())) / (k + 1)
    # two-sided around the null's centre (E[lag1] = -1/n under exchangeability)
    c = -1.0 / n
    p_two = (1 + int((np.abs(null - c) >= abs(r - c) - eps).sum())) / (k + 1)
    lo, hi = np.quantile(null, [0.025, 0.975])
    out.update(lag1=r, p=float(min(1.0, p_two)), p_neg=float(p_neg), p_pos=float(p_pos),
               lo=float(lo), hi=float(hi))
    return out


__all__ = ["elo_to_score", "score_to_elo", "wilson", "mean_ci", "score_variance", "power", "games_needed",
           "SPRTResult", "sprt_bounds", "mle_with_mean", "sprt_llr", "sprt", "head_to_head",
           "HeldOut", "held_out_plan", "held_out", "TRINOMIAL", "PENTANOMIAL",
           "fair_share_score", "finished_ahead", "rank_score", "seat_rank_scores",
           "RANK_MIN_GROUPS", "N_TOO_SMALL", "theil_sen_trend", "block_bootstrap_ci",
           "trend", "instability_ratio", "INSTABILITY_METHODS", "clamp_ci", "diff_interval",
           "newcombe_diff", "recent_window", "recent_trend", "rolling_median",
           "between_cycle_sd", "drawdown", "RECENT_MIN_POINTS", "RECENT_FRAC",
           "DRAWDOWN_WINDOW", "DRAWDOWN_Z", "bh_qvalues", "lag1_perm_null"]

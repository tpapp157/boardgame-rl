"""V-trace, GAE and Monte-Carlo targets over ONE seat's decision
subsequence, plus the per-seat split.

Two facts to keep in mind:
  * the acting seat can change mid-turn, so a trajectory is split by the
    seat that ACTED at each step -- never assume alternation;
  * a truncated game is not a terminal: its last value is a bootstrap
    (the learner's own value from self-play) that enters exactly once.
Rewards are terminal-only per stream: zero except at a seat's last logged
step. Computation is float64; results are float32.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def _f64(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _per_step(x, n: int, what: str) -> np.ndarray:
    """A number, or one number per step, in [0, 1] -> (n,) float64."""
    a = np.broadcast_to(np.asarray(x, dtype=np.float64), (n,))
    if not ((a >= 0.0) & (a <= 1.0)).all():
        raise ValueError(f"{what} must be in [0, 1], got {x}")
    return a


def vtrace(rewards, values, ratios, bootstrap: float, *, rho_bar: float = 1.0,
           c_bar: float = 1.0, gamma=1.0, lam=1.0) -> tuple[np.ndarray, np.ndarray]:
    """Returns (v_hat, adv), each (n,) float32.
        rho_t = min(rho_bar, r_t), c_t = lam_t min(c_bar, r_t), V_n = bootstrap
        (lam: the trace lambda of IMPALA, Espeholt et al. 2018 sec 4.1)
        delta_t = rho_t (rew_t + gamma_t V_{t+1} - V_t)
        v_hat_t = V_t + delta_t + gamma_t c_t (v_hat_{t+1} - V_{t+1})
        adv_t = rho_t (rew_t + gamma_t v_hat_{t+1} - V_t), v_hat_n = bootstrap
    gamma, lam: a number, or an array with the factor from step t to step t+1
    (the last entry: from the last step to the end).
    Use bootstrap = 0.0 at a real terminal."""
    rew, v, r = _f64(rewards), _f64(values), _f64(ratios)
    n = len(v)
    if not (len(rew) == len(r) == n):
        raise ValueError(f"length mismatch: rewards {len(rew)}, values {n}, ratios {len(r)}")
    gamma, lam = _per_step(gamma, n, "gamma"), _per_step(lam, n, "lam")
    rho = np.minimum(rho_bar, r)
    c = lam * np.minimum(c_bar, r)
    v_next = np.append(v[1:], float(bootstrap))
    v_hat = np.empty(n)
    acc = 0.0
    for t in range(n - 1, -1, -1):
        delta = rho[t] * (rew[t] + gamma[t] * v_next[t] - v[t])
        acc = delta + gamma[t] * c[t] * acc
        v_hat[t] = v[t] + acc
    v_hat_next = np.append(v_hat[1:], float(bootstrap))
    adv = rho * (rew + gamma * v_hat_next - v)
    return v_hat.astype(np.float32), adv.astype(np.float32)


def gae(rewards, values, bootstrap: float, *, ratios=None, c_bar: float = 1.0,
        gamma=1.0, lam=1.0) -> np.ndarray:
    """GAE(lambda), (n,) float32:
        delta_t = rew_t + gamma_t V_{t+1} - V_t, V_n = bootstrap
        adv_t = delta_t + gamma_t lam_t c_t adv_{t+1}
    c_t = min(c_bar, r_t), or 1 when ratios is None (on-policy). gamma and lam
    as in vtrace. Use bootstrap = 0.0 at a real terminal."""
    rew, v = _f64(rewards), _f64(values)
    n = len(v)
    c = np.ones(n) if ratios is None else np.minimum(c_bar, _f64(ratios))
    if not (len(rew) == len(c) == n):
        raise ValueError(f"length mismatch: rewards {len(rew)}, values {n}, ratios {len(c)}")
    gamma, lam = _per_step(gamma, n, "gamma"), _per_step(lam, n, "lam")
    delta = rew + gamma * np.append(v[1:], float(bootstrap)) - v
    adv = np.empty(n)
    acc = 0.0
    for t in range(n - 1, -1, -1):
        acc = delta[t] + gamma[t] * lam[t] * c[t] * acc
        adv[t] = acc
    return adv.astype(np.float32)


def mc(values, returns) -> np.ndarray:
    """Monte-Carlo advantage G_t - V_t (GAE with lambda = 1 on-policy).
    returns: one number, or the discounted return G_t of every step."""
    return (np.asarray(returns, dtype=np.float64) - _f64(values)).astype(np.float32)


def per_seat(players, fn: Callable[..., Any], **kwargs: Any) -> Any:
    """Apply `fn` to each acting seat's ordered subsequence and scatter the
    results back to trajectory order.

    kwargs: arrays of length T are split by seat; a dict {seat: value}
    passes that seat's value (e.g. its terminal or bootstrap); anything
    else is passed through unchanged. `fn` may return an array, a tuple of
    arrays or a dict of arrays (each of the subsequence's length); the same
    structure comes back, each entry (T,) float32."""
    players = np.asarray(players).reshape(-1)
    T = len(players)
    out: Any = None

    def alloc(res):
        if isinstance(res, dict):
            return {k: np.zeros(T, np.float32) for k in res}
        if isinstance(res, tuple):
            return tuple(np.zeros(T, np.float32) for _ in res)
        return np.zeros(T, np.float32)

    def put(dst, res, ix):
        if isinstance(res, dict):
            for k, val in res.items():
                dst[k][ix] = val
        elif isinstance(res, tuple):
            for d, val in zip(dst, res):
                d[ix] = val
        else:
            dst[ix] = res

    for seat in np.unique(players):
        ix = np.flatnonzero(players == seat)
        sub = {}
        for k, val in kwargs.items():
            if isinstance(val, dict):
                sub[k] = val[int(seat)]
            elif isinstance(val, np.ndarray | list | tuple) and len(val) == T:
                sub[k] = np.asarray(val)[ix]
            else:
                sub[k] = val
        res = fn(**sub)
        if out is None:
            out = alloc(res)
        put(out, res, ix)
    return out if out is not None else np.zeros(0, np.float32)


__all__ = ["vtrace", "gae", "mc", "per_seat"]

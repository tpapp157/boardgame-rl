"""Per-stream value targets and advantages for one game record, potential
shaping, the privileged baseline gate, and the epoch-level advantage modes.

Timing: targets are computed ONCE per epoch from the logged
values and the snapshot policy. Rows sampled at temperature != 1 are
ratio-corrected by default (cfg.tempered='correct'): they need target_probs,
since ratio 1 is wrong for them. cfg.tempered='exclude' marks them unusable
in StreamTargets.mask instead (their trajectory is still used as context).

Units: everything here is NORMALISED (game units / stream scale).
record.returns and record.bootstrap are stored in GAME units and are divided
by the stream's scale here; logged value:<stream> columns and `values` are
already normalised.

Time: lambda and gamma apply per unit of time between a seat's own
consecutive decisions (TargetConfig.time_unit; seat_dt). A finished game's
result counts as received with the seat's last decision, so the time after
that decision matters only for the bootstrap of a truncated game.

Potential shaping (GameHooks.shaping_potential): value targets v_hat
are ALWAYS the unshaped ones (the value head keeps predicting the true
return); only the ADVANTAGE uses the shaped TD error delta_t + k F_t with
F_t = gamma_t Phi(s_t+1) - Phi(s_t) over the seat's own steps (Phi after the
last step = phi_end: 0 at a terminal, Phi(s_T) at a truncation). That is
GAE / v-trace with the critic V + k Phi: at lambda = 1 the extra term
telescopes to -k Phi(s_t), a state-dependent baseline (unbiased); at
lambda < 1 it gives dense credit while V is poor. 'mc' targets and the
privileged baseline are left unshaped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from bgrl.core.errors import ConfigError, EngineError, SchemaError
from bgrl.learn.vtrace import gae, mc, vtrace

TARGET_KINDS = ("vtrace", "gae", "mc")
TEMPERED_MODES = ("correct", "exclude")
ADV_MODES = ("none", "rms_to_mc")
TIME_UNITS = ("decision", "turn", "game")
_TELESCOPE_TOL = 1e-6


@dataclass(frozen=True)
class TargetConfig:
    """targets: default target kind; rho_bar / c_bar: v-trace / GAE ratio
    clips; gamma: discount; time_unit: what lambda and gamma are counted in
    (seat_dt); k_shape: shaping coefficient (0 = off), one number
    for every stream or {stream: number} (unlisted streams: 0);
    privileged_baseline: use values['priv:<stream>'] as baseline
    (NOT IMPLEMENTED IN RUNS: nothing computes these values during training);
    tempered: 'correct' or 'exclude', for rows sampled at temperature != 1
    (module docstring)."""

    targets: str = "vtrace"
    rho_bar: float = 1.0
    c_bar: float = 1.0
    gamma: float = 1.0
    time_unit: str = "decision"
    k_shape: float | Mapping[str, float] = 0.0
    privileged_baseline: bool = False
    tempered: str = "correct"
    lam: Mapping[str, float] = field(default_factory=dict)
    """{stream: lambda} overriding StreamSpec.lam for the v-trace traces and
    GAE (empty: the game's StreamSpec.lam, default 1.0)."""

    def __post_init__(self) -> None:
        for s, v in dict(self.lam or {}).items():
            if not (isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0):
                raise ConfigError(f"lam[{s!r}] must be in [0, 1], got {v!r}")
        if self.targets not in TARGET_KINDS:
            raise ConfigError(f"targets must be one of {TARGET_KINDS}, got {self.targets!r}")
        if self.tempered not in TEMPERED_MODES:
            raise ConfigError(f"tempered must be one of {TEMPERED_MODES}, "
                              f"got {self.tempered!r}")
        if self.time_unit not in TIME_UNITS:
            raise ConfigError(f"time_unit must be one of {TIME_UNITS}, got {self.time_unit!r}")
        if not (0.0 < self.gamma <= 1.0):
            raise ConfigError(f"gamma must be in (0, 1], got {self.gamma}")
        if self.rho_bar <= 0 or self.c_bar <= 0:
            raise ConfigError("rho_bar and c_bar must be > 0")

    @property
    def shaped(self) -> bool:
        """Whether any stream has a non-zero shaping coefficient."""
        if isinstance(self.k_shape, Mapping):
            return any(v != 0.0 for v in self.k_shape.values())
        return self.k_shape != 0.0

    def k_of(self, stream: str) -> float:
        """The stream's own shaping coefficient."""
        return (self.k_shape.get(stream, 0.0) if isinstance(self.k_shape, Mapping)
                else self.k_shape)


def check_k_shape(k_shape: Any, streams: Sequence[Any]) -> None:
    """ConfigError when a {stream: k} k_shape names a stream the game lacks."""
    if isinstance(k_shape, Mapping):
        names = [s if isinstance(s, str) else s.name for s in streams]
        unknown = sorted(set(k_shape) - set(names))
        if unknown:
            raise ConfigError(f"learner.k_shape names unknown streams {unknown}; the game has "
                              f"{names}", context={"field": "k_shape"})


@dataclass(frozen=True)
class StreamTargets:
    v_hat: np.ndarray   # (T,) float32 value target (normalised units)
    adv: np.ndarray     # (T,) float32 policy advantage for this stream
    kind: str           # 'vtrace' | 'gae' | 'mc' (record-level: 'mc' if any seat forced)
    kinds: dict         # {seat: kind actually used}
    mask: np.ndarray    # (T,) bool: t >= lo and not an excluded tempered row
    ratios: np.ndarray  # (T,) float32 pi/mu used (1 where none)
    outcome: np.ndarray  # (T,) float64 discounted result (or bootstrap), normalised


def _where(record: Mapping[str, Any]) -> str:
    m = record.get("meta", {})
    return f"(spec={m.get('spec')!r}, seed={m.get('seed')!r})"


def seat_dt(record: Mapping[str, Any], ix: np.ndarray, unit: str) -> np.ndarray:
    """(n,) float64: the time from each of one seat's logged steps `ix` (in
    order) to its next one; the last entry is the time to the end.
      decision  1 everywhere
      turn      0 when the next step has the same turn_id, else 1; last: 1
      game      the difference of the engine's game_time"""
    n = len(ix)
    if unit == "decision":
        return np.ones(n)
    steps = record["steps"]
    if unit == "turn":
        turn = np.asarray(steps["turn_id"])[ix]
        return np.append((turn[1:] != turn[:-1]).astype(np.float64), 1.0)
    if unit != "game":
        raise ConfigError(f"time_unit must be one of {TIME_UNITS}, got {unit!r}")
    end = record["meta"].get("game_time_end")
    if "game_time" not in steps or end is None:
        raise SchemaError(f"record {_where(record)} has no game_time, which learner.time_unit "
                          f"'game' needs: it was played before the game's states had one")
    dt = np.diff(np.append(np.asarray(steps["game_time"], np.float64)[ix], float(end)))
    if not (dt >= 0).all():                    # also catches NaN
        raise EngineError(f"game_time decreases or is not finite in record {_where(record)}")
    return dt


def _seat_phi_rewards(phi: np.ndarray, phi_end: float, gamma: np.ndarray,
                      where: str, seat: int) -> np.ndarray:
    """F_t = gamma_t Phi_next - Phi_t over one seat's own steps, Phi_next at the
    last step = phi_end (0 at a terminal, Phi(s_T) at a truncation).
    Asserts telescoping: with D_t the product of the gammas before step t,
    |sum_t D_t F_t + Phi_first - D_n phi_end| < 1e-6 (catches NaN / overflow in
    a game's potential)."""
    phi = np.asarray(phi, dtype=np.float64)
    if not np.isfinite(phi).all() or not math.isfinite(phi_end):
        raise EngineError(f"shaping potential not finite for seat {seat} {where}")
    nxt = np.append(phi[1:], float(phi_end))
    F = gamma * nxt - phi
    disc = np.cumprod(np.append(1.0, gamma))
    resid = float(np.sum(disc[:-1] * F) + phi[0] - disc[-1] * float(phi_end))
    if abs(resid) >= _TELESCOPE_TOL * max(1.0, float(np.abs(phi).max(initial=0.0))):
        raise EngineError(f"shaping does not telescope for seat {seat} {where}: "
                          f"residual {resid:.3g}")
    return F


def _split_shaping(shaping: Any, T: int) -> tuple[np.ndarray, dict]:
    if isinstance(shaping, Mapping):
        phi = np.asarray(shaping["phi"], dtype=np.float64).reshape(-1)
        end = shaping.get("phi_end")
        ends = {} if end is None else {int(i): float(v) for i, v in enumerate(np.asarray(end))}
    else:
        phi, ends = np.asarray(shaping, dtype=np.float64).reshape(-1), {}
    if len(phi) != T:
        raise SchemaError(f"shaping has length {len(phi)}, record has {T} steps")
    return phi, ends


def _per_stream_shaping(shaping: Any, names: Sequence[str], T: int
                        ) -> dict[str, tuple[np.ndarray, dict]]:
    """{stream: (phi (T,), {seat: phi_end})} from either ONE potential for
    every stream ((T,) or {'phi', 'phi_end'}) or {stream: that form}
    (streams without an entry are unshaped)."""
    if isinstance(shaping, Mapping) and "phi" not in shaping:
        unknown = sorted(set(shaping) - set(names))
        if unknown:
            raise SchemaError(f"shaping names unknown streams {unknown}")
        return {s: _split_shaping(v, T) for s, v in shaping.items() if v is not None}
    one = _split_shaping(shaping, T)
    return {s: one for s in names}


def record_shaping(record: Mapping[str, Any], streams: Sequence[Any]) -> dict | None:
    """{stream: {'phi': (T,), 'phi_end': (N,)}} NORMALISED (/ scale) from a
    record's 'phi:<stream>' columns and 'phi_end' (game units); None when
    the record carries no potential."""
    steps = record["steps"]
    out = {}
    for st in streams:
        s = st if isinstance(st, str) else st.name
        col = steps.get(f"phi:{s}")
        if col is None:
            continue
        scale = 1.0 if isinstance(st, str) else float(st.scale)
        end = (record.get("phi_end") or {}).get(s)
        out[s] = {"phi": np.asarray(col, np.float64) / scale,
                  "phi_end": None if end is None else np.asarray(end, np.float64) / scale}
    return out or None


def build_targets(record: Mapping[str, Any], streams: Sequence[Any], cfg: TargetConfig,
                  *, values: Mapping[str, Any] | None = None, target_probs=None,
                  shaping: Any = None, lo: int = 0) -> dict[str, StreamTargets]:
    """Targets for every stream of one GameRecord.

    values: {stream: (T,)} normalised V(s_t); default the record's logged
      value:<stream>. 'priv:<stream>' entries feed the privileged baseline.
    target_probs: (T,) pi_snapshot(a_t|s_t); None means ratio 1 (valid only
      for the snapshot's own rows at temperature 1).
    shaping: NORMALISED potential: (T,) Phi(s_t) or {'phi': (T,), 'phi_end':
      (N,)} for every stream, or {stream: either form} (record_shaping
      builds it from a record); None or a k_shape of 0 = off. Shapes the
      advantage only, never v_hat (module doc).
    lo: steps < lo are left 0 (targets for t >= lo are exact)."""
    meta, steps = record["meta"], record["steps"]
    where = _where(record)
    if meta.get("abandoned"):
        raise SchemaError(f"abandoned record {where} has no targets")
    players = np.asarray(steps["player"]).astype(np.int64)
    T = len(players)
    mu = np.asarray(steps["behavior_prob"], dtype=np.float64)
    temp = np.asarray(steps["temperature"], dtype=np.float64)
    tempered = np.asarray(steps["sampled"], dtype=bool) & np.isfinite(temp) & (temp != 1.0)
    finished = bool(meta["finished"])
    if not finished and "bootstrap" not in record:
        raise SchemaError(f"truncated record {where} carries no bootstrap")

    # ratios pi/mu
    if target_probs is None:
        ratios = np.ones(T)
        if cfg.tempered == "correct" and tempered.any():
            raise ConfigError(f"record {where} has {int(tempered.sum())} rows sampled at "
                              f"temperature != 1: pass target_probs or use "
                              f"tempered='exclude'")
    else:
        tp = np.asarray(target_probs, dtype=np.float64).reshape(-1)
        if len(tp) != T:
            raise SchemaError(f"target_probs has length {len(tp)}, record has {T} steps")
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.where(np.isfinite(mu) & (mu > 0), tp / mu, 1.0)
    mask = np.arange(T) >= lo
    if cfg.tempered == "exclude":
        mask &= ~tempered

    check_k_shape(cfg.k_shape, streams)
    shaped: dict[str, tuple[np.ndarray, dict]] = {}
    if shaping is not None and cfg.shaped:
        shaped = _per_stream_shaping(shaping, [st.name for st in streams], T)

    seats = []                                 # (seat, its steps, dt, gamma per step)
    for p in np.unique(players):
        ix = np.flatnonzero(players == p)
        dt = seat_dt(record, ix, cfg.time_unit)
        seats.append((int(p), ix, dt, cfg.gamma ** dt))

    out: dict[str, StreamTargets] = {}
    for st in streams:
        s = st.name
        k = cfg.k_of(s)
        phi, ends = shaped.get(s, (None, {})) if k != 0.0 else (None, {})
        lam = float(dict(cfg.lam or {}).get(s, st.lam))
        if values is not None and s in values:
            V = np.asarray(values[s], dtype=np.float64).reshape(-1)
        elif f"value:{s}" in steps:
            V = np.asarray(steps[f"value:{s}"], dtype=np.float64)
        else:
            raise SchemaError(f"record {where} has no values for stream {s!r}")
        if len(V) != T:
            raise SchemaError(f"values[{s!r}] has length {len(V)}, record has {T} steps")
        priv = None
        if cfg.privileged_baseline:
            if (cfg.targets != "mc") and lam < 1.0:
                raise ConfigError(f"privileged baseline needs targets 'mc' or lam == 1; "
                                  f"stream {s!r} has targets {cfg.targets!r}, lam {lam} "
                                  f"(Baisero & Amato)")
            if values is None or f"priv:{s}" not in values:
                raise ConfigError(f"privileged baseline needs values['priv:{s}']")
            priv = np.asarray(values[f"priv:{s}"], dtype=np.float64).reshape(-1)
        v_hat, adv = np.zeros(T, np.float32), np.zeros(T, np.float32)
        outcome = np.zeros(T)
        kinds: dict[int, str] = {}
        for p, ix, dt, g in seats:
            Vp = V[ix]
            if not np.isfinite(Vp).all():
                raise SchemaError(f"stream {s!r} seat {p}: non-finite values {where}")
            if finished:
                terminal, boot = float(record["returns"][s][p]) / st.scale, 0.0
            else:
                b = float(record["bootstrap"][s][p])
                if not math.isfinite(b):
                    raise SchemaError(f"stream {s!r} seat {p}: no bootstrap {where}")
                terminal = boot = b / st.scale
            # G_t = terminal times the gammas from step t on. The last gamma leads
            # to the bootstrap; a finished game's reward comes with the last step.
            G = terminal * np.cumprod(np.append(g[:-1], 1.0 if finished else g[-1])[::-1])[::-1]
            outcome[ix] = G
            kind = cfg.targets
            if not np.isfinite(mu[ix]).all():
                kind = "mc"   # no mu -> no off-policy correction possible
            kinds[p] = kind
            rew = np.zeros(len(ix))
            if finished:
                rew[-1] = terminal
            F = None
            if phi is not None:
                # Phi after the seat's last step: 0 at a terminal, Phi(s_T) when truncated
                end = 0.0 if finished else ends.get(p, 0.0)
                F = k * _seat_phi_rewards(phi[ix], end, g, where, p)
            r = ratios[ix]
            # 0 ** 0 = 1: where no time passes the trace goes on, even at lambda 0
            trace = {"c_bar": cfg.c_bar, "gamma": g, "lam": lam ** dt}
            if kind == "vtrace":
                vh, a = vtrace(rew, Vp, r, boot, rho_bar=cfg.rho_bar, **trace)
                if F is not None:      # shaped advantage, unshaped value target
                    _, a = vtrace(rew + F, Vp, r, boot, rho_bar=cfg.rho_bar, **trace)
            elif kind == "gae":
                a = gae(rew if F is None else rew + F, Vp, boot,
                        ratios=None if target_probs is None else r, **trace)
                vh = G.astype(np.float32)
            else:
                a, vh = mc(Vp, G), G.astype(np.float32)
            if priv is not None:
                a = mc(priv[ix], G)
            v_hat[ix], adv[ix] = vh, a
        v_hat[~(np.arange(T) >= lo)] = 0.0
        adv[~(np.arange(T) >= lo)] = 0.0
        rec_kind = "mc" if "mc" in kinds.values() and cfg.targets != "mc" else cfg.targets
        out[s] = StreamTargets(v_hat=v_hat, adv=adv, kind=rec_kind, kinds=kinds,
                               mask=mask.copy(), ratios=ratios.astype(np.float32),
                               outcome=outcome)
    return out


def normalise_advantages(adv_by_stream: Mapping[str, Any], rows_mask, mode: str,
                         mc_by_stream: Mapping[str, Any] | None = None
                         ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Epoch-level advantage modes over ALL drawn rows of the epoch.
    rows_mask (R,) bool: rows of games that HAVE logged values (GAE rows);
    other rows already carry mc and are untouched.
      'none'       no-op (batch modes run inside nn.loss.compute_loss)
      'rms_to_mc'  per stream adv[mask] *= RMS(mc[mask]) / max(RMS(adv[mask]), 1e-8)
    Returns ({stream: adv}, {stream: scale})."""
    if mode not in ADV_MODES:
        raise ConfigError(f"advantage mode must be one of {ADV_MODES}, got {mode!r}")
    out = {s: np.asarray(a, dtype=np.float32).copy() for s, a in adv_by_stream.items()}
    scales = {s: 1.0 for s in out}
    if mode == "none":
        return out, scales
    if mc_by_stream is None:
        raise ConfigError("rms_to_mc needs mc_by_stream")
    m = np.asarray(rows_mask, dtype=bool)
    if not m.any():
        return out, scales
    for s, a in out.items():
        am = np.asarray(mc_by_stream[s], dtype=np.float64)[m]
        ag = a[m].astype(np.float64)
        scale = float(np.sqrt(np.mean(am ** 2)) / max(np.sqrt(np.mean(ag ** 2)), 1e-8))
        a[m] = (ag * scale).astype(np.float32)
        scales[s] = scale
    return out, scales


def zero_weight_streams(streams: Sequence[Any],
                        weights: Mapping[str, float] | None = None) -> list[str]:
    """Streams that train a value head but add nothing to the policy's
    advantage under combine_streams' rule (None: only the first counts)."""
    names = [s if isinstance(s, str) else s.name for s in streams]
    if weights is None:
        return names[1:]
    return [s for s in names if float(weights.get(s, 0.0)) == 0.0]


def combine_streams(adv_by_stream: Mapping[str, Any],
                    weights: Mapping[str, float] | None = None) -> np.ndarray:
    """A = sum_s w_s A_s; default {first stream: 1.0}. Applied after
    per-stream normalisation and before the operator."""
    if not adv_by_stream:
        raise ConfigError("combine_streams: no streams")
    if weights is None:
        weights = {next(iter(adv_by_stream)): 1.0}
    unknown = [s for s in weights if s not in adv_by_stream]
    if unknown:
        raise ConfigError(f"combine_streams: weights for unknown streams {unknown}")
    acc = None
    for s, w in weights.items():
        term = float(w) * np.asarray(adv_by_stream[s], dtype=np.float64)
        acc = term if acc is None else acc + term
    return np.asarray(acc, dtype=np.float32)


__all__ = ["TargetConfig", "StreamTargets", "build_targets", "normalise_advantages",
           "combine_streams", "zero_weight_streams", "check_k_shape", "seat_dt",
           "TARGET_KINDS", "ADV_MODES", "TIME_UNITS"]

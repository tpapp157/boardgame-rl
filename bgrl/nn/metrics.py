"""Trust region and epoch metrics.

Pure functions over Outputs dicts / numpy arrays plus the small KLStop
state machine; run_epoch (nn/epoch.py) wires them. No I/O.

  probe KL      KL(pi || snapshot) on a fixed, phase-stratified probe set,
                every probe_every steps, split per (phase, head): the head
                parts are the joint KL's cells summed per head, so they add
                up to the joint KL (heads are one joint distribution)
  kl_stop       {mode 'off'|'stop'|'lr_cut', kl_target 0.1, lr_factor 0.5}:
                the first probe with mean KL > kl_target stops the epoch
                ('stop') or multiplies the LR by lr_factor for the REST OF
                THIS EPOCH ONLY ('lr_cut', once per epoch: the probe KL is
                cumulative from the snapshot, so a second cut on the same
                excursion would compound)
  entropy       normalised joint entropy H / log|L| per phase, and per head
                (the head's conditional distribution, rows where the head
                has >= 2 legal cells)
  sign agree    split-half advantage sign agreement: games split at random
                in two halves; policy rows grouped by (phase, chosen cell);
                share of groups present in both halves whose mean advantages
                have the same sign (0.5 = noise, 1 = consistent signal)
  held-out      Brier / BSS (prob) or explained variance (real) per stream
                and game-progress decile (the values that built the targets,
                scored on finished games no gradient step has touched); the
                value bias mean(v - y), also per player count and per game
                role; BSS against the mean outcome of the row's
                (num_players, role) group; reliability bins
  tokens        per set / grid stream of the trunk, on the probe set: how
                different an item's tokens still are after the final norm
                (token_std; 0 = all the same vector: a pointer head on them
                cannot tell its options apart) and at the first block's input
  trunk         per block and stream of the trunk, on the probe set: residual
                size, attention entropy, how much attention differs between
                tokens
  policy width  per phase, head and legal count N: the top cell's probability,
                the spread of the logits and how often NeuRD's gate is
                closed to increases on it
  alarms        thresholds from cfg.alarms (None disables one); returns a
                list of fired alarms for the cycle report
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor

from bgrl.core.errors import ConfigError

KL_STOP_MODES = ("off", "stop", "lr_cut")
DEFAULT_KL_STOP = {"mode": "off", "kl_target": 0.1, "lr_factor": 0.5}
DEFAULT_ALARMS: dict[str, float | None] = {
    "probe_kl_max": 1.0,          # epoch-end KL(pi || snapshot)
    "ratio_p95_max": 2.5,         # both: levels healthy runs rarely cross (tools/alarm_evidence.py)
    "ratio_p05_min": None,
    "entropy_min": None,          # any phase's normalised joint entropy
    "neurd_clip_frac_max": None,
    "neurd_gate_frac_max": None,
    "grad_norm_p99_max": None,
    "sign_agreement_min": None,
    "brier_max": None,            # any prob stream, overall
    "token_std_min": 0.02,        # any token stream (TokenAccumulator)
}
"""Alarm thresholds. Also: the entropy floor of
cfg.entropy_floor {phase: floor} is checked per phase when set."""

TOKEN_IN_MIN = 0.1
TOKEN_MIN_ITEMS = 16
"""token_std_min is a COLLAPSE IN THE TRUNK, so only items whose tokens enter
the first block distinct (token_std_in >= TOKEN_IN_MIN) count: an item that
trips the default threshold lost at least 5x. Tokens that enter identical (a
set of empty slots) never alarm, nor does a stream with fewer than
TOKEN_MIN_ITEMS such items."""


# ----------------------------------------------------------------------------
# probe KL and entropy (torch, no grad)
# ----------------------------------------------------------------------------
def _head_slices(out: Mapping[str, Any]) -> list[tuple[str, int, int]]:
    offs = list(out["head_offsets"])
    return [(h, offs[i], offs[i + 1]) for i, h in enumerate(out["logp"])]


def kl_cells(out: Mapping[str, Any], ref_logp: Tensor) -> Tensor:
    """(B, C) per-cell KL contributions pi (log pi - log ref) on legal cells
    (0 elsewhere); their row sum is KL(pi || ref) (general logp form)."""
    pi = out["flat_probs"]
    return torch.where(out["flat_legal"], pi * (out["flat_logp"] - ref_logp.to(pi.dtype)),
                       torch.zeros_like(pi))


@dataclass
class KLAccumulator:
    """Sums of per-row KL (joint and per head) by phase over probe chunks."""
    total: float = 0.0
    n: int = 0
    max_row: float = 0.0
    phase: dict[int, list] = field(default_factory=dict)         # {ph: [sum, n]}
    head: dict[str, float] = field(default_factory=dict)         # {head: sum}
    phase_head: dict[tuple[int, str], float] = field(default_factory=dict)

    @torch.no_grad()
    def add(self, out: Mapping[str, Any], ref_logp: Tensor, phase: Any) -> None:
        cells = kl_cells(out, ref_logp).double()
        rows = cells.sum(dim=1).cpu().numpy()
        ph = np.asarray(phase).reshape(-1).astype(np.int64)
        self.total += float(rows.sum())
        self.n += int(rows.size)
        if rows.size:
            self.max_row = max(self.max_row, float(rows.max()))
        for p in np.unique(ph):
            m = ph == p
            acc = self.phase.setdefault(int(p), [0.0, 0])
            acc[0] += float(rows[m].sum())
            acc[1] += int(m.sum())
        for h, a, b in _head_slices(out):
            hr = cells[:, a:b].sum(dim=1).cpu().numpy()
            self.head[h] = self.head.get(h, 0.0) + float(hr.sum())
            for p in np.unique(ph):
                k = (int(p), h)
                self.phase_head[k] = self.phase_head.get(k, 0.0) + float(hr[ph == p].sum())

    def summary(self, phase_names: Sequence[str] | None = None) -> dict[str, Any]:
        def pn(p: int) -> str:
            return phase_names[p] if phase_names and 0 <= p < len(phase_names) else str(p)
        n = max(self.n, 1)
        return {"mean": self.total / n if self.n else math.nan, "max_row": self.max_row,
                "n": self.n,
                "by_phase": {pn(p): s / c for p, (s, c) in sorted(self.phase.items())},
                "by_head": {h: s / n for h, s in self.head.items()},
                "by_phase_head": {pn(p): {h: s / self.phase[p][1]
                                          for (pp, h), s in self.phase_head.items() if pp == p}
                                  for p in sorted(self.phase)}}


@torch.no_grad()
def entropy_breakdown(outs: Sequence[Mapping[str, Any]], phases: Sequence[Any],
                      phase_names: Sequence[str] | None = None) -> dict[str, Any]:
    """Normalised entropy per phase: 'joint' H / log|L| (rows with |L| > 1)
    and per head (the head's conditional distribution, rows where it has >= 2
    legal cells). Mean over rows; phases keyed by name when given."""
    acc: dict[int, dict[str, list]] = {}
    for out, phase in zip(outs, phases):
        pi = out["flat_probs"].double()
        legal = out["flat_legal"]
        ph = np.asarray(phase).reshape(-1).astype(np.int64)

        def add(key: str, p: Tensor, lg: Tensor) -> None:
            n = lg.sum(dim=1)
            tot = torch.where(lg, p, torch.zeros_like(p)).sum(dim=1)
            q = p / torch.clamp(tot, min=1e-300)[:, None]
            lq = torch.log(torch.clamp(q, min=1e-300))
            H = -torch.where(lg, q * lq, torch.zeros_like(q)).sum(dim=1)
            ok = (n > 1) & (tot > 0)
            Hn = (H / torch.log(torch.clamp(n, min=2).double())).cpu().numpy()
            okn = ok.cpu().numpy()
            for p_ in np.unique(ph):
                m = (ph == p_) & okn
                s = acc.setdefault(int(p_), {}).setdefault(key, [0.0, 0])
                s[0] += float(Hn[m].sum())
                s[1] += int(m.sum())
        add("joint", pi, legal)
        for h, a, b in _head_slices(out):
            add(h, pi[:, a:b], legal[:, a:b])

    def pn(p: int) -> str:
        return phase_names[p] if phase_names and 0 <= p < len(phase_names) else str(p)
    return {pn(p): {k: (s / c if c else math.nan) for k, (s, c) in d.items()}
            for p, d in sorted(acc.items())}


# ----------------------------------------------------------------------------
# token distinctness
# ----------------------------------------------------------------------------
def token_spread(x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """(live tokens, mean square, across-token variance), each (B,), of tokens
    x (B, T..., d) over the live positions of mask (B, T...). Both moments
    average over the live tokens and the features; sqrt(var / ms) is in
    [0, 1]: 0 = all live tokens are the same vector."""
    b, d = x.shape[0], x.shape[-1]
    x = x.reshape(b, -1, d)
    w = mask.reshape(b, -1, 1).to(x.dtype)
    x = torch.where(w > 0, x, torch.zeros_like(x))
    n = w.sum(dim=1)                                              # (B, 1)
    c = torch.clamp(n, min=1.0)
    mu = x.sum(dim=1) / c
    ms = (x.square().sum(dim=1) / c).mean(dim=1)
    var = (((x - mu[:, None, :]) * w).square().sum(dim=1) / c).mean(dim=1)
    return n[:, 0], ms, var


class TokenAccumulator:
    """Token distinctness per set / grid stream, from the model's optional
    'token_streams' output (nn/trunk.py), over probe chunks. Only items with
    >= 2 live tokens count. summary() per stream:
      token_std           median over items of (across-token std) / (rms),
                          after the final norm
      token_std_in        the same number at the first block's input
      token_std_distinct  token_std over the items that enter distinct
                          (TOKEN_IN_MIN); what the alarm token_std_min reads.
                          Missing when there is none
      resid_rms           rms of the stream before the final norm
      items, items_distinct   items behind token_std / token_std_distinct
    Medians: a few items with one odd token would hide a collapsed rest."""

    def __init__(self) -> None:
        self.rows: dict[str, list[np.ndarray]] = {}   # stream -> [(items, 3)]

    @torch.no_grad()
    def add(self, streams: Mapping[str, Mapping[str, Tensor]] | None) -> None:
        for s, t in (streams or {}).items():
            n, ms_out, var_out = token_spread(t["out"], t["mask"])
            _, ms_in, var_in = token_spread(t["input"], t["mask"])
            _, ms_res, _ = token_spread(t["resid"], t["mask"])
            r = torch.stack([torch.sqrt(var_out / torch.clamp(ms_out, min=1e-30)),
                             torch.sqrt(var_in / torch.clamp(ms_in, min=1e-30)),
                             ms_res], dim=1)[n >= 2]
            self.rows.setdefault(s, []).append(r.double().cpu().numpy())

    def summary(self) -> dict[str, dict[str, float]]:
        res: dict[str, dict[str, float]] = {}
        for s, parts in self.rows.items():
            a = np.concatenate(parts)
            if not len(a):
                continue
            into = a[:, 1] >= TOKEN_IN_MIN
            res[s] = {"token_std": float(np.median(a[:, 0])),
                      "token_std_in": float(np.median(a[:, 1])),
                      "resid_rms": float(np.sqrt(a[:, 2].mean())),
                      "items": len(a), "items_distinct": int(into.sum())}
            if into.any():
                res[s]["token_std_distinct"] = float(np.median(a[into, 0]))
        return res


class TrunkAccumulator:
    """Means over the probe items of the model's optional 'trunk_stats' output
    (nn/trunk.py), NaN items left out. summary(): {block: {stream: {...}}} with
    resid_rms as a root mean square and the attention numbers as they are.
    The last block also has resid_growth, its resid_rms / the first block's."""

    def __init__(self) -> None:
        self.sums: dict[tuple[str, str, str], list[Tensor]] = {}  # -> [sum, count] parts

    @torch.no_grad()
    def add(self, stats: Mapping[str, Mapping[str, Mapping[str, Tensor]]] | None) -> None:
        for blk, streams in (stats or {}).items():
            for s, d in streams.items():
                for k, v in d.items():
                    v = v.double()
                    part = torch.stack([v.nansum(), (~v.isnan()).sum().double()])
                    self.sums.setdefault((blk, s, k), []).append(part)

    def summary(self) -> dict[str, dict[str, dict[str, float]]]:
        res: dict[str, dict[str, dict[str, float]]] = {}
        if not self.sums:
            return res
        totals = torch.stack([torch.stack(p).sum(dim=0) for p in self.sums.values()]).tolist()
        for (blk, s, k), (total, n) in zip(self.sums, totals):
            if n:
                square = k == "resid"
                res.setdefault(blk, {}).setdefault(s, {})[f"{k}_rms" if square else k] = \
                    math.sqrt(total / n) if square else total / n
        first, last = (f(res, key=int, default=None) for f in (min, max))
        if first != last:
            for s, d in res[last].items():
                r0 = res[first].get(s, {}).get("resid_rms")
                if r0:
                    d["resid_growth"] = d["resid_rms"] / r0
        return res


# ----------------------------------------------------------------------------
# policy width and the NeuRD gate
# ----------------------------------------------------------------------------
WIDTH_BUCKETS = (("2-4", 2, 4), ("5-8", 5, 8), ("9-16", 9, 16), ("17-32", 17, 32),
                 ("33+", 33, math.inf))


class WidthAccumulator:
    """Per probe row and scope ('joint' = all heads; each head with >= 2 legal
    cells in the row): legal count, top probability (a head's own conditional
    distribution), the top cell's logit centred over the JOINT legal set,
    the number the NeuRD gate compares with +-beta (nn/loss._neurd), and the
    std of the scope's legal logits (0 = the head cannot tell its cells apart).
    summary(): {phase: {scope: {'all' | width bucket: {n, p_top, p_top_p90,
    logit_std, gate_top}}}}, logit_std the mean over the rows; 'all' also
    with legal_median / legal_p90. gate_top (only
    when beta is given: the 'neurd' operator) is the share of rows whose top
    cell is at or above +beta, where NeuRD no longer raises it directly. That
    is NOT a cap on its probability (pushing the other cells down still raises
    it), but it slows the rise, the more the more cells are legal."""

    def __init__(self) -> None:
        self.rows: dict[tuple[int, str], list[np.ndarray]] = {}   # -> [(rows, 4)]

    @torch.no_grad()
    def add(self, out: Mapping[str, Any], phase: Any) -> None:
        pi, legal = out["flat_probs"].double(), out["flat_legal"]
        z = torch.where(legal, out["flat_logits"].double(), torch.zeros_like(pi))
        z = z - (z.sum(dim=1) / torch.clamp(legal.sum(dim=1), min=1))[:, None]
        ph = np.asarray(phase).reshape(-1).astype(np.int64)
        for key, a, b in [("joint", 0, pi.shape[1]), *_head_slices(out)]:
            if b <= a:
                continue
            lg = legal[:, a:b]
            n = lg.sum(dim=1)
            p = torch.where(lg, pi[:, a:b], torch.zeros_like(pi[:, a:b]))
            tot = p.sum(dim=1)
            zt = torch.where(lg, z[:, a:b], torch.full_like(p, -math.inf)).max(dim=1).values
            zh, c = z[:, a:b], torch.clamp(n, min=1).double()     # illegal cells are 0 in z
            dev = torch.where(lg, zh - (torch.where(lg, zh, 0.0).sum(dim=1) / c)[:, None], 0.0)
            std = torch.sqrt(dev.square().sum(dim=1) / c)
            r = torch.stack([n.double(), p.max(dim=1).values / torch.clamp(tot, min=1e-300), zt,
                             std], dim=1).cpu().numpy()
            ok = ((n >= 2) & (tot > 0)).cpu().numpy()
            for q in np.unique(ph[ok]):
                self.rows.setdefault((int(q), key), []).append(r[ok & (ph == q)])

    def summary(self, phase_names: Sequence[str] | None = None, beta: float | None = None
                ) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
        def stats(a: np.ndarray) -> dict[str, float]:
            d = {"n": len(a), "p_top": float(a[:, 1].mean()),
                 "p_top_p90": float(np.quantile(a[:, 1], 0.9)),
                 "logit_std": float(a[:, 3].mean())}
            if beta is not None:
                d["gate_top"] = float((a[:, 2] >= beta).mean())
            return d
        res: dict[str, dict] = {}
        for (q, key), parts in sorted(self.rows.items(), key=lambda kv: kv[0][0]):
            a = np.concatenate(parts)
            name = phase_names[q] if phase_names and 0 <= q < len(phase_names) else str(q)
            d = {"all": {**stats(a), "legal_median": float(np.median(a[:, 0])),
                         "legal_p90": float(np.quantile(a[:, 0], 0.9))}}
            for label, lo, hi in WIDTH_BUCKETS:
                m = (a[:, 0] >= lo) & (a[:, 0] <= hi)
                if m.any():
                    d[label] = stats(a[m])
            res.setdefault(name, {})[key] = d
        return res


# ----------------------------------------------------------------------------
# KL stop
# ----------------------------------------------------------------------------
def kl_stop_config(x: Any) -> dict[str, Any]:
    d = dict(DEFAULT_KL_STOP)
    if x is not None:
        d.update(dict(x))
    unknown = set(d) - set(DEFAULT_KL_STOP)
    if unknown:
        raise ConfigError(f"kl_stop: unknown keys {sorted(unknown)}")
    if d["mode"] not in KL_STOP_MODES:
        raise ConfigError(f"kl_stop.mode {d['mode']!r} not in {KL_STOP_MODES}")
    if d["mode"] != "off" and not float(d["kl_target"]) > 0:
        raise ConfigError("kl_stop.kl_target must be > 0")
    if not 0 < float(d["lr_factor"]) < 1:
        raise ConfigError("kl_stop.lr_factor must be in (0, 1)")
    return d


class KLStop:
    """Decides on each probe KL: None (continue), 'stop' or 'lr_cut'. Fires
    at most once per epoch; `undo(learner)` restores an LR cut at epoch end."""

    def __init__(self, cfg: Any):
        c = kl_stop_config(cfg)
        self.mode = c["mode"]
        self.kl_target = float(c["kl_target"])
        self.lr_factor = float(c["lr_factor"])
        self.fired: dict[str, Any] | None = None

    def check(self, kl: float, step: int, learner: Any = None) -> str | None:
        if self.mode == "off" or self.fired is not None or not kl > self.kl_target:
            return None
        self.fired = {"step": int(step), "kl": float(kl), "action": self.mode}
        if self.mode == "lr_cut" and learner is not None:
            before = float(learner.lr)
            learner.lr_scale(self.lr_factor)
            self.fired.update(lr_before=before, lr_after=float(learner.lr))
        return self.mode

    def undo(self, learner: Any) -> None:
        if self.fired is not None and self.fired["action"] == "lr_cut" and learner is not None:
            learner.lr_scale(1.0 / self.lr_factor)

    def report(self) -> dict[str, Any]:
        return {"mode": self.mode, "kl_target": self.kl_target, "fired": self.fired}


# ----------------------------------------------------------------------------
# numpy epoch metrics
# ----------------------------------------------------------------------------
def grad_norm_stats(g: Sequence[float]) -> dict[str, float]:
    a = np.asarray(g, np.float64)
    a = a[np.isfinite(a)]
    if not a.size:
        return {}
    return {"median": float(np.median(a)), "sd": float(np.std(a)),
            "p99": float(np.quantile(a, 0.99))}


def split_half_sign_agreement(game: Sequence[Any], key: Sequence[Any], adv: Sequence[float],
                              rng: np.random.Generator, *, min_rows: int = 1
                              ) -> dict[str, Any]:
    """Games split at random in two halves; rows grouped by `key`; returns
    {agreement, groups, rows}: the share of groups with >= min_rows rows in
    both halves and non-zero means whose mean advantage signs agree."""
    games = sorted({tuple(g) if isinstance(g, (list, tuple)) else g for g in game}, key=repr)
    if len(games) < 2:
        return {"agreement": math.nan, "groups": 0, "rows": len(adv)}
    perm = rng.permutation(len(games))
    half = {games[i]: int(j < len(games) // 2) for j, i in enumerate(perm)}
    sums: dict[Any, list] = {}
    for g, k, a in zip(game, key, adv):
        gk = tuple(g) if isinstance(g, (list, tuple)) else g
        s = sums.setdefault(k, [[0.0, 0], [0.0, 0]])[half[gk]]
        s[0] += float(a)
        s[1] += 1
    agree = n = 0
    for (s0, n0), (s1, n1) in sums.values():
        if n0 < min_rows or n1 < min_rows:
            continue
        m0, m1 = s0 / n0, s1 / n1
        if m0 == 0 or m1 == 0:
            continue
        n += 1
        agree += int((m0 > 0) == (m1 > 0))
    return {"agreement": agree / n if n else math.nan, "groups": n, "rows": len(adv)}


CALIBRATION_BINS = 10            # equal-width forecast bins, as analysis.value_health


class _Groups:
    """(num_players, role) group of every held-out row. `games`: per game
    (num_players, role of each seat or None, seat of each row). A group seen
    in fewer than 2 games has no usable mean outcome (one game = one result):
    bss() leaves it out and `skipped` counts it. mean_by() applies the same
    minimum to a whole player count or role."""

    def __init__(self, games: Sequence[tuple[int, Sequence[str] | None, Any]]):
        ids: dict[tuple[int, str | None], int] = {}
        codes = [np.zeros(0, np.int64)]
        for n, roles, seat in games:
            seat = np.asarray(seat, np.int64)
            lut = np.array([ids.setdefault((int(n), r), len(ids)) for r in roles]
                           if roles else [ids.setdefault((int(n), None), len(ids))], np.int64)
            codes.append(lut[seat] if roles else np.full(seat.size, lut[0]))
        self.row = np.concatenate(codes)                          # group id per row
        self.keys = list(ids)
        G = len(ids)
        game = np.repeat(np.arange(len(games)), [c.size for c in codes[1:]])
        self.seen = np.bincount(game * G + self.row, minlength=len(games) * G
                                ).reshape(len(games), G) > 0      # (game, group)
        n_games = self.seen.sum(axis=0)
        self.ok = n_games >= 2
        self.skipped = int(((n_games > 0) & ~self.ok).sum())

    def sums(self, x: np.ndarray) -> np.ndarray:
        return np.bincount(self.row, weights=x, minlength=len(self.keys))

    def mean_by(self, part: int, x: np.ndarray) -> dict[str, float]:
        """Row mean of x per player count (part 0) or per role (part 1),
        over every row of a level that was seen in >= 2 games."""
        s, c = self.sums(x), self.sums(np.ones_like(x))
        out = {}
        for lv in sorted({k[part] for k in self.keys if k[part] is not None}):
            m = np.array([k[part] == lv for k in self.keys])
            if int(self.seen[:, m].any(axis=1).sum()) >= 2:
                out[str(lv)] = float(s[m].sum() / c[m].sum())
        return out

    def bss(self, v: np.ndarray, y: np.ndarray) -> float:
        """1 - SSE(v) / SSE(the group's mean outcome), over the kept groups."""
        c = self.sums(np.ones_like(y))
        mean = self.sums(y) / np.maximum(c, 1.0)
        keep = self.ok[self.row]
        ref = float(np.sum((y - mean[self.row])[keep] ** 2))
        return float(1.0 - np.sum((v - y)[keep] ** 2) / ref) if ref > 0 else math.nan


def _calibration(v: np.ndarray, y: np.ndarray) -> dict[str, list]:
    """Reliability bins {v: mean forecast, y: mean outcome, n: rows}, one
    entry per equal-width forecast bin of [0, 1] (v, y NaN in an empty bin)."""
    K = CALIBRATION_BINS
    b = np.digitize(v, np.linspace(0.0, 1.0, K + 1)[1:-1])
    n = np.bincount(b, minlength=K)
    out = {k: [float(s / c) if c else math.nan for s, c in
               zip(np.bincount(b, weights=x, minlength=K), n)] for k, x in (("v", v), ("y", y))}
    return {**out, "n": [int(c) for c in n]}


def held_out(acc: Mapping[str, list], kinds: Mapping[str, str],
             games: Sequence[tuple[int, Sequence[str] | None, Any]] | None = None
             ) -> dict[str, dict]:
    """Per stream from (v, y, progress) triples of finished games:
    prob -> {brier, bss, ...}; real -> {explained_variance, ...}; overall and
    per progress decile (progress in [0, 1]). BSS = 1 - brier / brier of the
    constant mean(y) forecast (climatology).
    Every stream: bias = mean(v - y), in the stream's scaled units (explained
    variance does not see a constant offset). Prob streams: calibration
    {v, y, n} (_calibration).
    games: one (num_players, role of each seat or None, seat of each row) per
    triple, in the same order. Adds bias_by_n, bias_by_role (games with
    roles), bss_stratified (prob: the reference is the mean outcome of the
    row's (num_players, role) group, so knowing the base rate 1/N earns no
    skill) and groups_skipped (groups seen in < 2 games, left out of
    bss_stratified; bias_by_* leave out a level seen in < 2 games)."""
    out: dict[str, dict] = {}
    grp = _Groups(games) if games else None
    for s, triples in acc.items():
        if not triples:
            continue
        v, y, pr = (np.concatenate([np.asarray(t[i], np.float64) for t in triples])
                    for i in range(3))
        dec = np.minimum(9, (pr * 10).astype(np.int64))
        prob = kinds.get(s) == "prob"

        def brier(m: np.ndarray) -> float:
            return float(np.mean((v[m] - y[m]) ** 2)) if m.any() else math.nan

        def bss(m: np.ndarray) -> float:
            if not m.any():
                return math.nan
            ref = float(np.mean((y[m] - y[m].mean()) ** 2))
            return float(1.0 - brier(m) / ref) if ref > 0 else math.nan

        def ev(m: np.ndarray) -> float:
            if not m.any():
                return math.nan
            var = float(np.var(y[m]))
            return float(1.0 - np.var(y[m] - v[m]) / var) if var > 0 else math.nan

        allm = np.ones_like(dec, bool)
        if prob:
            out[s] = {"brier": brier(allm), "bss": bss(allm), "n": int(v.size),
                      "by_decile": [brier(dec == d) for d in range(10)],
                      "bss_by_decile": [bss(dec == d) for d in range(10)]}
        else:
            out[s] = {"explained_variance": ev(allm), "n": int(v.size),
                      "by_decile": [ev(dec == d) for d in range(10)]}
        if not v.size:
            continue
        err = v - y
        out[s]["bias"] = float(err.mean())
        if prob:
            out[s]["calibration"] = _calibration(v, y)
        if grp is not None:
            out[s]["bias_by_n"] = grp.mean_by(0, err)
            by_role = grp.mean_by(1, err)
            if by_role:
                out[s]["bias_by_role"] = by_role
            if prob:
                out[s]["bss_stratified"] = grp.bss(v, y)
            out[s]["groups_skipped"] = grp.skipped
    return out


def step_means(parts: Mapping[str, Sequence[float]], keys: Sequence[str]) -> dict[str, float]:
    """Mean over the epoch's steps of the given per-step parts (if present)."""
    return {k: float(np.mean(parts[k])) for k in keys if parts.get(k)}


# ----------------------------------------------------------------------------
# alarms
# ----------------------------------------------------------------------------
def alarm_config(x: Any) -> dict[str, float | None]:
    d = dict(DEFAULT_ALARMS)
    if x is not None:
        d.update(dict(x))
    unknown = set(d) - set(DEFAULT_ALARMS)
    if unknown:
        raise ConfigError(f"alarms: unknown keys {sorted(unknown)} (known "
                          f"{sorted(DEFAULT_ALARMS)})")
    return d


def evaluate_alarms(m: Mapping[str, Any], alarms: Any = None,
                    entropy_floor: Mapping[Any, float] | None = None,
                    phase_names: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Fired alarms [{name, value, threshold, where}] from an epoch metrics
    dict with keys probe_kl_end (float), ratio {p05, p95}, entropy {phase:
    {'joint': H}}, neurd {neurd_clip_frac, neurd_gate_frac}, grad_norm
    {p99}, sign_agreement {agreement}, held_out {stream: {brier}}, tokens
    {stream: {token_std_distinct, items_distinct}}."""
    a = alarm_config(alarms)
    fired: list[dict[str, Any]] = []

    def chk(name: str, value: Any, hi: bool, where: str = "") -> None:
        th = a.get(name)
        if th is None or value is None:
            return
        v = float(value)
        if not math.isfinite(v):
            return
        if (v > th) if hi else (v < th):
            fired.append({"name": name, "value": v, "threshold": float(th), "where": where})

    chk("probe_kl_max", m.get("probe_kl_end"), True)
    r = m.get("ratio") or {}
    chk("ratio_p95_max", r.get("p95"), True)
    chk("ratio_p05_min", r.get("p05"), False)
    ent = m.get("entropy") or {}
    for ph, d in ent.items():
        chk("entropy_min", d.get("joint"), False, str(ph))
    for ph, floor in (entropy_floor or {}).items():
        key = (phase_names[int(ph)] if phase_names and isinstance(ph, int)
               and 0 <= ph < len(phase_names) else str(ph))
        h = (ent.get(key) or {}).get("joint")
        if h is not None and math.isfinite(h) and h < float(floor):
            fired.append({"name": "entropy_floor", "value": float(h),
                          "threshold": float(floor), "where": key})
    nd = m.get("neurd") or {}
    chk("neurd_clip_frac_max", nd.get("neurd_clip_frac"), True)
    chk("neurd_gate_frac_max", nd.get("neurd_gate_frac"), True)
    chk("grad_norm_p99_max", (m.get("grad_norm") or {}).get("p99"), True)
    chk("sign_agreement_min", (m.get("sign_agreement") or {}).get("agreement"), False)
    for s, d in (m.get("held_out") or {}).items():
        if "brier" in d:
            chk("brier_max", d["brier"], True, s)
    for s, d in (m.get("tokens") or {}).items():
        if d.get("items_distinct", 0) >= TOKEN_MIN_ITEMS:
            chk("token_std_min", d.get("token_std_distinct"), False, s)
    return fired


__all__ = ["KLAccumulator", "TokenAccumulator", "TrunkAccumulator", "WidthAccumulator",
           "token_spread", "KLStop",
           "kl_cells", "kl_stop_config", "entropy_breakdown",
           "grad_norm_stats", "split_half_sign_agreement", "held_out", "step_means",
           "alarm_config", "evaluate_alarms", "DEFAULT_ALARMS", "DEFAULT_KL_STOP",
           "KL_STOP_MODES", "TOKEN_IN_MIN", "TOKEN_MIN_ITEMS", "WIDTH_BUCKETS"]

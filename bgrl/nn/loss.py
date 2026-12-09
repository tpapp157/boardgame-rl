"""compute_loss: the PURE learner loss.

No optimizer, no model, no I/O: Outputs (PolicyValue.forward) + batch dict +
reference log-probs in, (loss, parts) out. Every cross-head reduction runs on
the flat (B, C_total) support the wrapper exposes ('flat_*'), so centering,
the NeuRD subtracted term and the KL all span every head (per-head means
would drift the heads apart).

Terms: the policy operator ('neurd', 'ppo_mmd' or 'pg') with optional batch
advantage normalisation ('batch', 'batch_scale'), reference KL terms, the
proximal term (prox_coef, snapshot Outputs), the per-phase entropy floor,
ce_to_target, the value terms of every family (sigmoid_scalar, real_scalar,
hlgauss, seat_vector; params in cfg.value_params), the privileged-baseline
value term (cfg.c_pb) and aux losses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from bgrl.core.errors import ConfigError, SchemaError
from bgrl.nn.wrap import (Outputs, flat_cell_index, hlgauss_target, seat_live,
                          seat_log_softmax)

OPERATORS = ("neurd", "ppo_mmd", "pg")
ADV_NORMS = ("none", "batch", "batch_scale")
ADV_NORM_EPS = 1e-8
VALUE_FAMILIES = ("sigmoid_scalar", "real_scalar", "hlgauss", "seat_vector")


@dataclass(frozen=True)
class AuxLossSpec:
    """The loss side of an aux head (nn.model_config.AuxSpec duck-types
    this): weight * masked mean over the MASKED elements."""
    name: str
    loss: str = "mse"                         # 'mse' | 'huber' | 'bce' | 'ce'
    weight: float = 1.0
    out_dim: int = 1
    huber_delta: float = 1.0


@dataclass(frozen=True)
class LossConfig:
    """Loss knobs resolved for ONE step (alpha already from its schedule)."""
    operator: str = "neurd"
    neurd_beta: float = 2.0
    neurd_clip: float = 100.0
    eps: float = 1e-8                         # mu floor in A / mu
    adv_norm: str = "none"
    stream_weights: Mapping[str, float] | None = None   # used only without 'adv'
    alpha: Mapping[str, float] = field(default_factory=dict)  # {ref name: alpha}
    value_family: Mapping[str, str] = field(default_factory=dict)
    value_coef: Mapping[str, float] = field(default_factory=dict)  # default 1.0
    value_loss: Mapping[str, str] = field(default_factory=dict)    # real: mse|huber
    huber_delta: float = 1.0
    aux: Sequence[Any] = ()                   # AuxLossSpec-like
    # other operators, proximal term, entropy floor, ce_to_target
    ppo_clip: float = 0.2                     # 'ppo_mmd' epsilon
    pg_rho_bar: float = 1.0                   # 'pg' truncated ratio sg(min(r, rho_bar))
    prox_coef: float = 0.0                    # > 0: L_prox = coef KL(pi || snapshot)
    entropy_floor: Mapping[int, float] = field(default_factory=dict)  # {phase: floor}
    c_ent: float = 1.0
    c_ce: float = 0.0                         # ce_to_target weight
    # value families, privileged baseline
    value_params: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    # NOT IMPLEMENTED IN RUNS: training batches hold no privileged tensors
    c_pb: float = 0.0                         # privileged critic's value weight

    def __post_init__(self):
        if self.operator not in OPERATORS:
            raise ConfigError(f"unknown operator {self.operator!r} (one of {OPERATORS})")
        if self.adv_norm not in ADV_NORMS:
            raise ConfigError(f"unknown adv_norm {self.adv_norm!r} (one of {ADV_NORMS})")
        if not 0 < self.ppo_clip < 1:
            raise ConfigError(f"ppo_clip must be in (0, 1), got {self.ppo_clip}")
        if not self.pg_rho_bar > 0:
            raise ConfigError(f"pg_rho_bar must be > 0, got {self.pg_rho_bar}")
        for k, v in (("prox_coef", self.prox_coef), ("c_ent", self.c_ent),
                     ("c_ce", self.c_ce)):
            if not v >= 0:
                raise ConfigError(f"{k} must be >= 0, got {v}")
        for ph, f in self.entropy_floor.items():
            if isinstance(ph, bool) or not isinstance(ph, int):
                raise ConfigError(f"entropy_floor keys are phase INDICES, got {ph!r}")
            if not 0 <= float(f) <= 1:
                raise ConfigError(f"entropy_floor[{ph!r}] = {f} not in [0, 1] (normalised)")
        if not self.c_pb >= 0:
            raise ConfigError(f"c_pb must be >= 0, got {self.c_pb}")
        for s, f in self.value_family.items():
            if f not in VALUE_FAMILIES:
                raise ConfigError(f"stream {s!r}: unknown value family {f!r}")
            if f == "hlgauss" and not {"lo", "hi", "bins"} <= set(self.value_params.get(s, {})):
                raise ConfigError(f"hlgauss stream {s!r} needs value_params {{lo, hi, bins}}")
        for s, k in self.value_loss.items():
            if k not in ("mse", "huber"):
                raise ConfigError(f"stream {s!r}: value_loss {k!r} not mse|huber")
        for a in self.aux:
            if a.loss not in ("mse", "huber", "bce", "ce"):
                raise ConfigError(f"aux {a.name!r}: unknown loss {a.loss!r}")


# ----------------------------------------------------------------------------
def _t(batch: Mapping[str, Any], key: str, like: Tensor, default: float | None = None
       ) -> Tensor:
    if key not in batch:
        if default is None:
            raise SchemaError(f"compute_loss: batch lacks {key!r}")
        return torch.full(like.shape[:1], default, dtype=like.dtype, device=like.device)
    return torch.as_tensor(batch[key], device=like.device).to(like.dtype).reshape(-1)


def _advantage(batch: Mapping[str, Any], cfg: LossConfig, like: Tensor) -> Tensor:
    if "adv" in batch:
        return _t(batch, "adv", like)
    w = cfg.stream_weights
    if not w:
        raise SchemaError("compute_loss: batch lacks 'adv' and no stream_weights "
                          "to combine 'adv:<s>'")
    # combined BEFORE the gate and the clip
    return sum(float(ws) * _t(batch, f"adv:{s}", like) for s, ws in w.items())


def _chosen(out: Outputs, batch: Mapping[str, Any]) -> Tensor:
    if "act_index" in batch:
        return torch.as_tensor(batch["act_index"]).to(torch.long).reshape(-1)
    names = list(out["logp"]) if "logp" in out else None
    if names is None:
        raise SchemaError("compute_loss: Outputs lack 'logp' head names and batch "
                          "lacks 'act_index'")
    return flat_cell_index(batch, out["head_offsets"], names)


def _ref_logp(ref: Outputs | Tensor) -> Tensor:
    """Log-probs of a reference, no grad."""
    return (ref["flat_logp"] if isinstance(ref, Mapping) else ref).detach()


def _neurd(out: Outputs, a: Tensor, A: Tensor, mu: Tensor, w: Tensor,
           cfg: LossConfig, parts: dict) -> Tensor:
    z = out["flat_logits"]
    legal = out["flat_legal"]
    L = legal.to(z.dtype)
    pi = out["flat_probs"]
    B, C = z.shape
    has = a >= 0
    a0 = a.clamp(min=0).to(z.device)
    onehot = torch.zeros_like(z)
    if C:
        onehot.scatter_(1, a0[:, None], has.to(z.dtype)[:, None].to(z.device))
    with torch.no_grad():
        # A gather written as a sum; the subtracted pi(a) is ONE scalar for every
        # cell of every head.
        pi_a = (pi * onehot).sum(dim=1)
        g = A / torch.clamp(mu, min=cfg.eps)
        raw = g[:, None] * (onehot - pi_a[:, None])
        y = torch.clamp(raw, -cfg.neurd_clip, cfg.neurd_clip) * L
    # center over the LEGAL support across all heads (softmax shift-invariance)
    n_legal = torch.clamp(L.sum(dim=1), min=1.0)
    zl = z * L
    zbar = zl.sum(dim=1) / n_legal
    zh = (zl - zbar[:, None]) * L
    with torch.no_grad():
        zd = zh.detach()
        # above +beta only decreases pass, below -beta only increases
        # (NeuRD's step is pi-independent; nothing else stops a runaway logit)
        yg = ((zd < cfg.neurd_beta).to(z.dtype) * torch.clamp(y, min=0.0)
              + (zd > -cfg.neurd_beta).to(z.dtype) * torch.clamp(y, max=0.0))
        n_l = torch.clamp(L.sum(), min=1.0)
        parts["neurd_clip_frac"] = ((raw.abs() > cfg.neurd_clip) & legal).sum() / n_l
        parts["neurd_gate_frac"] = ((y != 0) & (yg == 0) & legal).sum() / n_l
    return -(w * (yg * zh).sum(dim=1)).sum() / B


def _weighted(x: Tensor, bw: Tensor | None) -> Tensor:
    return x if bw is None else x * bw


def _normalise_adv(A: Tensor, pol: Tensor, mode: str, parts: dict,
                   bw: Tensor | None = None) -> Tensor:
    """Batch advantage normalisation over the policy rows;
    non-policy rows stay 0. bw: importance weights for the mean and scale."""
    if mode == "none" or not bool(pol.any()):
        return A
    Ap = A[pol]

    def mean(x: Tensor) -> Tensor:
        return x.mean() if bw is None else (bw[pol] * x).sum() / bw[pol].sum()
    if mode == "batch":
        m = mean(Ap)
        s = torch.sqrt(mean((Ap - m) ** 2))
        An = (A - m) / (s + ADV_NORM_EPS)
        parts["adv_mean"], parts["adv_std"] = m, s
    else:                                                 # batch_scale
        rms = torch.sqrt(mean(Ap ** 2))
        An = A / (rms + ADV_NORM_EPS)
        parts["adv_rms"] = rms
    return torch.where(pol, An, torch.zeros_like(A))


def _pi_a(out: Outputs, a: Tensor) -> tuple[Tensor, Tensor]:
    """(pi(a), log pi(a)) per row (with grad); rows with a < 0 read cell 0."""
    a0 = a.clamp(min=0).to(out["flat_probs"].device)[:, None]
    return out["flat_probs"].gather(1, a0)[:, 0], out["flat_logp"].gather(1, a0)[:, 0]


def _ppo_mmd(out: Outputs, a: Tensor, A: Tensor, mu: Tensor, w: Tensor, pol: Tensor,
             cfg: LossConfig, parts: dict) -> Tensor:
    """Clipped-ratio objective (as in the MMD paper's deep RL experiments)."""
    pa, _ = _pi_a(out, a)
    r = pa / torch.clamp(mu, min=cfg.eps)
    e = cfg.ppo_clip
    obj = torch.minimum(r * A, torch.clamp(r, 1.0 - e, 1.0 + e) * A)
    with torch.no_grad():
        n = torch.clamp(pol.sum(), min=1).to(r.dtype)
        parts["ppo_clip_frac"] = (((r - 1.0).abs() > e) & pol).sum().to(r.dtype) / n
    return -(w * obj).sum() / r.shape[0]


def _pg(out: Outputs, a: Tensor, A: Tensor, mu: Tensor, w: Tensor,
        cfg: LossConfig) -> Tensor:
    """-(1/B) sum w sg(min(r, rho_bar)) A log pi(a)."""
    pa, lpa = _pi_a(out, a)
    with torch.no_grad():
        c = torch.clamp(pa / torch.clamp(mu, min=cfg.eps), max=cfg.pg_rho_bar)
    return -(w * c * A * lpa).sum() / pa.shape[0]


def _entropy_term(out: Outputs, batch: Mapping[str, Any], cfg: LossConfig,
                  like: Tensor, parts: dict, bw: Tensor | None = None) -> Tensor:
    """c_ent (1/B) sum_b relu(floor[phase_b] - H_b), H normalised by
    log |L_b| over rows with |L_b| > 1."""
    legal = out["flat_legal"]
    pi = out["flat_probs"]
    n = legal.sum(dim=1)
    ent = -torch.where(legal, pi * out["flat_logp"], torch.zeros_like(pi)).sum(dim=1)
    multi = n > 1
    H = torch.where(multi, ent / torch.log(torch.clamp(n, min=2).to(pi.dtype)),
                    torch.ones_like(ent))
    phase = torch.as_tensor(batch["phase"], device=pi.device).reshape(-1).to(torch.long) \
        if "phase" in batch else torch.zeros(pi.shape[0], dtype=torch.long, device=pi.device)
    floor = torch.zeros_like(H)
    for ph, f in cfg.entropy_floor.items():
        floor = torch.where(phase == int(ph), torch.full_like(H, float(f)), floor)
    floor = torch.where(multi, floor, torch.zeros_like(floor))
    with torch.no_grad():
        parts["entropy_norm_mean"] = (H[multi].mean() if bool(multi.any())
                                      else like.new_zeros(()))
        parts["entropy_below_floor_frac"] = (H < floor).to(H.dtype).mean()
    return cfg.c_ent * _weighted(torch.relu(floor - H), bw).sum() / H.shape[0]


def _ce_term(out: Outputs, batch: Mapping[str, Any], cfg: LossConfig, parts: dict,
             bw: Tensor | None = None) -> Tensor:
    """c_ce (1/B) sum_b m_b sum_c -t_b(c) log pi_b(c) over legal cells.
    Targets 'target_policy:<head>' (padded head shapes, learn/rows.py) are
    flattened in head order to the (B, C_total) support."""
    logp = out["flat_logp"]
    B = logp.shape[0]
    ts = []
    for h, lp in out["logp"].items():
        key = f"target_policy:{h}"
        w = lp.reshape(B, -1).shape[1]
        if key in batch:
            t = torch.as_tensor(batch[key], device=logp.device).to(logp.dtype).reshape(B, -1)
            if t.shape[1] != w:
                raise SchemaError(f"{key} has {t.shape[1]} cells per row, head has {w}")
        else:
            t = logp.new_zeros((B, w))
        ts.append(t)
    t = torch.cat(ts, dim=1) if ts else logp.new_zeros(logp.shape)
    if "target_policy_mask" in batch:
        m = torch.as_tensor(batch["target_policy_mask"], device=logp.device).to(logp.dtype)
    else:
        m = (t.sum(dim=1) > 0).to(logp.dtype)
    el = torch.where(out["flat_legal"], -t * logp, torch.zeros_like(t)).sum(dim=1)
    with torch.no_grad():
        parts["ce_rows"] = m.sum()
    return cfg.c_ce * _weighted(m.reshape(-1) * el, bw).sum() / B


def _ref_kl(out: Outputs, ref: Outputs | Tensor) -> Tensor:
    """(B,) KL(pi || ref) over the joint legal set."""
    legal = out["flat_legal"]
    pi = out["flat_probs"]
    lp_ref = _ref_logp(ref)
    if tuple(lp_ref.shape) != tuple(pi.shape):
        raise SchemaError(f"reference logp {tuple(lp_ref.shape)} vs policy "
                          f"{tuple(pi.shape)}")
    lp_ref = lp_ref.to(pi.dtype)
    el = torch.where(legal, pi * (out["flat_logp"] - lp_ref), torch.zeros_like(pi))
    return el.sum(dim=1)


def _value_terms(out: Outputs, batch: Mapping[str, Any], cfg: LossConfig,
                 like: Tensor, parts: dict) -> Tensor:
    total = like.new_zeros(())
    raw = out.get("value_raw", {})
    if not raw:
        return total
    v = _t(batch, "value_w", like)
    B = v.shape[0]
    on = v > 0
    for s, l in raw.items():
        c = float(cfg.value_coef.get(s, 1.0))
        if c == 0.0:
            continue
        el = _value_el(s, l, batch, cfg, like, on)
        # (1/B) over the WHOLE batch incl. value_w == 0 rows: a real cut in value
        # gradient, not a noisier estimate of it
        term = c * (v * el).sum() / B
        parts[f"L_v:{s}"] = term
        total = total + term
    if cfg.c_pb > 0:
        # privileged baseline: the critic regresses the return (batch
        # 'ret:<s>', else v_hat:<s> -- the MC return when targets is 'mc' or
        # lam == 1), same family, same value rows and 1/B
        praw = out.get("privileged_value_raw") or out.get("privileged_value_logits")
        if not praw:
            raise SchemaError("compute_loss: c_pb > 0 needs privileged value outputs "
                              "(collate the batch in the privileged view)")
        L_pb = like.new_zeros(())
        for s, l in praw.items():
            key = f"ret:{s}" if f"ret:{s}" in batch else f"v_hat:{s}"
            el = _value_el(s, l, batch, cfg, like, on, target_key=key)
            term = cfg.c_pb * (v * el).sum() / B
            parts[f"L_pb:{s}"] = term
            L_pb = L_pb + term
        parts["L_pb"] = L_pb
        total = total + L_pb
    return total


def _value_el(s: str, l: Tensor, batch: Mapping[str, Any], cfg: LossConfig, like: Tensor,
              on: Tensor, *, target_key: str | None = None) -> Tensor:
    """(B,) per-row value loss of stream s for raw logits l."""
    fam = cfg.value_family.get(s)
    if fam is None:
        raise ConfigError(f"LossConfig.value_family lacks stream {s!r}")
    # rows with value_w == 0 may carry NaN targets; they stay in the 1/B
    y = torch.where(on, _t(batch, target_key or f"v_hat:{s}", like),
                    torch.zeros(on.shape, dtype=like.dtype, device=like.device))
    if fam == "sigmoid_scalar":
        return F.binary_cross_entropy_with_logits(l, torch.clamp(y, 0.0, 1.0), reduction="none")
    if fam == "real_scalar":
        return _reg(l, y, s, cfg)
    if fam == "hlgauss":
        p = cfg.value_params[s]
        t = hlgauss_target(y, float(p["lo"]), float(p["hi"]), int(p["bins"]))
        return -(t * torch.log_softmax(l, dim=-1)).sum(dim=-1)
    return _seat_vector_el(s, l, y, batch, cfg, on)


def _reg(pred: Tensor, y: Tensor, s: str, cfg: LossConfig) -> Tensor:
    if cfg.value_loss.get(s, "mse") == "huber":
        return F.huber_loss(pred, y, reduction="none", delta=cfg.huber_delta)
    return (pred - y) ** 2


def _seat_targets(batch: Mapping[str, Any], s: str, l: Tensor, on: Tensor
                  ) -> tuple[Tensor, Tensor]:
    """Per-seat target vectors (B, S) in relative seat order and the rows
    that have one: 'v_seats:<s>' (+ optional 'v_seats_mask:<s>'), else the
    final_returns aux target 'aux:returns:<s>' / 'aux_mask:returns:<s>'
    (MC, finished games only). Only value rows (on) use them."""
    B, S = l.shape
    for key, mkey in ((f"v_seats:{s}", f"v_seats_mask:{s}"),
                      (f"aux:returns:{s}", f"aux_mask:returns:{s}")):
        if key not in batch:
            continue
        vec = torch.as_tensor(batch[key], device=l.device).to(l.dtype).reshape(B, -1)
        if vec.shape[1] > S:
            raise SchemaError(f"{key} has {vec.shape[1]} seats, the value head {S}")
        vec = F.pad(vec, (0, S - vec.shape[1]))
        has = on.clone()
        if mkey in batch:
            has &= torch.as_tensor(batch[mkey], device=l.device).reshape(B) > 0
        has &= torch.isfinite(vec).all(dim=1)
        return torch.where(has[:, None], vec, torch.zeros_like(vec)), has
    return torch.zeros_like(l), torch.zeros(B, dtype=torch.bool, device=l.device)


def _seat_vector_el(s: str, l: Tensor, y: Tensor, batch: Mapping[str, Any], cfg: LossConfig,
                    on: Tensor) -> Tensor:
    """seat_vector (relative seat order, slot 0 = acting seat).
    Rows with a per-seat target vector: 'softmax' (constant-sum 'win') ->
    -sum_j t_j log q_j over live seats (t renormalised over live seats);
    'sigmoid' -> sum of per-seat BCE; 'identity' -> sum of per-seat squared
    (or huber) errors, live seats only. Rows with only v_hat:<s>: the same
    loss on slot 0 alone (softmax: binary CE of q_0 vs y)."""
    B, S = l.shape
    mode = cfg.value_params.get(s, {}).get("mode", "softmax")
    live = seat_live(batch, B, S, l.device)
    lf = live.to(l.dtype)
    vec, has = _seat_targets(batch, s, l, on)
    if mode == "softmax":
        lq = seat_log_softmax(l, live)
        t = torch.clamp(vec, min=0.0) * lf
        t = t / torch.clamp(t.sum(dim=1, keepdim=True), min=1e-30)
        full = -(t * torch.where(live, lq, torch.zeros_like(lq))).sum(dim=1)
        others = live.clone()
        others[:, 0] = False
        l1 = torch.logsumexp(torch.where(others, lq, torch.full_like(lq, -1e9)), dim=1)
        l1 = torch.where(others.any(dim=1), l1, torch.zeros_like(l1))
        yc = torch.clamp(y, 0.0, 1.0)
        slot0 = -(yc * lq[:, 0] + (1.0 - yc) * l1)
    elif mode == "sigmoid":
        full = (F.binary_cross_entropy_with_logits(l, torch.clamp(vec, 0.0, 1.0),
                                                   reduction="none") * lf).sum(dim=1)
        slot0 = F.binary_cross_entropy_with_logits(l[:, 0], torch.clamp(y, 0.0, 1.0),
                                                   reduction="none")
    else:
        full = (_reg(l, vec, s, cfg) * lf).sum(dim=1)
        slot0 = _reg(l[:, 0], y, s, cfg)
    return torch.where(has, full, slot0)


def _aux_term(spec: Any, pred: Tensor, batch: Mapping[str, Any]) -> Tensor:
    t = torch.as_tensor(batch[f"aux:{spec.name}"], device=pred.device)
    m = torch.as_tensor(batch[f"aux_mask:{spec.name}"], device=pred.device).to(pred.dtype)
    n = torch.clamp(m.sum(), min=1.0)
    if spec.loss == "ce":
        el = F.cross_entropy(pred.reshape(-1, pred.shape[-1]), t.reshape(-1).to(torch.long),
                             reduction="none").reshape(m.shape)
    else:
        if spec.out_dim == 1 and pred.dim() == t.dim() + 1:
            pred = pred.squeeze(-1)
        if tuple(pred.shape) != tuple(t.shape) and pred.numel() == t.numel():
            pred = pred.reshape(t.shape)        # flat out_dim vs a shaped target (belief)
        t = t.to(pred.dtype)
        if spec.loss == "mse":
            el = (pred - t) ** 2
        elif spec.loss == "huber":
            el = F.huber_loss(pred, t, reduction="none", delta=spec.huber_delta)
        else:                                            # bce on logits
            el = F.binary_cross_entropy_with_logits(pred, t, reduction="none")
        if el.dim() > m.dim():                  # vector elements averaged, then masked
            el = el.reshape(*m.shape, -1).mean(dim=-1)
    return spec.weight * (el * m).sum() / n


def compute_loss(out: Outputs, batch: Mapping[str, Any],
                 refs: Mapping[str, Outputs | Tensor], cfg: LossConfig, *,
                 snapshot: Outputs | None = None) -> tuple[Tensor, dict[str, Tensor]]:
    """(loss, parts). parts: 'loss', 'L_pol', 'L_ref' (sum of alpha-weighted
    terms), 'L_ref:<r>', 'kl:<r>' (unweighted mean KL), 'L_v:<s>',
    'L_aux:<name>', 'neurd_clip_frac', 'neurd_gate_frac', 'n_all_illegal';
    all 0-d and detached. refs: {name: (B, C_total) logp, or Outputs with
    'flat_logp' (+ 'flat_probs')}, same flat order as out. Policy rows are
    policy_w > 0; a NaN mu or a missing chosen cell on such a row raises.
    `snapshot` (snapshot Outputs, no grad) is required when cfg.prox_coef >
    0: 'L_prox' = coef * mean KL(pi || snapshot), 'kl:prox'. Also:
    'ppo_clip_frac' (ppo_mmd), 'adv_mean'/'adv_std' or 'adv_rms' (batch
    norms), 'L_ent', 'entropy_norm_mean', 'entropy_below_floor_frac', 'L_ce',
    'ce_rows', 'L_pb', 'L_pb:<s>' (cfg.c_pb > 0; needs
    'privileged_value_raw' from a privileged-view batch).
    Row weights: 'row_w' scales only the policy operator. 'balance_w' (balanced
    draws only) scales every per-row policy-side term, the KL terms too, so the
    balance between them stays that of the uniform draw. Value terms use
    'value_w' alone."""
    z = out["flat_logits"]
    B = z.shape[0]
    like = out["flat_probs"]
    parts: dict[str, Tensor] = {}

    # ---- policy operator ------------------------------------------------
    p = _t(batch, "policy_w", like, default=1.0)
    rw = _t(batch, "row_w", like, default=1.0)
    bw = _t(batch, "balance_w", like) if "balance_w" in batch else None
    w = _weighted(p * rw, bw)
    pol = p > 0
    mu = _t(batch, "mu", like)
    A = _advantage(batch, cfg, like)
    a = _chosen(out, batch).to(z.device)
    if bool(torch.isnan(mu[pol]).any()) or bool(torch.isnan(A[pol]).any()):
        raise SchemaError("compute_loss: NaN mu/adv on a policy row (policy_w > 0)")
    if bool((a[pol] < 0).any()):
        raise SchemaError("compute_loss: policy row without a chosen cell")
    mu = torch.where(pol, mu, torch.ones_like(mu))
    A = torch.where(pol, A, torch.zeros_like(A))
    A = _normalise_adv(A, pol, cfg.adv_norm, parts, bw)
    if cfg.operator == "neurd":
        L_pol = _neurd(out, a, A, mu, w, cfg, parts)
    elif cfg.operator == "ppo_mmd":
        L_pol = _ppo_mmd(out, a, A, mu, w, pol, cfg, parts)
    else:
        L_pol = _pg(out, a, A, mu, w, cfg)
    total = L_pol
    parts["L_pol"] = L_pol

    # ---- reference KL terms ---------------------------------------------
    missing = sorted(set(cfg.alpha) - set(refs))
    unknown = sorted(set(refs) - set(cfg.alpha))
    if missing or unknown:
        raise ConfigError(f"compute_loss: refs missing {missing}, without alpha {unknown}")
    L_ref = like.new_zeros(())
    for r, alpha in cfg.alpha.items():
        kl = _weighted(_ref_kl(out, refs[r]), bw).sum() / B
        term = float(alpha) * kl
        parts[f"kl:{r}"] = kl
        parts[f"L_ref:{r}"] = term
        L_ref = L_ref + term
    parts["L_ref"] = L_ref
    total = total + L_ref

    # ---- proximal term --------------------------------------------------
    if cfg.prox_coef > 0:
        if snapshot is None:
            raise SchemaError("compute_loss: prox_coef > 0 needs the snapshot Outputs")
        klp = _weighted(_ref_kl(out, snapshot), bw).sum() / B
        parts["kl:prox"] = klp
        parts["L_prox"] = cfg.prox_coef * klp
        total = total + parts["L_prox"]

    # ---- entropy floor and ce_to_target ----------------------------------
    if cfg.entropy_floor and cfg.c_ent > 0:
        L_ent = _entropy_term(out, batch, cfg, like, parts, bw)
        parts["L_ent"] = L_ent
        total = total + L_ent
    if cfg.c_ce > 0:
        L_ce = _ce_term(out, batch, cfg, parts, bw)
        parts["L_ce"] = L_ce
        total = total + L_ce

    # ---- values ---------------------------------------------------------
    total = total + _value_terms(out, batch, cfg, like, parts)

    # ---- aux --------------------------------------------------------------
    if cfg.aux:
        preds = out.get("aux") or {}
        for spec in cfg.aux:
            if spec.name not in preds:
                raise SchemaError(f"compute_loss: Outputs lack aux pred {spec.name!r}")
            term = _aux_term(spec, preds[spec.name], batch)
            parts[f"L_aux:{spec.name}"] = term
            total = total + term

    if "n_all_illegal" in out:
        parts["n_all_illegal"] = torch.as_tensor(out["n_all_illegal"])
    parts["loss"] = total
    return total, {k: v.detach() for k, v in parts.items()}


__all__ = ["compute_loss", "LossConfig", "AuxLossSpec"]

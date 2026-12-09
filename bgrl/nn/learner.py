"""The Learner: one optimizer step at a time.

Holds the trained model (a PolicyValue), the epoch snapshot, the references
and an Adam optimizer whose state is exported and imported BY PARAMETER NAME
(so it survives added or reordered parameters). compute_loss stays pure (nn/loss.py); this class owns the step: to
torch, forward, loss, backward, grad norm, NaN guard, optimizer step,
reference updates and per-row ratio statistics. No runtime imports and no
file I/O except the NaN dump.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from bgrl.core.config import RunClocks, Schedule, resolve
from bgrl.core.errors import ConfigError, InfraError
from bgrl.core.io import atomic_open, ensure_dir
from bgrl.nn.builders import assert_not_baked
from bgrl.nn.gpu import CachePolicy, clear_cache
from bgrl.nn.loss import LossConfig, compute_loss
from bgrl.nn.model_config import AuxSpec
from bgrl.nn.refs import Reference, build_refs, copy_by_name
from bgrl.nn.wrap import PolicyValue, flat_cell_index

DEFAULT_REFS = ({"kind": "ema", "name": "magnet", "alpha": 0.05,
                 "lag": {"unit": "steps", "value": 2000}},)
SYNC_KL_TOL = 1e-6


# ----------------------------------------------------------------------------
# config (LearnerConfig fields read here; any object with these attrs works)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class LearnerOptions:
    """The LearnerConfig fields the Learner reads, with the same defaults.
    RunConfig.learner may be passed instead: any attribute it lacks falls
    back to these defaults."""
    batch_size: int = 256
    steps_per_epoch: int = 2000
    lr: float | Schedule = 5e-4
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.0
    optimizer: str = "adam"                     # 'adamw': decoupled decay
    grad_clip: float | None = None
    ratio_tol: float = 0.02
    operator: str = "neurd"
    neurd_beta: float = 2.0
    neurd_clip: float = 100.0
    adv_norm: str = "none"
    stream_weights: Mapping[str, float] | None = None
    refs: Sequence[Mapping[str, Any]] = DEFAULT_REFS
    value_coef: Mapping[str, float] = field(default_factory=dict)
    value_loss: Mapping[str, str] = field(default_factory=dict)
    huber_delta: float = 1.0
    aux: Sequence[Any] = ()
    prox: Mapping[str, Any] = field(default_factory=lambda: {"mode": "off", "coef": 0.0,
                                                             "kl_target": 0.02})
    ppo_clip: float = 0.2
    pg_rho_bar: float = 1.0
    entropy_floor: Mapping[Any, float] = field(default_factory=dict)  # {phase: floor}
    c_ent: float = 1.0
    c_ce: float = 0.0
    c_pb: float = 0.0                           # privileged critic; not a run setting (LossConfig)


PROX_MODES = ("off", "fixed", "adaptive")
PROX_UP, PROX_BAND = 2.0, 1.5        # x2 above 1.5 kl_target, /2 below kl_target / 1.5


_DEFAULTS = LearnerOptions()


def _get(cfg: Any, name: str) -> Any:
    return getattr(cfg, name, getattr(_DEFAULTS, name))


# ----------------------------------------------------------------------------
@dataclass
class StepResult:
    """One train_step's outcome: plain floats only (no tensors kept)."""
    step: int                                  # learner step AFTER this call
    parts: dict[str, float]
    grad_norm: float
    lr: float
    ratio: dict[str, float]                    # n, mean, min, max on policy rows


def to_torch(batch_np: Mapping[str, Any], device: torch.device) -> dict[str, Tensor]:
    """numpy batch -> tensors on device (non_blocking); non-array entries
    are passed through unchanged."""
    out: dict[str, Any] = {}
    nb = device.type == "cuda"
    for k, v in batch_np.items():
        if isinstance(v, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(v))
            out[k] = t.to(device, non_blocking=nb) if nb else t
        elif isinstance(v, Tensor):
            out[k] = v.to(device, non_blocking=nb)
        else:
            out[k] = v
    return out


def _aux_specs(aux: Sequence[Any]) -> tuple:
    # dicts may be full ModelConfig.aux AuxSpec dicts (source / layers too)
    return tuple(AuxSpec.from_any(a) if isinstance(a, Mapping) else a for a in aux)


def _kl_rows(out_a: Mapping[str, Tensor], out_b: Mapping[str, Tensor]) -> Tensor:
    """(B,) KL(a || b) over a's flat legal support."""
    legal = out_a["flat_legal"]
    pa = out_a["flat_probs"]
    el = torch.where(legal, pa * (out_a["flat_logp"] - out_b["flat_logp"]),
                     torch.zeros_like(pa))
    return el.sum(dim=1)


class Learner:
    """Trained model + snapshot + references + name-keyed Adam.

    model_builder: a zero-argument callable returning a fresh raw model
    (BGRLModel contract) or PolicyValue -- called again for the snapshot
    and reference copies, so their parameter NAMES (not their registration
    order) must match -- or an nn.Module used as is (copies by deepcopy).
    `schema` is kept for checkpoint meta only."""

    def __init__(self, model_builder: Callable[[], nn.Module] | nn.Module, schema: Any,
                 actions: Any, streams: Sequence[Any], cfg: Any = None,
                 device: str | torch.device = "cpu", *,
                 value_family: Mapping[str, str] | None = None,
                 crash_dir: str | Path | None = None, clocks: RunClocks | None = None,
                 cache_policy: CachePolicy | None = None,
                 ckpt_resolver: Callable[[str], Any] | None = None):
        self.cfg = cfg if cfg is not None else LearnerOptions()
        self.ckpt_resolver = ckpt_resolver   # 'frozen' ref ckpt id -> dir
        self.device = torch.device(device)
        self.schema = schema
        self.actions = actions
        self.streams = tuple(streams)
        self.crash_dir = Path(crash_dir) if crash_dir is not None else None
        self.cache_policy = cache_policy or CachePolicy()
        self.clocks = clocks or RunClocks()

        def wrap(m: nn.Module) -> PolicyValue:
            assert_not_baked(m, "Learner")
            if isinstance(m, PolicyValue):
                return m
            return PolicyValue(m, actions, self.streams, value_family=value_family)

        if isinstance(model_builder, nn.Module):
            self.model = wrap(model_builder)
            proto = self.model

            def make_copy() -> PolicyValue:
                return copy.deepcopy(proto)
        else:
            self.model = wrap(model_builder())

            def make_copy() -> PolicyValue:
                return wrap(model_builder())
        self._make_copy = make_copy
        self.model.to(self.device)
        self.model.train()
        self.net: nn.Module = self.model.model            # the raw BGRLModel

        prox = dict(_get(self.cfg, "prox") or {})
        self.prox_mode = prox.get("mode", "off")
        if self.prox_mode not in PROX_MODES:
            raise ConfigError(f"learner.prox.mode {self.prox_mode!r} not in {PROX_MODES}")
        self.prox_coef = float(prox.get("coef", 0.0)) if self.prox_mode != "off" else 0.0
        self.prox_kl_target = float(prox.get("kl_target", 0.02))
        if self.prox_mode != "off" and not self.prox_coef > 0:
            raise ConfigError(f"learner.prox mode {self.prox_mode!r} needs coef > 0")
        if self.prox_mode == "adaptive" and not self.prox_kl_target > 0:
            raise ConfigError("learner.prox adaptive needs kl_target > 0")
        self._prox_kls: list[float] = []

        self.snapshot = self._copy_of_model()
        self.refs: dict[str, Reference] = build_refs(
            _get(self.cfg, "refs"), self.model, lambda: self._fresh_copy(),
            steps_per_epoch=int(_get(self.cfg, "steps_per_epoch")),
            batch_size=int(_get(self.cfg, "batch_size")), load_frozen=self._load_frozen)

        named = [(n, p) for n, p in self.net.named_parameters() if p.requires_grad]
        if not named:
            raise ConfigError("Learner: the model has no trainable parameters")
        kind = str(_get(self.cfg, "optimizer") or "adam")
        if kind not in ("adam", "adamw"):
            raise ConfigError(f"learner.optimizer {kind!r}: 'adam' | 'adamw'")
        common = dict(lr=self._lr_value(), betas=tuple(_get(self.cfg, "betas")),
                      eps=float(_get(self.cfg, "eps")))
        wd = float(_get(self.cfg, "weight_decay"))
        if kind == "adamw":
            # decoupled decay on weight matrices only; biases and LayerNorm
            # gains (ndim < 2) are never decayed (standard transformer
            # practice). param_names follow the groups' order, so optimizer
            # state positions stay name-mappable.
            decay = [(n, p) for n, p in named if p.dim() >= 2]
            nodecay = [(n, p) for n, p in named if p.dim() < 2]
            named = decay + nodecay
            self.param_names = [n for n, _ in named]
            self.params = [p for _, p in named]
            groups = [{"params": [p for _, p in decay], "bgrl_decay": True},
                      {"params": [p for _, p in nodecay], "bgrl_decay": False}]
            groups = [g for g in groups if g["params"]]
            for g in groups:
                g["weight_decay"] = wd if g["bgrl_decay"] else 0.0
            self.optimizer = torch.optim.AdamW(groups, **common)
        else:
            self.param_names = [n for n, _ in named]
            self.params = [p for _, p in named]
            self.optimizer = torch.optim.Adam([{"params": self.params}], weight_decay=wd,
                                              **common)
        self.lr_factor = 1.0
        self._loss_base = self._make_loss_cfg(self._alphas())
        self._ratios: list[np.ndarray] = []
        self.n_skipped = 0
        self.reassert_hyperparams()

    # ------------------------------------------------------------------
    # copies
    def _fresh_copy(self) -> PolicyValue:
        m = self._make_copy()
        m.to(self.device)
        return m

    def _load_frozen(self, ckpt: str) -> PolicyValue:
        """A 'frozen' reference's model: ckpt is resolved by ckpt_resolver
        (run driver: checkpoint id -> dir) or used as a directory path."""
        from bgrl.nn.checkpoint import load_model           # lazy: checkpoint is heavier
        d = self.ckpt_resolver(ckpt) if self.ckpt_resolver is not None else ckpt
        pv, _ = load_model(d, self.device, schema=self.schema, actions=self.actions,
                           streams=self.streams)
        return pv

    def _copy_of_model(self) -> PolicyValue:
        m = self._fresh_copy()
        m.eval()
        m.requires_grad_(False)
        copy_by_name(m, self.model)
        return m

    def sync_snapshot(self, probe_batch: Mapping[str, Any] | None = None) -> float | None:
        """snapshot <- learner by name (epoch start). With a probe batch,
        asserts KL(learner || snapshot) == 0 on it and returns the max
        row KL."""
        copy_by_name(self.snapshot, self.model)
        if probe_batch is None:
            return None
        b = to_torch(probe_batch, self.device)
        with torch.no_grad():
            kl = _kl_rows(self.model(b), self.snapshot(b))
        mx = float(kl.abs().max()) if kl.numel() else 0.0
        if not mx <= SYNC_KL_TOL:
            raise InfraError("sync_snapshot: KL(learner || snapshot) != 0 after the copy",
                             context={"max_kl": mx})
        return mx

    # ------------------------------------------------------------------
    # hyperparameters
    def _lr_value(self) -> float:
        return resolve(_get(self.cfg, "lr"), self.clocks)

    def _alphas(self) -> dict[str, float]:
        return {n: resolve(r.alpha, self.clocks) for n, r in self.refs.items()}

    def _make_loss_cfg(self, alpha: Mapping[str, float]) -> LossConfig:
        c = self.cfg
        return LossConfig(operator=_get(c, "operator"), neurd_beta=float(_get(c, "neurd_beta")),
                          neurd_clip=float(_get(c, "neurd_clip")), adv_norm=_get(c, "adv_norm"),
                          stream_weights=_get(c, "stream_weights"), alpha=dict(alpha),
                          value_family=dict(self.model.value_family),
                          value_params=dict(getattr(self.model, "value_params", {}) or {}),
                          c_pb=float(_get(c, "c_pb")),
                          value_coef=dict(_get(c, "value_coef") or {}),
                          value_loss=dict(_get(c, "value_loss") or {}),
                          huber_delta=float(_get(c, "huber_delta")),
                          # learner.aux overrides; default: the model's own aux heads
                          aux=_aux_specs(_get(c, "aux") or getattr(
                              getattr(self, "net", None), "aux_specs", ())),
                          ppo_clip=float(_get(c, "ppo_clip")),
                          pg_rho_bar=float(_get(c, "pg_rho_bar")),
                          prox_coef=self.prox_coef,
                          entropy_floor=dict(_get(c, "entropy_floor") or {}),
                          c_ent=float(_get(c, "c_ent")), c_ce=float(_get(c, "c_ce")))

    def reassert_hyperparams(self) -> None:
        """lr, betas, eps, weight_decay of EVERY param group from the config,
        never from a loaded state dict (else a loaded Adam state would
        silently keep the original run's LR)."""
        lr = self._lr_value() * self.lr_factor
        for g in self.optimizer.param_groups:
            g["lr"] = lr
            g["betas"] = tuple(float(b) for b in _get(self.cfg, "betas"))
            g["eps"] = float(_get(self.cfg, "eps"))
            g["weight_decay"] = float(_get(self.cfg, "weight_decay"))                 if g.get("bgrl_decay", True) else 0.0

    def lr_scale(self, f: float) -> None:
        """Cut (or raise) the LR by f -- the KL-stop 'lr_cut' action.
        Not persisted: a resume re-asserts the configured LR."""
        if not f > 0:
            raise ConfigError(f"lr_scale factor must be > 0, got {f}")
        self.lr_factor *= float(f)
        self.reassert_hyperparams()

    @property
    def loss_cfg(self) -> LossConfig:
        """The loss knobs train_step uses (alpha and prox_coef as of the start)."""
        return self._loss_base

    @property
    def lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    # ------------------------------------------------------------------
    # the step
    def train_step(self, batch_np: Mapping[str, Any], clocks: RunClocks | None = None, *,
                   check_ratio: bool = False) -> StepResult:
        """One optimizer step on a collated numpy batch (learn/rows.py).

        check_ratio: the batch was generated by the current snapshot and this
        is step 0 of the epoch -- rows sampled at T = 1 must have
        |pi(a)/mu - 1| < ratio_tol, else InfraError."""
        if clocks is not None:
            self.clocks = clocks
        assert_not_baked(self.model, "Learner.train_step")
        self.model.train()
        if isinstance(_get(self.cfg, "lr"), Schedule):
            self.reassert_hyperparams()
        alpha = self._alphas()
        loss_cfg = self._loss_base
        if alpha != dict(loss_cfg.alpha) or self.prox_coef != loss_cfg.prox_coef:
            loss_cfg = dataclasses.replace(loss_cfg, alpha=alpha, prox_coef=self.prox_coef)

        batch = to_torch(batch_np, self.device)
        out = self.model(batch)
        refs = {n: r.logp(batch, out) for n, r in self.refs.items()}
        snap = None
        if loss_cfg.prox_coef > 0:
            with torch.no_grad():
                snap = self.snapshot(batch)
        loss, parts = compute_loss(out, batch, refs, loss_cfg, snapshot=snap)
        if "kl:prox" in parts:
            self._prox_kls.append(float(parts["kl:prox"]))
        ratio = self._ratios_of(out, batch, check_ratio)

        self.optimizer.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            loss.backward()
            clip = _get(self.cfg, "grad_clip")
            gn = torch.nn.utils.clip_grad_norm_(self.params, max_norm=(
                float(clip) if clip else math.inf))
            grad_norm = float(gn)
        else:
            grad_norm = math.nan
        fparts = {k: float(v) for k, v in parts.items()}
        if not (math.isfinite(float(loss.detach())) and math.isfinite(grad_norm)):
            self.optimizer.zero_grad(set_to_none=True)
            self.n_skipped += 1
            path = self._nan_dump(batch_np, fparts)
            raise InfraError("non-finite loss or grad norm: optimizer step skipped",
                             context={"step": self.clocks.step, "loss": fparts.get("loss"),
                                      "grad_norm": grad_norm,
                                      "dump": None if path is None else str(path)})
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        for r in self.refs.values():
            r.on_step(self, self.clocks)
        self.clocks = self.clocks.advance(step=1)
        del out, refs, loss, batch, snap
        if self.cache_policy.check(self.device):
            clear_cache(self.device)
        return StepResult(step=self.clocks.step, parts=fparts, grad_norm=grad_norm,
                          lr=self.lr, ratio=ratio)

    def _ratios_of(self, out: Mapping[str, Any], batch: Mapping[str, Any],
                   check: bool) -> dict[str, float]:
        """Per-row r = pi(a)/mu on policy rows, accumulated for the epoch's
        p05/p95; the step-0 ratio check on T = 1 sampled rows when asked."""
        with torch.no_grad():
            B = out["flat_probs"].shape[0]
            if "act_index" in batch:
                a = torch.as_tensor(batch["act_index"]).to(torch.long).reshape(-1)
            else:
                a = flat_cell_index(batch, out["head_offsets"], list(out["logp"]))
            a = a.to(out["flat_probs"].device)
            pi_a = out["flat_probs"].gather(1, a.clamp(min=0)[:, None])[:, 0]
            dt = pi_a.dtype

            def col(key: str, default: float) -> Tensor:
                if key not in batch:
                    return torch.full((B,), default, dtype=dt, device=pi_a.device)
                return torch.as_tensor(batch[key]).to(pi_a.device, dt).reshape(-1)

            mu = col("mu", math.nan)
            rows = (col("policy_w", 1.0) > 0) & (a >= 0) & torch.isfinite(mu) & (mu > 0)
            r = (pi_a / torch.where(rows, mu, torch.ones_like(mu)))[rows]
            r_np = r.double().cpu().numpy()
            if check:
                t1 = (col("temperature", 1.0) == 1.0) & (col("sampled", 1.0) > 0)
                rc = (pi_a / torch.where(rows, mu, torch.ones_like(mu)))[rows & t1]
                dev = float((rc - 1.0).abs().max()) if rc.numel() else 0.0
                tol = float(_get(self.cfg, "ratio_tol"))
                if not dev < tol:
                    raise InfraError("step-0 ratio check: pi/mu != 1 on T=1 sampled rows "
                                     "generated by the current snapshot",
                                     context={"max_abs_dev": dev, "ratio_tol": tol,
                                              "rows": int(rc.numel())})
        if r_np.size:
            self._ratios.append(r_np)
            return {"n": float(r_np.size), "mean": float(r_np.mean()),
                    "min": float(r_np.min()), "max": float(r_np.max())}
        return {"n": 0.0, "mean": math.nan, "min": math.nan, "max": math.nan}

    def ratio_summary(self, reset: bool = True) -> dict[str, float]:
        """Epoch-end ratio statistics {n, mean, p05, p95}."""
        r = np.concatenate(self._ratios) if self._ratios else np.zeros(0)
        if reset:
            self._ratios = []
        if not r.size:
            return {"n": 0, "mean": math.nan, "p05": math.nan, "p95": math.nan}
        return {"n": int(r.size), "mean": float(r.mean()),
                "p05": float(np.quantile(r, 0.05)), "p95": float(np.quantile(r, 0.95))}

    def end_epoch(self, prox_kl: float | None = None) -> dict[str, float] | None:
        """References' on_epoch_end hooks (rnad_discrete etc.), then the
        adaptive prox coefficient. prox_kl = the epoch's KL(pi || snapshot)
        (e.g. run_epoch's probe KL); default the mean of this
        epoch's per-step 'kl:prox'. Returns the prox report or None."""
        for r in self.refs.values():
            r.on_epoch_end(self, self.clocks)
        kls, self._prox_kls = self._prox_kls, []
        if self.prox_mode != "adaptive":
            return None
        kl = prox_kl if prox_kl is not None else (float(np.mean(kls)) if kls else None)
        if kl is None:
            return None
        return self.adapt_prox(kl)

    def adapt_prox(self, kl: float) -> dict[str, float]:
        """x2 if kl > 1.5 kl_target, /2 if kl < kl_target / 1.5, else kept."""
        old, tgt = self.prox_coef, self.prox_kl_target
        if kl > PROX_BAND * tgt:
            self.prox_coef = old * PROX_UP
        elif kl < tgt / PROX_BAND:
            self.prox_coef = old / PROX_UP
        return {"kl": float(kl), "kl_target": tgt, "coef_old": old, "coef": self.prox_coef}

    def _nan_dump(self, batch_np: Mapping[str, Any], parts: Mapping[str, float]
                  ) -> Path | None:
        """crash_logs/nan_<step>.npz {batch/<k>, part/<k>, model_path} plus the
        model state_dict next to it."""
        if self.crash_dir is None:
            return None
        d = ensure_dir(self.crash_dir)
        step = int(self.clocks.step)
        mpath = d / f"nan_{step:08d}_model.pt"
        with atomic_open(mpath, "wb") as f:
            torch.save({k: v.detach().cpu() for k, v in self.net.state_dict().items()}, f)
        arrays: dict[str, np.ndarray] = {"model_path": np.array(str(mpath))}
        for k, v in batch_np.items():
            if isinstance(v, np.ndarray):
                arrays[f"batch/{k}"] = v
        for k, v in parts.items():
            arrays[f"part/{k}"] = np.array(v, dtype=np.float64)
        path = d / f"nan_{step:08d}.npz"
        with atomic_open(path, "wb") as f:
            np.savez(f, **arrays)
        return path

    # ------------------------------------------------------------------
    # optimizer state by name
    def optimizer_state_by_name(self) -> dict[str, Any]:
        """{'state': {param name: {k: tensor}}, 'param_groups': [{hyper...,
        'params': [names]}]} -- positions replaced by names."""
        sd = self.optimizer.state_dict()
        names = self.param_names
        state = {names[i]: {k: (v.detach().clone() if isinstance(v, Tensor) else v)
                            for k, v in st.items()}
                 for i, st in sd["state"].items()}
        groups = []
        for g in sd["param_groups"]:
            gg = {k: v for k, v in g.items() if k != "params"}
            gg["params"] = [names[i] for i in g["params"]]
            groups.append(gg)
        return {"state": state, "param_groups": groups}

    def load_optimizer_by_name(self, osd: Mapping[str, Any]) -> dict[str, list[str]]:
        """Import name-keyed optimizer state: params present in both (same
        shape) keep their state, new ones start fresh, removed / reshaped are
        dropped. Hyperparameters are then re-asserted from the config.
        Returns {'kept', 'new', 'dropped'} name lists."""
        saved = dict(osd.get("state", {}))
        shapes = {n: tuple(p.shape) for n, p in zip(self.param_names, self.params)}
        idx = {n: i for i, n in enumerate(self.param_names)}
        state: dict[int, Any] = {}
        kept, dropped = [], []
        for n, st in saved.items():
            ok = n in idx and all(tuple(v.shape) == shapes[n] for k, v in st.items()
                                  if isinstance(v, Tensor) and v.dim() > 0)
            if ok:
                state[idx[n]] = dict(st)
                kept.append(n)
            else:
                dropped.append(n)
        new = [n for n in self.param_names if n not in saved]
        cur = self.optimizer.state_dict()
        cur["state"] = state
        self.optimizer.load_state_dict(cur)
        self.reassert_hyperparams()
        return {"kept": sorted(kept), "new": sorted(new), "dropped": sorted(dropped)}

    # ------------------------------------------------------------------
    # whole-learner state (checkpoint.py writes the pieces to files)
    def state_dict(self) -> dict[str, Any]:
        return {"model": {k: v.detach().clone() for k, v in self.net.state_dict().items()},
                "refs": {n: r.state_dict() for n, r in self.refs.items()},
                "optimizer": self.optimizer_state_by_name(),
                "prox_coef": self.prox_coef,
                "clocks": {"step": self.clocks.step, "epoch": self.clocks.epoch,
                           "cycle": self.clocks.cycle}}

    def load_state_dict(self, sd: Mapping[str, Any], *,
                        components: Sequence[str] = ("model", "refs", "snapshot", "optim")
                        ) -> dict[str, Any]:
        """Restore the named components; ALWAYS re-asserts hyperparameters.
        A reference missing from `sd` is re-synced from the model and
        reported. Returns a report dict."""
        report: dict[str, Any] = {}
        if "model" in components:
            assert_not_baked(self.model, "Learner.load_state_dict")
            self.net.load_state_dict(dict(sd["model"]), strict=True)
        if "refs" in components:
            saved = sd.get("refs") or {}
            missing = []
            for n, r in self.refs.items():
                if n in saved:
                    r.load_state_dict(saved[n])
                else:
                    resync = getattr(r, "resync", None)
                    if resync is not None:
                        resync(self.model)
                    missing.append(n)
            report["refs_resynced"] = missing
            report["refs_unused"] = sorted(set(saved) - set(self.refs))
        if "snapshot" in components:
            self.sync_snapshot()
        if "optim" in components:
            if "optimizer" in sd:
                report["optimizer"] = self.load_optimizer_by_name(sd["optimizer"])
            self.prox_coef = float(sd.get("prox_coef", self.prox_coef))
            c = sd.get("clocks")
            if c:
                self.clocks = RunClocks(step=int(c.get("step", 0)), epoch=int(c.get("epoch", 0)),
                                        cycle=int(c.get("cycle", 0)))
        self.lr_factor = 1.0
        self.reassert_hyperparams()
        return report


__all__ = ["Learner", "LearnerOptions", "StepResult", "to_torch", "DEFAULT_REFS",
           "SYNC_KL_TOL"]

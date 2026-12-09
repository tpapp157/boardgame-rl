"""Policy references for the KL terms: 'ema', 'rnad_discrete', 'mix',
'frozen' and 'teacher', plus the effective-lag metric.

cfg.refs = [{kind, name, alpha, ...kind keys}], alpha a number or a
core.config.Schedule (resolved by the Learner each step from the clocks):
  ema            lag {unit 'steps'|'epochs'|'rows', value} (default 2000 steps)
  rnad_discrete  every M epochs (default 1); tol (optional: also replace when
                 the epoch-mean KL(pi||ref) changed by less than tol)
  mix            base (another reference name or 'uniform'), eps in [0, 1]
                 (default 1.0 for 'uniform', else required)
  frozen         ckpt (a checkpoint id or directory; the Learner's
                 checkpoint loader / resolver turns it into a model)
  teacher        bot (informational: which bot the actors query),
                 eps_teacher (default 1e-3); reads the logged
                 'ref_policy:<name>' collated as
                 batch['ref_policy:<name>:<head>'] + 'ref_policy_mask:<name>'

Every weight copy and EMA update here is BY PARAMETER NAME. Zipping two
weight lists by position would silently pair the wrong tensors in a model
whose submodules are registered in a different order.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Callable, Mapping
from typing import Any, Protocol, runtime_checkable

import torch
from torch import Tensor, nn

from bgrl.core.config import Schedule
from bgrl.core.errors import ConfigError, SchemaError
from bgrl.nn.builders import NEG

LAG_UNITS = ("steps", "epochs", "rows")
REF_KINDS = ("ema", "rnad_discrete", "mix", "frozen", "teacher")
LATER_REF_KINDS: tuple[str, ...] = ()            # all kinds implemented
KIND_KEYS = {"ema": {"lag"}, "rnad_discrete": {"every", "tol"}, "mix": {"base", "eps"},
             "frozen": {"ckpt"}, "teacher": {"bot", "eps_teacher"}}
EPS_TEACHER = 1e-3                                # keeps KL finite for a one-hot teacher
_META = "_ref."                                   # scalar state keys (0-d tensors)


# ----------------------------------------------------------------------------
# by-name tensor helpers
# ----------------------------------------------------------------------------
def named_params(module: nn.Module) -> dict[str, Tensor]:
    return dict(module.named_parameters())


def named_buffers(module: nn.Module) -> dict[str, Tensor]:
    return dict(module.named_buffers())


def _check_names(dst: Mapping[str, Tensor], src: Mapping[str, Tensor], what: str) -> None:
    if set(dst) != set(src):
        miss = sorted(set(dst) - set(src))[:5]
        extra = sorted(set(src) - set(dst))[:5]
        raise SchemaError(f"{what}: parameter names differ (missing in source {miss}, "
                          f"unknown {extra})")
    for k, t in dst.items():
        if tuple(t.shape) != tuple(src[k].shape):
            raise SchemaError(f"{what}: {k!r} shape {tuple(src[k].shape)} vs "
                              f"{tuple(t.shape)}")


@torch.no_grad()
def copy_by_name(dst: nn.Module, src: nn.Module) -> None:
    """dst <- src, every parameter and buffer matched by NAME (registration
    order irrelevant). Name or shape mismatch -> SchemaError."""
    dp, sp = named_params(dst), named_params(src)
    db, sb = named_buffers(dst), named_buffers(src)
    _check_names(dp, sp, "copy_by_name")
    _check_names(db, sb, "copy_by_name (buffers)")
    for k, t in dp.items():
        t.copy_(sp[k])
    for k, t in db.items():
        t.copy_(sb[k])


class EmaPairs:
    """Name-matched (ref, src) parameter lists built once, so the per-step
    update is one torch._foreach_lerp_ call; floating buffers are copied."""

    def __init__(self, ref: nn.Module, src: nn.Module):
        rp, sp = named_params(ref), named_params(src)
        _check_names(rp, sp, "ema")
        names = sorted(rp)
        self.ref = [rp[k] for k in names]
        self.src = [sp[k] for k in names]
        rb, sb = named_buffers(ref), named_buffers(src)
        _check_names(rb, sb, "ema (buffers)")
        self.ref_buf = [rb[k] for k in sorted(rb)]
        self.src_buf = [sb[k] for k in sorted(rb)]

    @torch.no_grad()
    def update(self, decay: float) -> None:
        """ref <- decay * ref + (1 - decay) * src."""
        if self.ref:
            torch._foreach_lerp_(self.ref, [s.detach() for s in self.src], 1.0 - decay)
        for r, s in zip(self.ref_buf, self.src_buf):
            r.copy_(s)


def lag_steps(lag: Mapping[str, Any], *, steps_per_epoch: int, batch_size: int) -> float:
    """EMA lag in optimizer steps from {unit: 'steps'|'epochs'|'rows', value}."""
    unit = lag.get("unit", "steps")
    value = float(lag.get("value", 0))
    if unit not in LAG_UNITS:
        raise ConfigError(f"ema lag unit {unit!r} not in {LAG_UNITS}")
    if value < 0:
        raise ConfigError(f"ema lag must be >= 0, got {value}")
    if unit == "steps":
        return value
    if unit == "epochs":
        return value * float(steps_per_epoch)
    return value / float(batch_size)


def ema_decay(lag_in_steps: float) -> float:
    """d = L / (L + 1) (lag 2000 -> d = 2000/2001)."""
    return lag_in_steps / (lag_in_steps + 1.0)


def kl_rows(out: Mapping[str, Tensor], ref_logp: Tensor) -> Tensor:
    """(B,) KL(pi || ref) over out's flat legal support (general logp form)."""
    legal = out["flat_legal"]
    pi = out["flat_probs"]
    el = torch.where(legal, pi * (out["flat_logp"] - ref_logp.to(pi.dtype)),
                     torch.zeros_like(pi))
    return el.sum(dim=1)


def effective_lag(kl_ref: float | None, kl_prev: float | None) -> float | None:
    """Effective magnet lag = KL(pi||ref) / KL(pi||previous checkpoint), in
    epochs-of-drift units: ~1 means the reference
    sits about one epoch behind. None when undefined (KL to prev ~ 0)."""
    if kl_ref is None or kl_prev is None or not math.isfinite(kl_ref) \
            or not math.isfinite(kl_prev) or kl_prev <= 1e-12:
        return None
    return float(kl_ref / kl_prev)


def _masked_logp(p: Tensor, legal: Tensor) -> Tensor:
    """log p on legal cells; a finite NEG elsewhere (never read by the KL,
    and finite so torch.where never sees inf - inf)."""
    return torch.where(legal, torch.log(torch.clamp(p, min=1e-30)), torch.full_like(p, NEG))


# ----------------------------------------------------------------------------
# protocol
# ----------------------------------------------------------------------------
@runtime_checkable
class Reference(Protocol):
    """A policy the learner is pulled towards with weight alpha (number or
    core.config.Schedule, resolved by the Learner each step)."""
    name: str
    kind: str
    alpha: float | Schedule

    def logp(self, batch: Mapping[str, Tensor], learner_out: Mapping[str, Any]) -> Tensor:
        """(B, C_total) log-probs over the learner's flat support, no grad."""
        ...

    def on_step(self, learner: Any, clocks: Any) -> None: ...
    def on_epoch_end(self, learner: Any, clocks: Any) -> None: ...
    def state_dict(self) -> dict[str, Tensor]: ...
    def load_state_dict(self, sd: Mapping[str, Tensor]) -> None: ...


class _RefBase:
    """Shared plumbing: a per-step logp cache (a 'mix' over this reference
    reuses the same tensor; cleared in on_step), empty state, no report."""

    kind = "?"

    def __init__(self, name: str, alpha: float | Schedule):
        self.name = name
        self.alpha = alpha
        self._cache: tuple[Any, Any, Tensor] | None = None

    def logp(self, batch: Mapping[str, Tensor], learner_out: Mapping[str, Any]) -> Tensor:
        c = self._cache
        if c is not None and c[0] is batch and c[1] is learner_out:
            return c[2]
        with torch.no_grad():
            lp = self._logp(batch, learner_out).detach()
        self._cache = (batch, learner_out, lp)
        return lp

    def _logp(self, batch: Mapping[str, Tensor], learner_out: Mapping[str, Any]) -> Tensor:
        raise NotImplementedError

    def on_step(self, learner: Any, clocks: Any) -> None:
        self._cache = None

    def on_epoch_end(self, learner: Any, clocks: Any) -> None:
        self._cache = None

    def report(self) -> dict[str, Any]:
        """Epoch-level facts for EpochResult.refs (plain JSON values)."""
        return {}

    def state_dict(self) -> dict[str, Tensor]:
        return {}

    def load_state_dict(self, sd: Mapping[str, Tensor]) -> None:
        if sd:
            raise SchemaError(f"reference {self.name!r} ({self.kind}) has no state, got "
                              f"{sorted(sd)[:5]}")


class _ModelRef(_RefBase):
    """A reference backed by a PolicyValue copy (eval mode, no grad)."""

    def __init__(self, name: str, alpha: float | Schedule, model: nn.Module):
        super().__init__(name, alpha)
        self.model = model
        model.eval()
        model.requires_grad_(False)

    def _logp(self, batch: Mapping[str, Tensor], learner_out: Mapping[str, Any]) -> Tensor:
        return self.model(batch)["flat_logp"]

    def _model_sd(self) -> dict[str, Tensor]:
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def _load_model_sd(self, sd: Mapping[str, Tensor]) -> None:
        """Strict by name, except aux params ('model.aux.*'): missing ones keep
        their current values, unknown ones are dropped (added / removed aux
        heads)."""
        own = set(self.model.state_dict())
        bad = [k for k in (own ^ set(sd)) if not k.startswith("model.aux.")]
        if bad:
            raise SchemaError(f"reference {self.name!r}: state names differ: {sorted(bad)[:8]}")
        self.model.load_state_dict({k: v for k, v in sd.items() if k in own}, strict=False)

    def state_dict(self) -> dict[str, Tensor]:
        return self._model_sd()

    def load_state_dict(self, sd: Mapping[str, Tensor]) -> None:
        self._load_model_sd(sd)


class EmaReference(_ModelRef):
    """'ema' (the magnet): a model copy lerped toward the learner after every
    optimizer step, by name."""

    kind = "ema"

    def __init__(self, name: str, model: nn.Module, learner_model: nn.Module, *,
                 alpha: float | Schedule = 0.05, lag_in_steps: float = 2000.0):
        super().__init__(name, alpha, model)
        self.lag_in_steps = float(lag_in_steps)
        self.decay = ema_decay(self.lag_in_steps)
        copy_by_name(model, learner_model)
        self._pairs = EmaPairs(model, learner_model)

    def on_step(self, learner: Any, clocks: Any) -> None:
        super().on_step(learner, clocks)
        self._pairs.update(self.decay)

    def report(self) -> dict[str, Any]:
        return {"lag_in_steps": self.lag_in_steps, "decay": self.decay}

    def resync(self, learner_model: nn.Module) -> None:
        """Hard copy (cold start / a checkpoint without this reference)."""
        copy_by_name(self.model, learner_model)


class RnadReference(_ModelRef):
    """'rnad_discrete' (R-NaD style): a frozen copy of the learner, replaced
    by the learner at epoch end every `every` epochs, or earlier when the
    epoch-mean KL(pi||ref) changed by less than `tol` from the previous
    epoch (the learner has settled near the current fixed point)."""

    kind = "rnad_discrete"

    def __init__(self, name: str, model: nn.Module, learner_model: nn.Module, *,
                 alpha: float | Schedule = 0.05, every: int = 1, tol: float | None = None):
        super().__init__(name, alpha, model)
        if int(every) < 1:
            raise ConfigError(f"reference {name!r}: rnad_discrete every must be >= 1")
        if tol is not None and not float(tol) >= 0:
            raise ConfigError(f"reference {name!r}: rnad_discrete tol must be >= 0")
        self.every = int(every)
        self.tol = None if tol is None else float(tol)
        copy_by_name(model, learner_model)
        self.epochs_since = 0
        self.replacements = 0
        self.prev_kl = math.nan
        self._kl_sum, self._kl_n = 0.0, 0
        self._last: dict[str, Any] = {}

    def on_step(self, learner: Any, clocks: Any) -> None:
        # the epoch KL counts TRAINING batches only: the cache holds this
        # step's (batch, learner out, ref logp); probe calls never reach here
        c = self._cache
        if c is not None:
            with torch.no_grad():
                kl = kl_rows(c[1], c[2])
            self._kl_sum += float(kl.sum())
            self._kl_n += int(kl.numel())
        super().on_step(learner, clocks)

    def on_epoch_end(self, learner: Any, clocks: Any) -> None:
        super().on_epoch_end(learner, clocks)
        kl = self._kl_sum / self._kl_n if self._kl_n else math.nan
        self._kl_sum, self._kl_n = 0.0, 0
        self.epochs_since += 1
        reason = None
        if self.epochs_since >= self.every:
            reason = "every"
        elif (self.tol is not None and math.isfinite(kl) and math.isfinite(self.prev_kl)
              and abs(kl - self.prev_kl) < self.tol):
            reason = "tol"
        self._last = {"epoch_kl": kl, "replaced": reason is not None, "reason": reason}
        if reason is not None:
            copy_by_name(self.model, learner.model)
            self.replacements += 1
            self.epochs_since = 0
            self.prev_kl = math.nan          # a new fixed point: restart the tol test
        else:
            self.prev_kl = kl

    def report(self) -> dict[str, Any]:
        return {**self._last, "replacements": self.replacements,
                "epochs_since": self.epochs_since}

    def resync(self, learner_model: nn.Module) -> None:
        copy_by_name(self.model, learner_model)

    def state_dict(self) -> dict[str, Tensor]:
        sd = self._model_sd()
        sd[_META + "epochs_since"] = torch.tensor(self.epochs_since, dtype=torch.int64)
        sd[_META + "replacements"] = torch.tensor(self.replacements, dtype=torch.int64)
        sd[_META + "prev_kl"] = torch.tensor(self.prev_kl, dtype=torch.float64)
        return sd

    def load_state_dict(self, sd: Mapping[str, Tensor]) -> None:
        sd = dict(sd)
        self.epochs_since = int(sd.pop(_META + "epochs_since", torch.tensor(0)))
        self.replacements = int(sd.pop(_META + "replacements", torch.tensor(0)))
        self.prev_kl = float(sd.pop(_META + "prev_kl", torch.tensor(math.nan)))
        self._load_model_sd(sd)


class FrozenReference(_ModelRef):
    """'frozen': a model loaded once from a checkpoint; never updated. Its
    weights are saved with the learner's checkpoints so a resume does not
    depend on the source checkpoint still existing."""

    kind = "frozen"

    def __init__(self, name: str, model: nn.Module, *, alpha: float | Schedule = 0.05,
                 ckpt: str = ""):
        super().__init__(name, alpha, model)
        self.ckpt = str(ckpt)

    def report(self) -> dict[str, Any]:
        return {"ckpt": self.ckpt}


class MixReference(_RefBase):
    """'mix': logp = log((1 - eps) exp(base.logp) + eps / |L_b|) over the
    legal cells. base is another Reference or None for 'uniform' (then the
    result is uniform over L_b whatever eps is)."""

    kind = "mix"

    def __init__(self, name: str, base: _RefBase | None, *, alpha: float | Schedule = 0.05,
                 eps: float = 1.0):
        super().__init__(name, alpha)
        if not 0.0 <= float(eps) <= 1.0:
            raise ConfigError(f"reference {name!r}: mix eps must be in [0, 1], got {eps}")
        self.base = base
        self.eps = float(eps)

    def _logp(self, batch: Mapping[str, Tensor], learner_out: Mapping[str, Any]) -> Tensor:
        legal = learner_out["flat_legal"]
        dt = learner_out["flat_probs"].dtype
        L = legal.to(dt)
        n = torch.clamp(L.sum(dim=1, keepdim=True), min=1.0)
        if self.base is None:
            p = L / n
        else:
            pb = torch.exp(self.base.logp(batch, learner_out).to(dt)) * L
            p = (1.0 - self.eps) * pb + self.eps * L / n
        return _masked_logp(p, legal)

    def report(self) -> dict[str, Any]:
        return {"base": "uniform" if self.base is None else self.base.name, "eps": self.eps}


class TeacherReference(_RefBase):
    """'teacher(bot)': the bot's policy logged by the actors per step
    ('ref_policy:<name>'), smoothed with the uniform
    distribution over the legal cells by eps_teacher so a one-hot policy
    gives a finite KL. Rows without a logged teacher policy return the
    learner's own logp (KL 0) and are counted in report()."""

    kind = "teacher"

    def __init__(self, name: str, *, alpha: float | Schedule = 0.05, bot: str | None = None,
                 eps_teacher: float = EPS_TEACHER):
        super().__init__(name, alpha)
        if not 0.0 < float(eps_teacher) <= 1.0:
            raise ConfigError(f"reference {name!r}: eps_teacher must be in (0, 1]")
        self.bot = bot
        self.eps = float(eps_teacher)
        self.rows_with, self.rows_total = 0, 0
        self._pending = (0, 0)
        self._last: dict[str, Any] = {}

    def _logp(self, batch: Mapping[str, Tensor], learner_out: Mapping[str, Any]) -> Tensor:
        own = learner_out["flat_logp"]
        legal = learner_out["flat_legal"]
        dt = learner_out["flat_probs"].dtype
        B = own.shape[0]
        self._pending = (0, B)
        keys = [f"ref_policy:{self.name}:{h}" for h in learner_out["logp"]]
        if not any(k in batch for k in keys):
            return own
        ts = []
        for k, lp in zip(keys, learner_out["logp"].values()):
            w = lp.reshape(B, -1).shape[1]
            if k in batch:
                t = torch.as_tensor(batch[k], device=own.device).to(dt).reshape(B, -1)
                if t.shape[1] != w:
                    raise SchemaError(f"{k} has {t.shape[1]} cells per row, head has {w}")
            else:
                t = own.new_zeros((B, w), dtype=dt)
            ts.append(t)
        L = legal.to(dt)
        t = torch.cat(ts, dim=1) * L
        s = t.sum(dim=1, keepdim=True)
        has = s[:, 0] > 0
        mk = f"ref_policy_mask:{self.name}"
        if mk in batch:
            has = has & torch.as_tensor(batch[mk], device=own.device).reshape(-1).bool()
        n = torch.clamp(L.sum(dim=1, keepdim=True), min=1.0)
        p = (1.0 - self.eps) * t / torch.clamp(s, min=1e-30) + self.eps * L / n
        self._pending = (int(has.sum()), B)
        return torch.where(has[:, None], _masked_logp(p, legal), own.to(dt))

    def on_step(self, learner: Any, clocks: Any) -> None:
        # coverage counts training batches only (probe calls never step)
        if self._cache is not None:
            self.rows_with += self._pending[0]
            self.rows_total += self._pending[1]
        self._pending = (0, 0)
        super().on_step(learner, clocks)

    def on_epoch_end(self, learner: Any, clocks: Any) -> None:
        super().on_epoch_end(learner, clocks)
        self._last = {"rows_with_policy": self.rows_with, "rows": self.rows_total}
        self.rows_with, self.rows_total = 0, 0

    def report(self) -> dict[str, Any]:
        return {"bot": self.bot, **self._last}


# ----------------------------------------------------------------------------
# building from config
# ----------------------------------------------------------------------------
def _spec_dict(spec: Any) -> dict[str, Any]:
    if isinstance(spec, Mapping):
        return dict(spec)
    if dataclasses.is_dataclass(spec):
        return {f.name: getattr(spec, f.name) for f in dataclasses.fields(spec)}
    raise ConfigError(f"reference spec must be a dict or a config section, got {spec!r}")


def _order(specs: list[dict]) -> list[dict]:
    """Specs in dependency order (a mix after its base); cycles refused."""
    by = {s["name"]: s for s in specs}
    out, state = [], {}

    def visit(n: str, path: tuple) -> None:
        if state.get(n) == 2:
            return
        if state.get(n) == 1:
            raise ConfigError(f"reference mix cycle: {' -> '.join(path + (n,))}")
        state[n] = 1
        s = by[n]
        if s["kind"] == "mix":
            base = s.get("base")
            if base is None:
                raise ConfigError(f"reference {n!r}: mix needs base (a reference name or "
                                  "'uniform')")
            if base != "uniform":
                if base not in by:
                    raise ConfigError(f"reference {n!r}: mix base {base!r} is not a "
                                      f"configured reference ({sorted(by)})")
                visit(base, path + (n,))
        state[n] = 2
        out.append(s)

    for s in specs:
        visit(s["name"], ())
    return out


def build_refs(specs: Any, learner_model: nn.Module,
               make_copy: Callable[[], nn.Module] | None = None, *,
               steps_per_epoch: int, batch_size: int,
               load_frozen: Callable[[str], nn.Module] | None = None
               ) -> dict[str, Reference]:
    """cfg.refs -> {name: Reference} in the configured order.
    make_copy builds a fresh PolicyValue of the same architecture (default
    deepcopy of the learner's); weights are then copied by name.
    load_frozen(ckpt) -> PolicyValue loads a 'frozen' reference's model
    (the Learner supplies one built on nn.checkpoint.load_model)."""
    parsed: list[dict] = []
    seen: set[str] = set()
    for spec in specs or ():
        spec = _spec_dict(spec)
        kind = spec.get("kind", "ema")
        if kind not in REF_KINDS:
            raise ConfigError(f"unknown reference kind {kind!r} (kinds {REF_KINDS})")
        name = spec.get("name") or kind
        if name == "uniform" or ":" in name:
            raise ConfigError(f"reference name {name!r} is reserved / contains ':'")
        if name in seen:
            raise ConfigError(f"duplicate reference name {name!r}")
        seen.add(name)
        unknown = set(spec) - {"kind", "name", "alpha"} - KIND_KEYS[kind]
        if unknown:
            raise ConfigError(f"reference {name!r} ({kind}): unknown keys {sorted(unknown)}")
        alpha = spec.get("alpha", 0.05)
        if isinstance(alpha, Mapping):
            alpha = Schedule.from_json(alpha, f"refs.{name}.alpha")
        parsed.append({**spec, "kind": kind, "name": name, "alpha": alpha})

    def fresh() -> nn.Module:
        return make_copy() if make_copy is not None else copy.deepcopy(learner_model)

    built: dict[str, Any] = {}
    for s in _order(parsed):
        kind, name, alpha = s["kind"], s["name"], s["alpha"]
        if kind == "ema":
            lag = s.get("lag") or {"unit": "steps", "value": 2000}
            L = lag_steps(lag, steps_per_epoch=steps_per_epoch, batch_size=batch_size)
            built[name] = EmaReference(name, fresh(), learner_model, alpha=alpha, lag_in_steps=L)
        elif kind == "rnad_discrete":
            built[name] = RnadReference(name, fresh(), learner_model, alpha=alpha,
                                        every=int(s.get("every", 1)), tol=s.get("tol"))
        elif kind == "mix":
            base = s["base"]
            eps = s.get("eps", 1.0 if base == "uniform" else None)
            if eps is None:
                raise ConfigError(f"reference {name!r}: mix over {base!r} needs eps")
            built[name] = MixReference(name, None if base == "uniform" else built[base],
                                       alpha=alpha, eps=float(eps))
        elif kind == "frozen":
            ck = s.get("ckpt")
            if not ck:
                raise ConfigError(f"reference {name!r}: frozen needs ckpt")
            if load_frozen is None:
                raise ConfigError(f"reference {name!r}: frozen needs a checkpoint loader")
            built[name] = FrozenReference(name, load_frozen(str(ck)), alpha=alpha, ckpt=str(ck))
        else:
            built[name] = TeacherReference(name, alpha=alpha, bot=s.get("bot"),
                                           eps_teacher=float(s.get("eps_teacher", EPS_TEACHER)))
    return {s["name"]: built[s["name"]] for s in parsed}


__all__ = ["Reference", "EmaReference", "RnadReference", "MixReference", "FrozenReference",
           "TeacherReference", "EmaPairs", "build_refs", "copy_by_name", "named_params",
           "named_buffers", "lag_steps", "ema_decay", "kl_rows", "effective_lag",
           "LAG_UNITS", "REF_KINDS", "LATER_REF_KINDS", "KIND_KEYS", "EPS_TEACHER"]

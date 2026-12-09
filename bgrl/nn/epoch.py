"""run_epoch: the ONE epoch algorithm, shared by runtime/train.py and the
bench.

Pure apart from torch compute: records come in, an EpochResult goes out; no
file I/O (the caller loads shards and writes checkpoints / metrics).

Order of work (the plan comes first, so the snapshot forwards only what is
drawn):
  0 learner.sync_snapshot(); clocks.
  1 plan = sampling.plan_draws (ladder; rung 3 via more_records).
  2 per drawn game: values / pi(a) -- logged with ratio 1 when the record's
    generator is the snapshot (cfg.targets_from 'logged'); else a snapshot
    forward over steps [lo, T) (batched, no grad, counted).
  3 targets.build_targets from draw.lo; epoch adv mode; combine streams.
  4 rows -> TrajectoryPool.  5 probe rows (phase-stratified, fixed for the
    epoch; snapshot logp cached).
  6 loop: pool.sample(batch) -> collate_rows -> learner.train_step; every
    probe_every steps KL(pi || snapshot) on the probe set, and cfg.kl_stop
    ('stop' ends the epoch, 'lr_cut' cuts the LR for the rest of it).
  7 epoch-end probe metrics (KL, entropy, KL to each reference, effective
    lag, token distinctness, policy width), learner.end_epoch(prox_kl=probe
    KL), metrics + alarms (nn/metrics.py) -> EpochResult.
"""

from __future__ import annotations

import dataclasses
import gc
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from bgrl.core.config import RunClocks, Schedule, resolve
from bgrl.core.errors import ConfigError
from bgrl.learn import aux_targets as AX
from bgrl.learn import sampling as S
from bgrl.learn import strata as ST
from bgrl.learn.rows import Row, collate_rows, rows_from_draws
from bgrl.learn.targets import (TargetConfig, build_targets, combine_streams,
                                normalise_advantages, record_shaping, zero_weight_streams)
from bgrl.nn import metrics as M
from bgrl.nn.gpu import clear_cache
from bgrl.nn.learner import to_torch
from bgrl.nn.refs import effective_lag
from bgrl.nn.wrap import flat_cell_index

TARGETS_FROM = ("logged", "snapshot")
ADV_EPOCH_MODES = ("none", "rms_to_mc")


@dataclass(frozen=True)
class EpochOptions:
    """run_epoch's own LearnerConfig fields, with defaults. Sampling
    (sampling.SamplingConfig) and target (targets.TargetConfig) fields are
    read from the same cfg object, each with its own defaults."""
    steps_per_epoch: int = 2000
    batch_size: int = 256
    need_rows: int | None = None          # default steps_per_epoch * batch_size
    targets_from: str = "logged"          # 'logged' | 'snapshot'
    adv_epoch_mode: str = "none"          # 'none' | 'rms_to_mc'
    stream_weights: Mapping[str, float] | None = None
    probe_rows: int = 1024
    forward_batch: int = 2048            # refresh chunk (rows, across games)
    # trust region / metrics
    probe_every: int = 100                # steps between probe KLs (0: epoch end only)
    kl_stop: Mapping[str, Any] | None = None   # {mode off|stop|lr_cut, kl_target, lr_factor}
    alarms: Mapping[str, Any] | None = None    # metrics.DEFAULT_ALARMS overrides


_DEFAULTS = EpochOptions()
_TDEF = TargetConfig()


def _get(cfg: Any, name: str) -> Any:
    return getattr(cfg, name, getattr(_DEFAULTS, name))


def target_config(cfg: Any, clocks: Any = None) -> TargetConfig:
    """TargetConfig from any cfg object (missing fields -> defaults); a
    Schedule-valued k_shape, or a Schedule inside a {stream: k} one, is
    resolved at `clocks` (so shaping can anneal)."""
    kw = {f.name: getattr(cfg, f.name, getattr(_TDEF, f.name))
          for f in dataclasses.fields(TargetConfig)}
    k = kw["k_shape"]
    per_stream = isinstance(k, Mapping)
    if clocks is None and any(isinstance(v, Schedule) for v in (k.values() if per_stream
                                                                else (k,))):
        raise ConfigError("learner.k_shape is a Schedule: target_config needs the clocks")
    if per_stream:
        kw["k_shape"] = {str(s): float(resolve(v, clocks)) for s, v in k.items()}
    elif isinstance(k, Schedule):
        kw["k_shape"] = float(resolve(k, clocks))
    return TargetConfig(**kw)


@dataclass
class EpochResult:
    """Plain data only (JSON-serialisable via to_dict)."""
    steps: int
    stopped: str                                  # 'steps' | 'pool_dry' | 'no_rows' | 'kl_stop'
    parts_median: dict[str, float]
    grad_norm: dict[str, float]
    ratio: dict[str, float]
    probe_kl: list | None
    held_out: dict[str, dict]
    plan: dict[str, Any]
    derived: dict[str, Any]
    counters: dict[str, int]
    adv_scales: dict[str, float]
    timing: dict[str, float]
    clocks: dict[str, int] = field(default_factory=dict)
    prox: dict[str, float] | None = None          # adaptive prox report
    # kl_stop report {mode, kl_target, fired}; metrics {probe_kl_end, entropy,
    # neurd, sign_agreement, ref_kl, effective_lag, refs, tokens, trunk,
    # policy_width, trained_rows, zero_weight_streams, balance (only with
    # learner.balance on: {stratum: counts and weights})};
    # alarms [{name, value, threshold, where}]
    kl_stop: dict[str, Any] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    alarms: list = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _names(streams: Sequence[Any]) -> list[str]:
    return [s if isinstance(s, str) else s.name for s in streams]


def _logged_ok(rec: Mapping[str, Any], streams: Sequence[str]) -> bool:
    st = rec["steps"]
    return all(f"value:{s}" in st and np.isfinite(np.asarray(st[f"value:{s}"])).all()
               for s in streams)


def snapshot_forward_many(learner: Any, records: Mapping[Any, Any],
                          jobs: Sequence[tuple[Any, int]], *, chunk: int = 2048,
                          indices: dict | None = None
                          ) -> list[tuple[dict[str, np.ndarray], np.ndarray, int]]:
    """Snapshot V(s_t) (normalised) and pi(a_t|s_t) over steps [lo, T) of
    every (ref, lo) job, no grad. The rows of ALL jobs are gathered into
    chunks of `chunk` rows (spanning games), each chunk is forwarded once,
    and the results are split back per job. Steps < lo get V = 0 and
    pi = mu (ratio 1; they never enter targets for t >= lo). One
    clear_cache after the whole pass. Returns one (values, target_probs, rows
    forwarded) per job, in job order."""
    names = _names(learner.streams)
    heads = [h.name for h in learner.actions.heads]
    snap = learner.snapshot
    snap.eval()
    out: list[tuple[dict[str, np.ndarray], np.ndarray, int]] = []
    rows: list[tuple[int, int]] = []
    for j, (ref, lo) in enumerate(jobs):
        st = records[ref]["steps"]
        T = int(np.asarray(st["player"]).shape[0])
        probs = np.asarray(st["behavior_prob"], np.float64).copy()
        probs[~np.isfinite(probs)] = 1.0
        out.append(({s: np.zeros(T, np.float64) for s in names}, probs, max(0, T - int(lo))))
        rows += [(j, t) for t in range(int(lo), T)]
    chunk = max(1, int(chunk))
    for a in range(0, len(rows), chunk):
        part = rows[a:a + chunk]
        b_np = collate_rows([Row(game=jobs[j][0], step=t) for j, t in part], records,
                            learner.schema, learner.actions, learner.streams, indices=indices)
        b = to_torch(b_np, learner.device)
        with torch.no_grad():
            o = snap(b)
            idx = flat_cell_index(b, o["head_offsets"], heads).to(o["flat_probs"].device)
            pa = o["flat_probs"].gather(1, idx.clamp(min=0)[:, None])[:, 0].double().cpu().numpy()
            v = {s: o["value"][s].double().cpu().numpy().reshape(-1) for s in names}
        js = np.fromiter((j for j, _ in part), np.int64, len(part))
        ts = np.fromiter((t for _, t in part), np.int64, len(part))
        for j in np.unique(js):
            sel = js == j
            vals, probs, _ = out[int(j)]
            probs[ts[sel]] = pa[sel]
            for s in names:
                vals[s][ts[sel]] = v[s][sel]
        del o, b
    if rows:
        clear_cache(learner.device)
    return out


class _Probe:
    """The fixed probe set: collated chunks, their phases and the snapshot's
    flat logp (computed once; the snapshot is frozen for the epoch)."""

    def __init__(self, learner: Any, rows: list[Row], recs: Mapping, streams: Any,
                 indices: dict, chunk: int):
        self.learner = learner
        self.chunks: list[tuple[dict, np.ndarray, Any]] = []
        for a in range(0, len(rows), chunk):
            part = rows[a:a + chunk]
            b_np = collate_rows(part, recs, learner.schema, learner.actions, streams,
                                indices=indices)
            b = to_torch(b_np, learner.device)
            with torch.no_grad():
                snap = learner.snapshot(b)["flat_logp"].detach()
            self.chunks.append((b_np, np.asarray(b_np["phase"]), snap))
            del b
        clear_cache(learner.device)

    def _learner_outs(self, tokens: bool = False):
        """Yields (batch, learner Outputs, phase, snapshot logp), eval mode.
        tokens: ask for 'token_streams' and 'trunk_stats'; a custom model without
        the emit_token_streams switch just does not return them."""
        m = self.learner.model
        net = getattr(m, "model", m)
        tokens = tokens and hasattr(net, "emit_token_streams")
        was = m.training
        m.eval()
        if tokens:
            emit, net.emit_token_streams = net.emit_token_streams, True
        try:
            for b_np, ph, snap in self.chunks:
                b = to_torch(b_np, self.learner.device)
                with torch.no_grad():
                    yield b, m(b), ph, snap
        finally:
            m.train(was)
            if tokens:
                net.emit_token_streams = emit

    def kl(self, phase_names: Sequence[str] | None) -> dict[str, Any]:
        acc = M.KLAccumulator()
        for _, out, ph, snap in self._learner_outs():
            acc.add(out, snap, ph)
        clear_cache(self.learner.device)
        return acc.summary(phase_names)

    def end_metrics(self, phase_names: Sequence[str] | None) -> dict[str, Any]:
        """Epoch end: KL to the snapshot, entropy, KL to every reference,
        token distinctness, trunk stats, policy width. One forward per chunk
        for all."""
        acc = M.KLAccumulator()
        tok, trunk, width = M.TokenAccumulator(), M.TrunkAccumulator(), M.WidthAccumulator()
        refs = {n: M.KLAccumulator() for n in self.learner.refs}
        outs, phases = [], []
        for b, out, ph, snap in self._learner_outs(tokens=True):
            tok.add(out.pop("token_streams", None))       # reduced and freed first
            trunk.add(out.pop("trunk_stats", None))
            width.add(out, ph)
            acc.add(out, snap, ph)
            for n, r in self.learner.refs.items():
                refs[n].add(out, r.logp(b, out), ph)
            outs.append({k: out[k] for k in ("flat_probs", "flat_legal", "head_offsets",
                                             "logp")})
            phases.append(ph)
        ent = M.entropy_breakdown(outs, phases, phase_names)
        del outs
        clear_cache(self.learner.device)
        loss = self.learner.loss_cfg
        beta = loss.neurd_beta if loss.operator == "neurd" else None
        return {"kl": acc.summary(phase_names), "entropy": ent, "tokens": tok.summary(),
                "trunk": trunk.summary(), "policy_width": width.summary(phase_names, beta),
                "ref_kl": {n: a.summary(phase_names)["mean"] for n, a in refs.items()}}


def _count_rows(acc: dict[str, dict], rows: Sequence[Row], recs: Mapping,
                pnames: Sequence[str] | None) -> None:
    """Trained (sampled) rows by phase / role / spec_family; the plan's
    drawn-row counts are in EpochResult.derived."""
    for r in rows:
        ph = pnames[r.phase] if pnames and 0 <= r.phase < len(pnames) else str(r.phase)
        role = "learner" if r.role == 0 else "other"
        fam = str(recs[tuple(r.game)]["meta"].get("spec_family"))
        for k, v in (("by_phase", ph), ("by_role", role), ("by_family", fam)):
            acc[k][v] = acc[k].get(v, 0) + 1


def _sign_agreement(rows: Sequence[Row], recs: Mapping, rng: np.random.Generator
                    ) -> dict[str, Any]:
    """Split-half advantage sign agreement over the epoch's policy rows,
    grouped by (phase, chosen cell) -- a state-free action identity."""
    pol = [r for r in rows if r.policy_w > 0]
    keys = []
    for r in pol:
        st = recs[tuple(r.game)]["steps"]
        keys.append((r.phase, int(st["cell_head"][r.step]), int(st["cell_flat"][r.step])))
    return M.split_half_sign_agreement([tuple(r.game) for r in pol], keys,
                                       [r.adv for r in pol], rng)


def _probe_rows(rows: list[Row], n: int, rng: np.random.Generator) -> list[Row]:
    """Up to n policy rows, stratified by phase (proportional shares). Rows of
    a balanced draw are picked by their importance weight and at most once, so
    the probe set has the natural mix of decisions."""
    pol = [r for r in rows if r.policy_w > 0]
    if not pol or n <= 0:
        return []
    balanced = any(r.balance_w is not None for r in pol)
    mass: dict[tuple, float] = {}                  # balanced: weight per distinct step
    if balanced:
        first: dict[tuple, Row] = {}
        for r in pol:
            key = (tuple(r.game), r.step)
            first.setdefault(key, r)
            mass[key] = mass.get(key, 0.0) + r.balance_w
        pol = list(first.values())
    total = sum(mass.values()) if balanced else len(pol)
    phases = sorted({r.phase for r in pol})
    out: list[Row] = []
    for p in phases:
        group = [r for r in pol if r.phase == p]
        w = np.array([mass[tuple(r.game), r.step] for r in group]) if balanced else None
        size = w.sum() if balanced else len(group)
        k = min(len(group), max(1, round(n * size / total)))
        out += [group[i] for i in rng.choice(len(group), size=k, replace=False,
                                             p=w / size if balanced else None)]
    return out[:n]


def _stratum_name(phase: int, head: int, seat: int | None, phases: Sequence[str] | None,
                  heads: Sequence[str]) -> str:
    ph = phases[phase] if phases and 0 <= phase < len(phases) else str(phase)
    return f"{ph}/{heads[head]}" + ("" if seat is None else f"/seat {seat}")


def _balance_metrics(strata: Sequence[Mapping], trained: Mapping[tuple, int],
                     phases: Sequence[str] | None, heads: Sequence[str]) -> dict[str, dict]:
    """{stratum: numbers}. The shares are of learner policy rows: natural_share
    in the window, trained_share in the steps of this epoch."""
    n = max(1, sum(s["eligible"] for s in strata))
    t = max(1, sum(trained.values()))
    out = {}
    for s in strata:
        ident = (s["phase"], s["head"], s["seat"])
        rows = trained.get(ident, 0)
        out[_stratum_name(*ident, phases, heads)] = {
            "natural_rows": s["eligible"], "natural_share": s["eligible"] / n,
            "drawn_rows": s["drawn"], "trained_rows": rows, "trained_share": rows / t,
            "weight_min": s["weight_min"], "weight_max": s["weight_max"],
            "repeat": s["repeat"]}
    return out


def _count_strata(acc: dict, rows: Sequence[Row], recs: Mapping, by_seat: bool) -> None:
    for r in rows:
        if r.policy_w > 0 and r.role == S.ROLE_LEARNER:
            st = recs[tuple(r.game)]["steps"]
            key = (r.phase, int(st["cell_head"][r.step]),
                   int(st["player"][r.step]) if by_seat else None)
            acc[key] = acc.get(key, 0) + 1


def run_epoch(learner: Any, records: Mapping[Any, Any] | Sequence[Any], cfg: Any,
              rng: np.random.Generator, clocks: RunClocks | None = None, *,
              more_records: Callable[[int], Mapping] | None = None, game: Any = None,
              snapshot_id: str | None = None, aux_targets: Sequence[Any] = (),
              phases: Sequence[str] | None = None) -> EpochResult:
    """One learner epoch on `records` ({GameRef: record} or a list; refs
    (0, i)).

    snapshot_id   id of the checkpoint the learner currently holds (the
                  epoch-start snapshot). Records whose meta.generator equals
                  it use logged values with ratio 1; None means every drawn
                  record is forwarded through the snapshot.
    game          GameModule; its phases (phase-named weights) and roles (the
                  held-out value metrics per role) are read.
    aux_targets   learn.aux_targets.AuxTarget list (rows get 'aux:<name>').
    clocks        run clocks; the learner's are used when None. The learner's
                  clocks advance by 1 epoch at the end (steps per train_step).
    """
    t0 = time.perf_counter()
    if clocks is not None:
        learner.clocks = clocks
    steps_n = int(_get(cfg, "steps_per_epoch"))
    B = int(_get(cfg, "batch_size"))
    tfrom = _get(cfg, "targets_from")
    if tfrom not in TARGETS_FROM:
        raise ConfigError(f"targets_from {tfrom!r} not in {TARGETS_FROM}")
    adv_mode = _get(cfg, "adv_epoch_mode")
    if adv_mode not in ADV_EPOCH_MODES:
        raise ConfigError(f"adv_epoch_mode {adv_mode!r} not in {ADV_EPOCH_MODES}")
    tcfg = target_config(cfg, learner.clocks)
    streams = learner.streams
    names = _names(streams)
    kinds = {s.name: s.kind for s in streams if not isinstance(s, str)}
    if phases is None and game is not None:
        phases = tuple(getattr(game, "phases", ()) or ()) or None

    # 0 snapshot
    learner.sync_snapshot()

    # 1 plan (records added at rung 3 are captured for the later steps)
    recs: dict = dict(S._as_map(records))
    more = None
    if more_records is not None:
        def more(n: int) -> Mapping:
            extra = dict(S._as_map(more_records(n)))
            recs.update(extra)
            return extra
    balance = ST.BalanceSpec.of(getattr(cfg, "balance", None))
    need = _get(cfg, "need_rows")
    need = int(need) if need is not None else steps_n * B
    plan = S.plan_draws(recs, cfg, rng, need, learner.clocks, batch_size=B,
                        more_records=more, phases=phases)
    t_plan = time.perf_counter()

    # 2 + 3 values and targets per drawn game
    indices: dict = {}
    counters = {"games_drawn": len(plan.draws), "forwarded_games": 0, "forward_rows": 0,
                "no_value_games": 0, "logged_games": 0}
    per_stream: dict[str, dict] = {s: {} for s in names}
    mc_stream: dict[str, dict] = {s: {} for s in names}
    v_hat: dict = {}
    mask: dict = {}
    has_logged: dict = {}
    held: dict[str, list] = {s: [] for s in names}
    held_games: list[tuple] = []          # per held-out game: (num_players, roles, row seats)
    has_roles = getattr(game, "role_of", None) is not None
    shape_share: dict[str, list[float]] = {}             # stream -> [sum |dA|, sum |A|]
    all_from_snap = bool(plan.draws) and snapshot_id is not None
    fb = int(_get(cfg, "forward_batch"))
    # pass 1: which drawn games need the snapshot (off-policy / tempered)
    need_fwd: list[bool] = []
    for d in plan.draws:
        rec = recs[tuple(d.game)]
        st = rec["steps"]
        logged = _logged_ok(rec, names)
        temp = np.asarray(st["temperature"], np.float64)
        tempered = bool((np.asarray(st["sampled"], bool) & np.isfinite(temp)
                         & (temp != 1.0)).any())
        from_snap = (snapshot_id is not None and rec["meta"].get("generator") == snapshot_id
                     and tfrom == "logged")
        all_from_snap &= from_snap
        need_fwd.append(not (from_snap and logged
                             and not (tempered and tcfg.tempered == "correct")))
    # pass 2: ONE batched refresh across all those games
    jobs = [(tuple(d.game), int(d.lo)) for d, f in zip(plan.draws, need_fwd) if f]
    fwd = iter(snapshot_forward_many(learner, recs, jobs, chunk=fb, indices=indices))
    # pass 3: targets per drawn game
    for d, forward in zip(plan.draws, need_fwd):
        ref, rec = tuple(d.game), recs[tuple(d.game)]
        st = rec["steps"]
        logged = _logged_ok(rec, names)
        from_snap = (snapshot_id is not None and rec["meta"].get("generator") == snapshot_id
                     and tfrom == "logged")
        if not forward:
            values, tprobs = None, None
            counters["logged_games"] += 1
        else:
            values, tprobs, n = next(fwd)
            counters["forwarded_games"] += 1
            counters["forward_rows"] += n
            if from_snap and logged:      # only the ratios were needed (tempered rows)
                values = None
        if not logged:
            counters["no_value_games"] += 1
        has_logged[ref] = logged
        shaping = record_shaping(rec, streams) if tcfg.shaped else None
        tg = build_targets(rec, streams, tcfg, values=values, target_probs=tprobs, lo=d.lo,
                           shaping=shaping)
        if shaping is not None:
            # how much of the advantage the shaping term moved
            base = build_targets(rec, streams, dataclasses.replace(tcfg, k_shape=0.0),
                                 values=values, target_probs=tprobs, lo=d.lo)
            for s in shaping:
                shape_share.setdefault(s, [0.0, 0.0])
                shape_share[s][0] += float(np.abs(tg[s].adv - base[s].adv).sum())
                shape_share[s][1] += float(np.abs(tg[s].adv).sum())
        if adv_mode == "rms_to_mc":
            mct = build_targets(rec, streams, dataclasses.replace(tcfg, targets="mc"),
                                values=values, target_probs=tprobs, lo=d.lo)
            for s in names:
                mc_stream[s][ref] = mct[s].adv
        m = np.ones(len(st["player"]), bool)
        for s in names:
            per_stream[s][ref] = tg[s].adv
            m &= tg[s].mask
        v_hat[ref] = {s: tg[s].v_hat for s in names}
        mask[ref] = m
        # held-out value quality: the values used for targets vs the outcome
        if rec["meta"].get("finished"):
            T = len(st["player"])
            pl = np.asarray(st["player"], np.int64)
            ply = np.asarray(st["ply"], np.float64)
            nply = max(1.0, float(ply.max()) + 1.0) if T else 1.0
            sel = np.arange(T) >= d.lo
            meta = rec["meta"]
            held_games.append((int(meta["num_players"]),
                               game.roles(meta["spec"]) if has_roles else None, pl[sel]))
            for s in names:
                V = (np.asarray(st[f"value:{s}"], np.float64) if values is None
                     else np.asarray(values[s], np.float64))
                held[s].append((V[sel], tg[s].outcome[sel], ply[sel] / nply))

    # epoch-level advantage mode over the drawn rows, then combine streams
    scales = {s: 1.0 for s in names}
    if adv_mode == "rms_to_mc" and plan.draws:
        cat = {s: np.concatenate([per_stream[s][tuple(d.game)][d.steps] for d in plan.draws])
               for s in names}
        mcc = {s: np.concatenate([mc_stream[s][tuple(d.game)][d.steps] for d in plan.draws])
               for s in names}
        rmask = np.concatenate([np.full(d.steps.size, has_logged[tuple(d.game)])
                                for d in plan.draws])
        _, scales = normalise_advantages(cat, rmask, "rms_to_mc", mcc)
        for s in names:
            for ref in per_stream[s]:
                if has_logged[ref]:
                    per_stream[s][ref] = per_stream[s][ref] * np.float32(scales[s])
    weights = _get(cfg, "stream_weights")
    adv = {ref: combine_streams({s: per_stream[s][ref] for s in names},
                                None if weights is None else dict(weights))
           for ref in v_hat}
    extra = None
    if aux_targets:
        extra = {ref: AX.build_aux(recs[ref], aux_targets) for ref in v_hat}
    by_game = rows_from_draws(plan, recs, adv, v_hat, mask=mask, extra=extra,
                              outcome_aux=AX.outcome_names(aux_targets))
    t_targets = time.perf_counter()

    # 4 pool, 5 probe
    pool = S.TrajectoryPool(by_game, rng)
    all_rows = [r for rows in by_game.values() for r in rows]
    probe = _probe_rows(all_rows, int(_get(cfg, "probe_rows")), rng)
    if probe:
        pb = collate_rows(probe[:B], recs, learner.schema, learner.actions, streams,
                          indices=indices)
        learner.sync_snapshot(pb)                 # checks KL(learner || snapshot) == 0
        del pb
        clear_cache(learner.device)
    prober = _Probe(learner, probe, recs, streams, indices, fb) if probe else None
    pnames = list(phases) if phases else None
    probe_every = int(_get(cfg, "probe_every") or 0)
    kl_stop = M.KLStop(_get(cfg, "kl_stop"))
    t_probe = time.perf_counter()

    # 6 loop (probe KL every probe_every steps; KL stop / LR cut)
    parts: dict[str, list[float]] = {}
    gnorms: list[float] = []
    trajectory: list[dict[str, Any]] = []
    trained = {"by_phase": {}, "by_role": {}, "by_family": {}}
    trained_strata: dict = {}
    steps = 0
    stopped = "steps" if all_rows else "no_rows"
    gc.collect()
    gc.freeze()
    try:
        while steps < steps_n and all_rows:
            rows = pool.sample(B)
            if not rows:
                stopped = "pool_dry"
                break
            batch = collate_rows(rows, recs, learner.schema, learner.actions, streams,
                                 indices=indices)
            res = learner.train_step(batch, check_ratio=(steps == 0 and all_from_snap))
            steps += 1
            gnorms.append(res.grad_norm)
            for k, v in res.parts.items():
                parts.setdefault(k, []).append(v)
            _count_rows(trained, rows, recs, pnames)
            if plan.balance is not None:
                _count_strata(trained_strata, rows, recs, balance.by_seat)
            del batch
            if prober is not None and probe_every > 0 and steps % probe_every == 0:
                kl = prober.kl(pnames)
                trajectory.append({"step": steps, "lr": learner.lr, **kl})
                if kl_stop.check(kl["mean"], steps, learner) == "stop":
                    stopped = "kl_stop"
                    break
        t_train = time.perf_counter()
        # 7 epoch-end probe metrics (before end_epoch: rnad may replace there)
        end = prober.end_metrics(pnames) if prober is not None else None
    finally:
        gc.unfreeze()
        kl_stop.undo(learner)                     # an LR cut lasts this epoch only
    clear_cache(learner.device)

    kl_end = end["kl"]["mean"] if end is not None else None
    if end is not None and (not trajectory or trajectory[-1]["step"] != steps):
        trajectory.append({"step": steps, "lr": learner.lr, **end["kl"]})
    prox_report = learner.end_epoch(prox_kl=kl_end)
    learner.clocks = learner.clocks.advance(epoch=1)
    ho = M.held_out(held, kinds, held_games)
    gstats = M.grad_norm_stats(gnorms)
    ratio = learner.ratio_summary()
    metrics: dict[str, Any] = {
        "probe_kl_end": kl_end,
        "entropy": end["entropy"] if end is not None else {},
        "neurd": M.step_means(parts, ("neurd_clip_frac", "neurd_gate_frac")),
        "sign_agreement": _sign_agreement(all_rows, recs, rng),
        "ref_kl": end["ref_kl"] if end is not None else {},
        "effective_lag": ({n: effective_lag(v, kl_end) for n, v in end["ref_kl"].items()}
                          if end is not None else {}),
        "refs": {n: dict(r.report()) for n, r in learner.refs.items()
                 if hasattr(r, "report")},
        "tokens": end["tokens"] if end is not None else {},
        "trunk": end["trunk"] if end is not None else {},
        "policy_width": end["policy_width"] if end is not None else {},
        "trained_rows": trained,
        "zero_weight_streams": zero_weight_streams(streams, weights),
    }
    if plan.balance is not None:
        metrics["balance"] = _balance_metrics(plan.balance, trained_strata, pnames,
                                              [h.name for h in learner.actions.heads])
    alarms = M.evaluate_alarms({**metrics, "ratio": ratio, "grad_norm": gstats,
                                "held_out": ho}, _get(cfg, "alarms"),
                               entropy_floor=getattr(cfg, "entropy_floor", None),
                               phase_names=pnames)
    return EpochResult(
        steps=steps, stopped=stopped,
        parts_median={k: float(np.median(v)) for k, v in parts.items()},
        grad_norm=gstats,
        ratio=ratio,
        probe_kl=trajectory if prober is not None else None,
        held_out=ho,
        plan={"rung": plan.rung, "cap": plan.cap, "notes": list(plan.notes),
              "rows": plan.rows, "shortfall": plan.shortfall,
              "admit_truncated": plan.admit_truncated,
              "with_replacement": plan.with_replacement,
              "window_shards_used": plan.window_shards_used,
              "widened_window": plan.widened_window, "pool_games": plan.pool_games,
              "admitted_games": plan.admitted_games, "cap_unit": plan.cap_unit,
              "games_drawn": len(plan.draws), "eligible_rows": plan.eligible_rows,
              "discarded_frac": plan.discarded_frac,
              **({} if plan.balance is None else {"balance": balance.describe()})},
        derived={**S.derived_quantities(plan, recs, cfg),
                 **({"shaping": {"k_shape": tcfg.k_shape,
                                 "share": {s: (a / b if b > 0 else None)
                                           for s, (a, b) in sorted(shape_share.items())}}}
                    if shape_share else {})},
        counters={**counters, "rows": len(all_rows), "pool_games": len(by_game),
                  "probe_rows": len(probe)},
        adv_scales={s: float(v) for s, v in scales.items()},
        timing={"plan_s": t_plan - t0, "targets_s": t_targets - t_plan,
                "probe_setup_s": t_probe - t_targets, "train_s": t_train - t_probe,
                "end_metrics_s": time.perf_counter() - t_train},
        prox=prox_report,
        clocks={"step": learner.clocks.step, "epoch": learner.clocks.epoch,
                "cycle": learner.clocks.cycle},
        kl_stop=kl_stop.report(), metrics=metrics, alarms=alarms)


__all__ = ["run_epoch", "EpochOptions", "EpochResult", "snapshot_forward_many", "target_config",
           "TARGETS_FROM", "ADV_EPOCH_MODES"]

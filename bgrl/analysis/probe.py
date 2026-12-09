"""Probe set: KL and entropy across the archive by (phase, head).

A fixed sample of logged states is drawn ONCE per run and stored under
runs/<id>/probe/probe.pkl.gz, so every later checkpoint is measured on the
same states even after the shards it came from were pruned. Each item holds
the step's model inputs (enc, head-shaped legal masks) and its provenance;
the file is a gzip'd pickle of builtin containers and numpy arrays, read
with the shards' restricted unpickler.

probe_kl(run, ckpts) scores every checkpoint on the probe and reports, per
phase and per head ('joint' = the whole joint softmax):
  entropy   normalised entropy H / log|L| (rows with |L| > 1; a head's
            conditional distribution over its own legal cells)
  kl_prev   KL(pi_i || pi_{i-1}) to the previous checkpoint in the list
  kl_last   KL(pi_i || pi_last) to the newest checkpoint in the list
Per-head KL is the head's share of the joint KL (the heads sum to 'joint';
nn.metrics.KLAccumulator uses the same split).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import math
import os
import pickle
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from bgrl.analysis import infer
from bgrl.analysis.cpu import Guard, cpu_guard
from bgrl.analysis.discover import (CheckpointSelection, ShardSelection, run_info, select,
                                    select_checkpoints)
from bgrl.analysis.rows import as_selection, rows
from bgrl.core.errors import ConfigError, OutdatedSetError, SchemaError
from bgrl.core.game import load_game
from bgrl.core.io import atomic_write_bytes, ensure_dir, read_bytes
from bgrl.core.records import restricted_loads

PROBE_DIR = "probe"
PROBE_FILE = "probe.pkl.gz"
PROBE_KIND = "bgrl-probe"
PROBE_VERSION = 2            # bump when the stored item layout changes
EPS = 1e-12

log = logging.getLogger(__name__)


@dataclass
class ProbeSet:
    items: list[dict]
    header: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    def __len__(self) -> int:
        return len(self.items)


def probe_path(run: Any, runs_root_: str | os.PathLike | None = None) -> Path:
    return run_info(run, runs_root_).path / PROBE_DIR / PROBE_FILE


def load_probe(run: Any, runs_root_: str | os.PathLike | None = None) -> ProbeSet:
    """The stored probe of a run; ConfigError when none was built."""
    return load_probe_file(probe_path(run, runs_root_))


def load_probe_file(path: str | os.PathLike) -> ProbeSet:
    """A probe set from an explicit file (build_probe(..., out_path=)).
    OutdatedSetError when an older build wrote it."""
    p = Path(path)
    try:
        data = read_bytes(p)
    except FileNotFoundError:
        raise ConfigError(f"no probe set at {p}; build it with build_probe()") from None
    obj = restricted_loads(gzip.decompress(data))
    if not isinstance(obj, dict) or obj.get("kind") != PROBE_KIND:
        raise SchemaError(f"{p} is not a bgrl probe set")
    ver = obj.get("version")
    if isinstance(ver, int) and ver < PROBE_VERSION:
        raise OutdatedSetError(f"{p}: probe version {ver}, this build reads {PROBE_VERSION}; "
                               f"rebuild it with build_probe()")
    if ver != PROBE_VERSION:
        raise SchemaError(f"{p}: probe version {ver!r}, this build reads {PROBE_VERSION}")
    return ProbeSet(list(obj["items"]), dict(obj["header"]), p)


def build_probe(run: Any, shards: ShardSelection | Sequence[Any] | None = None, *,
                n: int = 256, seed: int = 0, role: str = "learner",
                games_per_shard: int | None = None, cross_segment: bool = False,
                overwrite: bool = False, gm: Any = None,
                runs_root_: str | os.PathLike | None = None,
                out_path: str | os.PathLike | None = None,
                stratify: str | None = None) -> ProbeSet:
    """Draw n states uniformly over the rows of `shards` (default: the
    run's newest shard) and store them. An existing probe is returned
    unchanged unless overwrite=True (the probe is fixed per run) or an older
    build wrote it: then it is drawn again and replaced.
    out_path: store there instead of runs/<id>/probe/ (the dashboard keeps
    its probes in its own store and never writes into a run dir).
    stratify='phase': split n as evenly as possible over the phases present
    (a phase with fewer rows gives its rest to the others), uniform within a
    phase, so a rare phase is not left out; None (default): uniform."""
    ri = run_info(run, runs_root_)
    path = Path(out_path) if out_path is not None else ri.path / PROBE_DIR / PROBE_FILE
    if path.exists() and not overwrite:
        try:
            return load_probe_file(path)
        except OutdatedSetError as e:
            log.warning("drawing a new probe set: %s", e)
    if n < 1:
        raise ConfigError(f"probe size must be >= 1, got {n}")
    gm = gm or load_game(ri.game)
    sel = as_selection(shards) if shards is not None else select(ri, "newest", 1)
    table = rows(sel, role=role, games_per_shard=games_per_shard, seed=seed,
                 cross_segment=cross_segment, gm=gm)
    if len(table) == 0:
        raise ConfigError("no rows to draw a probe set from")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), 7])))
    if stratify not in (None, "phase"):
        raise ConfigError(f"build_probe: stratify must be None or 'phase', got {stratify!r}")
    if stratify == "phase":
        idx = stratified_indices(np.asarray(table.cols["phase"]), n, rng)
    else:
        idx = np.sort(rng.choice(len(table), size=min(n, len(table)), replace=False))
    inputs = infer.step_inputs(table, idx, gm)
    items = []
    for i, it in zip(idx, inputs):
        g = table.games[int(table.cols["game"][i])]
        items.append({"enc": {k: np.asarray(v) for k, v in it["enc"].items()},
                      "legal": {k: np.asarray(v, bool) for k, v in it["legal"].items()},
                      "sizes": dict(it["sizes"]), "phase": int(it["phase"]),
                      "player": int(it["player"]),
                      "player_count": int(it["player_count"]),
                      "cell": (int(table.cols["cell_head"][i]),
                               int(table.cols["cell_flat"][i])),
                      "behavior_prob": float(table.cols["behavior_prob"][i]),
                      "round": g["round"], "game_idx": g["game_idx"],
                      "t": int(table.cols["t"][i]),
                      "spec_family": str(table.cols["spec_family"][i]),
                      "seating_entry": str(table.cols["seating_entry"][i])})
    header = {"run_id": ri.run_id, "game": ri.game,
              "schema_hash": sel.shards[0].schema_hash,
              "phases": list(gm.phases), "heads": [h.name for h in gm.encoder.actions.heads],
              "n": len(items), "seed": int(seed), "role": role, "stratify": stratify,
              "provenance": dict(table.provenance),
              "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    ensure_dir(path.parent)
    blob = pickle.dumps({"kind": PROBE_KIND, "version": PROBE_VERSION, "header": header,
                         "items": items}, protocol=5)
    atomic_write_bytes(path, gzip.compress(blob, compresslevel=3, mtime=0))
    return ProbeSet(items, header, path)


def stratified_indices(groups: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sorted row indices: n split as evenly as possible over the group
    values (water-filling: a group with fewer rows than its share gives the
    rest to the others), drawn uniformly without replacement within each."""
    groups = np.asarray(groups)
    vals = sorted(set(groups.tolist()))
    pools = {g: np.flatnonzero(groups == g) for g in vals}
    want = min(int(n), len(groups))
    take = {g: 0 for g in vals}
    left = want
    open_ = [g for g in vals if len(pools[g])]
    while left > 0 and open_:
        share = max(1, left // len(open_))
        for g in list(open_):
            k = min(share, len(pools[g]) - take[g], left)
            take[g] += k
            left -= k
            if take[g] >= len(pools[g]):
                open_.remove(g)
            if left == 0:
                break
    out = [rng.choice(pools[g], size=take[g], replace=False) for g in vals if take[g]]
    return np.sort(np.concatenate(out)) if out else np.zeros(0, np.int64)


# ---------------------------------------------------------------------------
# entropy / KL (numpy)
# ---------------------------------------------------------------------------
def _flat(item: Mapping[str, Any], reply: Mapping[str, Any], heads: Sequence[str]
          ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    p = {h: np.asarray(reply["priors"][h], np.float64).reshape(-1) for h in heads}
    m = {h: np.asarray(item["legal"][h], bool).reshape(-1) for h in heads}
    return p, m


def _norm_entropy(p: np.ndarray, m: np.ndarray) -> float | None:
    n = int(m.sum())
    tot = float(p[m].sum())
    if n < 2 or tot <= 0:
        return None
    q = p[m] / tot
    q = q[q > 0]
    return float(-(q * np.log(q)).sum() / math.log(n))


def entropies(item: Mapping[str, Any], reply: Mapping[str, Any], heads: Sequence[str]
              ) -> dict[str, float | None]:
    """{'joint': H/log|L|, head: conditional H/log|L_h|} (None: < 2 legal)."""
    p, m = _flat(item, reply, heads)
    out = {"joint": _norm_entropy(np.concatenate([p[h] for h in heads]),
                                  np.concatenate([m[h] for h in heads]))}
    for h in heads:
        out[h] = _norm_entropy(p[h], m[h])
    return out


def kl_parts(item: Mapping[str, Any], a: Mapping[str, Any], b: Mapping[str, Any],
             heads: Sequence[str]) -> dict[str, float]:
    """KL(a || b) on legal cells: {'joint': total, head: that head's share}.
    Heads with no legal cell in this item are left out (not reported as 0),
    so a head that is never legal in a variant never shows up in a report."""
    pa, m = _flat(item, a, heads)
    pb, _ = _flat(item, b, heads)
    out = {}
    for h in heads:
        if not m[h].any():
            continue
        x, y = pa[h][m[h]], np.maximum(pb[h][m[h]], EPS)
        pos = x > 0
        out[h] = float((x[pos] * (np.log(x[pos]) - np.log(y[pos]))).sum())
    out["joint"] = float(sum(out.values()))
    return out


def _mean_by_phase(per_item: Sequence[Mapping[str, float | None]], phases: Sequence[int],
                   names: Sequence[str]) -> dict[str, dict[str, float]]:
    acc: dict[str, dict[str, list[float]]] = {}
    for d, ph in zip(per_item, phases):
        pn = names[ph] if 0 <= ph < len(names) else str(ph)
        for k, v in d.items():
            if v is not None:
                acc.setdefault(pn, {}).setdefault(k, []).append(v)
                acc.setdefault("all", {}).setdefault(k, []).append(v)
    return {pn: {k: float(np.mean(v)) for k, v in d.items()} for pn, d in acc.items()}


# ---------------------------------------------------------------------------
# per-checkpoint policy records and pairwise distances
# ---------------------------------------------------------------------------
RECORD_KIND = "bgrl-policy-record"
RECORD_VERSION = 1
METRICS = ("kl", "tv", "js")


def probe_id(probe: ProbeSet) -> str:
    """Identity of a probe set: records are comparable only on one probe."""
    h = probe.header
    blob = json.dumps({k: h.get(k) for k in ("run_id", "game", "schema_hash", "n", "seed",
                                             "role", "created")}, sort_keys=True, default=str)
    return hashlib.blake2b(blob.encode(), digest_size=8).hexdigest()


@dataclass
class PolicyRecord:
    """One checkpoint's outputs on one probe set, without the model.

    probs[head]    float32, the head's priors on its LEGAL cells of every
                   item concatenated (raw, as the model replied: not
                   renormalised); item i is probs[head][off[head][i]:
                   off[head][i+1]] (an item with no legal cell is empty)
    phase          int per item; phase_names the game's phase names
    entropy[key]   float32 per item, normalised entropy (entropies():
                   'joint' and each head; NaN where < 2 legal cells)
    values[stream] float32 per item (the reply's value; slot 0 / the
                   player to move)
    Pure numpy; save()/load() use a compressed NPZ (no pickle)."""
    ckpt: str
    probe_id: str
    heads: list[str]
    phase_names: list[str]
    phase: np.ndarray
    probs: dict[str, np.ndarray]
    off: dict[str, np.ndarray]
    entropy: dict[str, np.ndarray]
    values: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(len(self.phase))

    def entropy_by_phase(self) -> dict[str, dict[str, float]]:
        """{phase name | 'all': {'joint' | head: mean normalised entropy}}."""
        return _mean_arrays(self.entropy, self.phase, self.phase_names)

    def to_arrays(self) -> dict[str, np.ndarray]:
        """The record as plain named arrays (what save() writes into its NPZ;
        a store that writes its own NPZ, e.g. the dashboard's, uses this)."""
        meta = {"kind": RECORD_KIND, "version": RECORD_VERSION, "ckpt": self.ckpt,
                "probe_id": self.probe_id, "heads": self.heads,
                "phase_names": self.phase_names, "entropy": list(self.entropy),
                "values": list(self.values)}
        arrs: dict[str, np.ndarray] = {"meta": np.array(json.dumps(meta)),
                                       "phase": np.asarray(self.phase, np.int16)}
        for i, h in enumerate(self.heads):
            arrs[f"p_{i}"] = np.asarray(self.probs[h], np.float32)
            arrs[f"off_{i}"] = np.asarray(self.off[h], np.int64)
        for i, k in enumerate(self.entropy):
            arrs[f"ent_{i}"] = np.asarray(self.entropy[k], np.float32)
        for i, k in enumerate(self.values):
            arrs[f"val_{i}"] = np.asarray(self.values[k], np.float32)
        return arrs

    @classmethod
    def from_arrays(cls, z: Mapping[str, np.ndarray], where: str = "record") -> "PolicyRecord":
        meta = json.loads(str(z["meta"]))
        if meta.get("kind") != RECORD_KIND or meta.get("version") != RECORD_VERSION:
            raise SchemaError(f"{where}: not a bgrl policy record v{RECORD_VERSION}")
        heads = list(meta["heads"])
        return cls(ckpt=meta["ckpt"], probe_id=meta["probe_id"], heads=heads,
                   phase_names=list(meta["phase_names"]),
                   phase=np.asarray(z["phase"]).astype(np.int64),
                   probs={h: z[f"p_{i}"] for i, h in enumerate(heads)},
                   off={h: z[f"off_{i}"] for i, h in enumerate(heads)},
                   entropy={k: z[f"ent_{i}"] for i, k in enumerate(meta["entropy"])},
                   values={k: z[f"val_{i}"] for i, k in enumerate(meta["values"])})

    def save(self, path: str | os.PathLike) -> Path:
        buf = io.BytesIO()
        np.savez_compressed(buf, **self.to_arrays())
        p = Path(path)
        ensure_dir(p.parent)
        atomic_write_bytes(p, buf.getvalue())
        return p

    @classmethod
    def load(cls, path: str | os.PathLike) -> "PolicyRecord":
        with np.load(io.BytesIO(read_bytes(path)), allow_pickle=False) as z:
            return cls.from_arrays({k: z[k] for k in z.files}, str(path))


def probe_policies(probe: ProbeSet, ckpt: str, *,
                   forward: Callable[[str, Sequence[dict]], Sequence[Mapping[str, Any]]],
                   heads: Sequence[str] | None = None,
                   phase_names: Sequence[str] | None = None) -> PolicyRecord:
    """Run `forward(ckpt, probe.items)` (replies with 'priors' per head
    and 'values' per stream, e.g. infer.forward) once and keep what every
    later comparison needs. heads / phase_names default to the probe
    header's. The caller owns the device: run it under analysis.cpu_guard."""
    heads = list(heads if heads is not None else probe.header.get("heads") or [])
    names = list(phase_names if phase_names is not None else probe.header.get("phases") or [])
    if not heads:
        raise ConfigError("probe_policies: the probe header names no heads; pass heads=")
    replies = list(forward(ckpt, probe.items))
    if len(replies) != len(probe.items):
        raise SchemaError(f"probe_policies: {len(replies)} replies for {len(probe)} items")
    probs: dict[str, list[np.ndarray]] = {h: [] for h in heads}
    ent: dict[str, list[float]] = {k: [] for k in ("joint", *heads)}
    vals: dict[str, list[np.ndarray]] = {}
    for it, rep in zip(probe.items, replies):
        p, m = _flat(it, rep, heads)
        for h in heads:
            probs[h].append(p[h][m[h]].astype(np.float32))
        for k, v in entropies(it, rep, heads).items():
            ent[k].append(np.nan if v is None else v)
        for s, v in (rep.get("values") or {}).items():
            vals.setdefault(str(s), []).append(np.asarray(v, np.float32).reshape(-1))
    off = {h: np.concatenate([[0], np.cumsum([len(x) for x in probs[h]])]).astype(np.int64)
           for h in heads}
    flat = {h: (np.concatenate(probs[h]) if probs[h] else np.zeros(0, np.float32))
            for h in heads}
    values = {}
    for s, vs in vals.items():
        if len(vs) == len(replies):
            a = np.stack(vs)
            values[s] = a[:, 0] if a.shape[1] == 1 else a
    return PolicyRecord(ckpt=str(ckpt), probe_id=probe_id(probe), heads=heads,
                        phase_names=names,
                        phase=np.asarray([int(it["phase"]) for it in probe.items], np.int64),
                        probs=flat, off=off,
                        entropy={k: np.asarray(v, np.float64) for k, v in ent.items()},
                        values=values)


def _segment_sums(x: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Per-item sums of a flat per-cell array (0 for empty items)."""
    n = len(off) - 1
    out = np.zeros(n, np.float64)
    if x.size == 0:
        return out
    lens = np.diff(off)
    nz = lens > 0
    out[nz] = np.add.reduceat(x, off[:-1][nz])
    return out


def _cell_terms(x: np.ndarray, y: np.ndarray, metric: str) -> np.ndarray:
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    if metric == "kl":                        # kl_parts: KL(a || b) on legal cells
        yy = np.maximum(y, EPS)
        t = np.zeros_like(x)
        pos = x > 0
        t[pos] = x[pos] * (np.log(x[pos]) - np.log(yy[pos]))
        return t
    if metric == "tv":
        return 0.5 * np.abs(x - y)
    if metric == "js":
        mid = 0.5 * (x + y)
        t = np.zeros_like(x)
        for z in (x, y):
            pos = z > 0
            t[pos] += 0.5 * z[pos] * (np.log(z[pos]) - np.log(np.maximum(mid[pos], EPS)))
        return t
    raise ConfigError(f"policy_distance: metric must be one of {METRICS}, got {metric!r}")


def policy_distance(a: PolicyRecord, b: PolicyRecord, probe: ProbeSet | None = None, *,
                    metric: str = "kl", by: str | None = "phase") -> Any:
    """Distance between two checkpoints' policies on one probe set, from
    their records (no forward pass). Per item and head, over the head's
    legal cells: 'kl' KL(a || b) (as kl_parts), 'tv' half the L1 distance,
    'js' Jensen-Shannon; 'joint' = the sum over heads (the joint softmax).
    tv and js are symmetric. A head with no legal cell in an item is left
    out of that item. Item values are averaged:
      by='phase'  {phase name | 'all': {'joint' | head: mean}} (probe_kl's shape)
      by='head'   {'joint' | head: mean} over all items
      by=None     the mean joint distance (float)"""
    if a.probe_id != b.probe_id or len(a) != len(b):
        raise ConfigError("policy_distance: records come from different probe sets",
                          context={"a": a.probe_id, "b": b.probe_id})
    if probe is not None and probe_id(probe) != a.probe_id:
        raise ConfigError("policy_distance: records were not made on this probe set")
    if by not in ("phase", "head", None):
        raise ConfigError(f"policy_distance: by must be 'phase', 'head' or None, got {by!r}")
    n = len(a)
    per = item_distances(a, b, metric=metric)
    joint = per["joint"]
    if by is None:
        return float(np.mean(joint)) if n else float("nan")
    if by == "head":
        return {k: float(np.nanmean(v)) for k, v in per.items() if np.isfinite(v).any()}
    return _mean_arrays(per, a.phase, a.phase_names)


def item_distances(a: PolicyRecord, b: PolicyRecord, *, metric: str = "kl"
                   ) -> dict[str, np.ndarray]:
    """Per-item distances {'joint': (n,), head: (n,) with NaN where the head
    has no legal cell} between two records of one probe set (the terms
    policy_distance averages)."""
    if a.probe_id != b.probe_id or len(a) != len(b):
        raise ConfigError("item_distances: records come from different probe sets",
                          context={"a": a.probe_id, "b": b.probe_id})
    n = len(a)
    per: dict[str, np.ndarray] = {}
    joint = np.zeros(n, np.float64)
    for h in a.heads:
        if not np.array_equal(a.off[h], b.off[h]):
            raise ConfigError(f"policy_distance: head {h!r} legal cells differ")
        d = _segment_sums(_cell_terms(a.probs[h], b.probs[h], metric), a.off[h])
        has = np.diff(a.off[h]) > 0
        joint += np.where(has, d, 0.0)
        per[h] = np.where(has, d, np.nan)
    return {"joint": joint, **per}


def _mean_arrays(per: Mapping[str, np.ndarray], phase: np.ndarray, names: Sequence[str]
                 ) -> dict[str, dict[str, float]]:
    """_mean_by_phase over per-item arrays (NaN = no value for that item)."""
    out: dict[str, dict[str, float]] = {}
    groups = [(names[p] if 0 <= p < len(names) else str(p), phase == p)
              for p in dict.fromkeys(int(x) for x in phase)]
    groups.append(("all", np.ones(len(phase), bool)))
    for pn, sel in groups:
        for k, v in per.items():
            x = np.asarray(v, np.float64)[sel]
            x = x[np.isfinite(x)]
            if x.size:
                out.setdefault(pn, {})[k] = float(np.mean(x))
    return out


def probe_kl(run: Any, ckpts: CheckpointSelection | Sequence[str] | None = None, *,
             probe: ProbeSet | None = None, max_ckpts: int = 6, gm: Any = None,
             guard: Guard | None = None, batch: int = infer.DEFAULT_BATCH,
             runs_root_: str | os.PathLike | None = None) -> dict[str, Any]:
    """Entropy and KL by (phase, head) for each checkpoint (module
    docstring). ckpts default: the archive downsampled to max_ckpts.
    Built on probe_policies + policy_distance."""
    ri = run_info(run, runs_root_)
    guard = guard or cpu_guard()
    gm = gm or load_game(ri.game)
    probe = probe or load_probe(ri)
    if ckpts is None:
        ckpts = select_checkpoints(ri, max_ckpts=max_ckpts)
    ids = list(ckpts.ids) if isinstance(ckpts, CheckpointSelection) else [str(c) for c in ckpts]
    if not ids:
        raise ConfigError("probe_kl: no checkpoints")
    heads = [h.name for h in gm.encoder.actions.heads]
    names = list(gm.phases)
    local = infer.make_local(gm, guard, runs_root_=ri.path.parent, max_models=2)

    def fwd(cid: str, items: Sequence[dict]) -> list[dict]:
        return infer.forward(local, cid, items, batch=batch)
    recs: dict[str, PolicyRecord] = {}
    for cid in ids:
        recs[cid] = probe_policies(probe, cid, forward=fwd, heads=heads, phase_names=names)
        local.remove_model(cid)            # one model resident at a time
    last = ids[-1]
    out: dict[str, Any] = {"run_id": ri.run_id, "ckpts": ids, "n_probe": len(probe),
                           "probe": {k: probe.header.get(k) for k in
                                     ("n", "seed", "role", "created", "provenance")},
                           "entropy": {}, "kl_prev": {}, "kl_last": {}}
    for j, cid in enumerate(ids):
        out["entropy"][cid] = recs[cid].entropy_by_phase()
        out["kl_prev"][cid] = None if j == 0 else policy_distance(recs[cid], recs[ids[j - 1]])
        out["kl_last"][cid] = policy_distance(recs[cid], recs[last])
    return out


def report_probe(res: Mapping[str, Any]) -> str:
    """One line per (checkpoint, phase): joint entropy, KL prev, KL last."""
    lines = [f"probe set: {res['n_probe']} states (run {res['run_id']}); "
             f"checkpoints: {', '.join(res['ckpts'])}",
             f"{'ckpt':>16} {'phase':>10} {'H_norm':>8} {'KL_prev':>9} {'KL_last':>9}"]
    for cid in res["ckpts"]:
        ent = res["entropy"][cid]
        for ph in sorted(ent):
            kp = (res["kl_prev"][cid] or {}).get(ph, {}).get("joint")
            kl = res["kl_last"][cid].get(ph, {}).get("joint")
            f = (lambda x: "-" if x is None else f"{x:.4f}")
            lines.append(f"{cid:>16} {ph:>10} {f(ent[ph].get('joint')):>8} {f(kp):>9} "
                         f"{f(kl):>9}")
    return "\n".join(lines)


__all__ = ["ProbeSet", "probe_path", "load_probe", "load_probe_file", "build_probe", "entropies",
           "kl_parts", "PolicyRecord", "probe_policies", "policy_distance", "item_distances",
           "stratified_indices", "probe_id",
           "probe_kl", "report_probe", "PROBE_DIR", "PROBE_FILE"]

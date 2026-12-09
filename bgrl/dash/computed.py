"""The computed store's checkpoint results.

IDENTITY  A job result belongs to a checkpoint's WEIGHTS, not to its step:

            computed/ckpt/<weights_hash[:16]>/<job>_<inputs_hash[:16]>.json
                                                     (+ .npz with arrays)

          inputs_hash covers what the job read besides the weights (the set
          content hash, the game source hash from code.json, the viewer;
          jobs.InputsSpec). A rollback that re-creates a step with new
          weights has a new weights_hash, so the old result is never served
          for it; the same weights under another run or step (a fork's
          first checkpoint) share one result.

INDEX     ckpt_index(run_path) reads archive/<step>/meta.json NOW (jobs use
          it, not the collector's cached index): {step: {weights_hash,
          cycle, path}} of the present checkpoints. The collector keeps the
          dashboard's index, pruned steps included (dash.collect).

WRITE     write_result() writes the .npz first and the .json last, both
          atomically: the .json's presence means the result is complete.

GC        gc(store, keep) removes every ckpt/<hash>/ dir whose hash is not
          in `keep` (the weights hashes of every scoped run's checkpoint
          index, pruned steps included: their results cannot be recomputed).
          gc_studies(store) prunes computed/studies/: it keeps every fit a
          targets/*.json pointer names, the newest finished fit per (target, main | audit), and every queued or
          running fit; it deletes the other finished fits (superseded:
          their ledgers changed since) and failed / orphan dirs older than
          1 day (a fresh failure stays readable on the page).
Torch-free; numpy only.
"""

from __future__ import annotations

import io
import os
import shutil
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from bgrl.core.io import atomic_write_bytes, atomic_write_json, ensure_dir, read_json

CKPT_DIR = "ckpt"
HASH_LEN = 16


def _short(h: str) -> str:
    h = str(h or "")
    if len(h) < HASH_LEN or not all(c in "0123456789abcdef" for c in h.lower()):
        raise ValueError(f"not a hex hash: {h!r}")
    return h.lower()[:HASH_LEN]


def ckpt_root(store: Any) -> Path:
    return Path(store.computed) / CKPT_DIR


def result_base(store: Any, weights_hash: str, job: str, inputs_hash: str) -> Path:
    """computed/ckpt/<wh16>/<job>_<ih16> (add .json / .npz)."""
    if not job or not job.replace("_", "").isalnum():
        raise ValueError(f"bad job name {job!r}")
    return ckpt_root(store) / _short(weights_hash) / f"{job}_{_short(inputs_hash)}"


def has_result(store: Any, weights_hash: str, job: str, inputs_hash: str) -> bool:
    return result_base(store, weights_hash, job, inputs_hash).with_suffix(".json").is_file()


def write_result(store: Any, weights_hash: str, job: str, inputs_hash: str,
                 payload: Mapping[str, Any], arrays: Mapping[str, np.ndarray] | None = None
                 ) -> Path:
    """Write one job result: arrays (compressed .npz) first, the JSON record
    last. Returns the .json path."""
    base = result_base(store, weights_hash, job, inputs_hash)
    ensure_dir(base.parent)
    if arrays:
        buf = io.BytesIO()
        np.savez_compressed(buf, **{k: np.asarray(v) for k, v in arrays.items()})
        atomic_write_bytes(base.with_suffix(".npz"), buf.getvalue())
    rec = {**dict(payload), "job": job, "weights_hash": weights_hash,
           "inputs_hash": inputs_hash, "arrays": sorted(arrays or {}), "written": time.time()}
    atomic_write_json(base.with_suffix(".json"), rec, indent=None)
    return base.with_suffix(".json")


def load_result(store: Any, weights_hash: str, job: str, inputs_hash: str
                ) -> tuple[dict, dict[str, np.ndarray]] | None:
    """(record, arrays) or None when the result is missing or incomplete."""
    base = result_base(store, weights_hash, job, inputs_hash)
    try:
        rec = read_json(base.with_suffix(".json"))
    except (OSError, ValueError):
        return None
    arrays: dict[str, np.ndarray] = {}
    if rec.get("arrays"):
        try:
            with np.load(base.with_suffix(".npz"), allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
        except (OSError, ValueError):
            return None
    return rec, arrays


# ---- the checkpoint index (read now) ---------------------------------------------------
def ckpt_index(run_path: str | os.PathLike) -> dict[int, dict[str, Any]]:
    """{step: {weights_hash, cycle, path}} of the run's present checkpoints,
    from archive/<step>/meta.json as it is now. A dir whose meta.json is
    missing or unreadable (being written) is left out."""
    arch = Path(run_path) / "archive"
    out: dict[int, dict[str, Any]] = {}
    try:
        dirs = [d for d in arch.iterdir() if d.is_dir() and d.name.isdigit()]
    except OSError:
        return out
    for d in sorted(dirs, key=lambda d: int(d.name)):
        try:
            meta = read_json(d / "meta.json")
        except (OSError, ValueError):
            continue
        wh = meta.get("weights_hash") if isinstance(meta, Mapping) else None
        if not isinstance(wh, str) or not wh:
            continue
        out[int(d.name)] = {"weights_hash": wh,
                            "cycle": (meta.get("clocks") or {}).get("cycle"),
                            "path": d}
    return out


def coverage(store: Any, index: Mapping[int, Mapping[str, Any]], job: str, inputs_hash: str
             ) -> dict[int, bool]:
    """{step: has a result} for the steps of an index (present or pruned
    entries with a weights_hash)."""
    out = {}
    for step, c in index.items():
        wh = c.get("weights_hash")
        try:
            out[int(step)] = bool(wh) and has_result(store, wh, job, inputs_hash)
        except ValueError:
            out[int(step)] = False
    return out


# ---- gc ------------------------------------------------------------------------------
def _size(p: Path) -> int:
    tot = 0
    for root, _dirs, files in os.walk(p):
        for f in files:
            try:
                tot += (Path(root) / f).stat().st_size
            except OSError:
                pass
    return tot


def gc(store: Any, keep: Iterable[str], *, dry_run: bool = False) -> list[dict[str, Any]]:
    """Remove ckpt/<hash>/ dirs whose hash no checkpoint index holds any
    more. Returns [{hash, bytes, files, removed}] of every candidate."""
    keep16 = set()
    for h in keep:
        try:
            keep16.add(_short(h))
        except ValueError:
            continue
    root = ckpt_root(store)
    out = []
    try:
        dirs = sorted(d for d in root.iterdir() if d.is_dir())
    except OSError:
        return out
    for d in dirs:
        if d.name in keep16:
            continue
        rec = {"hash": d.name, "bytes": _size(d),
               "files": sorted(p.name for p in d.iterdir()), "removed": False}
        if not dry_run:
            shutil.rmtree(d, ignore_errors=True)
            rec["removed"] = not d.exists()
        out.append(rec)
    return out


STUDY_ORPHAN_AGE_S = 86400.0


def _read(p: Path) -> Any:
    try:
        return read_json(p)
    except (OSError, ValueError):
        return None


def _newest_mtime(p: Path) -> float:
    try:
        return max([p.stat().st_mtime] + [f.stat().st_mtime for f in p.iterdir()])
    except OSError:
        return 0.0


def gc_studies(store: Any, *, dry_run: bool = False, now: float | None = None,
               max_age_s: float = STUDY_ORPHAN_AGE_S) -> list[dict[str, Any]]:
    """Prune computed/studies/ (see GC above). Returns [{key, kind
    (superseded | failed | orphan | pointer), target, bytes, removed}] of
    every candidate; a dangling pointer (its fit dir is gone) older than
    max_age_s is a candidate too."""
    from bgrl.dash import fitworker
    now = time.time() if now is None else now
    root = fitworker.fits_root(store)
    try:
        dirs = sorted(d for d in root.iterdir() if d.is_dir() and d.name != "targets")
    except OSError:
        return []
    pointers: dict[Path, dict] = {}
    tdir = root / "targets"
    if tdir.is_dir():
        for p in sorted(tdir.glob("*.json")):
            t = _read(p)
            pointers[p] = t if isinstance(t, Mapping) else {}
    keep = {t.get("key") for t in pointers.values() if t.get("key")}
    done: dict[tuple[str, bool], list[tuple[float, str]]] = {}
    info: dict[str, dict] = {}
    for d in dirs:
        job = _read(d / "job.json")
        job = job if isinstance(job, Mapping) else {}
        tid = (job.get("target") or {}).get("id")
        audit = bool(job.get("n_sim"))
        info[d.name] = {"dir": d, "target": tid}
        fit_p = d / "fit.json"
        if fit_p.is_file():
            if tid is None:                         # no job.json: the fit names it
                fin = _read(fit_p)
                tid = info[d.name]["target"] = \
                    fin.get("target") if isinstance(fin, Mapping) else None
            if tid is None:
                info[d.name]["kind"] = "orphan"
                continue
            try:
                t = fit_p.stat().st_mtime           # written once, at the finish
            except OSError:
                t = 0.0
            done.setdefault((tid, audit), []).append((t, d.name))
            info[d.name]["kind"] = "superseded"
            continue
        st = _read(d / "status.json")
        try:
            js = fitworker.job_state(store, d.name, pump_queue=False)
        except ValueError:                          # not a fit key
            js = {"state": "none"}
        if js["state"] in ("queued", "running"):
            keep.add(d.name)
        elif isinstance(st, Mapping) or job:
            info[d.name]["kind"] = "failed"
        else:
            info[d.name]["kind"] = "orphan"
    for fits in done.values():
        keep.add(max(fits)[1])                      # the newest finished fit per target
    out = []
    for key, i in info.items():
        if key in keep or "kind" not in i:
            continue
        d = i["dir"]
        if i["kind"] in ("failed", "orphan") and now - _newest_mtime(d) < max_age_s:
            continue
        rec = {"key": key, "kind": i["kind"], "target": i["target"], "bytes": _size(d),
               "removed": False}
        if not dry_run:
            shutil.rmtree(d, ignore_errors=True)
            rec["removed"] = not d.exists()
        out.append(rec)
    for p, t in pointers.items():
        k = t.get("key")
        if k and (root / str(k)).is_dir():
            continue
        try:
            age = now - p.stat().st_mtime
        except OSError:
            continue
        if age < max_age_s:
            continue
        rec = {"key": k, "kind": "pointer", "target": t.get("target"),
               "bytes": p.stat().st_size, "removed": False}
        if not dry_run:
            try:
                p.unlink()
            except OSError:
                pass
            rec["removed"] = not p.exists()
        out.append(rec)
    return out


__all__ = ["ckpt_root", "result_base", "has_result", "write_result", "load_result",
           "ckpt_index", "coverage", "gc", "gc_studies", "CKPT_DIR", "HASH_LEN"]

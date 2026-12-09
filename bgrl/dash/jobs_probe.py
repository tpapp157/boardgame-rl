"""The probe job.

PROBE SET  One frozen set of logged states per (module, encoder schema):
             runs/<id>/probe/probe.pkl.gz            when the run has one (read
                                                     only), else
             computed/sets/<module>/<schema12>/probe_n<N>_s<seed>.pkl.gz
           (a set written by an older build counts as missing: the next
           compute draws a new one in the store). Built ONCE by
           analysis.probe.build_probe(out_path=..., stratify='phase') from
           the run's newest available shard: N states split evenly over the
           phases present. The dashboard never writes into a
           run dir. Runs of one module and schema share the set, so their
           policies are measured on the same states.
JOB        probe(ckpt): analysis.probe.probe_policies on the set through
           analysis.infer (LocalInference on the guard's device, one model
           resident, removed after): a PolicyRecord (priors over legal
           cells per head, normalised entropies, values) stored as the
           result's arrays by weights_hash + inputs hash (set id, game
           source hash). Relations between checkpoints are computed at read
           time (dash.recurrence).
This module is torch-free at import; torch arrives with analysis.infer
inside run().
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from bgrl.core.errors import ConfigError, OutdatedSetError

PROBE_N = 256
PROBE_SEED = 0
SETS_DIR = "sets"
JOB_NAME = "probe"


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("_") or "x"


def set_dir(store: Any, meta: Any) -> Path:
    return (Path(store.computed) / SETS_DIR / _safe(meta.module)
            / _safe((meta.schema_hash or "noschema")[:12]))


def set_path(store: Any, meta: Any) -> Path:
    return set_dir(store, meta) / f"probe_n{PROBE_N}_s{PROBE_SEED}.pkl.gz"


def find_probe(meta: Any, store: Any) -> Path | None:
    """The probe set this run's records are made on, or None (not built, or
    written by an older build)."""
    for p in (Path(meta.path) / "probe" / "probe.pkl.gz", set_path(store, meta)):
        if p.is_file() and not _outdated(p):
            return p
    return None


_SETS: dict[str, tuple[int, Any]] = {}       # path -> (mtime, ProbeSet | OutdatedSetError)


def _outdated(path: Path) -> bool:
    try:
        load_set(path)
    except OutdatedSetError:
        return True
    return False


def load_set(path: Path) -> Any:
    """A probe set, cached by path + mtime (the view loads it for its id)."""
    from bgrl.analysis.probe import load_probe_file
    mt = path.stat().st_mtime_ns
    hit = _SETS.get(str(path))
    if not hit or hit[0] != mt:
        try:
            got: Any = load_probe_file(path)
        except OutdatedSetError as e:
            got = e.with_traceback(None)
        hit = _SETS[str(path)] = (mt, got)
    if isinstance(hit[1], OutdatedSetError):
        raise hit[1]
    return hit[1]


def inputs_spec(meta: Any, probe: Any) -> Any:
    from bgrl.analysis.probe import probe_id
    from bgrl.dash.jobs import InputsSpec, game_source_hash
    return InputsSpec(set_hash=probe_id(probe), game_source_hash=game_source_hash(meta.path),
                      viewer=None, extra={"set": JOB_NAME, "n": len(probe)})


def current_inputs(meta: Any, store: Any) -> Any:
    """The InputsSpec a probe result of this run has NOW, without building
    anything (None while the run has no probe set): what the views read."""
    p = find_probe(meta, store)
    return None if p is None else inputs_spec(meta, load_set(p))


class ProbeJob:
    name = JOB_NAME

    def __init__(self, n: int = PROBE_N, seed: int = PROBE_SEED):
        self.n, self.seed = n, seed
        self._active: dict[str, Any] = {}
        self._local: Any = None
        self._local_key: tuple | None = None

    def inputs(self, meta: Any, store: Any) -> Any:
        """Find or build the frozen probe set; remember it, the game and the
        runs root for run()."""
        from bgrl.core.game import load_game
        p = find_probe(meta, store)
        if p is None:
            from bgrl.analysis.probe import build_probe
            p = set_path(store, meta)
            try:
                build_probe(meta.run_id, n=self.n, seed=self.seed, runs_root_=meta.path.parent,
                            out_path=p, stratify="phase")
            except ConfigError as exc:
                raise ConfigError(f"cannot build the probe set for {meta.run_id}: {exc}") \
                    from None
        probe = load_set(p)
        gm = load_game(meta.game)
        self._active = {"probe": probe, "gm": gm, "runs_root": meta.path.parent,
                        "heads": [h.name for h in gm.encoder.actions.heads],
                        "phases": list(gm.phases), "path": p}
        return inputs_spec(meta, probe)

    def _local_for(self, guard: Any) -> Any:
        from bgrl.analysis import infer
        key = (id(self._active["gm"]), str(self._active["runs_root"]), guard.device)
        if self._local is None or self._local_key != key:
            self._local = infer.make_local(self._active["gm"], guard,
                                           runs_root_=self._active["runs_root"], max_models=1)
            self._local_key = key
        return self._local

    def run(self, ckpt: Any, inputs: Any, guard: Any) -> tuple[dict, dict]:
        from bgrl.analysis import infer
        from bgrl.analysis.probe import probe_policies
        if not self._active:
            raise ConfigError("probe job: inputs() was not called")
        local = self._local_for(guard)
        cid = f"{ckpt.run}/{ckpt.step}"
        try:
            rec = probe_policies(self._active["probe"], cid,
                                 forward=lambda c, items: infer.forward(local, c, items),
                                 heads=self._active["heads"],
                                 phase_names=self._active["phases"])
        finally:
            try:
                local.remove_model(cid)          # one model resident at a time
            except Exception:                    # never loaded: nothing to remove
                pass
            if getattr(guard, "device", "cpu") == "cuda":
                import torch
                torch.cuda.empty_cache()
        return ({"probe_id": rec.probe_id, "n": len(rec), "set": str(self._active["path"]),
                 "entropy_by_phase": rec.entropy_by_phase()}, rec.to_arrays())


__all__ = ["ProbeJob", "find_probe", "set_path", "set_dir", "load_set", "inputs_spec",
           "current_inputs", "PROBE_N", "PROBE_SEED", "JOB_NAME"]

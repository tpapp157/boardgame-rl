"""The value job.

Old shards are pruned, so "the held-out shard of each checkpoint" does not
exist for most checkpoints. The value job therefore
scores:

FIXED SET   a FROZEN value set, sampled ONCE from the run's available shards
            (newest schema; VALUE_GAMES finished games spread evenly over
            the shards, every learner decision of them, at most VALUE_ROWS
            rows) into
                computed/sets/<module>/<schema12>/value_g<G>_s<seed>.pkl.gz
            with each row's model inputs and outcome, so it outlives the
            shards. Labelled "fixed set" in the UI: every checkpoint is
            scored on the same rows, so the curve is comparable over steps;
            it is neither on-policy nor held out for any one checkpoint.
ON-POLICY   when the checkpoint's own generator shard still exists (header
            generator == '<run>/<step>'): that shard, never trained on by it.
IN-WINDOW   then also the shard just before it (the checkpoint trained on
            it). MEMORISATION GAP = on-policy minus in-window error, per
            stream: brier (prob) / mse (real) and AUC (in - on), so > 0
            means the head does worse on data it has not seen.
Metrics per set: analysis.value_health (AUC, Brier + Murphy / MSE + corr,
game-level AUC with a bootstrap CI over games, committed calls, progress
deciles), resolved games only. NaN is stored as null.
Torch-free at import; torch arrives with analysis.* inside run().
"""

from __future__ import annotations

import gzip
import math
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from bgrl.core.errors import ConfigError, OutdatedSetError, SchemaError

JOB_NAME = "value"
VALUE_VERSION = 2            # of the set file and the results: an older set is rebuilt
VALUE_GAMES = 64             # games in the fixed set
VALUE_ROWS = 2048            # row cap of the fixed set (rows subsampled past it)
VALUE_SEED = 0
SHARD_GAMES = 16             # games read from an on-policy / in-window shard (long games:
#                              ~ 2800 rows, ~ 35 s CPU per shard)
N_BOOT = 200
SET_KIND = "bgrl-dash-valueset"
SET_LABEL = "fixed set"


# ---- the fixed set -----------------------------------------------------------------------
def set_path(store: Any, meta: Any, games: int = VALUE_GAMES, seed: int = VALUE_SEED) -> Path:
    from bgrl.dash.jobs_probe import set_dir
    return set_dir(store, meta) / f"value_g{int(games)}_s{int(seed)}.pkl.gz"


def _shards(meta: Any) -> list[Any]:
    from bgrl.analysis.discover import discover_shards
    return discover_shards(Path(meta.path) / "experience")


def build_value_set(meta: Any, store: Any, gm: Any = None, *, games: int = VALUE_GAMES,
                    max_rows: int = VALUE_ROWS, seed: int = VALUE_SEED) -> Path:
    """Sample and freeze the fixed value set (an existing one is kept, unless
    an older build wrote it)."""
    from bgrl.analysis import infer
    from bgrl.analysis.rows import rows
    from bgrl.analysis.discover import ShardSelection
    from bgrl.core.game import load_game
    from bgrl.core.io import atomic_write_bytes, ensure_dir
    path = set_path(store, meta, games, seed)
    if _usable(path):
        return path
    gm = gm or load_game(meta.game)
    shards = _shards(meta)
    if not shards:
        raise ConfigError(f"{meta.run_id}: no experience shard left to sample a value set from")
    schema = shards[-1].schema_hash
    use = [s for s in shards if s.schema_hash == schema]
    per = max(1, math.ceil(games / len(use)))
    table = rows(ShardSelection(tuple(use), "all", len(shards)), role="learner",
                 games_per_shard=per, seed=seed, gm=gm, cross_segment=True)
    fin = np.flatnonzero(np.asarray(table.cols["finished"], bool))
    if fin.size == 0:
        raise ConfigError(f"{meta.run_id}: the shards hold no finished game to score values on")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), 30])))
    idx = np.sort(rng.choice(fin, size=min(int(max_rows), fin.size), replace=False))
    inputs = infer.step_inputs(table, idx, gm)
    names = [s.name for s in gm.streams]
    items = []
    for i, it in zip(idx, inputs):
        g = table.games[int(table.cols["game"][i])]
        items.append({"enc": {k: np.asarray(v) for k, v in it["enc"].items()},
                      "legal": {k: np.asarray(v, bool) for k, v in it["legal"].items()},
                      "player": int(table.cols["player"][i]),
                      "player_count": int(it["player_count"]),
                      "phase": int(table.cols["phase"][i]),
                      "progress": float(table.cols["progress"][i]),
                      "game": int(table.cols["game"][i]),
                      "spec_family": str(table.cols["spec_family"][i]),
                      "round": g["round"], "game_idx": g["game_idx"],
                      "ret": {s: float(table.cols[f"ret:{s}"][i]) for s in names}})
    header = {"run_id": meta.run_id, "module": meta.module, "schema_hash": schema,
              "label": SET_LABEL, "games": int(np.unique([it["game"] for it in items]).size),
              "rows": len(items), "seed": int(seed), "games_per_shard": per,
              "shards": [s.name for s in use], "streams": names,
              "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    ensure_dir(path.parent)
    blob = pickle.dumps({"kind": SET_KIND, "version": VALUE_VERSION, "header": header,
                         "items": items}, protocol=5)
    atomic_write_bytes(path, gzip.compress(blob, compresslevel=3, mtime=0))
    return path


def load_value_set(path: Path) -> dict:
    from bgrl.core.io import read_bytes
    from bgrl.core.records import restricted_loads
    obj = restricted_loads(gzip.decompress(read_bytes(path)))
    if not isinstance(obj, dict) or obj.get("kind") != SET_KIND:
        raise SchemaError(f"{path} is not a dashboard value set")
    ver = obj.get("version")
    if isinstance(ver, int) and ver < VALUE_VERSION:
        raise OutdatedSetError(f"{path}: value set version {ver}, this build reads "
                               f"{VALUE_VERSION}; the next value compute rebuilds it")
    if ver != VALUE_VERSION:
        raise SchemaError(f"{path}: value set version {ver!r}, this build reads "
                          f"{VALUE_VERSION}")
    return obj


def value_set_id(vs: Mapping[str, Any]) -> str:
    from bgrl.core.gamelog import canonical_json
    import hashlib
    h = vs["header"]
    body = {k: h.get(k) for k in ("run_id", "module", "schema_hash", "rows", "seed", "shards",
                                  "created")}
    return hashlib.sha256(canonical_json(body).encode()).hexdigest()[:16]


def fixed_table(vs: Mapping[str, Any], gm: Any) -> Any:
    """The fixed set as an analysis RowTable (resolved rows only)."""
    from bgrl.analysis.rows import RowTable
    items = vs["items"]
    names = [s.name for s in gm.streams]
    cols: dict[str, np.ndarray] = {
        "game": np.asarray([it["game"] for it in items], np.int64),
        "player": np.asarray([it["player"] for it in items], np.int64),
        "phase": np.asarray([it["phase"] for it in items], np.int64),
        "progress": np.asarray([it["progress"] for it in items], np.float64),
        "finished": np.ones(len(items), bool),
        "spec_family": np.asarray([it["spec_family"] for it in items], dtype=object)}
    for s in names:
        cols[f"ret:{s}"] = np.asarray([it["ret"].get(s, math.nan) for it in items], np.float64)
    games = [{"finished": True} for _ in range(int(cols["game"].max()) + 1 if items else 0)]
    return RowTable(cols, games, None, tuple(names), "learner", (),
                    {"value_set": vs["header"].get("label"), "shards": vs["header"]["shards"]},
                    tuple(gm.phases))


# ---- metrics -----------------------------------------------------------------------------
def _clean(x: Any) -> Any:
    """JSON-safe: NaN / inf -> None, numpy scalars -> python."""
    if isinstance(x, Mapping):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def compact(res: Mapping[str, Any]) -> dict[str, Any]:
    """The parts of a value_health result the dashboard keeps per set."""
    out = {"rows": res.get("rows"), "rows_resolved": res.get("rows_resolved"), "streams": {}}
    for s, st in (res.get("streams") or {}).items():
        allf = (st.get("by_family") or {}).get("all") or {}
        out["streams"][s] = {"kind": st["kind"], "n": st["n"], "overall": st["overall"],
                             "game_auc": st["game_auc"], "committed": st.get("committed"),
                             "deciles": allf.get("deciles", [])}
    return _clean(out)


def gap(on: Mapping[str, Any] | None, inw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Memorisation gap per stream (module doc); None without both sets."""
    if not on or not inw:
        return None
    out = {}
    for s, a in on["streams"].items():
        b = inw["streams"].get(s)
        if not b:
            continue
        err = "brier" if a["kind"] == "prob" else "mse"
        ea, eb = a["overall"].get(err), b["overall"].get(err)
        aa, ab = a["overall"].get("auc"), b["overall"].get("auc")
        out[s] = {"metric": err,
                  "error": None if ea is None or eb is None else round(ea - eb, 6),
                  "auc": None if aa is None or ab is None else round(ab - aa, 6)}
    return out


# ---- the job --------------------------------------------------------------------------------
def _usable(path: Path) -> bool:
    """The set exists and this build reads it."""
    if not path.is_file():
        return False
    try:
        _load_cached(path)
    except OutdatedSetError:
        return False
    return True


def find_set(meta: Any, store: Any) -> Path | None:
    """The run's fixed set, or None (not built, or written by an older build)."""
    p = set_path(store, meta)
    return p if _usable(p) else None


_SETS: dict[str, tuple[int, Any]] = {}       # path -> (mtime, set | OutdatedSetError)


def _load_cached(path: Path) -> dict:
    mt = path.stat().st_mtime_ns
    hit = _SETS.get(str(path))
    if not hit or hit[0] != mt:
        try:
            got: Any = load_value_set(path)
        except OutdatedSetError as e:
            got = e.with_traceback(None)
        hit = _SETS[str(path)] = (mt, got)
    if isinstance(hit[1], OutdatedSetError):
        raise hit[1]
    return hit[1]


def inputs_spec(meta: Any, vs: Mapping[str, Any]) -> Any:
    from bgrl.dash.jobs import InputsSpec, game_source_hash
    return InputsSpec(set_hash=value_set_id(vs), game_source_hash=game_source_hash(meta.path),
                      viewer=None, extra={"job": JOB_NAME, "version": VALUE_VERSION,
                                          "shard_games": SHARD_GAMES})


def current_inputs(meta: Any, store: Any) -> Any:
    """The InputsSpec value results of this run have NOW (None: no set yet)."""
    p = find_set(meta, store)
    return None if p is None else inputs_spec(meta, _load_cached(p))


class ValueJob:
    name = JOB_NAME

    def __init__(self, games: int = VALUE_GAMES, max_rows: int = VALUE_ROWS,
                 seed: int = VALUE_SEED, shard_games: int = SHARD_GAMES, n_boot: int = N_BOOT):
        self.games, self.max_rows, self.seed = games, max_rows, seed
        self.shard_games, self.n_boot = shard_games, n_boot
        self._ctx: dict[str, Any] = {}
        self._local: Any = None
        self._local_key: tuple | None = None

    def inputs(self, meta: Any, store: Any) -> Any:
        from bgrl.core.game import load_game
        gm = load_game(meta.game)
        p = set_path(store, meta, self.games, self.seed)
        if not _usable(p):
            build_value_set(meta, store, gm, games=self.games, max_rows=self.max_rows,
                            seed=self.seed)
        vs = _load_cached(p)
        self._ctx = {"gm": gm, "vs": vs, "path": p, "meta": meta,
                     "runs_root": Path(meta.path).parent}
        return inputs_spec(meta, vs)

    def _local_for(self, guard: Any) -> Any:
        from bgrl.analysis import infer
        key = (id(self._ctx["gm"]), str(self._ctx["runs_root"]), guard.device)
        if self._local is None or self._local_key != key:
            self._local = infer.make_local(self._ctx["gm"], guard,
                                           runs_root_=self._ctx["runs_root"], max_models=1)
            self._local_key = key
        return self._local

    def _shard_metrics(self, shard: Any, cid: str, local: Any) -> dict[str, Any]:
        from bgrl.analysis.rows import rows
        from bgrl.analysis.value_health import score_rows, value_health_table
        gm = self._ctx["gm"]
        table = rows([shard], role="learner", games_per_shard=self.shard_games,
                     seed=self.seed, gm=gm)
        vals = score_rows(table, cid, gm, local=local)
        res = compact(value_health_table(table, gm, vals, n_boot=self.n_boot, seed=self.seed))
        return {**res, "shard": shard.name, "round": shard.round,
                "generator": shard.generator}

    def run(self, ckpt: Any, inputs: Any, guard: Any) -> tuple[dict, dict | None]:
        from bgrl.analysis import infer
        from bgrl.analysis.value_health import value_health_table
        if not self._ctx:
            raise ConfigError("value job: inputs() was not called")
        gm, vs = self._ctx["gm"], self._ctx["vs"]
        local = self._local_for(guard)
        cid = f"{ckpt.run}/{ckpt.step}"
        try:
            items = vs["items"]
            reps = infer.forward(local, cid, items, want="value")
            names = [s.name for s in gm.streams]
            vals = {s: np.asarray([r["values"].get(s, math.nan) for r in reps], np.float64)
                    for s in names}
            fixed = compact(value_health_table(fixed_table(vs, gm), gm, vals,
                                               n_boot=self.n_boot, seed=self.seed))
            fixed["label"] = SET_LABEL
            on = inw = None
            schema = vs["header"]["schema_hash"]
            shards = [s for s in _shards(self._ctx["meta"]) if s.schema_hash == schema]
            mine = [s for s in shards if s.generator == cid]
            if mine:
                on = self._shard_metrics(mine[-1], cid, local)
                before = [s for s in shards if s.round is not None and mine[-1].round is not None
                          and s.round < mine[-1].round]
                if before:
                    inw = self._shard_metrics(before[-1], cid, local)
        finally:
            try:
                local.remove_model(cid)
            except Exception:
                pass
            if getattr(guard, "device", "cpu") == "cuda":
                import torch
                torch.cuda.empty_cache()
        why = None if on else "the checkpoint's own shard is pruned or was never written"
        if on and inw is None:
            why = "no earlier shard is left to compare with"
        return ({"set": str(self._ctx["path"]), "fixed": fixed, "on_policy": on,
                 "in_window": inw, "gap": gap(on, inw), "gap_missing": why if not
                 (on and inw) else None}, None)


def load_results(store: Any, index: Mapping[int, Mapping[str, Any]], inputs_hash: str
                 ) -> dict[int, dict]:
    """{step: value record} of the computed checkpoints of an index."""
    from bgrl.dash import computed
    out = {}
    for step, c in index.items():
        wh = c.get("weights_hash")
        try:
            got = computed.load_result(store, wh, JOB_NAME, inputs_hash) if wh else None
        except ValueError:
            got = None
        if got is not None:
            out[int(step)] = got[0]
    return out


__all__ = ["ValueJob", "build_value_set", "load_value_set", "value_set_id", "fixed_table",
           "compact", "gap", "set_path", "find_set", "current_inputs", "inputs_spec",
           "load_results", "JOB_NAME", "SET_LABEL", "VALUE_GAMES", "VALUE_ROWS"]

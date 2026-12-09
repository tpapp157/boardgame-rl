"""Checkpoints.

ON DISK  <run_dir>/archive/<step:08d>/
    model.safetensors          the raw model's state_dict (incl. aux.*)
    refs/<name>.safetensors    reference models
    learner_state.pt           {optimizer (by name), prox_coef, clocks}
                               torch.save; loaded with weights_only=True
    meta.json                  builder, builder_config, schema_hash, versions,
                               streams, heads, run_id, step, clocks, config,
                               config_segment, parent, metrics, created
    manifest.json              {files: {relpath: sha256}, weights_hash}
Written into archive/.tmp_<step>_<token>/ and renamed onto archive/<step>/
(with retries: a file-sync client can lock files for a moment).
<run_dir>/latest.json points at the newest checkpoint; the previous pointer
is kept in latest.prev.json. The archive is authoritative.

Weights only, keyed by parameter name; the architecture is code (meta
builder 'module:fn'), so layer classes must be importable to load.

init_from(src, components, new_run_dir, clock_mode) seeds a forked run: exact
copies of the named components, the rest rebuilt from the model at load.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

import bgrl
from bgrl.core.config import from_dict
from bgrl.core.errors import ConfigError, InfraError, SchemaError
from bgrl.core.game import check_requires_bgrl, load_game
from bgrl.core.io import (atomic_write_bytes, atomic_write_json, ensure_dir, read_bytes,
                          read_json, with_retry)
from bgrl.core.schema import schema_hash as _schema_hash
from bgrl.nn.builders import BUILDERS_VERSION, assert_not_baked, bake_copy
from bgrl.nn.wrap import PolicyValue

try:                                          # in the [nn] extra
    import safetensors.torch as _st
except ImportError:                           # pragma: no cover - fallback path
    _st = None

ARCHIVE = "archive"
LATEST = "latest.json"
LATEST_PREV = "latest.prev.json"
MODEL_FILE = "model.safetensors"
STATE_FILE = "learner_state.pt"
META_FILE = "meta.json"
MANIFEST_FILE = "manifest.json"
AUX_PREFIX = "aux."
REF_PREFIX = "model."                         # a model reference's PolicyValue keys
COMPONENTS = ("model", "refs", "snapshot", "optim")


# ----------------------------------------------------------------------------
# tensor files
# ----------------------------------------------------------------------------
def weights_format() -> str:
    return "safetensors" if _st is not None else "torch"


def _tensors_bytes(sd: Mapping[str, Tensor]) -> bytes:
    flat = {k: v.detach().cpu().contiguous().clone() for k, v in sd.items()}
    if _st is not None:
        return _st.save(flat)
    buf = io.BytesIO()
    torch.save(flat, buf)
    return buf.getvalue()


def _tensors_load(data: bytes, fmt: str) -> dict[str, Tensor]:
    if fmt == "safetensors":
        if _st is None:
            raise InfraError("checkpoint written with safetensors, which is not installed")
        return dict(_st.load(data))
    return dict(torch.load(io.BytesIO(data), map_location="cpu", weights_only=True))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _plain(x: Any) -> Any:
    """JSON-able copy (tuples -> lists, dataclass configs via to_dict)."""
    if hasattr(x, "__dataclass_fields__"):
        from bgrl.core.config import is_section, to_dict
        if is_section(type(x)):
            return to_dict(x)
    if isinstance(x, Mapping):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


# ----------------------------------------------------------------------------
# save
# ----------------------------------------------------------------------------
def _model_meta(net: nn.Module, learner: Any) -> dict[str, Any]:
    cfg = getattr(net, "builder_config", None)
    if isinstance(cfg, str):
        cfg = json.loads(cfg)
    return {"builder": getattr(net, "builder", "") or "",
            "builder_config": _plain(cfg) if cfg is not None else None,
            "schema_hash": getattr(net, "schema_hash", None),
            "builders_version": BUILDERS_VERSION,
            "model_version": getattr(net, "model_version", None),
            "framework_version": bgrl.framework_version,
            "streams": list(learner.model.stream_names),
            "heads": list(learner.model.head_names),
            "value_family": dict(learner.model.value_family)}


def _clean_tmp(archive: Path) -> int:
    n = 0
    for p in archive.glob(".tmp_*"):
        try:
            shutil.rmtree(p)
            n += 1
        except OSError:
            pass                                   # locked: retried next save
    return n


def save(learner: Any, run_dir: str | os.PathLike, step: int | None = None,
         meta_extra: Mapping[str, Any] | None = None, *, overwrite: bool = False) -> Path:
    """Write archive/<step:08d>/ atomically and move latest.json to it.
    step defaults to learner.clocks.step. meta_extra adds run_id, config
    (resolved), config_segment, parent {ckpt_id, weights_hash}, metrics,
    game ... to meta.json. An existing archive/<step> is refused unless
    overwrite=True. Stale .tmp_ dirs are removed first."""
    assert_not_baked(learner.model, "checkpoint.save")
    step = int(learner.clocks.step if step is None else step)
    run_dir = Path(run_dir)
    archive = ensure_dir(run_dir / ARCHIVE)
    _clean_tmp(archive)
    final = archive / f"{step:08d}"
    if final.exists() and not overwrite:
        raise InfraError(f"checkpoint {final} exists", context={"step": step})

    sd = learner.state_dict()
    files: dict[str, bytes] = {MODEL_FILE: _tensors_bytes(sd["model"])}
    for name, rsd in sd["refs"].items():
        files[f"refs/{name}.safetensors"] = _tensors_bytes(rsd)
    buf = io.BytesIO()
    torch.save({"optimizer": sd["optimizer"], "prox_coef": float(sd["prox_coef"]),
                "clocks": dict(sd["clocks"])}, buf)
    files[STATE_FILE] = buf.getvalue()
    weights_hash = _sha256(files[MODEL_FILE])

    meta = _model_meta(learner.net, learner)
    meta.update({"step": step, "clocks": dict(sd["clocks"]), "refs": sorted(sd["refs"]),
                 "weights_format": weights_format(), "weights_hash": weights_hash,
                 "run_id": None, "config": None, "config_segment": None, "parent": None,
                 "metrics": None,
                 "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    meta.update(_plain(dict(meta_extra or {})))
    return _write_archive(run_dir, step, files, meta)


def save_weights(run_dir: str | os.PathLike, model_sd: Mapping[str, Tensor],
                 meta: Mapping[str, Any], *, refs: Mapping[str, Mapping[str, Tensor]]
                 | None = None, step: int = 0, overwrite: bool = False) -> Path:
    """Write a WEIGHTS-ONLY checkpoint archive/<step:08d>/ (no learner): the
    model state_dict, optional reference state_dicts, a learner_state.pt
    holding clocks only (so the optimizer starts fresh), meta.json and the
    manifest; latest.json -> it. For weights imported from elsewhere: `meta`
    must carry 'builder' (and normally builder_config, schema_hash, streams,
    heads, value_family); refs, weights_format, weights_hash, step and clocks
    are filled in here.
    Loadable by load_model, init_from and load_learner (model / refs /
    snapshot). refs: {name: RAW net state_dict} with the model's keys (a
    model reference, e.g. the ema magnet); stored under the reference's
    PolicyValue keys 'model.<key>', as Learner.state_dict writes them. An
    existing archive/<step> is refused unless overwrite."""
    if not meta.get("builder"):
        raise ConfigError("save_weights: meta needs a 'builder' ('module:fn')")
    run_dir = Path(run_dir)
    step = int(step)
    archive = ensure_dir(run_dir / ARCHIVE)
    _clean_tmp(archive)
    if (archive / f"{step:08d}").exists() and not overwrite:
        raise InfraError(f"checkpoint {archive / f'{step:08d}'} exists",
                         context={"step": step})
    files: dict[str, bytes] = {MODEL_FILE: _tensors_bytes(model_sd)}
    for name, rsd in (refs or {}).items():
        if set(rsd) != set(model_sd):
            raise SchemaError(f"save_weights: ref {name!r} keys differ from the model's")
        # a model reference stores its PolicyValue copy's state ('model.<key>')
        files[f"refs/{name}.safetensors"] = _tensors_bytes(
            {REF_PREFIX + k: v for k, v in rsd.items()})
    clocks = {"step": step, "epoch": 0, "cycle": 0}
    buf = io.BytesIO()
    torch.save({"clocks": dict(clocks)}, buf)
    files[STATE_FILE] = buf.getvalue()
    full = {"builders_version": BUILDERS_VERSION, "framework_version": bgrl.framework_version,
            "run_id": None, "config": None, "config_segment": None, "parent": None,
            "metrics": None}
    full.update(_plain(dict(meta)))
    full.update({"step": step, "clocks": clocks, "refs": sorted(refs or {}),
                 "weights_format": weights_format(),
                 "weights_hash": _sha256(files[MODEL_FILE]),
                 "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    return _write_archive(run_dir, step, files, full)


def _write_archive(run_dir: Path, step: int, files: Mapping[str, bytes],
                   meta: Mapping[str, Any]) -> Path:
    """files + meta.json + manifest.json into archive/.tmp_*, renamed onto
    archive/<step:08d> (replacing it if present: callers refuse first), then
    latest.json -> it."""
    archive = ensure_dir(run_dir / ARCHIVE)
    final = archive / f"{step:08d}"
    weights_hash = _sha256(files[MODEL_FILE])
    manifest = {"files": {k: _sha256(v) for k, v in sorted(files.items())},
                "weights_hash": weights_hash}

    tmp = archive / f".tmp_{step:08d}_{os.getpid()}_{os.urandom(3).hex()}"
    try:
        ensure_dir(tmp / "refs")
        for rel, data in files.items():
            atomic_write_bytes(tmp / rel, data)
        atomic_write_json(tmp / META_FILE, meta)
        atomic_write_json(tmp / MANIFEST_FILE, manifest)
        if final.exists():                         # overwrite=True
            with_retry(lambda: shutil.rmtree(final), what=f"rmtree {final}")
        with_retry(lambda: os.replace(tmp, final), what=f"replace {final}")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    _write_latest(run_dir, {"step": step, "path": f"{ARCHIVE}/{step:08d}",
                            "weights_hash": weights_hash})
    return final


def _write_latest(run_dir: Path, ptr: dict) -> None:
    cur = run_dir / LATEST
    if cur.exists():
        try:
            atomic_write_bytes(run_dir / LATEST_PREV, read_bytes(cur))
        except OSError:
            pass
    atomic_write_json(cur, ptr)


# ----------------------------------------------------------------------------
# read / verify
# ----------------------------------------------------------------------------
def read_latest(run_dir: str | os.PathLike) -> int | None:
    """Step of latest.json, or None (no pointer yet)."""
    p = Path(run_dir) / LATEST
    if not p.exists():
        return None
    return int(read_json(p)["step"])


def latest_dir(run_dir: str | os.PathLike) -> Path | None:
    p = Path(run_dir) / LATEST
    if not p.exists():
        return None
    return Path(run_dir) / read_json(p)["path"]


def read_meta(ckpt_dir: str | os.PathLike) -> dict:
    return read_json(Path(ckpt_dir) / META_FILE)


def verify(ckpt_dir: str | os.PathLike) -> bool:
    """Every manifest file present with its sha256, and no weights mismatch."""
    d = Path(ckpt_dir)
    try:
        man = read_json(d / MANIFEST_FILE)
        for rel, h in man["files"].items():
            if _sha256(read_bytes(d / rel)) != h:
                return False
        return man["files"].get(MODEL_FILE) == man["weights_hash"]
    except (OSError, KeyError, ValueError, InfraError):
        return False


def _require_verified(d: Path) -> dict:
    if not verify(d):
        raise SchemaError(f"checkpoint {d} failed manifest verification")
    return read_meta(d)


def _load_tensors(d: Path, rel: str, meta: Mapping[str, Any]) -> dict[str, Tensor]:
    return _tensors_load(read_bytes(d / rel), meta.get("weights_format", "safetensors"))


def _load_model_weights(net: nn.Module, sd: Mapping[str, Tensor]) -> dict[str, list[str]]:
    """Strict by name except 'aux.*': an aux param missing from the file keeps
    its fresh init, an aux key the model lacks is dropped (both reported)."""
    own = set(net.state_dict())
    missing = sorted(own - set(sd))
    unexpected = sorted(set(sd) - own)
    bad = [k for k in missing + unexpected if not k.startswith(AUX_PREFIX)]
    if bad:
        raise SchemaError(f"checkpoint / model parameter names differ: {bad[:8]}")
    keep = {k: v for k, v in sd.items() if k in own}
    net.load_state_dict(keep, strict=False)
    return {"aux_fresh": missing, "aux_dropped": unexpected}


# ----------------------------------------------------------------------------
# load into a learner (resume)
# ----------------------------------------------------------------------------
def load_learner(learner: Any, ckpt_dir: str | os.PathLike, *,
                 components: Sequence[str] = COMPONENTS) -> dict[str, Any]:
    """Restore `components` of a learner from a checkpoint. Optimizer state
    is remapped BY NAME (kept / new / dropped are reported); hyperparameters
    are ALWAYS re-asserted from the learner's config afterwards."""
    unknown = set(components) - set(COMPONENTS)
    if unknown:
        raise ConfigError(f"load_learner: unknown components {sorted(unknown)}")
    d = Path(ckpt_dir)
    meta = _require_verified(d)
    want = getattr(learner.net, "schema_hash", None)
    if want and meta.get("schema_hash") and want != meta["schema_hash"]:
        raise SchemaError("checkpoint schema_hash does not match the learner's model",
                          context={"checkpoint": meta["schema_hash"], "model": want})
    report: dict[str, Any] = {"step": meta.get("step"), "dir": str(d)}
    if "model" in components:
        assert_not_baked(learner.model, "load_learner")
        report["model"] = _load_model_weights(learner.net, _load_tensors(d, MODEL_FILE, meta))
    sd: dict[str, Any] = {}
    if "refs" in components:
        sd["refs"] = {n: _load_tensors(d, f"refs/{n}.safetensors", meta)
                      for n in meta.get("refs", []) if (d / "refs" / f"{n}.safetensors").exists()}
    if "optim" in components:
        st = torch.load(io.BytesIO(read_bytes(d / STATE_FILE)), map_location="cpu",
                        weights_only=True)
        sd.update(st)
    rest = [c for c in components if c != "model"]
    report.update(learner.load_state_dict(sd, components=rest))
    if "snapshot" not in rest and "model" in components:
        learner.sync_snapshot()
    learner.reassert_hyperparams()
    return report


# ----------------------------------------------------------------------------
# forks
# ----------------------------------------------------------------------------
CLOCK_MODES = ("continue", "reset")
DEFAULT_INIT = ("model", "refs", "snapshot")


def parse_components(spec: str | Sequence[str] | None) -> tuple[str, ...]:
    """'model,refs' -> ('model', 'refs'); None -> DEFAULT_INIT. Unknown
    names, or a list without 'model', -> ConfigError."""
    if spec is None:
        return DEFAULT_INIT
    items = [s.strip() for s in (spec.split(",") if isinstance(spec, str) else spec)]
    items = [s for s in items if s]
    unknown = sorted(set(items) - set(COMPONENTS))
    if unknown:
        raise ConfigError(f"--init: unknown components {unknown} (known: {list(COMPONENTS)})")
    if "model" not in items:
        raise ConfigError("--init must include 'model' (a fork starts from the parent's "
                          "weights; the other components are rebuilt from them)")
    return tuple(c for c in COMPONENTS if c in items)


def init_from(src: str | os.PathLike, components: Sequence[str],
              new_run_dir: str | os.PathLike, clock_mode: str = "continue", *,
              meta_extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Seed a NEW run from the verified checkpoint dir `src`: writes
    <new_run_dir>/archive/<step>/ and latest.json, copying exactly
    `components` and nothing else:
      model     model.safetensors byte for byte (weights_hash unchanged);
                required
      refs      refs/*.safetensors; when absent the checkpoint has no ref
                files and load_learner rebuilds every reference from the
                model (Learner.load_state_dict resync, e.g. EMA magnet = model)
      snapshot  never stored: the snapshot is always rebuilt from the model
                at load (sync_snapshot); accepted so --init can name it
      optim     the optimizer state (by name) and prox_coef; when absent
                learner_state.pt holds clocks only, so the optimizer starts
                fresh. Hyperparameters are re-asserted from the NEW config
                at every load (load_learner) either way.
    clock_mode 'continue' keeps the parent's {step, epoch, cycle} and writes
    archive/<parent step>; 'reset' zeroes them and writes archive/0.
    meta.json = the parent's model meta + step, clocks, refs, parent
    {ckpt_id, weights_hash} (default: from the parent's meta), init
    {from, components, clock}, metrics None; meta_extra (run_id, game,
    config, config_segment, ...) overrides. Refuses a new_run_dir that
    already has a checkpoint. Returns {dir, step, clocks, weights_hash,
    parent, components, clock}."""
    comps = parse_components(list(components))
    if clock_mode not in CLOCK_MODES:
        raise ConfigError(f"--clock must be one of {CLOCK_MODES}, got {clock_mode!r}")
    d = Path(src)
    meta = _require_verified(d)
    run_dir = Path(new_run_dir)
    if read_latest(run_dir) is not None or any((run_dir / ARCHIVE).glob("[0-9]*")):
        raise ConfigError(f"init_from: {run_dir} already has a checkpoint",
                          context={"run_dir": str(run_dir)})
    st = torch.load(io.BytesIO(read_bytes(d / STATE_FILE)), map_location="cpu",
                    weights_only=True)
    pc = dict(st.get("clocks") or meta.get("clocks") or {})
    parent_clocks = {k: int(pc.get(k, 0)) for k in ("step", "epoch", "cycle")}
    clocks = parent_clocks if clock_mode == "continue" else {"step": 0, "epoch": 0, "cycle": 0}
    step = clocks["step"]

    files: dict[str, bytes] = {MODEL_FILE: read_bytes(d / MODEL_FILE)}
    refs: list[str] = []
    if "refs" in comps:
        for n in meta.get("refs") or []:
            p = d / "refs" / f"{n}.safetensors"
            if p.exists():
                files[f"refs/{n}.safetensors"] = read_bytes(p)
                refs.append(n)
    state: dict[str, Any] = {"clocks": dict(clocks)}
    if "optim" in comps:
        for k in ("optimizer", "prox_coef"):
            if k in st:
                state[k] = st[k]
    buf = io.BytesIO()
    torch.save(state, buf)
    files[STATE_FILE] = buf.getvalue()
    weights_hash = _sha256(files[MODEL_FILE])
    parent_id = (f"{meta['run_id']}/{int(meta.get('step', parent_clocks['step']))}"
                 if meta.get("run_id") else str(d))
    parent = {"ckpt_id": parent_id, "weights_hash": meta.get("weights_hash") or weights_hash}

    new_meta = {k: meta.get(k) for k in ("builder", "builder_config", "schema_hash",
                                         "builders_version", "model_version", "streams",
                                         "heads", "value_family", "game", "weights_format")
                if k in meta}
    new_meta.update({"framework_version": bgrl.framework_version, "step": step,
                     "clocks": dict(clocks), "refs": sorted(refs),
                     "weights_hash": weights_hash, "run_id": None, "config": None,
                     "config_segment": None, "parent": parent, "metrics": None,
                     "init": {"from": parent_id, "components": list(comps),
                              "clock": clock_mode, "parent_clocks": parent_clocks},
                     "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    new_meta.update(_plain(dict(meta_extra or {})))
    ensure_dir(run_dir)
    _clean_tmp(ensure_dir(run_dir / ARCHIVE))
    out = _write_archive(run_dir, step, files, new_meta)
    return {"dir": str(out), "step": step, "clocks": dict(clocks),
            "weights_hash": weights_hash, "parent": new_meta["parent"],
            "components": list(comps), "clock": clock_mode}


# ----------------------------------------------------------------------------
# load an inference model
# ----------------------------------------------------------------------------
def _build(meta: Mapping[str, Any], schema: Any, actions: Any, streams: Sequence[Any],
           encoder_version: str | None) -> nn.Module:
    from bgrl.nn.model import build_model, resolve_builder
    from bgrl.nn.model_config import ModelConfig
    builder = meta.get("builder")
    if not builder:
        raise SchemaError("checkpoint meta has no builder")
    cfg = meta.get("builder_config")
    if isinstance(cfg, Mapping) and "builder" in cfg:   # a ModelConfig
        mc = from_dict(ModelConfig, dict(cfg))
        return build_model(schema, actions, streams, mc, encoder_version=encoder_version)
    net = resolve_builder(builder)(schema, actions, tuple(streams), cfg)
    if not isinstance(net, nn.Module):
        raise ConfigError(f"builder {builder!r} did not return an nn.Module")
    return net


def load_model(ckpt_dir: str | os.PathLike, device: str | torch.device = "cpu", *,
               gm: Any = None, schema: Any = None, actions: Any = None,
               streams: Sequence[Any] | None = None, encoder_version: str | None = None,
               baked: bool = False) -> tuple[PolicyValue, dict]:
    """(PolicyValue, meta) for inference. The architecture comes from
    meta['builder'] called with the game's schema / actions / streams: pass
    gm (a GameModule), or schema + actions + streams, or let meta['game']
    ('module:attr') name the game. With a known encoder the schema_hash is
    checked (SchemaError on mismatch), and a game's requires_bgrl always is
    (ConfigError). Weights load strictly by name, aux.*
    ignored. baked=True returns an inference-only bake_copy (never
    trainable); otherwise the model is in eval mode."""
    d = Path(ckpt_dir)
    meta = _require_verified(d)
    if gm is None and schema is None and meta.get("game"):
        gm = load_game(meta["game"])
    if gm is not None:
        check_requires_bgrl(gm)
        schema, actions = gm.encoder.schema, gm.encoder.actions
        streams = gm.streams if streams is None else streams
        encoder_version = gm.encoder.encoder_version
    if schema is None or actions is None or streams is None:
        raise ConfigError("load_model needs gm, or schema + actions + streams")
    saved_hash = meta.get("schema_hash")
    if encoder_version is not None and saved_hash:
        mine = _schema_hash(schema, actions, encoder_version)
        if mine != saved_hash:
            raise SchemaError("checkpoint schema_hash does not match the encoder",
                              context={"checkpoint": saved_hash, "encoder": mine})
    net = _build(meta, schema, actions, streams, encoder_version)
    sd = {k: v for k, v in _load_tensors(d, MODEL_FILE, meta).items()
          if not k.startswith(AUX_PREFIX)}
    own = {k for k in net.state_dict() if not k.startswith(AUX_PREFIX)}
    if set(sd) != own:
        raise SchemaError("checkpoint / model parameter names differ: "
                          f"{sorted(set(sd) ^ own)[:8]}")
    net.load_state_dict(sd, strict=False)
    pv = PolicyValue(net, actions, streams, value_family=meta.get("value_family"))
    pv.to(torch.device(device))
    pv.eval()
    if baked:
        pv = bake_copy(pv)
    return pv, meta


__all__ = ["save", "save_weights", "load_learner", "load_model", "read_latest", "latest_dir", "read_meta",
           "verify", "weights_format", "init_from", "parse_components", "ARCHIVE", "LATEST",
           "LATEST_PREV", "COMPONENTS", "CLOCK_MODES", "DEFAULT_INIT"]

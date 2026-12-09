"""Run metadata for the dashboard: what each run IS, read from its small
files only.

RunMeta per run dir (a dir under runs_root holding state.json, not starting
with '.' or '_'):
  game / module      state.json 'game' ('mygame.variant:GAME'); the
                     module ref is the facet the dashboard groups by
  schema_hash        encoder identity (state.json)
  config             config.json (the LATEST segment), flattened to dotted
                     keys; lists of dicts are indexed (selfplay.specs.0.params
                     .num_players), other lists are values
  changed_mid_run    config keys changed after the run started training
                     (config_history entries replaced after the start step;
                     a fork's own setup at its first cycle does not count)
  parent, fork_step  state.json parent {ckpt_id} of a fork
  seeds              every config key whose last segment mentions 'seed'
  doc, tags          run_file.json {_doc, tags} in the run dir when present
  kind               'training', or 'abr' for an exploiter run (abr.json or
                     an 'abr_' id): attached to its target run, hidden from
                     the run list
Torch-free; never writes.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from bgrl.core.io import read_json
from bgrl.dash.scope import Scope, split_ref

log = logging.getLogger(__name__)

ABR_FILE = "abr.json"            # eval.abr.ABR_FILE (not imported: eval is heavy-ish)
RUN_FILE = "run_file.json"       # the run file as launched (its _doc and tags)


def flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    """Nested config -> {dotted key: value}."""
    out: dict[str, Any] = {}
    if isinstance(d, Mapping):
        if not d and prefix:
            out[prefix] = {}
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(d, list) and d and all(isinstance(x, Mapping) for x in d):
        for i, v in enumerate(d):
            out.update(flatten(v, f"{prefix}.{i}"))
    else:
        out[prefix] = d
    return out


def _read(path: Path) -> Any:
    try:
        return read_json(path)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning("unreadable %s: %s", path, exc)
        return None


def _step_of(ckpt_id: Any) -> int | None:
    try:
        return int(str(ckpt_id).rsplit("/", 1)[1])
    except (IndexError, ValueError):
        return None


def abr_target_of(run_id: str, abr_json: Mapping[str, Any] | None) -> str | None:
    """The checkpoint id an ABR exploiter run trained against: abr.json
    'target', else parsed from 'abr_<run>_<step>[_warm]' (eval.abr)."""
    if abr_json and abr_json.get("target"):
        return str(abr_json["target"])
    if not run_id.startswith("abr_"):
        return None
    body = run_id[4:]
    if body.endswith("_warm"):
        body = body[:-5]
    run, _, step = body.rpartition("_")
    return f"{run}/{step}" if run and step.isdigit() else None


@dataclass
class RunMeta:
    run_id: str
    path: Path
    game: str
    schema_hash: str | None = None
    state: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    changed_mid_run: list[dict[str, Any]] = field(default_factory=list)
    parent: str | None = None
    fork_step: int | None = None
    seeds: dict[str, Any] = field(default_factory=dict)
    doc: str = ""
    tags: list[str] = field(default_factory=list)
    kind: str = "training"
    abr_target: str | None = None
    abr_runs: list[str] = field(default_factory=list)       # attached exploiters

    @property
    def pkg(self) -> str:
        return split_ref(self.game)[0]

    @property
    def module(self) -> str:
        return self.game

    @property
    def parent_run(self) -> str | None:
        return self.parent.rsplit("/", 1)[0] if self.parent else None

    @property
    def changed_keys(self) -> list[str]:
        return sorted({c["path"] for c in self.changed_mid_run})

    def to_json(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "path": str(self.path), "game": self.game,
                "module": self.module, "schema_hash": self.schema_hash,
                "cycle": self.state.get("cycle"), "round": self.state.get("round"),
                "created": self.state.get("created"), "updated": self.state.get("updated"),
                "config_segment": self.state.get("config_segment"),
                "changed_mid_run": self.changed_mid_run, "parent": self.parent,
                "parent_run": self.parent_run, "fork_step": self.fork_step,
                "seeds": self.seeds, "doc": self.doc, "tags": self.tags, "kind": self.kind,
                "abr_target": self.abr_target, "abr_runs": self.abr_runs}


def run_meta(path: str | os.PathLike) -> RunMeta | None:
    """RunMeta of one run dir; None when it has no readable state.json."""
    p = Path(path)
    state = _read(p / "state.json")
    if not isinstance(state, dict) or not state.get("game"):
        return None
    cfg = _read(p / "config.json")
    parent = state.get("parent")
    parent_id = parent.get("ckpt_id") if isinstance(parent, Mapping) else \
        (str(parent) if parent else None)
    fork_step = _step_of(parent_id) if parent_id else None
    start = fork_step or 0
    changed = []
    hist_dir = p / "config_history"
    if hist_dir.is_dir():
        for h in sorted(hist_dir.glob("*.json")):
            rec = _read(h)
            if not isinstance(rec, Mapping):
                continue
            at = rec.get("replaced_at") or {}
            step = at.get("step")
            if not isinstance(step, int) or step <= start:
                continue
            for d in rec.get("diff") or []:
                if isinstance(d, Mapping) and d.get("path"):
                    changed.append({"path": str(d["path"]), "class": d.get("class"),
                                    "step": step, "cycle": at.get("cycle"),
                                    "old": d.get("old"), "new": d.get("new")})
    flat = flatten(cfg) if isinstance(cfg, Mapping) else {}
    seeds = {k: v for k, v in flat.items() if "seed" in k.rsplit(".", 1)[-1].lower()}
    rf = _read(p / RUN_FILE)
    doc, tags = "", []
    if isinstance(rf, Mapping):
        doc = str(rf.get("_doc") or rf.get("doc") or "")
        tags = [str(t) for t in rf.get("tags") or [] if isinstance(t, (str, int))]
    abr_json = _read(p / ABR_FILE)
    target = abr_target_of(p.name, abr_json if isinstance(abr_json, Mapping) else None)
    kind = "abr" if (abr_json is not None or p.name.startswith("abr_")) else "training"
    return RunMeta(run_id=str(state.get("run_id") or p.name), path=p, game=str(state["game"]),
                   schema_hash=state.get("schema_hash"), state=dict(state), config=flat,
                   changed_mid_run=changed, parent=parent_id, fork_step=fork_step,
                   seeds=seeds, doc=doc, tags=tags, kind=kind,
                   abr_target=target if kind == "abr" else None)


def list_runs(runs_root: str | os.PathLike, scope: Scope) -> list[RunMeta]:
    """Training runs in scope, by id; each carries the ids of the ABR runs
    attached to it (abr_runs). ABR runs themselves are not listed."""
    root = Path(runs_root)
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return []
    metas = []
    for d in entries:
        if not d.is_dir() or d.name.startswith((".", "_")):
            continue
        m = run_meta(d)
        if m is not None and scope.matches(m.game):
            metas.append(m)
    runs = {m.run_id: m for m in metas if m.kind == "training"}
    for m in metas:
        if m.kind == "abr" and m.abr_target:
            host = runs.get(m.abr_target.rsplit("/", 1)[0])
            if host is not None:
                host.abr_runs.append(m.run_id)
    return list(runs.values())


__all__ = ["RunMeta", "run_meta", "list_runs", "flatten", "abr_target_of"]

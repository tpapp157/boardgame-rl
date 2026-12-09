"""Config change on an existing run.

  classify(old, new, gm)  path-level diff, each row's class from the field
                          metadata (core.config: free < data < structural,
                          inherited from enclosing sections)
  apply_change(...)       STRUCTURAL -> ConfigError before anything is
                          written; otherwise config_history/NNNN.json, the
                          new config.json, event 'config_change' {diff,
                          classes, clocks}; DATA -> a new config segment
                          (segments.json, state.json, event 'segment_start')
  mixable_segments(rd, s) segments the shard window may span with
                          learner.cross_segment: back from s over boundaries
                          whose every DATA field is declared compatible
  require_shards(rd, st)  --skip-selfplay-first with no shard in the current
                          segment -> ConfigError naming the DATA field(s)
  format_diff(rows)       the lines the cycle report prints

FREE changes need no action here: every stage re-reads config.json at its
start, so they apply at the next stage boundary. Torch-free.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from bgrl.core import metrics
from bgrl.core.config import diff, meta_at, to_dict
from bgrl.core.errors import ConfigError
from bgrl.runtime.config import RunConfig, game_cfg_cls, hashes, save_run_config
from bgrl.runtime.rundir import RunDir, RunState

FREE, DATA, STRUCTURAL = "FREE", "DATA", "STRUCTURAL"


@dataclass(frozen=True)
class ChangeResult:
    state: RunState
    rows: list[dict]
    segment_opened: int | None      # the new config_segment, if a DATA change opened one


def classify(old: RunConfig, new: RunConfig, gm: Any) -> list[dict]:
    """[{path, old, new, class: FREE|DATA|STRUCTURAL, compatible}] for every
    changed leaf. `compatible` is the field's metadata flag (DATA only)."""
    gcls = game_cfg_cls(gm)
    rows = []
    for path, a, b, c in diff(old, new, game_cfg_cls=gcls):
        compatible = False
        if c == "data":
            try:
                compatible = bool(meta_at(new, path, game_cfg_cls=gcls)[1].compatible)
            except ConfigError:
                compatible = False
        rows.append({"path": path, "old": a, "new": b, "class": c.upper(),
                     "compatible": compatible})
    return rows


def classes(rows: Sequence[Mapping]) -> dict[str, list[str]]:
    """{class: [paths]} for the classes present."""
    out: dict[str, list[str]] = {}
    for r in rows:
        out.setdefault(r["class"], []).append(r["path"])
    return out


def refuse_structural(rows: Sequence[Mapping], run_id: str) -> None:
    """ConfigError naming every STRUCTURAL path (nothing has been written)."""
    bad = [r for r in rows if r["class"] == STRUCTURAL]
    if bad:
        shown = ", ".join(f"{r['path']} ({r['old']!r} -> {r['new']!r})" for r in bad)
        raise ConfigError(
            f"run {run_id}: STRUCTURAL config change refused on resume: {shown}. Start a "
            f"new run from this one instead: bgrl-run --run NEW --init-from {run_id}/latest "
            f"--set ...",
            context={"fields": [r["path"] for r in bad], "run": run_id})


def apply_change(rd: RunDir, st: RunState, old: RunConfig, new: RunConfig, gm: Any, *,
                 clocks: Mapping[str, int], skip_selfplay_first: bool = False
                 ) -> ChangeResult:
    """Record and apply a resume-time change. Refuses STRUCTURAL
    -- and, with `skip_selfplay_first`, DATA (the new segment has no shard
    yet) -- before writing anything. A no-op when nothing changed."""
    rows = classify(old, new, gm)
    if not rows:
        return ChangeResult(st, [], None)
    refuse_structural(rows, rd.run_id)
    by_cls = classes(rows)
    if skip_selfplay_first and DATA in by_cls:
        raise ConfigError(
            f"--skip-selfplay-first: the DATA change of {', '.join(by_cls[DATA])} opens a "
            f"new config segment with no shard to train on; run self-play first (drop "
            f"--skip-selfplay-first)", context={"fields": by_cls[DATA]})
    rd.append_config_history(to_dict(old), rows,
                             {"cycle": int(clocks.get("cycle", st.cycle)),
                              "step": int(clocks.get("step", 0))})
    save_run_config(rd.config_json, new)
    metrics.log("event", None, name="config_change", diff=rows, classes=by_cls,
                clocks=dict(clocks), config_segment=st.config_segment)
    old_h, new_h = hashes(old, gm)[0], hashes(new, gm)[0]
    data_rows = [r for r in rows if r["class"] == DATA]
    if not data_rows and old_h == new_h:
        return ChangeResult(st, rows, None)
    fields = [r["path"] for r in data_rows]
    compatible = bool(data_rows) and all(r["compatible"] for r in data_rows)
    seg = rd.append_segment(new_h, rd.next_round(), "config_change", fields=fields,
                            compatible=compatible)
    st = rd.write_state(dataclasses.replace(st, config_segment=seg))
    metrics.log("event", None, name="segment_start", config_segment=seg, data_hash=new_h,
                fields=fields, compatible=compatible,
                cross_segment=bool(new.learner.cross_segment))
    return ChangeResult(st, rows, seg)


# ----------------------------------------------------------------------------
# segments
# ----------------------------------------------------------------------------
def segment_info(rd: RunDir, segment: int) -> dict | None:
    for s in rd.read_segments():
        if int(s.get("config_segment", -1)) == int(segment):
            return s
    return None


def mixable_segments(rd: RunDir, current: int) -> list[int]:
    """[current, current-1, ...] while the boundary INTO each segment is
    recorded compatible (segments.json 'compatible'); an unrecorded boundary
    is not compatible. Newest first."""
    by_id = {int(s["config_segment"]): s for s in rd.read_segments()}
    out = [int(current)]
    s = int(current)
    while s > 0 and bool(by_id.get(s, {}).get("compatible", False)):
        s -= 1
        out.append(s)
    return out


def require_shards(rd: RunDir, st: RunState) -> None:
    """--skip-selfplay-first needs a finished shard in the current segment;
    the refusal names the DATA field(s) that opened the segment."""
    if rd.finished_shards(st.config_segment):
        return
    info = segment_info(rd, st.config_segment) or {}
    fields = list(info.get("fields") or [])
    why = (f" (opened by the DATA change of {', '.join(fields)})" if fields else "")
    raise ConfigError(
        f"--skip-selfplay-first: no finished shard in config segment {st.config_segment}"
        f"{why} to train on; run self-play first (drop --skip-selfplay-first)",
        context={"config_segment": st.config_segment, "fields": fields})


# ----------------------------------------------------------------------------
# report hook
# ----------------------------------------------------------------------------
def _short(v: Any, n: int = 60) -> str:
    import json
    s = json.dumps(v, sort_keys=True, default=str)
    return s if len(s) <= n else s[: n - 3] + "..."


def format_diff(rows: Sequence[Mapping]) -> list[str]:
    """'  learner.lr  0.0005 -> 0.001  [FREE]' per row."""
    return [f"  {r['path']}  {_short(r.get('old'))} -> {_short(r.get('new'))}  [{r['class']}]"
            for r in rows]


__all__ = ["FREE", "DATA", "STRUCTURAL", "ChangeResult", "classify", "classes",
           "refuse_structural", "apply_change", "segment_info", "mixable_segments",
           "require_shards", "format_diff"]

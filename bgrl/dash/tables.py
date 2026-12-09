"""Per-run tables built from the collector's fold. Columnar dicts of lists,
held in memory only: they are rebuilt from the persisted fold, so nothing is
written.

  cycles    one row per cycle: cycle, step (epoch end, else the round's
            start step), step_round, step_epoch, ts_round, ts_epoch, round,
            then every DIMENSIONLESS key of the cycle's round event and its
            LAST epoch (keys.normalise). A key logged by both sources keeps
            the round's name; the epoch's becomes 'learner.<key>'.
  dims      long: cycle, step, source, key, dims ('family=3p|...'), value:
            every key with fan-out dimensions (split-by options)
  probe_kl  long: cycle, step (epoch end), i (entry), at (step inside the
            epoch), phase, head, value; phase/head None = the mean / the
            by_head / by_phase marginals (default scalar: the last entry,
            i.e. metrics.probe_kl_end)
  events    the fold timeline: name, cycle, step, ts, detail (without the
            per-cycle 'cycle_time' events, which are not lifecycle events)
  stages    cycle, eval_s, dash_s: the driver's 'cycle_time' events (None =
            the stage did not run); no rows for a run that does not log them
  gpu       cycle, round, ts, stage, dedicated_mb, dedicated_max_mb,
            shared_mb, shared_max_mb
  keys      catalogue: key, source, dims, group, scale, help
TableBuilder.update(fold, changed_cycles) re-normalises only those cycles.
TableBuilder(allow=, fanout=) takes the game's declared allow globs and
fan-out (GameHooks.dash). Torch-free.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from bgrl.dash import keys as K
from bgrl.runtime.report import CycleFold

TABLES_VERSION = 1


def dims_str(dims: Sequence[tuple[str, str]]) -> str:
    return "|".join(f"{k}={v}" for k, v in dims)


def parse_dims(s: str) -> dict[str, str]:
    return dict(p.split("=", 1) for p in s.split("|")) if s else {}


def _ev_step(ev: Mapping[str, Any] | None) -> int | None:
    if not ev:
        return None
    s = ev.get("step")
    if isinstance(s, int):
        return s
    s = (ev.get("clocks") or {}).get("step")
    return s if isinstance(s, int) else None


def _probe_rows(cycle: int, step: int | None, ep: Mapping[str, Any]) -> list[tuple]:
    out = []
    for i, e in enumerate(ep.get("probe_kl") or []):
        if not isinstance(e, Mapping):
            continue
        at = e.get("step")
        if isinstance(e.get("mean"), (int, float)):
            out.append((cycle, step, i, at, None, None, float(e["mean"])))
        for h, v in (e.get("by_head") or {}).items():
            if isinstance(v, (int, float)):
                out.append((cycle, step, i, at, None, h, float(v)))
        for ph, v in (e.get("by_phase") or {}).items():
            if isinstance(v, (int, float)):
                out.append((cycle, step, i, at, ph, None, float(v)))
        for ph, hv in (e.get("by_phase_head") or {}).items():
            for h, v in (hv or {}).items() if isinstance(hv, Mapping) else ():
                if isinstance(v, (int, float)):
                    out.append((cycle, step, i, at, ph, h, float(v)))
    return out


class TableBuilder:
    """Per-cycle row caches; tables() assembles them."""

    def __init__(self, allow: tuple[str, ...] = (),
                 fanout: Mapping[str, tuple[str, ...]] | None = None):
        # the game's declared allow globs / fanout (GameHooks.dash)
        self.allow = tuple(allow)
        self.fanout = {g: tuple(d) for g, d in (fanout or {}).items()}
        self._rows: dict[int, dict[str, Any]] = {}

    @property
    def declared(self) -> tuple:
        """What the rows were built with: a builder for another declaration
        must start over (server: a changed GameHooks.dash)."""
        return (self.allow, tuple(sorted(self.fanout.items())))

    def update(self, fold: CycleFold, changed: Iterable[int] | None = None) -> None:
        state = fold.state()
        todo = set(state) if changed is None else set(changed)
        for c in todo:
            if c not in state:
                self._rows.pop(c, None)
            else:
                self._rows[c] = self._cycle_rows(c, state[c])
        for c in set(self._rows) - set(state):
            del self._rows[c]

    def _cycle_rows(self, c: int, slot: Mapping[str, Any]) -> dict[str, Any]:
        r = slot.get("round")
        ep = (slot.get("epochs") or [None])[-1]
        sr, se = _ev_step(r), _ev_step(ep)
        wide: dict[str, float] = {}
        dims: list[tuple] = []
        src_of: dict[str, str] = {}
        for src, ev, st in (("round", r, sr), ("epoch", ep, se)):
            if not ev:
                continue
            for key, d, v in K.normalise(ev, allow=self.allow, fanout=self.fanout):
                if d:
                    dims.append((c, st, src, key, dims_str(d), v))
                    src_of.setdefault(("d", key), src)
                    continue
                if src == "epoch" and key in wide and src_of.get(key) == "round":
                    key = f"learner.{key}"
                wide[key] = v
                src_of[key] = src
        return {"cycle": c, "step": se if se is not None else sr, "step_round": sr,
                "step_epoch": se, "ts_round": (r or {}).get("ts"),
                "ts_epoch": (ep or {}).get("ts"), "round": (r or ep or {}).get("round"),
                "wide": wide, "dims": dims,
                "probe": _probe_rows(c, se, ep) if ep else [],
                "gpu": [(c, g.get("round"), g.get("ts"), g.get("stage"), g.get("dedicated_mb"),
                         g.get("dedicated_max_mb"), g.get("shared_mb"), g.get("shared_max_mb"))
                        for g in slot.get("gpu") or []],
                "sources": {k: s for k, s in src_of.items() if isinstance(k, str)},
                "dim_sources": {k[1]: s for k, s in src_of.items() if isinstance(k, tuple)}}

    def tables(self, fold: CycleFold, labels: Mapping[str, Any] | None = None) -> dict:
        cyc = [self._rows[c] for c in sorted(self._rows)]
        wide_keys = sorted({k for r in cyc for k in r["wide"]})
        cycles: dict[str, list] = {k: [r[k] for r in cyc] for k in
                                   ("cycle", "step", "step_round", "step_epoch", "ts_round",
                                    "ts_epoch", "round")}
        for k in wide_keys:
            cycles[k] = [r["wide"].get(k) for r in cyc]
        dcols = ("cycle", "step", "source", "key", "dims", "value")
        drows = [d for r in cyc for d in r["dims"]]
        pcols = ("cycle", "step", "i", "at", "phase", "head", "value")
        prows = [p for r in cyc for p in r["probe"]]
        gcols = ("cycle", "round", "ts", "stage", "dedicated_mb", "dedicated_max_mb",
                 "shared_mb", "shared_max_mb")
        grows = [g for r in cyc for g in r["gpu"]]
        events = {"name": [], "cycle": [], "step": [], "ts": [], "detail": []}
        for e in fold.timeline:
            if e.get("name") == "cycle_time":
                continue
            events["name"].append(e.get("name"))
            events["cycle"].append((e.get("clocks") or {}).get("cycle", e.get("cycle")))
            events["step"].append(_event_step(e))
            events["ts"].append(e.get("ts"))
            events["detail"].append(_detail(e))
        src: dict[str, str] = {}
        dsrc: dict[str, set] = {}
        for r in cyc:
            src.update(r["sources"])
            for d in r["dims"]:
                dsrc.setdefault(d[3], set()).add(tuple(sorted(parse_dims(d[4]))))
        cat = {"key": [], "source": [], "dims": [], "group": [], "scale": [], "help": [],
               "label": [], "unit": [], "kind": []}   # label / unit / kind: GameHooks.dash
        for k in wide_keys:
            self._cat(cat, k, src.get(k, "round"), [], labels)
        for k in sorted(dsrc):
            names = sorted({n for t in dsrc[k] for n in t})
            src_k = next((r["dim_sources"][k] for r in cyc if k in r["dim_sources"]), "round")
            self._cat(cat, k, src_k, names, labels)
        return {"version": TABLES_VERSION, "cycles": cycles,
                "dims": {c: [r[i] for r in drows] for i, c in enumerate(dcols)},
                "probe_kl": {c: [r[i] for r in prows] for i, c in enumerate(pcols)},
                "events": events, "stages": _stages(fold.timeline),
                "gpu": {c: [r[i] for r in grows] for i, c in enumerate(gcols)},
                "keys": cat}

    @staticmethod
    def _cat(cat: dict, key: str, source: str, dims: list[str],
             labels: Mapping[str, Any] | None) -> None:
        base = key[len("learner."):] if key.startswith("learner.") else key
        cat["key"].append(key)
        cat["source"].append(source)
        cat["dims"].append(dims)
        cat["group"].append(K.group_of(base))
        cat["scale"].append(K.scale_of(base, labels))
        cat["help"].append(K.help_of(base, labels))     # a declared label help wins
        lab = None
        if labels:
            from fnmatch import fnmatchcase
            lab = next((d for g, d in labels.items() if fnmatchcase(base, g)), None)
        get = (lambda k: (lab.get(k) if isinstance(lab, Mapping) else getattr(lab, k, None))
               if lab is not None else None)
        cat["label"].append(get("label") or "")
        cat["unit"].append(get("unit") or "")
        cat["kind"].append(get("kind") or "")


def _stages(timeline: Iterable[Mapping[str, Any]]) -> dict[str, list]:
    """The 'cycle_time' events as columns: the last one of a cycle counts,
    and a rollback drops the cycles it discards (as CycleFold does)."""
    rows: dict[int, Mapping[str, Any]] = {}
    for e in timeline:
        if e.get("name") == "rollback" and isinstance(e.get("to_cycle"), int):
            rows = {c: r for c, r in rows.items() if c < e["to_cycle"]}
        elif e.get("name") == "cycle_time" and isinstance(e.get("cycle"), int):
            rows[e["cycle"]] = e
    cs = sorted(rows)
    return {"cycle": cs, **{k: [rows[c].get(k) for c in cs] for k in ("eval_s", "dash_s")}}


def _event_step(e: Mapping[str, Any]) -> int | None:
    for v in ((e.get("clocks") or {}).get("step"), e.get("to_step"), e.get("ckpt_step"),
              e.get("step")):
        if isinstance(v, int):
            return v
    return None


def _detail(e: Mapping[str, Any]) -> str:
    name = e.get("name")
    if name == "config_change":
        return ", ".join(sorted(d.get("path", "?") for d in e.get("diff") or []
                                if isinstance(d, Mapping)))
    if name == "rollback":
        return f"to cycle {e.get('to_cycle')} (discarded {e.get('discarded_cycles')})"
    if name == "fork":
        p = e.get("parent")
        return f"from {p.get('ckpt_id') if isinstance(p, Mapping) else p}"
    if name == "stage_fail":
        return f"{e.get('stage')} exit {e.get('exit')} {e.get('error') or ''}".strip()
    if name == "segment_start":
        return ", ".join(map(str, e.get("fields") or []))
    return ""


def degenerate_splits(tables: Mapping[str, Any]) -> list[str]:
    """game_diag split fields whose only value is 'None' (a summary_splits
    key its specs never set: the split is one bucket and tells nothing)."""
    vals: dict[str, set[str]] = {}
    d = tables.get("dims") or {}
    for key, ds in zip(d.get("key", []), d.get("dims", [])):
        if not key.startswith("game_diag."):
            continue
        for name, v in parse_dims(ds).items():
            if name != "family":
                vals.setdefault(name, set()).add(v)
    return sorted(n for n, vs in vals.items() if vs == {"None"})


def keyset(tables: Mapping[str, Any]) -> dict[str, list[str]]:
    """{key: dims} of a table set (the golden-tested key set)."""
    cat = tables["keys"]
    return {k: d for k, d in zip(cat["key"], cat["dims"])}


__all__ = ["TableBuilder", "degenerate_splits", "keyset", "dims_str", "parse_dims"]

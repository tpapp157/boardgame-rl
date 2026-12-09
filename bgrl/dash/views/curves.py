"""Curves: free exploration of every logged key.

Payload (GET /api/view/curves/keys?runs=a,b):
  the picker tree: keys grouped by meaning (keys.GROUPS order), each with
  dims (split-by options), scale, source, help, a sparkline (the last
  SPARK_N cycle values of the first selected run that logs it) and an
  "unusual now" z-score (last value vs the run's earlier history; the
  largest |z| over the selected runs and split values). Also the top
  `unusual` keys, the split dims, the x options and the runs' schedules.

Panels:
  curves/chart      ?runs=&key=&x=&split=&value=&sm=   one key x the runs
  curves/schedules  ?runs=&x=                          the schedule ribbon

x (X_OPTIONS): step (default) | games (cumulative games played) |
cycle | wall (hours since the run's first log event) | active (wall hours
with idle gaps > IDLE_GAP_S between log events counted as one typical
gap) | sched:<config path> (the value of a param_schedules /
weight_schedule entry at each point). A fork is stitched onto its parent
when the parent is in scope: the parent's points up to the fork step are
drawn first (parent colour, 40% opacity, series.line fork_x) and the fork's
games / wall / active coordinates are offset by the parent's cumulative
values at the fork. step and cycle continue across a fork by themselves.

Split-by: a key with fan-out dims is drawn one line per value of the split
dim (default: the key's first dim; 'none' = the mean over its dims); rows
that differ in other dims are averaged. ?value=a,b keeps those values.

Smoothing (?sm=<weight in [0, 0.99]>; 0 = off): a debiased EMA
  s_t = w s_{t-1} + (1 - w) y_t,  shown s_t / (1 - w^n)  (n points since reset)
reset at segment starts (segments.json), rollbacks and the fork point.
It is OFF below MIN_SMOOTH_POINTS points and never applied to estimates
(Strength keys, '*_lo' / '*_hi' / CI keys). When on, the raw line stays
faint under the smoothed one. The setting is in the figure's subtitle.
Smoothing happens here, in Python; the page only sends ?sm=.

Schedules: every '<entry>.param_schedules.<p>' and '<entry>.weight_schedule'
in the run's config, evaluated per logged cycle with the config in force
at that cycle (config_history/*.json replaced_at, else config.json); a
param that is plain at that time ('<entry>.params.<p>', '<entry>.weight')
gives its plain value. The epoch clock is approximated as cycle x
learner.epochs_per_cycle. Torch-free; reads only small run files.
"""

from __future__ import annotations

import math
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from bgrl.core.io import read_json
from bgrl.dash import fmt, helptext, scales
from bgrl.dash import keys as K
from bgrl.dash.figures import layout as lay
from bgrl.dash.figures import base, lane, multiples, series
from bgrl.dash.meta import flatten
from bgrl.dash.panels import PanelCtx, empty, panel
from bgrl.dash.tables import parse_dims
from bgrl.dash.views import payload
from bgrl.play.httpcore import HttpError

X_OPTIONS = ("step", "games", "cycle", "wall", "active")
SCHED_PREFIX = "sched:"
IDLE_GAP_S = 1800.0              # a gap between log events above this is idle
MIN_SMOOTH_POINTS = 100          # smoothing is off below this many points
# picker groups whose names do not explain themselves -> help (Self-play,
# Learner, Strength, Throughput, GPU and Other have no icon)
GROUP_HELP = {"Value": "@curves.group.value", "Seating": "@curves.group.seating",
              "Game": "@curves.group.game"}
DEFAULT_SMOOTH = 0.6
SPARK_N = 60
Z_MIN_HISTORY = 5                # "unusual now" needs this many earlier values
Z_CAP = 99.0
UNUSUAL_TOP = 12
RAW_OPACITY = 0.3                # raw line under a smoothed one
_SRC_ORDER = {"round": 0, "epoch": 1}


def _f(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return float(v)
    return None


# ---------------------------------------------------------------------------
# small run files (read-only, cached by mtime)
# ---------------------------------------------------------------------------
_FILE_CACHE: dict[str, tuple[int, Any]] = {}


def _read_cached(path: Path) -> Any:
    try:
        mt = path.stat().st_mtime_ns
    except OSError:
        return None
    hit = _FILE_CACHE.get(str(path))
    if hit and hit[0] == mt:
        return hit[1]
    try:
        data = read_json(path)
    except (OSError, ValueError):
        data = None
    _FILE_CACHE[str(path)] = (mt, data)
    return data


def config_history(meta: Any) -> list[tuple[int, dict[str, Any]]]:
    """[(replaced_at cycle, flat config in force BEFORE it)] in cycle order."""
    path = getattr(meta, "path", None)
    if path is None:
        return []
    d = Path(path) / "config_history"
    out = []
    if d.is_dir():
        for p in sorted(d.glob("*.json")):
            rec = _read_cached(p)
            if not isinstance(rec, Mapping) or not isinstance(rec.get("config"), Mapping):
                continue
            c = (rec.get("replaced_at") or {}).get("cycle")
            if isinstance(c, int):
                out.append((c, flatten(rec["config"])))
    return sorted(out, key=lambda t: t[0])


def segments_of(meta: Any) -> list[dict]:
    path = getattr(meta, "path", None)
    s = _read_cached(Path(path) / "segments.json") if path is not None else None
    return [x for x in s if isinstance(x, Mapping)] if isinstance(s, list) else []


# ---------------------------------------------------------------------------
# x coordinates
# ---------------------------------------------------------------------------
def active_clock(ts: Iterable[float], idle_s: float = IDLE_GAP_S) -> dict[float, float]:
    """{ts: active seconds since the first ts}: gaps between consecutive log
    events above idle_s count as the median of the other gaps (one typical
    step of work), so pauses and outages vanish from the axis."""
    xs = sorted({float(t) for t in ts if _f(t) is not None})
    if not xs:
        return {}
    gaps = [b - a for a, b in zip(xs, xs[1:])]
    busy = [g for g in gaps if g <= idle_s]
    typical = median(busy) if busy else 0.0
    out, acc = {xs[0]: 0.0}, 0.0
    for t, g in zip(xs[1:], gaps):
        acc += g if g <= idle_s else typical
        out[t] = acc
    return out


class RunAxes:
    """Per (cycle, source) coordinates of one run: step, cycle, games
    (cumulative, this round included), wall and active (hours). `offset`
    adds a parent's cumulative games / wall / active (fork stitching)."""

    def __init__(self, tables: Mapping[str, Any], offset: Mapping[str, float] | None = None):
        cyc = tables.get("cycles") or {}
        n = len(cyc.get("cycle") or [])
        col = lambda k: cyc.get(k) or [None] * n            # noqa: E731
        cycles, steps, sr, se = col("cycle"), col("step"), col("step_round"), col("step_epoch")
        tr, te, rounds, games = col("ts_round"), col("ts_epoch"), col("round"), col("games")
        off = {"games": 0.0, "wall": 0.0, "active": 0.0, **(offset or {})}
        all_ts = [t for t in list(tr) + list(te) if _f(t) is not None]
        t0 = min(all_ts) if all_ts else None
        act = active_clock(all_ts)
        self.rows: dict[tuple[int, str], dict[str, float | None]] = {}
        self.order: list[tuple[int, str]] = []
        self.round_of: dict[int, Any] = {}
        self.step_of: dict[int, Any] = {}
        g = 0.0
        for i in range(n):
            c = cycles[i]
            g += _f(games[i]) or 0.0
            self.round_of[c] = rounds[i]
            self.step_of[c] = steps[i]
            for src, st, ts in (("round", sr[i], tr[i]), ("epoch", se[i], te[i])):
                ts = ts if _f(ts) is not None else (te[i] if src == "round" else tr[i])
                st = st if st is not None else steps[i]
                wall = (ts - t0) / 3600.0 if _f(ts) is not None and t0 is not None else None
                a = act.get(float(ts)) / 3600.0 if _f(ts) is not None else None
                self.rows[(c, src)] = {
                    "step": st, "cycle": c, "games": g + off["games"],
                    "wall": None if wall is None else wall + off["wall"],
                    "active": None if a is None else a + off["active"]}
                self.order.append((c, src))

    def at(self, cycle: int, source: str) -> dict[str, float | None]:
        return self.rows.get((cycle, source)) or self.rows.get(
            (cycle, "epoch" if source == "round" else "round")) or {}

    def at_or_before(self, step: int) -> dict[str, float | None]:
        """The last coordinates at a training step <= step ({} if none)."""
        best: dict[str, float | None] = {}
        for k in self.order:                                # time order
            r = self.rows[k]
            if r["step"] is not None and r["step"] <= step:
                best = r
        return best


def parse_x(x: str | None) -> str:
    x = x or "step"
    if x in X_OPTIONS or (x.startswith(SCHED_PREFIX) and len(x) > len(SCHED_PREFIX)):
        return x
    raise HttpError("bad_request", f"x must be one of {', '.join(X_OPTIONS)} or "
                    f"{SCHED_PREFIX}<schedule path>, got {x!r}", {"field": "x"})


# ---------------------------------------------------------------------------
# schedules
# ---------------------------------------------------------------------------
def schedules_of(flat: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """{path: {clock, at, value, label, plain}} of every param_schedules /
    weight_schedule in a flat config. `plain` is the config key holding
    the unscheduled value (params.<p> / weight)."""
    out: dict[str, dict[str, Any]] = {}
    for k, v in flat.items():
        if not k.endswith(".clock"):
            continue
        p = k[:-len(".clock")]
        at, val = flat.get(p + ".at"), flat.get(p + ".value")
        if not (isinstance(at, list) and isinstance(val, list) and at and len(at) == len(val)):
            continue
        parts = p.split(".")
        if len(parts) >= 2 and parts[-2] == "param_schedules":
            entry, name = ".".join(parts[:-2]), parts[-1]
            plain = f"{entry}.params.{name}"
        elif parts[-1] == "weight_schedule":
            entry, name = ".".join(parts[:-1]), "weight"
            plain = f"{entry}.weight"
        else:
            continue
        who = flat.get(f"{entry}.family") or flat.get(f"{entry}.name") or entry
        section = entry.split(".")[1] if entry.count(".") >= 1 else entry
        out[p] = {"clock": str(v), "at": [float(a) for a in at],
                  "value": [float(x) for x in val], "plain": plain,
                  "label": f"{section} {who}: {name}"}
    return out


def schedule_value(s: Mapping[str, Any], t: float) -> float:
    """Piecewise-linear, held flat outside [at0, at-1] (core.config.Schedule)."""
    at, val = s["at"], s["value"]
    if t <= at[0]:
        return val[0]
    if t >= at[-1]:
        return val[-1]
    i = int(np.searchsorted(at, t, side="right"))
    a0, a1, v0, v1 = at[i - 1], at[i], val[i - 1], val[i]
    return v0 + (v1 - v0) * (t - a0) / (a1 - a0)


class RunSchedules:
    """Schedule values of one run per logged cycle, with the config in force
    at that cycle."""

    def __init__(self, meta: Any):
        self.current = dict(getattr(meta, "config", {}) or {})
        self.history = config_history(meta)
        self.paths: dict[str, str] = {}                  # path -> label (any config)
        for _, cfg in self.history + [(None, self.current)]:
            for p, s in schedules_of(cfg).items():
                self.paths.setdefault(p, s["label"])

    def config_at(self, cycle: int) -> dict[str, Any]:
        for c, cfg in self.history:
            if cycle < c:
                return cfg
        return self.current

    def value(self, path: str, cycle: int, step: Any) -> float | None:
        cfg = self.config_at(cycle)
        s = schedules_of(cfg).get(path)
        if s is None:                                     # plain (unscheduled) then
            plain = _plain_key(path)
            return _f(cfg.get(plain)) if plain else None
        clock = s["clock"]
        if clock == "step":
            t = _f(step)
        elif clock == "epoch":
            t = cycle * float(cfg.get("learner.epochs_per_cycle") or 1)
        else:
            t = float(cycle)
        return None if t is None else schedule_value(s, t)


def _plain_key(path: str) -> str | None:
    parts = path.split(".")
    if len(parts) >= 2 and parts[-2] == "param_schedules":
        return ".".join(parts[:-2]) + ".params." + parts[-1]
    if parts[-1] == "weight_schedule":
        return ".".join(parts[:-1]) + ".weight"
    return None


# ---------------------------------------------------------------------------
# key points, split-by
# ---------------------------------------------------------------------------
def _catalogue(tables: Mapping[str, Any], key: str) -> dict[str, Any] | None:
    cat = tables.get("keys") or {}
    ks = cat.get("key") or []
    if key not in ks:
        return None
    i = ks.index(key)
    return {f: cat[f][i] for f in ("key", "source", "dims", "group", "scale", "help")}


_DIMS_INDEX: dict[int, tuple[Any, dict]] = {}


def _dims_index(tables: Mapping[str, Any]) -> dict[str, list[tuple]]:
    """{key: [(cycle, source, dims, value)]} of the long dims table, built
    once per tables object (the server replaces the dict when it changes;
    the cache holds the dict so its id is not reused)."""
    hit = _DIMS_INDEX.get(id(tables))
    if hit is not None and hit[0] is tables:
        return hit[1]
    d = tables.get("dims") or {}
    idx: dict[str, list[tuple]] = {}
    for k, c, s, ds, v in zip(d.get("key", []), d.get("cycle", []), d.get("source", []),
                              d.get("dims", []), d.get("value", [])):
        idx.setdefault(k, []).append((c, s, ds, v))
    if len(_DIMS_INDEX) > 64:
        _DIMS_INDEX.clear()
    _DIMS_INDEX[id(tables)] = (tables, idx)
    return idx


def key_points(tables: Mapping[str, Any], key: str, split: str | None = None
               ) -> dict[str, list[tuple[int, str, float]]]:
    """{split value ('' when not split): [(cycle, source, value)]} in time
    order. Rows of a dims key that differ in other dims are averaged."""
    entry = _catalogue(tables, key)
    if entry is None:
        return {}
    if not entry["dims"]:
        cyc = tables.get("cycles") or {}
        vals = cyc.get(key) or []
        src = entry["source"]
        return {"": [(c, src, float(v)) for c, v in zip(cyc.get("cycle") or [], vals)
                     if _f(v) is not None]}
    acc: dict[tuple[str, int, str], list[float]] = {}
    for c, s, ds, v in _dims_index(tables).get(key, ()):
        if _f(v) is None:
            continue
        sv = parse_dims(ds).get(split, "?") if split else ""
        acc.setdefault((sv, c, s), []).append(float(v))
    out: dict[str, list[tuple[int, str, float]]] = {}
    for (sv, c, s), vs in sorted(acc.items(), key=lambda t: (t[0][0], t[0][1],
                                                             _SRC_ORDER.get(t[0][2], 2))):
        out.setdefault(sv, []).append((c, s, sum(vs) / len(vs)))
    return out


def _split_of(entry: Mapping[str, Any], split: str | None) -> tuple[str | None, str]:
    """(split dim or None, note)."""
    dims = list(entry.get("dims") or [])
    if not dims:
        return None, ""
    if split == "none":
        return None, f"mean over {', '.join(dims)}"
    if split in dims:
        rest = [x for x in dims if x != split]
        return split, (f"mean over {', '.join(rest)}" if rest else "")
    rest = dims[1:]
    return dims[0], (f"mean over {', '.join(rest)}" if rest else "")


def no_smooth_key(entry: Mapping[str, Any]) -> bool:
    """Estimates (with a CI, or strength) are never smoothed."""
    k = entry["key"]
    return (entry.get("group") == "Strength" or str(entry.get("scale", "")).startswith("elo")
            or k.endswith(("_lo", "_hi", ".lo", ".hi", ".ci", "_ci")))


# ---------------------------------------------------------------------------
# smoothing
# ---------------------------------------------------------------------------
def ema(y: Sequence[float], weight: float, resets: Iterable[int] = ()) -> np.ndarray:
    """Debiased EMA: s = w s + (1 - w) y, shown s / (1 - w^n), n = finite
    points since the last reset; s and n restart at each index in resets.
    Non-finite y stay NaN and do not advance the average."""
    ya = np.asarray(y, np.float64)
    out = np.full(len(ya), np.nan)
    rs = set(int(i) for i in resets)
    s, n = 0.0, 0
    for i, v in enumerate(ya):
        if i in rs:
            s, n = 0.0, 0
        if not math.isfinite(v):
            continue
        n += 1
        s = weight * s + (1.0 - weight) * v
        out[i] = s / (1.0 - weight ** n) if weight > 0 else v
    return out


def reset_cycles(tables: Mapping[str, Any], meta: Any) -> set[int]:
    """Cycles at which the EMA restarts: the first cycle of every config
    segment after the first, and the first cycle after each rollback."""
    cyc = tables.get("cycles") or {}
    cycles, rounds, steps = cyc.get("cycle") or [], cyc.get("round") or [], cyc.get("step") or []
    out: set[int] = set()
    for seg in segments_of(meta)[1:]:
        r = seg.get("started_round")
        if isinstance(r, int):
            c = next((c for c, rr in zip(cycles, rounds) if isinstance(rr, int) and rr >= r),
                     None)
            if c is not None:
                out.add(c)
    ev = tables.get("events") or {}
    for name, step in zip(ev.get("name", []), ev.get("step", [])):
        if name == "rollback" and isinstance(step, int):
            c = next((c for c, s in zip(cycles, steps) if isinstance(s, int) and s > step), None)
            if c is not None:
                out.add(c)
    return out


# ---------------------------------------------------------------------------
# "unusual now"
# ---------------------------------------------------------------------------
def unusual_z(values: Sequence[float]) -> float | None:
    """z of the last value vs the earlier ones (mean, sample sd); None with
    fewer than Z_MIN_HISTORY earlier values; +-Z_CAP for a jump off a flat
    history."""
    v = [float(x) for x in values if _f(x) is not None]
    if len(v) < Z_MIN_HISTORY + 1:
        return None
    hist, last = np.asarray(v[:-1]), v[-1]
    mu, sd = float(hist.mean()), float(hist.std(ddof=1))
    d = last - mu
    if sd <= 1e-12 * max(1.0, abs(mu)):
        return 0.0 if abs(d) <= 1e-12 * max(1.0, abs(mu)) else math.copysign(Z_CAP, d)
    return max(-Z_CAP, min(Z_CAP, d / sd))


def _cycle_series(pts: Sequence[tuple[int, str, float]]) -> list[float]:
    """One value per cycle (mean over sources, e.g. round + epoch)."""
    by: dict[int, list[float]] = {}
    for c, _, v in pts:
        by.setdefault(c, []).append(v)
    return [sum(by[c]) / len(by[c]) for c in sorted(by)]


def picker_label(e: dict[str, Any]) -> dict[str, Any]:
    """Picker-row fields: label = the help text's first
    sentence in sentence case ('' without help: the row shows the key
    only); no_smooth = an estimate the EMA never touches; smooth_ok = the
    chart of this key can be smoothed at all (not an estimate and some
    series has MIN_SMOOTH_POINTS points)."""
    h = str(e.get("help") or "")
    # a family's generic text (a game_diag key the game did not describe)
    # names no key: the row shows the key alone
    h = "" if helptext.is_generic(h) else h.split(". ")[0].strip().rstrip(".")
    e["label"] = (h[:1].upper() + h[1:]) if h else ""
    e["no_smooth"] = no_smooth_key(e)
    e["smooth_ok"] = not e["no_smooth"] and int(e.get("n_max") or 0) >= MIN_SMOOTH_POINTS
    return e


def picker(tables_by_run: Mapping[str, Mapping[str, Any]], label: Any = None) -> dict[str, Any]:
    """The picker tree over runs (in order): see the module doc. label(dim,
    value) names a split value (default: decl.split_label without a
    declaration)."""
    if label is None:
        from bgrl.dash.decl import split_label
        label = split_label
    entries: dict[str, dict[str, Any]] = {}
    for run, t in tables_by_run.items():
        cat = (t or {}).get("keys") or {}
        for i, k in enumerate(cat.get("key") or []):
            e = entries.get(k)
            if e is None:
                e = entries[k] = {"key": k, "source": cat["source"][i], "dims": cat["dims"][i],
                                  "group": cat["group"][i], "scale": cat["scale"][i],
                                  "help": cat["help"][i], "runs": [], "spark": [],
                                  "z": None, "z_run": None, "z_split": "", "last": "",
                                  "constant": True, "_points": 0, "n_max": 0}
            e["runs"].append(run)
            dims = list(cat["dims"][i] or [])
            groups = key_points(t, k, dims[0] if dims else None)
            if not e["spark"]:
                merged = [p for pts in groups.values() for p in pts]
                ser = _cycle_series(merged)
                e["spark"] = [round(x, 6) for x in ser[-SPARK_N:]]
                e["last"] = fmt.num(ser[-1]) if ser else ""
            for sv, pts in groups.items():
                ser = _cycle_series(pts)
                e["_points"] += len(ser)
                e["n_max"] = max(e["n_max"], len(ser))    # the longest series
                # constant: every run's every split series is flat
                if ser and lay.tight_range(ser) is None:
                    e["constant"] = False
                z = unusual_z(ser)
                if z is not None and (e["z"] is None or abs(z) > abs(e["z"])):
                    e["z"], e["z_run"] = round(z, 3), run
                    e["z_split"] = label(dims[0], sv) if dims else ""
    for e in entries.values():
        e["constant"] = bool(e["constant"] and e.pop("_points"))
        picker_label(e)
        e.pop("_points", None)
    order = {g: i for i, g in enumerate(K.GROUPS)}
    groups: dict[str, list] = {}
    for e in sorted(entries.values(), key=lambda e: e["key"]):
        groups.setdefault(e["group"], []).append(e)
    tree = [{"group": g, "keys": groups[g], "help": GROUP_HELP.get(g),
             "n_constant": sum(1 for e in groups[g] if e["constant"])}
            for g in sorted(groups, key=lambda g: order.get(g, len(order)))]
    ranked = sorted((e for e in entries.values() if e["z"] is not None
                     and not e["constant"]),
                    key=lambda e: -abs(e["z"]))
    dims = sorted({d for e in entries.values() for d in e["dims"] or []})
    return {"groups": tree, "unusual": [e["key"] for e in ranked[:UNUSUAL_TOP]],
            "dims": dims, "n_keys": len(entries)}


def split_namer(ctx: PanelCtx) -> Any:
    """(dim, value) -> the value's reader name through the first selected
    run's declaration (decl.split_label), never the raw 'family=5p'."""
    from bgrl.dash import decl as D
    return D.split_namer(ctx.views, ctx.runs)


@payload("curves", "keys")
def keys_payload(ctx: PanelCtx) -> dict:
    out = picker({r: ctx.views[r].tables or {} for r in ctx.runs}, label=split_namer(ctx))
    scheds: dict[str, dict] = {}
    for r in ctx.runs:
        for p, label in RunSchedules(ctx.views[r].meta).paths.items():
            scheds.setdefault(p, {"path": p, "label": label, "runs": []})["runs"].append(r)
    out["schedules"] = sorted(scheds.values(), key=lambda s: s["label"])
    out["x_options"] = list(X_OPTIONS) + [SCHED_PREFIX + p for p in sorted(scheds)]
    out["runs"] = list(ctx.runs)
    out["min_smooth_points"] = MIN_SMOOTH_POINTS
    out["default_smooth"] = DEFAULT_SMOOTH
    return out


# ---------------------------------------------------------------------------
# the chart
# ---------------------------------------------------------------------------
def _parent_view(ctx: PanelCtx, run: str) -> Any:
    meta = ctx.views[run].meta
    parent = getattr(meta, "parent_run", None)
    if not parent or getattr(meta, "fork_step", None) is None:
        return None
    if parent in ctx.views:
        return ctx.views[parent]
    app = ctx.app
    if app is not None and parent in app.metas():
        return app.view(parent)
    return None


def title_of(key: str) -> str:
    """A chart title for a metric key: its help text up to the first '. '
    (the "good: ..." advice stays in the picker tooltip), sentence case;
    the key itself when there is no help."""
    h = K.help_of(key)
    h = "" if helptext.is_generic(h) else h.split(". ")[0].strip().rstrip(".")
    return (h[:1].upper() + h[1:]) if h else key


def _x_title(x: str, labels: Mapping[str, str]) -> tuple[str, str | None]:
    if x.startswith(SCHED_PREFIX):
        p = x[len(SCHED_PREFIX):]
        return "sched", labels.get(p, p)
    return x, None


class _Series:
    """One drawn line: prefix (parent) points then the run's own."""

    def __init__(self) -> None:
        self.x: list[float] = []
        self.y: list[float] = []
        self.cd: list[list[str]] = []
        self.resets: list[int] = []
        self.n_prefix = 0


def _coords(axes: RunAxes, sched: RunSchedules | None, x: str, c: int, src: str
            ) -> tuple[float | None, dict]:
    co = axes.at(c, src)
    if x.startswith(SCHED_PREFIX):
        xv = sched.value(x[len(SCHED_PREFIX):], c, co.get("step")) if sched else None
    else:
        xv = co.get(x)
    return xv, co


def _cd(key_val: float, sm: float | None, co: Mapping[str, Any], sv: str) -> list[str]:
    row = [fmt.num(key_val)] + ([fmt.num(sm)] if sm is not None else [])
    row += [fmt.step(co.get("step")), str(co.get("cycle", "")), fmt.count(co.get("games")),
            fmt.dur(co["wall"] * 3600.0) if co.get("wall") is not None else fmt.MISSING]
    return row + ([sv] if sv else [])


def chart(ctx: PanelCtx) -> dict:
    key = ctx.p("key")
    if not key:
        raise HttpError("bad_request", "curves/chart needs ?key=", {"field": "key"})
    x = parse_x(ctx.p("x", "step"))
    try:
        sm = float(ctx.p("sm", "0"))
    except ValueError:
        raise HttpError("bad_request", "sm must be a number in [0, 0.99]",
                        {"field": "sm"}) from None
    if not 0.0 <= sm <= 0.99:
        raise HttpError("bad_request", "sm must be in [0, 0.99]", {"field": "sm"})
    keep = {v for v in (ctx.p("value", "") or "").split(",") if v}
    entry = next((e for e in (_catalogue(ctx.views[r].tables or {}, key) for r in ctx.runs)
                  if e), None)
    xq = x if not x.startswith(SCHED_PREFIX) else "sched"
    if entry is None:
        return empty(f"no run in the selection logs '{key}'",
                     "pick another key from the picker", x=xq)
    split, split_note = _split_of(entry, ctx.p("split"))
    labels: dict[str, str] = {}
    lines: list[tuple[str, str, _Series, str | None]] = []     # run, split value, series, parent
    notes: list[str] = []
    for run in ctx.runs:
        v = ctx.views[run]
        t = v.tables or {}
        if _catalogue(t, key) is None:
            continue
        meta = v.meta
        sched = RunSchedules(meta) if x.startswith(SCHED_PREFIX) else None
        if sched:
            labels.update(sched.paths)
        pv = _parent_view(ctx, run) if not x.startswith(SCHED_PREFIX) else None
        fork_step = getattr(meta, "fork_step", None)
        offset, p_axes = None, None
        if pv is not None and pv.tables:
            p_axes = RunAxes(pv.tables)
            at = p_axes.at_or_before(fork_step)
            offset = {k: at.get(k) or 0.0 for k in ("games", "wall", "active")}
        elif fork_step is not None and x in ("games", "wall", "active"):
            notes.append(f"{run}: parent {getattr(meta, 'parent_run', '?')} not in scope, "
                         f"{x} counted from the fork")
        axes = RunAxes(t, offset)
        resets = reset_cycles(t, meta)
        groups = key_points(t, key, split)
        # the parent drawn as a run of its own: offsets only, no second copy
        own_line = getattr(meta, "parent_run", None) in ctx.runs
        pgroups = key_points(pv.tables, key, split) if p_axes is not None and \
            not own_line else {}
        for sv in sorted(groups):
            if keep and sv not in keep:
                continue
            s = _Series()
            for c, src, val in pgroups.get(sv, []):
                co = p_axes.at(c, src)
                if co.get("step") is None or co["step"] > fork_step:
                    continue
                xv = co.get(x)
                if xv is None:
                    continue
                s.x.append(xv)
                s.y.append(val)
                s.cd.append(co)
            s.n_prefix = len(s.x)
            s.resets = [s.n_prefix] if s.n_prefix else []
            last_c = None
            for c, src, val in groups[sv]:
                xv, co = _coords(axes, sched, x, c, src)
                if xv is None:
                    continue
                # restart after a reset cycle in (previous point, this point]
                if last_c is not None and any(last_c < r <= c for r in resets):
                    s.resets.append(len(s.x))
                last_c = c
                s.x.append(xv)
                s.y.append(val)
                s.cd.append(co)
            if len(s.x) > s.n_prefix:
                lines.append((run, sv, s, getattr(meta, "parent_run", None)
                              if s.n_prefix else None))
    if not lines:
        why = f"no run in the selection logs '{key}'"
        if x.startswith(SCHED_PREFIX):
            why = f"no selected run has the schedule {x[len(SCHED_PREFIX):]}"
        return empty(why, "pick another key or x axis", x=xq)

    banned = no_smooth_key(entry)
    n_max = max(len(s.x) for _, _, s, _ in lines)
    smooth_on = sm > 0 and not banned and n_max >= MIN_SMOOTH_POINTS
    if sm <= 0:
        sub = "smoothing off"
    elif banned:
        sub = "not smoothed: an estimate"
    elif not smooth_on:
        sub = f"smoothing off: fewer than {MIN_SMOOTH_POINTS} points"
    else:
        sub = (f"EMA {sm:g} (debiased; reset at segments, forks, rollbacks; "
               f"raw line faint)")
    split_vals = sorted({sv for _, sv, _, _ in lines})
    vlabel = split_namer(ctx)
    bits = [sub]
    if split:
        bits.append(f"split by {split}")
    if split_note:
        bits.append(split_note)
    bits += notes
    xk, x_title = _x_title(x, labels)
    # title = the key's help label, the raw key as a small subtitle; no y
    # title repeating it
    label = title_of(key)
    sub_line = " · ".join([key] + bits) if label != key else " · ".join(bits)
    rows = [key] + (["EMA"] if smooth_on else []) + ["step", "cycle", "games", "wall"] + \
        ([split] if split else [])
    # a split shares the chart with dash = value for <= 3 values, else one
    # small multiple per value, value first in its title
    facets = bool(split) and lay.needs_facets(split_vals)
    xr = None if x.startswith(SCHED_PREFIX) else page_x_range(ctx, x)
    gutter = page_gutter(ctx)

    def one(sel: Sequence[tuple]) -> dict:
        f = base.figure(x=xk, x_title=x_title, y_title="", uirevision="")
        if facets:                       # labels placed by combine, at the facet's height
            f["meta"]["defer_labels"] = True
            f["meta"]["plot_px"] = multiples.panel_plot_px(FACET_H)
        if xr:
            f["layout"]["xaxis"]["range"] = xr
        dmap = lay.dash_map({sv for _, sv, _, _ in sel}) if split and not facets else {}
        _draw(ctx, f, sel, entry, split, dmap, smooth_on, sm, rows, vlabel)
        lay.key_dashes(f, dmap, split or "", label=lambda v: vlabel(split, v))
        return base.finalize(f, ctx.styles, header=label)

    if facets:
        figs = [one([ln for ln in lines if ln[1] == sv]) for sv in split_vals]
        fig = multiples.combine(figs, titles=[vlabel(split, sv) for sv in split_vals],
                                panel_height=FACET_H)
        fig["layout"]["margin"]["t"] += 60          # the chart title + subtitle above
        fig["meta"]["size"]["chrome_h"] += 60
    else:
        fig = one(lines)
        fig["layout"]["margin"] = {**(fig["layout"].get("margin") or {}), "t": 56}
    fig["layout"]["title"] = {"text": f"{label}<br><sup>{sub_line}</sup>",
                              "x": 0, "xanchor": "left"}
    # every chart of the page: the same plot-area left edge, gutter and x
    # range, so stacked charts align
    m = fig["layout"].setdefault("margin", {})
    m["l"] = PAGE_MARGIN_L
    m["r"] = max(int(m.get("r") or 0), gutter)
    fig["layout"]["yaxis"]["automargin"] = False
    fig["meta"]["title"] = label
    fig["meta"]["smooth"] = {"weight": sm, "on": smooth_on, "banned": banned,
                             "min_points": MIN_SMOOTH_POINTS}
    fig["meta"]["key"] = key
    fig["meta"]["split"] = split
    fig["meta"]["x_range"] = xr
    if not x.startswith(SCHED_PREFIX):           # the event lane row
        lane.attach(fig, ctx, xk, place=lane_place(ctx, x))
    return fig


def lane_place(ctx: PanelCtx, x: str) -> Any:
    """Where an event of a run sits on a games / wall / active x: the
    coordinates of the last logged cycle at or before its step (else of its
    cycle), with the fork offsets of page_x_range. None for step / cycle
    (figures.lane places those itself)."""
    if x in ("step", "cycle"):
        return None
    axes: dict[str, RunAxes] = {}
    for run in ctx.runs:
        v = ctx.views[run]
        pv = _parent_view(ctx, run)
        offset = None
        if pv is not None and pv.tables:
            at = RunAxes(pv.tables).at_or_before(getattr(v.meta, "fork_step", None) or 0)
            offset = {k: at.get(k) or 0.0 for k in ("games", "wall", "active")}
        axes[run] = RunAxes(v.tables or {}, offset)

    def place(run: str, cycle: Any, step: Any) -> Any:
        a = axes.get(run)
        if a is None:
            return None
        co = a.at_or_before(step) if isinstance(step, int) else \
            (a.at(cycle, "round") if isinstance(cycle, int) else {})
        return co.get(x)
    return place


FACET_H = 140                    # a split value's small multiple
PAGE_MARGIN_L = 64                # one plot-area left edge for every chart of the page


def page_gutter(ctx: PanelCtx) -> int:
    """The right gutter of every Curves chart of a page: room for the
    longest run end label (an end label is only the run), so stacked
    charts share one plot width."""
    return lay.gutter_for(ctx.runs) if len(ctx.runs) > 1 else 16


def page_x_range(ctx: PanelCtx, x: str) -> list[float] | None:
    """One x range for every chart of the page: every logged coordinate of
    the selected runs (fork offsets and stitched parent prefixes included),
    whatever key each chart draws."""
    xs: list[float] = []
    for run in ctx.runs:
        v = ctx.views[run]
        meta = v.meta
        pv = _parent_view(ctx, run)
        offset = None
        fork_step = getattr(meta, "fork_step", None)
        if pv is not None and pv.tables:
            p_axes = RunAxes(pv.tables)
            at = p_axes.at_or_before(fork_step)
            offset = {k: at.get(k) or 0.0 for k in ("games", "wall", "active")}
            if getattr(meta, "parent_run", None) not in ctx.runs:
                xs += [r.get(x) for r in p_axes.rows.values()
                       if r.get("step") is not None and r["step"] <= fork_step]
        xs += [r.get(x) for r in RunAxes(v.tables or {}, offset).rows.values()]
    return lay.pad_range(xs)


def _draw(ctx: PanelCtx, fig: dict, lines: Sequence[tuple], entry: Mapping[str, Any],
          split: str | None, dmap: Mapping[str, str], smooth_on: bool, sm: float,
          rows: list[str], vlabel: Any = None) -> None:
    vlabel = vlabel or split_namer(ctx)
    for run, sv, s, parent in lines:
        st = ctx.styles[run]
        name = f"{run} · {vlabel(split, sv)}" if split else run
        dash = dmap.get(sv, "solid")
        fork_x = s.x[s.n_prefix - 1] if s.n_prefix else None
        pcol = ctx.styles[parent].colour if parent and parent in ctx.styles else None
        sm_y = ema(s.y, sm, s.resets) if smooth_on else None
        cd = [_cd(s.y[i], None if sm_y is None else sm_y[i], s.cd[i], sv)
              for i in range(len(s.x))]
        n0 = len(fig["data"])
        if smooth_on:
            series.line(fig, style=st, x=s.x, y=s.y, name=name, scale=entry["scale"],
                        fork_x=fork_x, parent_colour=pcol)
            for tr in fig["data"][n0:]:
                tr["opacity"] = RAW_OPACITY * (tr.get("opacity") or 1.0)
                tr["showlegend"] = False
                tr["hoverinfo"] = "skip"
                tr["line"]["dash"] = dash
                tr["meta"].update(role="raw", no_smooth=True)
            n0 = len(fig["data"])
            series.line(fig, style=st, x=s.x, y=sm_y, name=name, scale=entry["scale"],
                        hover_rows=rows, customdata=cd, fork_x=fork_x, parent_colour=pcol)
        else:
            series.line(fig, style=st, x=s.x, y=s.y, name=name, scale=entry["scale"],
                        hover_rows=rows, customdata=cd, fork_x=fork_x, parent_colour=pcol)
        for tr in fig["data"][n0:]:
            tr["line"]["dash"] = dash
            if smooth_on:
                tr["meta"]["no_smooth"] = True            # already smoothed here
            tr["meta"]["split"] = sv


@panel("curves", "chart")
def chart_panel(ctx: PanelCtx) -> dict:
    return chart(ctx)


# ---------------------------------------------------------------------------
# the schedule ribbon
# ---------------------------------------------------------------------------
@panel("curves", "schedules")
def schedules_panel(ctx: PanelCtx) -> dict:
    x = parse_x(ctx.p("x", "step"))
    if x.startswith(SCHED_PREFIX):
        return empty("the x axis is a schedule itself", "pick a time x axis for the ribbon",
                     x="sched")
    per_run = {r: RunSchedules(ctx.views[r].meta) for r in ctx.runs}
    paths: dict[str, str] = {}
    for rs in per_run.values():
        for p, lab in rs.paths.items():
            paths.setdefault(p, lab)
    if not paths:
        return empty("no param_schedules or weight_schedule in the selected runs' configs",
                     "a schedule ribbon appears when a config schedules a parameter", x=x)
    figs, titles = [], []
    for p in sorted(paths, key=lambda q: paths[q]):
        f = base.figure(x=x, scale=scales.key("schedule:" + p))
        f["layout"]["annotations"].append({         # label inside the short panel
            "xref": "paper", "x": 0, "yref": "paper", "y": 1, "xanchor": "left",
            "yanchor": "bottom", "text": paths[p], "showarrow": False})
        for run in ctx.runs:
            rs = per_run[run]
            t = ctx.views[run].tables or {}
            pv = _parent_view(ctx, run)
            offset = None
            if pv is not None and pv.tables:
                at = RunAxes(pv.tables).at_or_before(ctx.views[run].meta.fork_step)
                offset = {k: at.get(k) or 0.0 for k in ("games", "wall", "active")}
            axes = RunAxes(t, offset)
            xs, ys, cd = [], [], []
            for c, src in axes.order:
                if src != "round":
                    continue
                co = axes.at(c, src)
                val = rs.value(p, c, co.get("step"))
                if val is None or co.get(x) is None:
                    continue
                xs.append(co[x])
                ys.append(val)
                cd.append([fmt.num(val), fmt.step(co.get("step")), str(c)])
            if xs:
                series.line(f, style=ctx.styles[run], x=xs, y=ys,
                            scale=scales.key("schedule:" + p),
                            hover_rows=[paths[p], "step", "cycle"], customdata=cd)
                f["data"][-1]["meta"]["no_smooth"] = True
        if f["data"]:
            figs.append(base.finalize(f, ctx.styles))
            titles.append(paths[p])
    if not figs:
        return empty("the scheduled parameters have no logged cycles yet", x=x)
    out = multiples.combine(figs, titles=[""] * len(figs), panel_height=90, cols=1)
    out["layout"]["title"] = {"text": "Schedules (value in force per logged cycle)",
                              "x": 0, "xanchor": "left"}
    out["layout"]["margin"]["t"] = 56
    # aligned with the charts above it: same x range, plot edges
    xr = page_x_range(ctx, x)
    if xr:
        out["layout"]["xaxis"]["range"] = xr
    out["layout"]["margin"]["l"] = PAGE_MARGIN_L
    out["layout"]["margin"]["r"] = max(out["layout"]["margin"]["r"], page_gutter(ctx))
    out["meta"]["schedules"] = [{"path": p, "label": paths[p]} for p in sorted(paths)]
    out["meta"]["x_range"] = xr
    return out


__all__ = ["X_OPTIONS", "MIN_SMOOTH_POINTS", "IDLE_GAP_S", "RunAxes", "RunSchedules",
           "active_clock", "schedules_of", "schedule_value", "key_points", "ema",
           "reset_cycles", "unusual_z", "picker", "chart", "parse_x", "no_smooth_key", "title_of"]

"""Cycle report, alarms and the "what to read" footer.

Everything is materialised from logs/metrics.jsonl: round events
(self-play), epoch events (learner), 'gpu' events (the driver's GpuMonitor),
'config_change' events and 'alarm' events (written here).

  cycle_table(metrics_path, since_cycle, game_columns)
      one row per cycle: framework columns + the game's
      hooks.cycle_report_columns [(key, fmt)] read from the round's
      game_diag; when a round has > 1 spec family, one sub-row per family
  cycle_alarms(...)  cfg.report.alarms {column: [op, threshold]} over the
      cycle's row, plus the always-on ones: abandoned games > 0, every
      learner alarm of the cycle's epochs (nn.metrics), shortfall-ladder
      rungs taken (the learner's fallbacks when rows are short)
  cycle_report(...)  the text the driver prints after each cycle: the config
      diff recorded before it, the table, the alarms: in full at
      onset, one short line while on and when cleared (each logged every
      cycle as event 'alarm')
  footer(...)        "what to read", generated from the alarms that fired

Framework columns (key -> meaning):
  cyc round games  res (resolved %)  trunc (truncated share of games)
  rows (usable rows)  cover (window coverage, median)  pres (lifetime value
  presentations per seat-game, estimate)  kl (epoch-end probe KL)  r05 r95
  (pi/mu ratio quantiles)  entF (entropy-floor breaches)  gpu_shared_mb
  loss (median loss parts, free text at the end)
Not in the table, but usable in report.alarms: abandoned, ep_games (games the
epoch drew from), disc (share of eligible learner rows no draw took); the
last two are printed for the reported cycle by draw_line(). With
learner.balance on, balance_lines() adds one line per kind of decision.
Torch-free.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from bgrl.core import metrics
from bgrl.runtime.configchange import format_diff

# (key, header, width, format)
FRAMEWORK_COLUMNS: tuple[tuple[str, str, int, str], ...] = (
    ("cyc", "cyc", 4, "d"),
    ("round", "round", 6, "d"),
    ("games", "games", 7, "d"),
    ("res", "res%", 6, ".1f"),
    ("trunc", "trunc", 7, ".3f"),
    ("rows", "rows", 8, "d"),
    ("cover", "cover", 7, ".3f"),
    ("pres", "pres", 6, ".2f"),
    ("kl", "kl", 8, ".4f"),
    ("r05", "r05", 6, ".3f"),
    ("r95", "r95", 6, ".3f"),
    ("entF", "entF", 5, "d"),
    ("gpu_shared_mb", "shMB", 7, ".0f"),
)
_OPS: dict[str, Callable[[float, float], bool]] = {
    ">": lambda v, t: v > t, ">=": lambda v, t: v >= t,
    "<": lambda v, t: v < t, "<=": lambda v, t: v <= t}

# what to read when an alarm fires (footer); key: alarm name prefix
_READ_HINTS = {
    "abandoned": "crash dumps in crash_logs/ (open with bgrl-play --load); MUST be 0",
    "shortfall": "the round summaries: self-play supplied fewer rows/games than the learner "
                 "needs (raise target_rows / min_games or check truncation)",
    "probe_kl_max": "the train log's probe KL trajectory: the policy moved far from its "
                    "snapshot in one epoch (lower lr, or kl_stop)",
    "ratio": "the train log's pi/mu quantiles: the learner trains off-policy (stale or "
             "tempered rows)",
    "entropy": "entropy by phase in the epoch event: a phase is collapsing",
    "token_std": "metrics.tokens in the epoch event: the trunk made the tokens of this set "
                 "identical, so a pointer head on it cannot tell its options apart",
    "gpu": "shared GPU memory: the GPU spills into system RAM (lower "
           "train.memory_fraction / server batch, or stop the other GPU job)",
}


# ----------------------------------------------------------------------------
# reading
# ----------------------------------------------------------------------------
def read_events(metrics_path: str | Path) -> list[dict]:
    """Every parseable line of metrics.jsonl (a torn last line is skipped)."""
    try:
        text = Path(metrics_path).read_text(encoding="utf-8")
    except OSError:
        return []
    out = []
    for line in text.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if isinstance(ev, dict):
            out.append(ev)
    return out


def _round_cycle(ev: Mapping) -> int | None:
    c = (ev.get("clocks") or {}).get("cycle", ev.get("cycle"))
    return int(c) if isinstance(c, (int, float)) and not isinstance(c, bool) else None


def _int(x: Any) -> int | None:
    return x if isinstance(x, int) and not isinstance(x, bool) else None


def event_digest(ev: Mapping) -> str:
    """Content digest of one event (identical lines -> same digest)."""
    blob = json.dumps(ev, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.blake2b(blob.encode("utf-8"), digest_size=10).hexdigest()


_SLOT_KEYS = ("round", "epochs", "gpu", "eval")      # what collect() returns per cycle


class CycleFold:
    """Incremental fold of metrics.jsonl events into per-cycle slots.
    The cycle report (collect) and the dashboard collector share it, so
    rollback / re-run semantics live here once.

    feed(events) may be called any number of times with consecutive chunks
    of the log; the result equals one feed of the whole log. Per cycle
    (cycles >= since_cycle):
      round    the last round event (clocks.cycle)
      epochs   the epoch events of the cycle's latest run: an epoch whose
               'round' differs from the previous epoch's starts over (a
               re-run cycle after a failed stage)
      gpu      every 'gpu' event
      eval     the last mini-eval event (study 'mini')
      evals    every other eval event carrying a cycle
      alarms   every 'alarm' event carrying a cycle
    A 'rollback' event drops every slot >= its to_cycle collected so far
    (the re-run cycles that follow replace them; runtime.rollback). --fresh
    moves the run dir away (runtime.run), so a new log starts a new fold.
    Every other event (fresh, resume, fork, config_change, segment_start,
    paused, code_change, stage_fail, rollback, cycle-less alarm / eval) is
    appended to `timeline` in log order, unfiltered.
    Exactly repeated lines (same content digest) are dropped once seen
    (`duplicates` counts them): a re-appended or merged log stays correct.

    snapshot() / restore() persist the fold as JSON so a reader can resume
    at a byte offset without re-reading the log. For incremental
    persistence (the dashboard collector), track() starts
    recording what feed() touches and delta() returns only that (the
    changed / dropped cycles, new timeline events, new digests);
    apply_delta() of every delta in order onto CycleFold() -- or onto a
    restored snapshot -- reproduces the fold exactly. A snapshot is itself
    a valid delta from an empty fold. Torch-free."""

    VERSION = 1

    def __init__(self, since_cycle: int = 0):
        self.since_cycle = int(since_cycle)
        self._cyc: dict[int, dict] = {}
        self.timeline: list[dict] = []
        self._seen: set[str] = set()
        self.events = 0          # events folded (after dedupe)
        self.duplicates = 0
        self._dirty: set[int] | None = None      # tracking off (track() turns it on)
        self._new_seen: list[str] = []
        self._tl_mark = 0

    # ---- folding -----------------------------------------------------------
    def _slot(self, c: int) -> dict:
        return self._cyc.setdefault(c, {"round": None, "epochs": [], "gpu": [], "eval": None,
                                        "evals": [], "alarms": []})

    def feed(self, events: Iterable[Mapping]) -> set[int]:
        """Fold more events; returns the cycles added, changed or dropped."""
        changed: set[int] = set()
        since = self.since_cycle
        for ev in events:
            if not isinstance(ev, Mapping):
                continue
            d = event_digest(ev)
            if d in self._seen:
                self.duplicates += 1
                continue
            self._seen.add(d)
            if self._dirty is not None:
                self._new_seen.append(d)
            self.events += 1
            kind, name = ev.get("kind"), ev.get("name")
            if kind == "round":
                c = _round_cycle(ev)
                if c is not None and c >= since:
                    self._slot(c)["round"] = ev
                    changed.add(c)
                continue
            if kind == "epoch":
                c = _int(ev.get("cycle"))
                if c is not None and c >= since:
                    s = self._slot(c)
                    if s["epochs"] and ev.get("round") != s["epochs"][-1].get("round"):
                        s["epochs"] = []
                    s["epochs"].append(ev)
                    changed.add(c)
                continue
            if kind != "event":
                continue
            c = _int(ev.get("cycle"))
            if name == "rollback":
                to = ev.get("to_cycle")
                if isinstance(to, int):
                    gone = [k for k in self._cyc if k >= to]
                    for k in gone:
                        del self._cyc[k]
                    changed.update(gone)
                self.timeline.append(ev)
            elif name == "gpu":
                if c is not None and c >= since:
                    self._slot(c)["gpu"].append(ev)
                    changed.add(c)
            elif name == "eval" and c is not None:
                if c >= since:
                    s = self._slot(c)
                    if ev.get("study") == "mini":
                        s["eval"] = ev
                    else:
                        s["evals"].append(ev)
                    changed.add(c)
            elif name == "alarm" and c is not None:
                if c >= since:
                    self._slot(c)["alarms"].append(ev)
                    changed.add(c)
            else:
                self.timeline.append(ev)
        if self._dirty is not None:
            self._dirty |= changed
        return changed

    # ---- views ---------------------------------------------------------------
    def cycles(self) -> list[int]:
        return sorted(self._cyc)

    def state(self) -> dict[int, dict]:
        """{cycle: slot} sorted by cycle (the slots themselves, not copies)."""
        return dict(sorted(self._cyc.items()))

    def collect_view(self) -> dict[int, dict]:
        """The collect() shape: {cycle: {round, epochs, gpu, eval}}."""
        return {c: {k: s[k] for k in _SLOT_KEYS} for c, s in sorted(self._cyc.items())}

    # ---- persistence ---------------------------------------------------------
    def snapshot(self) -> dict:
        """JSON-able state; restore(snapshot()) continues the fold exactly."""
        return {"version": self.VERSION, "since_cycle": self.since_cycle,
                "cycles": [[c, s] for c, s in sorted(self._cyc.items())],
                "timeline": list(self.timeline), "seen": sorted(self._seen),
                "events": self.events, "duplicates": self.duplicates}

    @classmethod
    def restore(cls, snap: Mapping) -> "CycleFold":
        if snap.get("version") != cls.VERSION:
            raise ValueError(f"CycleFold snapshot version {snap.get('version')!r} "
                             f"!= {cls.VERSION}: re-read the log")
        f = cls(int(snap.get("since_cycle", 0)))
        f._cyc = {int(c): s for c, s in snap.get("cycles") or []}
        f.timeline = list(snap.get("timeline") or [])
        f._seen = set(snap.get("seen") or [])
        f.events = int(snap.get("events", 0))
        f.duplicates = int(snap.get("duplicates", 0))
        return f

    # ---- incremental persistence ---------------------------------------------
    def track(self) -> "CycleFold":
        """Start (or restart) recording what feed() changes; returns self."""
        self._dirty, self._new_seen, self._tl_mark = set(), [], len(self.timeline)
        return self

    @property
    def tracking(self) -> bool:
        return self._dirty is not None

    def pending(self) -> bool:
        """Has feed() changed anything since track() / the last delta()?"""
        return bool(self._dirty or self._new_seen or len(self.timeline) > self._tl_mark)

    def delta(self) -> dict:
        """JSON-able change since track() / the last delta() (which it
        restarts): the current slot of every changed cycle, the cycles
        dropped by a rollback, the new timeline events and digests, and the
        counters. Requires track()."""
        if self._dirty is None:
            raise ValueError("CycleFold.delta() needs track() first")
        dirty = sorted(self._dirty)
        out = {"version": self.VERSION, "since_cycle": self.since_cycle,
               "cycles": [[c, self._cyc[c]] for c in dirty if c in self._cyc],
               "drop": [c for c in dirty if c not in self._cyc],
               "timeline": self.timeline[self._tl_mark:], "seen": list(self._new_seen),
               "events": self.events, "duplicates": self.duplicates}
        self.track()
        return out

    def apply_delta(self, d: Mapping) -> None:
        """Apply one delta() (or snapshot()) record. Not recorded by
        tracking: what is applied is already persisted."""
        if d.get("version") != self.VERSION:
            raise ValueError(f"CycleFold delta version {d.get('version')!r} != {self.VERSION}")
        self.since_cycle = int(d.get("since_cycle", self.since_cycle))
        for c in d.get("drop") or []:
            self._cyc.pop(int(c), None)
        for c, s in d.get("cycles") or []:
            self._cyc[int(c)] = s
        self.timeline.extend(d.get("timeline") or [])
        self._seen.update(d.get("seen") or [])
        self.events = int(d.get("events", self.events))
        self.duplicates = int(d.get("duplicates", self.duplicates))
        if self._dirty is not None:
            self._tl_mark = len(self.timeline)


def collect(events: Sequence[Mapping], since_cycle: int = 0) -> dict[int, dict]:
    """{cycle: {'round': last round event, 'epochs': [epoch events],
    'gpu': [gpu events], 'eval': last mini-eval event}} for cycles >=
    since_cycle. A 'rollback' event drops every cycle >= its to_cycle
    collected so far (the re-run cycles that follow it replace them).
    Implemented on CycleFold (one set of semantics for the report and the
    dashboard)."""
    f = CycleFold(since_cycle)
    f.feed(events)
    return f.collect_view()


def _get(d: Any, dotted: str) -> Any:
    for k in dotted.split("."):
        if not isinstance(d, Mapping) or k not in d:
            return None
        d = d[k]
    return d


def _finite(x: Any) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x) if math.isfinite(float(x)) else None


# ----------------------------------------------------------------------------
# rows
# ----------------------------------------------------------------------------
def row_values(cycle: int, c: Mapping, game_columns: Sequence = ()) -> dict[str, Any]:
    """Column key -> value for one cycle (ALL row). Missing -> None."""
    r = c.get("round") or {}
    ep = (c.get("epochs") or [None])[-1] or {}
    games = r.get("games")
    trunc = r.get("trunc_by_reason")
    der = ep.get("derived") or {}
    ratio = ep.get("ratio") or {}
    alarms = [a for e in c.get("epochs") or [] for a in e.get("alarms") or []]
    gpu = _finite(_get(r, "gpu.shared_mb"))
    if gpu is None and c.get("gpu"):
        vals = [_finite(g.get("shared_max_mb", g.get("shared_mb"))) for g in c["gpu"]]
        vals = [v for v in vals if v is not None]
        gpu = max(vals) if vals else None
    v: dict[str, Any] = {
        "cyc": cycle,
        "round": r.get("round", ep.get("round")),
        "games": games,
        "res": (100.0 * r["resolved_frac"]) if _finite(r.get("resolved_frac")) is not None
        else None,
        "trunc": (sum(float(x) for x in trunc.values()) if isinstance(trunc, Mapping)
                  else None) if games else None,
        "rows": r.get("rows_usable"),
        "ep_games": _finite(_get(ep, "plan.games_drawn")),
        "disc": _finite(_get(ep, "plan.discarded_frac")),
        "cover": _finite(_get(der, "window_coverage.median")),
        "pres": _finite(der.get("lifetime_presentations_est")),
        "kl": _finite(_get(ep, "metrics.probe_kl_end")),
        "r05": _finite(ratio.get("p05")),
        "r95": _finite(ratio.get("p95")),
        "entF": sum(1 for a in alarms if a.get("name") == "entropy_floor") if c.get("epochs")
        else None,
        "gpu_shared_mb": gpu,
        "abandoned": r.get("abandoned"),
        "loss": dict(ep.get("parts_median") or {}),
    }
    diag = _get(r, "game_diag.all")
    for key, _fmt in _norm_game_columns(game_columns):
        v[key] = _get(diag, key)
    return v


def _norm_game_columns(cols: Any) -> list[tuple[str, str]]:
    out = []
    for c in cols or ():
        if isinstance(c, str):
            out.append((c, ""))
        else:
            key, fmt = c[0], (c[1] if len(c) > 1 else "")
            out.append((str(key), str(fmt or "")))
    return out


def _fmt(v: Any, fmt: str, width: int) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        s = "-"
    else:
        try:
            if "{" in fmt:
                s = fmt.format(v)
            elif fmt == "d":
                s = str(int(round(float(v))))
            else:
                s = format(v, fmt)
        except (TypeError, ValueError):
            s = str(v)
    return s.rjust(width)


def _loss_text(parts: Mapping[str, Any]) -> str:
    """Loss terms only (L_* and loss); diagnostics such as clip fractions
    stay in the epoch event."""
    return " ".join(f"{k}={v:.4g}" for k, v in sorted(parts.items())
                    if _finite(v) is not None and (k.startswith("L_") or k == "loss"
                                                   or k in ("policy",) or k.startswith("value")))


def cycle_table(metrics_path: str | Path, since_cycle: int = 0, *,
                game_columns: Sequence = (), events: Sequence[Mapping] | None = None) -> str:
    """The cycle table text (header + one row per cycle, family sub-rows)."""
    evs = read_events(metrics_path) if events is None else events
    cyc = collect(evs, since_cycle)
    if not cyc:
        return "cycle report: no round or epoch events yet"
    gcols = _norm_game_columns(game_columns)
    gw = [max(7, len(k.split(".")[-1]) + 1) for k, _ in gcols]
    head = "".join(h.rjust(w) for _, h, w, _ in FRAMEWORK_COLUMNS)
    head += "".join(k.split(".")[-1].rjust(w) for (k, _), w in zip(gcols, gw))
    lines = [head + "   loss parts"]
    for c, data in cyc.items():
        v = row_values(c, data, gcols)
        line = "".join(_fmt(v[k], f, w) for k, _, w, f in FRAMEWORK_COLUMNS)
        line += "".join(_fmt(v[k], f, w) for (k, f), w in zip(gcols, gw))
        lines.append(line + "   " + _loss_text(v["loss"]))
        r = data.get("round") or {}
        fams = r.get("per_family") or {}
        if len(fams) > 1:
            for fam, fd in sorted(fams.items()):
                fv = {"games": fd.get("games"), "rows": fd.get("rows"),
                      "res": 100.0 * fd["resolved"] if _finite(fd.get("resolved")) is not None
                      else None}
                fdiag = ((r.get("game_diag") or {}).get("by_family") or {}).get(fam)
                lead = sum(w for _, _, w, _ in FRAMEWORK_COLUMNS[:2])
                sub = f"  {fam}"[:lead].ljust(lead)
                sub += "".join(_fmt(fv.get(k), f, w) for k, _, w, f in FRAMEWORK_COLUMNS[2:6])
                sub += " " * sum(w for _, _, w, _ in FRAMEWORK_COLUMNS[6:])
                sub += "".join(_fmt(_get(fdiag, k), f, w) for (k, f), w in zip(gcols, gw))
                lines.append(sub.rstrip())
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# alarms
# ----------------------------------------------------------------------------
def evaluate_alarms(values: Mapping[str, Any], alarms: Mapping[str, Any]) -> list[dict]:
    """cfg.report.alarms {column: [op, threshold]} over one row's values;
    a missing / non-finite value never fires."""
    fired = []
    for key, spec in dict(alarms or {}).items():
        op, th = spec[0], float(spec[1])
        v = _finite(values.get(key))
        if v is not None and _OPS[op](v, th):
            fired.append({"alarm": key, "value": v, "op": op, "threshold": th,
                          "source": "report"})
    return fired


def cycle_alarms(cycle: int, data: Mapping, alarms_cfg: Mapping[str, Any], *,
                 game_columns: Sequence = ()) -> list[dict]:
    """Every alarm of one cycle: configured, abandoned, learner, shortfall."""
    v = row_values(cycle, data, game_columns)
    fired = evaluate_alarms(v, alarms_cfg)
    ab = v.get("abandoned")
    if isinstance(ab, int) and ab > 0:
        fired.append({"alarm": "abandoned", "value": ab, "op": ">", "threshold": 0,
                      "source": "selfplay"})
    for ep in data.get("epochs") or []:
        for a in ep.get("alarms") or []:
            fired.append({"alarm": str(a.get("name")), "value": a.get("value"),
                          "op": "learner", "threshold": a.get("threshold"),
                          "where": a.get("where", ""), "source": "learner"})
        plan = ep.get("plan") or {}
        rung = plan.get("rung")
        if isinstance(rung, int) and rung > 0:
            fired.append({"alarm": "shortfall", "value": rung, "op": "rung",
                          "threshold": 0, "where": "; ".join(map(str, plan.get("notes") or [])),
                          "shortfall_rows": plan.get("shortfall"), "source": "learner"})
    for f in fired:
        f["cycle"] = cycle
    return fired


def alarm_key(a: Mapping) -> tuple[str, str]:
    """What makes two alarm events the same standing alarm: the name and the
    place (a phase or stream). A shortfall's `where` is free text: name only."""
    name = str(a.get("alarm"))
    return name, "" if name == "shortfall" else str(a.get("where") or "")


def alarm_spans(slots: Mapping[int, Mapping]) -> dict[tuple[str, str], list[list[int]]]:
    """{alarm_key: [[first, last], ...]}: the unbroken stretches of reported
    cycles in which each alarm was logged, in order of first appearance
    (slots: CycleFold.state(), so rolled-back cycles do not count)."""
    out: dict[tuple[str, str], list[list[int]]] = {}
    prev = None
    for c in sorted(slots):
        for k in dict.fromkeys(alarm_key(a) for a in slots[c].get("alarms") or []):
            sp = out.setdefault(k, [])
            if sp and sp[-1][1] == prev:
                sp[-1][1] = c
            else:
                sp.append([c, c])
        prev = c
    return out


def _standing(slots: Mapping[int, Mapping], cycle: int) -> dict[tuple[str, str], int]:
    """{alarm_key: onset cycle} of the alarms on in the last cycle before `cycle`."""
    before = {c: s for c, s in slots.items() if c < cycle}
    if not before:
        return {}
    last = max(before)
    return {k: sp[-1][0] for k, sp in alarm_spans(before).items() if sp[-1][1] == last}


def alarm_lines(fired: Sequence[Mapping], standing: Mapping[tuple[str, str], int]) -> list[str]:
    """The report's alarm lines: in full when an alarm starts, one short line
    while it stays on, one when it clears."""
    out, still = [], {}
    for a in fired:
        k = alarm_key(a)
        if k in standing:
            still[k] = a                    # several epochs: the last value
        else:
            out.append(_alarm_line(a))
    for k, a in still.items():
        out.append(f"  still on since c{standing[k]}: {_key_text(k)} {_g(a.get('value'))}")
    on = {alarm_key(a) for a in fired}
    out.extend(f"  cleared: {_key_text(k)} (on since c{c0})"
               for k, c0 in standing.items() if k not in on)
    return out


def _key_text(k: tuple[str, str]) -> str:
    return f"{k[0]} [{k[1]}]" if k[1] else k[0]


def _g(x: Any) -> str:
    return f"{x:.4g}" if isinstance(x, float) else str(x)


def _alarm_line(a: Mapping) -> str:
    where = f" [{a['where']}]" if a.get("where") else ""
    g = _g
    vs = g(a.get("value"))
    if a.get("op") == "rung":
        return (f"  ALARM {a['alarm']}{where}: ladder rung {vs} taken "
                f"({g(a.get('shortfall_rows'))} rows short)")
    if a.get("op") == "learner":
        return f"  ALARM {a['alarm']}{where}: {vs} (threshold {g(a.get('threshold'))})"
    return f"  ALARM {a['alarm']}{where}: {vs} {a['op']} {g(a.get('threshold'))}"


def _config_changes(events: Iterable[Mapping], cycle: int) -> list[dict]:
    """config_change events recorded right before `cycle` ran."""
    return [e for e in events if e.get("kind") == "event" and e.get("name") == "config_change"
            and (e.get("clocks") or {}).get("cycle") == cycle]


def cycle_report(metrics_path: str | Path, cycle: int, *, since_cycle: int = 0,
                 alarms_cfg: Mapping[str, Any] | None = None, game_columns: Sequence = (),
                 log_alarms: bool = True) -> str:
    """Report text after `cycle`: config diff (if any), table from
    since_cycle, this cycle's alarms: in full when they start, short while
    they stay on (alarm_lines). Every fired alarm is logged as event 'alarm'
    each cycle, also when it was on before (the dashboard's episodes)."""
    evs = read_events(metrics_path)
    out = []
    for ch in _config_changes(evs, cycle):
        cls = ", ".join(f"{k} {len(v)}" for k, v in sorted((ch.get("classes") or {}).items()))
        out.append(f"config change before cycle {cycle} ({cls}):")
        out.extend(format_diff(ch.get("diff") or []))
    out.append(f"CYCLE REPORT (cycles {since_cycle}-{cycle}):")
    out.append(cycle_table(metrics_path, since_cycle, game_columns=game_columns, events=evs))
    data = collect(evs, cycle).get(cycle)
    drawn = draw_line(data) if data else None
    if drawn:
        out.append(drawn)
    out.extend(balance_lines(data) if data else [])
    if data and data.get("eval"):
        out.append(mini_eval_line(data["eval"]))
    fired = cycle_alarms(cycle, data, alarms_cfg or {}, game_columns=game_columns) if data \
        else []
    if data:
        fold = CycleFold()
        fold.feed(evs)
        out.extend(alarm_lines(fired, _standing(fold.state(), cycle)))
    if log_alarms:
        for a in fired:
            metrics.log("event", None, name="alarm", **a)
    return "\n".join(out)


def draw_line(data: Mapping) -> str | None:
    """'epoch draw: 5075 games, 889764 eligible learner rows, 65.5% discarded
    (cap 64 per game)' of the cycle's last epoch; None when the epoch event
    lacks the numbers."""
    plan = ((data.get("epochs") or [None])[-1] or {}).get("plan") or {}
    if plan.get("games_drawn") is None:
        return None
    disc = _finite(plan.get("discarded_frac"))
    return (f"epoch draw: {plan['games_drawn']} games, {plan.get('eligible_rows')} eligible "
            f"learner rows, {'-' if disc is None else f'{100 * disc:.1f}%'} discarded "
            f"(cap {plan.get('cap')} per {plan.get('cap_unit')})")


def balance_lines(data: Mapping) -> list[str]:
    """The balanced draw of the cycle's last epoch, rarest kind of decision
    first; [] when learner.balance is off."""
    ep = (data.get("epochs") or [None])[-1] or {}
    strata = _get(ep, "metrics.balance")
    if not strata:
        return []

    def num(x: Any) -> str:
        return "-" if _finite(x) is None else f"{x:.2f}"
    width = max(len("phase/head"), *map(len, strata))
    out = [f"balanced draw ({_get(ep, 'plan.balance')}), learner policy rows:",
           f"  {'phase/head':<{width}}  {'natural rows':>12} {'share':>7}  "
           f"{'trained rows':>12} {'share':>7}  {'weight':>11}  repeat"]
    for name, s in sorted(strata.items(), key=lambda kv: (kv[1]["natural_rows"], kv[0])):
        weight = "-" if s["weight_min"] is None else f"{s['weight_min']:.2f}-{s['weight_max']:.2f}"
        out.append(f"  {name:<{width}}  {s['natural_rows']:>12} {100 * s['natural_share']:>6.2f}%"
                   f"  {s['trained_rows']:>12} {100 * s['trained_share']:>6.2f}%"
                   f"  {weight:>11}  {num(s['repeat']):>6}")
    return out


def mini_eval_line(ev: Mapping[str, Any]) -> str:
    """'mini-eval: <latest> Elo +x [lo, hi] (anchor A); vs prev +d [lo, hi]
    score 0.56 [0.40, 0.71] (32); vs B 0.62 [0.45, 0.77] (32)' from an 'eval'
    event (bgrl.eval.mini); scores carry 95% intervals. At N > 2
    the scores read 'rank score 0.52 [..] (96)' (kind 'rank_score', 0.5 =
    even, no Elo). With several table sizes the first line has the pooled
    Elo and one indented line per N follows: 'Np: Elo ..; vs prev ..; vs B
    ..'. A coop game's event prints mean primary returns instead."""
    def elo(d: Any) -> str:
        if not isinstance(d, Mapping) or _finite(d.get("elo")) is None:
            return "-"
        lo, hi = _finite(d.get("lo")), _finite(d.get("hi"))
        ci = f" [{lo:+.0f}, {hi:+.0f}]" if lo is not None and hi is not None else ""
        # an all-win / all-loss entrant: the true rating is beyond the number
        mark = {"lower": ">", "upper": "<"}.get(d.get("bound"), "")
        return f"{mark}{d['elo']:+.0f}{ci}"
    def score(v: Mapping[str, Any]) -> str:
        s = f"{float(v.get('score', float('nan'))):.2f}"
        lo, hi = _finite(v.get("score_lo")), _finite(v.get("score_hi"))
        ci = f" [{lo:.2f}, {hi:.2f}]" if lo is not None and hi is not None else ""
        note = f", {v['note']}" if v.get("note") else ""
        return f"{s}{ci} ({v.get('n')}{note})"

    def is_rank(v: Mapping[str, Any]) -> bool:
        # an event without a kind is a 2-seat win share
        return v.get("kind", "head_to_head") != "head_to_head"

    def versus(vp: Any, vs: Mapping[str, Any]) -> list[str]:
        out = []
        if vp and is_rank(vp):
            out.append(f"vs prev rank score {score(vp)}")
        elif vp:
            tail = f" score {score(vp)}" if "score_lo" in vp else ""
            out.append(f"vs prev {elo(vp)}{tail}")
        for k, v in sorted(vs.items()):
            if k != ev.get("prev") and isinstance(v, Mapping):
                out.append(f"vs {k} {'rank score ' if is_rank(v) else ''}{score(v)}")
        return out

    latest = ev.get("latest")
    if isinstance(ev.get("scores"), Mapping):                    # outcome='coop'
        def mean(d: Any) -> str:
            if not isinstance(d, Mapping) or _finite(d.get("mean")) is None:
                return "-"
            lo, hi = _finite(d.get("lo")), _finite(d.get("hi"))
            ci = f" [{lo:.3g}, {hi:.3g}]" if lo is not None and hi is not None else ""
            return f"{d['mean']:.3g}{ci} ({d.get('n')})"
        sc = ev["scores"]
        parts = [f"mini-eval: {latest} mean {ev.get('primary', 'primary')} {mean(sc.get(latest))}"]
        if isinstance(ev.get("vs_prev"), Mapping):
            parts.append(f"vs prev {float(ev['vs_prev'].get('diff', float('nan'))):+.3g}")
        parts += [f"{k} {mean(v)}" for k, v in sorted(sc.items()) if k != latest]
        return "; ".join(parts)
    head = (f"mini-eval: {latest} Elo {elo((ev.get('ratings') or {}).get(latest))} "
            f"(anchor {ev.get('anchor')}")
    vp, vs = ev.get("vs_prev"), ev.get("vs") or {}
    by_n = ev.get("ratings_by_n") or {}
    if len(by_n) < 2:
        return "; ".join([head + ")", *versus(vp, vs)])
    ns = sorted(by_n, key=int)
    lines = [f"{head}; pooled over {', '.join(f'{n}p' for n in ns)})"]
    for n in ns:
        at = {k: (v.get("by_n") or {}).get(n) for k, v in vs.items() if isinstance(v, Mapping)}
        lines.append("; ".join([f"  {n}p: Elo {elo(by_n[n].get(latest))}",
                                *versus(((vp or {}).get("by_n") or {}).get(n), at)]))
    return "\n".join(lines)


def fired_alarms(metrics_path: str | Path, since_cycle: int = 0) -> list[dict]:
    return [e for e in read_events(metrics_path) if e.get("kind") == "event"
            and e.get("name") == "alarm" and int(e.get("cycle", -1)) >= since_cycle]


def zero_weight_note(metrics_path: str | Path) -> str | None:
    """One line naming the streams that train a value head but carry no policy
    weight, from the newest epoch event; None when there are none. A note:
    it is often intended."""
    ep = next((e for e in reversed(read_events(metrics_path)) if e.get("kind") == "epoch"), {})
    idle = _get(ep, "metrics.zero_weight_streams")
    if not idle:
        return None
    return (f"note: streams with a value head but no policy weight: {', '.join(map(str, idle))} "
            f"(learner.stream_weights; unset = first stream only)")


def footer(rd: Any, since_cycle: int = 0) -> str:
    """"what to read": fixed pointers, the zero-weight stream note, then one
    line with a hint per kind of alarm that STARTED since since_cycle, in order
    of first appearance. Alarms that were on before are only named."""
    try:
        crashes = sum(1 for p in rd.crash_dir.iterdir() if p.suffix == ".json")
    except OSError:
        crashes = 0
    lines = ["what to read:",
             f"  events      {rd.metrics_path}",
             f"  rounds      {rd.experience_dir / 'shard_*.summary.json'}",
             f"  stage logs  {rd.logs_dir / '<stage>_<cycle>.log'}",
             f"  checkpoints {rd.archive_dir} (latest.json)"]
    if crashes:
        lines.append(f"  crash dumps {rd.crash_dir} ({crashes}; open with bgrl-play --load)")
    note = zero_weight_note(rd.metrics_path)
    if note:
        lines.append(note)
    fold = CycleFold()
    fold.feed(read_events(rd.metrics_path))
    new: dict[str, list[str]] = {}
    old: list[str] = []
    spans = alarm_spans(fold.state())
    for k, sp in spans.items():
        for first, last in sp:
            if first >= since_cycle:
                rng = str(first) if first == last else f"{first}-{last}"
                cyc = new.setdefault(k[0], [])
                if rng not in cyc:
                    cyc.append(rng)
            elif last >= since_cycle:
                old.append(f"{_key_text(k)} (since c{first})")
    if new:
        lines.append(f"alarms started ({len(new)}):")
        for name, cyc in new.items():
            hint = next((h for p, h in _READ_HINTS.items() if name.startswith(p)),
                        "the cycle table above and the epoch / round events")
            lines.append(f"  {name} (cycles {','.join(cyc)}): read {hint}")
    if old:
        lines.append(f"alarms from before cycle {since_cycle}: {', '.join(old)}")
    if not new and not old:
        lines.append("no alarms fired. Strength is not in these logs: run bgrl-eval.")
    return "\n".join(lines)


__all__ = ["FRAMEWORK_COLUMNS", "read_events", "CycleFold", "event_digest", "collect",
           "row_values", "cycle_table",
           "evaluate_alarms", "cycle_alarms", "alarm_key", "alarm_spans", "alarm_lines",
           "cycle_report", "fired_alarms",
           "zero_weight_note", "footer"]

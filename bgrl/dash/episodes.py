"""Alarm episodes.

The driver logs an 'alarm' event every cycle an alarm fires; with strict
thresholds that is every cycle, and a wall of red teaches nothing. The
dashboard folds them into ONE episode per (run, alarm) with a state:

  NEW       firing, and not (yet) chronic
  CHRONIC   fired in >= 80% of the run's last 10 cycles (>= 5 cycles seen):
            a standing condition, shown but not red
  CLEARED   absent in the run's last 3 cycles
  ACKED     acknowledged by a note; the ack expires (back to NEW / CHRONIC)
            when the current value exceeds 1.25 x the worst value acked
  ESCALATION re-opens NEW (escalated=True) whatever the state when the
            latest ratio is > median + 3 robust SDs (MAD x 1.4826) of the
            alarm's firing values BEFORE the last 3 cycles, and the bar is
            also exceeded in another of the last 3 cycles (2 of 3: a single
            high cycle is often chance). The MAD is floored at 5% of the
            median so a flat history can still escalate. `escalations`
            counts the rising edges of that rule over the run's own cycles
            (the payload shows the per-run total, so the threshold can be
            calibrated).

CHRONIC is GRADED by magnitude: worst or current ratio > 3 x the threshold
-> grade 'standing' ("standing violation, not noise"), rendered amber by
Health; below that it stays muted.

FORK ANCESTRY: a fork's history is seeded with its
parent's cycles up to the fork step (as curves stitch), so an alarm that
was already chronic in the parent does not "begin" at the fork's first
cycle. An episode whose onset lies in the parent prefix is `inherited`; an
onset at the first cycle of a segment (the run's first own cycle, a fork,
resume, rollback or config change) is labelled "at segment start" -- a
stop / restart, not a change in the policy (onset_note says which).

GPU SPILL: when gpumon logged the run's own pids
(shared_by_pid non-empty), the spill rule uses the sum over those pids
against their own baseline; else the adapter-wide shared memory, with
where = "adapter-wide (other processes count)".

Tiers: HARD (abandoned games, a stage failure, GPU spill into shared
memory) and SOFT (learner and report thresholds). The status light is red
only for an active HARD episode; a NEW or escalated SOFT episode is amber;
chronic SOFT episodes count as "chronic", not as failures. Each episode carries the
cycle report's "what to read" hint (runtime.report) and, for probe-KL
alarms with kl_stop off, a 'kl_stop off' badge. Torch-free.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from bgrl.runtime.report import _READ_HINTS

HARD = ("abandoned", "stage_fail", "gpu_spill", "crash")
CHRONIC_WINDOW = 10
CHRONIC_SHARE = 0.8
CHRONIC_MIN = 5
CLEAR_AFTER = 3
ACK_EXPIRY = 1.25
ESCALATE_SD = 3.0               # robust SDs above the earlier median
ESCALATE_PERSIST = (2, 3)       # ... in 2 of the last 3 cycles
ESCALATE_MIN_BASE = 5           # firing values before the window needed to judge
ESCALATE_MAD_FLOOR = 0.05       # x |median|: a flat history can still escalate
STANDING_RATIO = 3.0            # CHRONIC with worst / current ratio above -> 'standing'
GPU_SPILL_MB = 200.0
SEGMENT_EVENTS = ("fork", "resume", "rollback", "config_change")
GPU_WHERE_PID = "the run's own processes"
GPU_WHERE_ADAPTER = "adapter-wide (other processes count)"


@dataclass
class Episode:
    run: str
    alarm: str
    tier: str
    state: str
    onset_cycle: int
    last_cycle: int
    n_cycles: int
    threshold: Any = None
    op: str = ""
    worst_value: float | None = None
    worst_ratio: float | None = None
    current_value: float | None = None
    current_ratio: float | None = None
    escalated: bool = False
    acked: bool = False
    hint: str = ""
    where: str = ""
    badges: list[str] = field(default_factory=list)
    grade: str = ""                 # 'standing' for a CHRONIC > 3x threshold
    escalations: int = 0            # escalation onsets over the run's own cycles
    inherited: bool = False         # onset in the parent's prefix (a fork)
    segment_start: bool = False     # onset at the first cycle of a segment
    onset_note: str = ""            # "inherited from <parent>" / "at segment start (resume)"

    def to_json(self) -> dict:
        return asdict(self)


def tier_of(alarm: str) -> str:
    return "hard" if any(alarm.startswith(h) for h in HARD) else "soft"


def _ratio(value: Any, threshold: Any, op: str) -> float | None:
    try:
        v, t = float(value), float(threshold)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(v) and np.isfinite(t)) or t == 0:
        return None
    return t / v if op in ("<", "<=") and v != 0 else v / t


def _hint(alarm: str) -> str:
    return next((h for k, h in _READ_HINTS.items() if alarm.startswith(k)), "")


# ---- GPU ----------------------------------------------------------------------------
def _pid_mb(g: Mapping[str, Any]) -> float | None:
    by = g.get("shared_by_pid")
    if not isinstance(by, Mapping) or not by:
        return None
    vals = [float(x) for x in by.values() if isinstance(x, (int, float))]
    return float(sum(vals)) if vals else None


def gpu_per_pid(fold: Any) -> bool:
    """True when gpumon attributed shared memory to the run's own pids in
    any sample (shared_by_pid non-empty)."""
    return any(_pid_mb(g) is not None for s in fold.state().values() for g in s.get("gpu") or [])


def gpu_pid_baseline(fold: Any, n: int = 3) -> float | None:
    """Like gpu_baseline, over the run's own pids (summed per sample)."""
    vals = []
    for _c, s in sorted(fold.state().items()):
        g = [_pid_mb(x) for x in s.get("gpu") or []]
        g = [v for v in g if v is not None]
        if g:
            vals.append(min(g))
        if len(vals) >= n:
            break
    return float(np.median(vals)) if vals else None


def alarms_by_cycle(fold: Any, *, gpu_baseline_mb: float | None = None) -> dict[int, list[dict]]:
    """{cycle: [alarm dicts]} from the fold: logged 'alarm' events, plus the
    HARD ones derived here (a stage_fail logged with that cycle, GPU shared
    memory above a baseline + 200 MB: the run's own pids when gpumon logged
    them, else adapter-wide against gpu_baseline_mb)."""
    state = fold.state()
    per_pid = gpu_per_pid(fold)
    base = gpu_pid_baseline(fold) if per_pid else gpu_baseline_mb
    out: dict[int, list[dict]] = {}
    for c, s in state.items():
        lst = [dict(a) for a in s.get("alarms") or []]
        for a in lst:
            a["alarm"] = str(a.get("alarm") or a.get("name"))
        if per_pid:
            shared = [_pid_mb(g) for g in s.get("gpu") or []]
            shared = [x for x in shared if x is not None]
        else:
            shared = [g.get("shared_max_mb", g.get("shared_mb")) for g in s.get("gpu") or []]
            shared = [float(x) for x in shared if isinstance(x, (int, float))]
        if base is not None and shared and max(shared) > base + GPU_SPILL_MB:
            lst.append({"alarm": "gpu_spill", "value": max(shared),
                        "threshold": base + GPU_SPILL_MB, "op": ">",
                        "where": GPU_WHERE_PID if per_pid else GPU_WHERE_ADAPTER})
        out[c] = lst
    for e in fold.timeline:
        if e.get("name") == "stage_fail" and isinstance(e.get("cycle"), int) \
                and e["cycle"] in out:
            out[e["cycle"]].append({"alarm": "stage_fail", "value": e.get("exit"),
                                    "threshold": 0, "op": ">",
                                    "where": str(e.get("stage") or "")})
    return out


def gpu_baseline(fold: Any, n: int = 3) -> float | None:
    """Shared-memory baseline: the median shared_mb of the run's first n
    cycles with GPU samples (the desktop's own usage, ~150-200 MB)."""
    vals = []
    for _c, s in sorted(fold.state().items()):
        g = [x.get("shared_mb") for x in s.get("gpu") or []]
        g = [float(v) for v in g if isinstance(v, (int, float))]
        if g:
            vals.append(min(g))
        if len(vals) >= n:
            break
    return float(np.median(vals)) if vals else None


# ---- fork ancestry and segments ---------------------------------------------------------
def cycle_steps(fold: Any) -> dict[int, int]:
    """{cycle: step at the cycle's end} (the last epoch's step, else the
    round's step clock)."""
    out = {}
    for c, s in fold.state().items():
        st = None
        for e in reversed(s.get("epochs") or []):
            if isinstance(e.get("step"), int):
                st = e["step"]
                break
        if st is None:
            r = s.get("round") or {}
            st = (r.get("clocks") or {}).get("step") if isinstance(r, Mapping) else None
        if isinstance(st, int):
            out[c] = st
    return out


def parent_prefix(parent_fold: Any, fork_step: int | None, *, before_cycle: int | None = None
                  ) -> dict[int, list[dict]]:
    """The parent's alarms_by_cycle up to the fork step (cycles whose end
    step <= fork_step, and before the fork's own first cycle)."""
    if parent_fold is None or fork_step is None:
        return {}
    steps = cycle_steps(parent_fold)
    by = alarms_by_cycle(parent_fold, gpu_baseline_mb=gpu_baseline(parent_fold))
    return {c: a for c, a in by.items() if c in steps and steps[c] <= fork_step
            and (before_cycle is None or c < before_cycle)}


def segment_starts(fold: Any, *, own_first: int | None = None) -> dict[int, str]:
    """{cycle: reason}: the first cycle of each segment -- the run's first
    own cycle ('run start' / 'fork'), and the cycle a fork / resume /
    rollback / config change event names (its top-level cycle, else its
    clocks.cycle: the next cycle to run)."""
    out: dict[int, str] = {}
    cycles = sorted(fold.state())
    first = own_first if own_first is not None else (cycles[0] if cycles else None)
    if first is not None:
        out[first] = "run start"
    for e in fold.timeline:
        name = e.get("name")
        if name not in SEGMENT_EVENTS:
            continue
        c = e.get("cycle")
        if not isinstance(c, int):
            c = (e.get("clocks") or {}).get("cycle")
        if name == "rollback" and isinstance(e.get("to_cycle"), int):
            c = e["to_cycle"]
        if not isinstance(c, int):
            continue
        word = name.replace("_", " ")
        # one word per cycle: fork > run start > rollback > config change > resume
        if c not in out or _SEG_RANK[word] < _SEG_RANK[out[c]]:
            out[c] = word
    return out


_SEG_RANK = {"fork": 0, "run start": 1, "rollback": 2, "config change": 3, "resume": 4}


def with_ancestry(run_fold: Any, parent_fold: Any, fork_step: int | None,
                  *, gpu_baseline_mb: float | None = None
                  ) -> tuple[dict[int, list[dict]], set[int], dict[int, str]]:
    """(by_cycle, inherited cycles, segment starts) of a run, its parent's
    prefix stitched in front when it is a fork."""
    own = alarms_by_cycle(run_fold, gpu_baseline_mb=gpu_baseline_mb)
    first = min(own) if own else None
    pre = parent_prefix(parent_fold, fork_step, before_cycle=first) if first is not None else {}
    starts = segment_starts(run_fold, own_first=first)
    if pre and first is not None:
        starts[first] = "fork"
    return {**pre, **own}, set(pre), starts


# ---- episodes ------------------------------------------------------------------------
def _robust_bar(base: Sequence[float]) -> float | None:
    if len(base) < ESCALATE_MIN_BASE:
        return None
    med = float(np.median(base))
    mad = float(np.median(np.abs(np.asarray(base) - med))) * 1.4826
    mad = max(mad, ESCALATE_MAD_FLOOR * abs(med))
    if mad <= 0:
        return None
    return med + ESCALATE_SD * mad


def escalated_at(hits: Mapping[int, float | None], cycles: Sequence[int]) -> bool:
    """The escalation rule (module docstring) at the last of `cycles`: hits
    = {cycle: ratio} of the alarm's firing cycles."""
    k_need, w = ESCALATE_PERSIST
    if not cycles:
        return False
    window = list(cycles[-w:])
    base = [r for c, r in hits.items() if c < window[0] and r is not None]
    bar = _robust_bar(base)
    if bar is None:
        return False
    last = hits.get(window[-1])
    if last is None or last <= bar:
        return False
    return sum(1 for c in window if hits.get(c) is not None and hits[c] > bar) >= k_need


def escalation_count(hits: Mapping[int, float | None], cycles: Sequence[int],
                     own: set[int] | None = None) -> int:
    """Rising edges of the escalation rule over the cycles (only those in
    `own` when given: a fork's inherited prefix does not count)."""
    n, prev = 0, False
    for i in range(len(cycles)):
        cur = escalated_at(hits, cycles[:i + 1])
        if cur and not prev and (own is None or cycles[i] in own):
            n += 1
        prev = cur
    return n


def episodes(run: str, by_cycle: Mapping[int, Sequence[Mapping[str, Any]]], *,
             acks: Mapping[str, Mapping[str, Any]] | None = None,
             kl_stop_off: bool = False, inherited: set[int] | None = None,
             parent: str | None = None, segments: Mapping[int, str] | None = None
             ) -> list[Episode]:
    """One Episode per alarm name of the run (module docstring). by_cycle
    must list every cycle of the run (an empty list = no alarm); a fork's
    by_cycle may start with the parent's prefix (with_ancestry), whose
    cycles are `inherited`."""
    cycles = sorted(by_cycle)
    if not cycles:
        return []
    inherited = set(inherited or ())
    own = set(cycles) - inherited
    last10 = cycles[-CHRONIC_WINDOW:]
    last3 = set(cycles[-CLEAR_AFTER:])
    names: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
    for c in cycles:
        seen = set()
        for a in by_cycle[c]:
            n = str(a.get("alarm"))
            if n in seen:                     # several epochs: keep the worst
                prev = names[n][-1][1]
                if (_ratio(a.get("value"), a.get("threshold"), str(a.get("op", ">"))) or 0) <= \
                        (_ratio(prev.get("value"), prev.get("threshold"),
                                str(prev.get("op", ">"))) or 0):
                    continue
                names[n].pop()
            seen.add(n)
            names.setdefault(n, []).append((c, a))
    out = []
    for name, hits in sorted(names.items()):
        fired = {c for c, _ in hits}
        op = str(hits[-1][1].get("op") or ">")
        op_r = "<" if op in ("<", "<=") else ">"
        ratios = [_ratio(a.get("value"), a.get("threshold"), op_r) for _, a in hits]
        vals = [a.get("value") for _, a in hits]
        finite = [(r, v) for r, v in zip(ratios, vals) if r is not None]
        worst_r, worst_v = max(finite, key=lambda t: t[0]) if finite else (None, None)
        cur_c, cur_a = hits[-1]
        cur_r = ratios[-1]
        hit_r = {c: r for (c, _a), r in zip(hits, ratios)}
        onset = hits[0][0]
        ep = Episode(run=run, alarm=name, tier=tier_of(name), state="NEW",
                     onset_cycle=onset, last_cycle=cur_c, n_cycles=len(hits),
                     threshold=cur_a.get("threshold"), op=op, worst_value=_f(worst_v),
                     worst_ratio=worst_r, current_value=_f(cur_a.get("value")),
                     current_ratio=cur_r, hint=_hint(name), where=str(cur_a.get("where") or ""))
        if onset in inherited:
            ep.inherited = True
            ep.onset_note = f"inherited from {parent}" if parent else "inherited from the parent"
        elif segments and onset in segments:
            ep.segment_start = True
            ep.onset_note = f"at segment start: {segments[onset]}"
        ep.escalations = escalation_count(hit_r, cycles, own if inherited else None)
        if not (fired & last3):
            ep.state = "CLEARED"
        else:
            share = len(fired & set(last10)) / len(last10)
            chronic = len(last10) >= CHRONIC_MIN and share >= CHRONIC_SHARE
            ack = (acks or {}).get(name)
            if ack is not None and cur_r is not None and \
                    cur_r <= ACK_EXPIRY * float(ack.get("worst_ratio") or cur_r):
                ep.state, ep.acked = "ACKED", True
            elif chronic:
                ep.state = "CHRONIC"
                big = max((r for r in (worst_r, cur_r) if r is not None), default=None)
                if big is not None and big > STANDING_RATIO:
                    ep.grade = "standing"
            if escalated_at(hit_r, cycles):
                ep.state, ep.escalated, ep.grade = "NEW", True, ""
        if kl_stop_off and name.startswith("probe_kl"):
            ep.badges.append("kl_stop off")
        out.append(ep)
    return out


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


STANDING_WORD = "standing violation, not noise"


def status_light(eps: Sequence[Episode]) -> dict[str, Any]:
    """{'light': ok|warn|bad, 'text': '0 new . 2 chronic', counts...}:
    bad = an active HARD episode; warn = a NEW (incl. escalated) SOFT
    episode; chronic / acked / cleared never turn the light red. 'standing'
    counts the chronic episodes graded by magnitude (> 3x threshold) and
    'escalations' the escalation onsets over the run."""
    active = [e for e in eps if e.state != "CLEARED"]
    n = {s: sum(1 for e in active if e.state == s) for s in ("NEW", "CHRONIC", "ACKED")}
    standing = sum(1 for e in active if e.state == "CHRONIC" and e.grade == "standing")
    if any(e.tier == "hard" for e in active):
        light = "bad"
    elif n["NEW"]:
        light = "warn"
    else:
        light = "ok"
    text = f"{n['NEW']} new · {n['CHRONIC']} chronic" + \
        (f" ({standing} standing)" if standing else "") + \
        (f" · {n['ACKED']} acked" if n["ACKED"] else "")
    return {"light": light, "text": text, **{k.lower(): v for k, v in n.items()},
            "standing": standing, "escalations": sum(e.escalations for e in eps)}


def kl_stop_is_off(fold: Any) -> bool:
    for _c, s in reversed(list(fold.state().items())):
        eps = s.get("epochs") or []
        if eps:
            return ((eps[-1].get("kl_stop") or {}).get("mode")) == "off"
    return False


__all__ = ["Episode", "episodes", "alarms_by_cycle", "gpu_baseline", "gpu_pid_baseline",
           "gpu_per_pid", "status_light", "tier_of", "kl_stop_is_off", "HARD", "cycle_steps",
           "parent_prefix", "segment_starts", "with_ancestry", "escalated_at",
           "escalation_count", "STANDING_RATIO", "STANDING_WORD", "GPU_WHERE_PID",
           "GPU_WHERE_ADAPTER", "SEGMENT_EVENTS"]

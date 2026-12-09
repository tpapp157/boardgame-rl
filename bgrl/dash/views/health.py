"""Health view: a 3x2 grid of small multiples, one cell per area, plus the
"More health" fold. The status matrix cell holds ONE fact (area_fact) and
the Strength subtitle leads with the refit Elo's rolling median
(elo_headline).

  STRENGTH  fair-share score vs the strongest anchor, per N (dots + CI +
            rolling median, never smoothed); learner_vs_bots; the refit Elo
            of each run (one sub-panel per run: each refit is its own scale)
  DATA      resolved %, truncated share per N (1 - per_family.resolved,
            games-weighted over a table size's families), window coverage
            p10, shortfall rung, median game length per N, game length
            p90 / p10 and tie share per N (a note for runs without them), seat
            share x N per N with Wilson bands, a rolling median and games in
            the hover for the keys the game declares per_seat_share
            (GameHooks.dash labels; a game Health panel of only those keys is
            not promoted again); N per family from the config
            (selfplay.specs.<i>.family / .params.num_players); games with
            GameModule.role_of: win share x N per GAME role (round per_role,
            Wilson band, 1 = equal share), one panel per role, runs overlaid,
            and past 4 roles the extra heatmap health/roles
  LEARNER   probe KL as a multiple of kl_stop.kl_target (kl_stop state in
            the subtitle), ratio p95, sign agreement, magnet KL, effective
            lag, token distinctness of the worst entity set / grid
  VALUE     held-out BSS per prob stream, BSS early vs late in the game
            (progress deciles 1-3 / 8-10), explained variance per real
            stream, value bias (a note for runs without it); the "not
            comparable across data distributions" note when the runs' spec
            mixes differ; extra figure value_reliability (latest epoch, 10
            bins)
  POLICY    normalised entropy per phase (vs the entropy floor), action-mix
            total variation to the previous cycle per phase, the newest
            checkpoint vs the previous one per N > 2 (fair = 1; a streak of
            3+ evals with upper CI < 1 turns the area amber)
  SYSTEM    games / min per round minute and per cycle-wall minute, mean
            inference batch size, sample reuse (value presentations per
            seat-game), GPU dedicated + shared MB (baseline and spill line);
            extra figure stage_time (stacked minutes per cycle: self-play,
            train, eval, dash, other; eval and dash are part of other in
            runs without 'cycle_time' events)
  MORE      loss parts, grad norm p99, per-phase ms
Every win-share hover (Strength, vs previous, seat share) shows the games
behind the point.

Each cell is one figure: its sub-panels stacked with multiples.combine
(one scale per sub-panel, shared x, synced hover). Alarm thresholds are
drawn as out-of-bounds bands and alarm episodes of the cell's alarms as
tints (their union once; none when it covers > 80% of the range). Every
cell shares one x range over the shown runs (x_range), so the grid reads
as one time axis. A split shares its sub-panel with dash = level value for
<= 3 levels, else one sub-panel per level ("<level> · <title>"); colour is
always the run. The x-target ratio panels (probe KL x kl_target,
ratio p95) default to a log y axis; ?ys=linear|clip (clip = linear up to
the 99th percentile).

Served at /api/figure/health/<cell>?runs=&hl=&x=step|cycle&ys= and the
subtitles (current value + status per run) at /api/view/health/grid.
Torch-free.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from bgrl.dash import fmt, gating, helptext, roles, theme
from bgrl.dash.roles import role_share
from bgrl.dash.figures import base, lane, multiples, series
from bgrl.dash.figures import layout as lay
from bgrl.dash.panels import PanelCtx, empty, panel
# series access lives in the model layer (dash.series)
from bgrl.dash.series import by_n as _by_n
from bgrl.dash.series import cycle_x as _cycle_x
from bgrl.dash.series import dim_pts, episode_spans, family_n, key_pts, x_range
from bgrl.dash.series import ok as _ok
from bgrl.dash.views import payload
from bgrl.eval.stats import wilson
from bgrl.play.httpcore import HttpError

SUB_HEIGHT = 120                 # px per stacked sub-panel
GPU_SPILL_MB = 200.0             # = episodes.GPU_SPILL_MB
# Mirrors bgrl.nn.metrics.DEFAULT_ALARMS (a torch module, not importable
# here). A run's own thresholds win: the logged alarm's threshold, then
# config learner.alarms.<name>.
LEARNER_ALARMS: dict[str, float | None] = {
    "probe_kl_max": 1.0, "ratio_p95_max": 2.5, "ratio_p05_min": None,
    "entropy_min": None, "grad_norm_p99_max": None, "sign_agreement_min": None,
    "token_std_min": 0.02}
TOKEN_MIN_ITEMS = 16             # = nn.metrics.TOKEN_MIN_ITEMS
KL_TARGET_DEFAULT = 0.1          # = nn.metrics.DEFAULT_KL_STOP['kl_target']


# ---------------------------------------------------------------------------
# data access: points are (cycle, x, value)
def _x_of(ctx: PanelCtx) -> str:
    x = ctx.p("x", "step")
    if x not in ("step", "cycle"):
        raise HttpError("bad_request", f"x must be step or cycle, got {x!r}", {"field": "x"})
    return x


def _tables(v: Any) -> dict:
    return v.tables or {}


def _last(v: Any, key: str) -> float | None:
    p = key_pts(v, key)
    return p[-1][2] if p else None


def _cfg(v: Any, key: str) -> Any:
    """A config value, flattened (a.b.c) or nested under a dict leaf."""
    conf = v.meta.config or {}
    if key in conf:
        return conf[key]
    head, _, tail = key.rpartition(".")
    leaf = conf.get(head)
    return leaf.get(tail) if isinstance(leaf, Mapping) else None


# ---------------------------------------------------------------------------
# sub-panel specs
@dataclass
class Sub:
    """One stacked sub-panel: a title, one scale, and per-run series."""
    title: str
    scale: str
    series: Callable[[Any, str], dict[str, list[tuple]]]     # (view, x) -> {level: pts}
    fmt: Callable[[Any], str] = fmt.num
    dots: bool = False            # independent estimates: dots + CI + rolling median
    band: Callable[[Any], tuple | None] | None = None        # view -> (thr, op, tier, label)
    refs: Callable[[Any], list[tuple]] | None = None         # view -> [(y, label)]
    runs: Sequence[str] | None = None                        # only these runs
    alarms: tuple[str, ...] = ()  # alarm prefixes whose episodes tint THIS sub-panel
    pct: bool = False             # a share: % ticks
    ratio: bool = False           # an x-target ratio: log y by default (?ys=)
    n_hover: bool = False         # points carry the games per point at [5]: in the hover
    #                               (every win-share hover shows games-per-point)
    absent: str = ""              # NOT_LOGGED key: a note when no shown run has data
    help_id: str | None = None    # health.sub.<id>; None: by the title (SUB_HELP)


def _one(key: str) -> Callable[[Any, str], dict]:
    return lambda v, x: {"": key_pts(v, key, x)}


def _split(key: str, dim: str) -> Callable[[Any, str], dict]:
    return lambda v, x: dim_pts(v, key, dim, x)


def _alarm_th(v: Any, name: str) -> float | None:
    for e in v.episodes:
        if e.alarm == name and _ok(e.threshold):
            return float(e.threshold)
    c = _cfg(v, f"learner.alarms.{name}")
    if _ok(c):
        return float(c)
    return LEARNER_ALARMS.get(name)


def _report_th(v: Any, column: str) -> tuple[str, float] | None:
    """cfg.report.alarms {column: [op, threshold]}."""
    a = _cfg(v, f"report.alarms.{column}")
    if isinstance(a, (list, tuple)) and len(a) == 2 and _ok(a[1]):
        return str(a[0]), float(a[1])
    return None


def kl_target(v: Any) -> float:
    t = _last(v, "kl_stop.kl_target")
    if t is None:
        t = _cfg(v, "learner.kl_stop.kl_target")
    return float(t) if _ok(t) and t > 0 else KL_TARGET_DEFAULT


def _kl_x(v: Any, x: str) -> dict:
    tgt = {c: val for c, _x, val in key_pts(v, "kl_stop.kl_target", x) if val > 0}
    dflt = kl_target(v)
    return {"": [(c, xv, val / tgt.get(c, dflt))
                 for c, xv, val in key_pts(v, "metrics.probe_kl_end", x)]}


def _kl_band(v: Any) -> tuple | None:
    th = _alarm_th(v, "probe_kl_max")
    return None if th is None else (th / kl_target(v), ">", "soft", "probe_kl_max")


def token_std(v: Any, x: str) -> dict:
    """Per epoch: the least distinct token set, as the alarm token_std_min
    reads it (sets with too few items that entered distinct are left out)."""
    n = {s: {p[0]: p[2] for p in pts} for s, pts in
         dim_pts(v, "metrics.tokens.items_distinct", "token_set", x).items()}
    worst: dict[int, tuple] = {}
    for s, pts in dim_pts(v, "metrics.tokens.token_std_distinct", "token_set", x).items():
        for p in pts:
            if n.get(s, {}).get(p[0], 0) >= TOKEN_MIN_ITEMS and (
                    p[0] not in worst or p[2] < worst[p[0]][2]):
                worst[p[0]] = p
    return {"": [worst[c] for c in sorted(worst)]}


def _max_band(name: str) -> Callable[[Any], tuple | None]:
    def f(v: Any) -> tuple | None:
        th = _alarm_th(v, name)
        if th is None:
            return None
        return (th, "<" if name.endswith("_min") else ">", "soft", name)
    return f


def _res_band(v: Any) -> tuple | None:
    r = _report_th(v, "res")
    return None if r is None else (r[1] / 100.0, r[0], "soft", "report.alarms.res")


def _trunc(v: Any, x: str) -> dict:
    res = dim_pts(v, "per_family.resolved", "family", x)
    games = dim_pts(v, "per_family.games", "family")
    trunc = {f: [(c, xv, 1.0 - val) for c, xv, val in p] for f, p in res.items()}
    fam_n = family_n(v)
    if not fam_n:                              # no table sizes declared: per family
        return {f: p for f, p in trunc.items()}
    return _by_n(trunc, fam_n, games)


def seat_share_keys(v: Any) -> list[str]:
    """Keys the game declared as per_seat_share (GameHooks.dash labels kind
    'per_seat_share', which keys.scale_of maps to that scale) and that are
    split by family."""
    cat = _tables(v).get("keys") or {}
    return sorted({k for k, d, s in zip(cat.get("key") or [], cat.get("dims") or [],
                                        cat.get("scale") or [])
                   if s == "per_seat_share" and "family" in (d or [])})


def seat_share(v: Any, x: str) -> dict:
    """Per declared per_seat_share key and table size: the seat's share of
    wins x N (1 = a fair seat), with the Wilson 95% interval of the share
    over that size's games in the cycle (per_family.games) and the game
    count for the hover: (cycle, x, share x N, lo, hi, games). Drawn as
    dots + CI + rolling median, because swings between single cycles are
    mostly sampling noise. Nothing when the game declares no such key."""
    keys = seat_share_keys(v)
    fam_n = family_n(v)
    games = dim_pts(v, "per_family.games", "family")
    n_games = _n_games(v)
    out = {}
    for key in keys:
        for n, pts in _by_n(dim_pts(v, key, "family", x), fam_n, games).items():
            lab = n if len(keys) == 1 else f"{key.rsplit('.', 1)[-1]} {n}"
            k = int(n[:-1])
            rows = []
            for c, xv, val in pts:
                g = n_games.get(n, {}).get(c)
                lo = hi = None
                if g and g > 0 and 0.0 <= val <= 1.0:
                    lo, hi = wilson(val, int(round(g)))
                    lo, hi = lo * k, hi * k
                rows.append((c, xv, val * k, lo, hi, int(round(g)) if g else None))
            out[lab] = rows
    return out


def _fair_one(v: Any) -> list[tuple]:
    return [(1.0, "fair share")]


def _equal_one(v: Any) -> list[tuple]:
    return [(1.0, "equal share")]


def _bss_phase(v: Any, x: str) -> dict:
    """Held-out BSS early and late in the game, per prob stream: the mean of
    the first three / last three progress deciles of
    held_out.<stream>.bss_by_decile. A late BSS that rises while the early
    one stays near 0 is normal; an early one that falls below 0 means the value head is confidently wrong
    at the start."""
    cat = _tables(v).get("keys") or {}
    keys = sorted(k for k, d in zip(cat.get("key") or [], cat.get("dims") or [])
                  if k.startswith("held_out.") and k.endswith(".bss_by_decile")
                  and list(d or []) == ["decile"])
    out = {}
    for key in keys:
        stream = key.split(".")[1]
        by = dim_pts(v, key, "decile", x)
        for part, decs in (("early", EARLY_DECILES), ("late", LATE_DECILES)):
            acc: dict[int, list] = {}
            for d in decs:
                for c, xv, val in by.get(d, []):
                    acc.setdefault(c, [xv, []])[1].append(val)
            pts = [(c, a[0], float(np.mean(a[1]))) for c, a in sorted(acc.items()) if a[1]]
            if pts:
                out[part if len(keys) == 1 else f"{stream} · {part}"] = pts
    return out


EARLY_DECILES = ("0", "1", "2")      # the first 30% of a game (progress deciles)
LATE_DECILES = ("7", "8", "9")       # the last 30%


def spec_mix(v: Any) -> tuple:
    """The run's self-play data distribution as comparable text: sorted
    (family, num_players, weight share) from selfplay.specs.<i>.*."""
    conf = v.meta.config or {}
    rows = {}
    for k, fam in conf.items():
        m = re.match(r"^selfplay\.specs\.(\d+)\.family$", k)
        if m:
            i = m.group(1)
            w = conf.get(f"selfplay.specs.{i}.weight", 1)
            rows[i] = (str(fam), conf.get(f"selfplay.specs.{i}.params.num_players"),
                       float(w) if _ok(w) else 1.0)
    tot = sum(r[2] for r in rows.values()) or 1.0
    return tuple(sorted((f, n, round(w / tot, 3)) for f, n, w in rows.values() if w > 0))


def value_mix_note(ctx: PanelCtx) -> str | None:
    """The 'not comparable across data distributions' note when the runs on
    one Value chart train on different spec mixes (the BSS of a 3p-only run
    and of a 3/4/5p mix are relative to different base rates)."""
    mixes = {r: spec_mix(ctx.views[r]) for r in ctx.runs}
    known = {m for m in mixes.values() if m}
    if len(known) < 2:
        return None
    return ("Not comparable across data distributions: these runs train on different "
            "spec mixes (" + "; ".join(f"{r}: " + ", ".join(f[0] for f in m)
                                       for r, m in mixes.items() if m) + ").")


def _rung_band(v: Any) -> tuple | None:
    # rungs are integers: anything above 0.5 means a rung was taken
    return (0.5, ">", "soft", "shortfall: a ladder rung taken")


def _held_out(metric: str) -> Callable[[Any, str], dict]:
    def f(v: Any, x: str) -> dict:
        cyc = _tables(v).get("cycles") or {}
        keys = sorted(k for k in cyc if k.startswith("held_out.") and k.endswith("." + metric))
        return {k.split(".")[1]: key_pts(v, k, x) for k in keys}
    return f


def _entropy_floors(v: Any) -> dict[str, float]:
    conf = v.meta.config or {}
    out = {}
    leaf = conf.get("learner.entropy_floor")
    if isinstance(leaf, Mapping):
        out.update({str(k): float(val) for k, val in leaf.items() if _ok(val)})
    for k, val in conf.items():
        if k.startswith("learner.entropy_floor.") and _ok(val):
            out[k.rsplit(".", 1)[1]] = float(val)
    return out


def _entropy_band(v: Any) -> tuple | None:
    th = _alarm_th(v, "entropy_min")
    if th is not None:
        return (th, "<", "soft", "entropy_min")
    fl = set(_entropy_floors(v).values())
    return (fl.pop(), "<", "soft", "entropy floor") if len(fl) == 1 else None


def _entropy_refs(v: Any) -> list[tuple]:
    fl = _entropy_floors(v)
    return [(val, f"floor {ph}") for ph, val in sorted(fl.items())] if len(set(fl.values())) > 1 \
        else []


def action_tv(v: Any, x: str = "step") -> dict[str, list[tuple]]:
    """Total variation distance of each phase's action mix to the previous
    cycle's (action_mix shares renormalised within the phase)."""
    mix = dim_pts(v, "action_mix", "move", x)
    by: dict[str, dict[int, tuple[float, dict[str, float]]]] = {}
    for mv, pts in mix.items():
        ph, _, act = mv.partition("/")
        for c, xv, val in pts:
            slot = by.setdefault(ph, {}).setdefault(c, (xv, {}))
            slot[1][act] = val
    out = {}
    for ph, cs in sorted(by.items()):
        prev, pts = None, []
        for c in sorted(cs):
            xv, d = cs[c]
            tot = sum(d.values())
            p = {a: val / tot for a, val in d.items()} if tot > 0 else None
            if p is not None and prev is not None:
                acts = set(p) | set(prev)
                pts.append((c, xv, 0.5 * sum(abs(p.get(a, 0.0) - prev.get(a, 0.0))
                                             for a in acts)))
            prev = p if p is not None else prev
        if pts:
            out[ph] = pts
    return out


def _games_per_min(v: Any, x: str) -> dict:
    """games / self-play round minute, and games / minute of the whole
    cycle's wall time (self-play + train + eval + start-up)."""
    mins = {c: val for c, _x, val in key_pts(v, "minutes")}
    wall = cycle_wall_s(v)
    games = key_pts(v, "games", x)
    out = {"per round minute": [(c, xv, g / mins[c]) for c, xv, g in games
                                if mins.get(c, 0) > 0]}
    cw = [(c, xv, g / (wall[c] / 60.0)) for c, xv, g in games if wall.get(c, 0) > 0]
    if cw:
        out["per cycle wall minute"] = cw
    return out


# events that make a cycle's wall time meaningless (a stop / restart in it)
_WALL_BREAKS = ("resume", "stage_fail", "fork", "rollback", "config_change")


def cycle_wall_s(v: Any) -> dict[int, float]:
    """Cycle wall seconds: the time between consecutive EPOCH ends (the
    round's end when a cycle has no epoch), so cycle c = the previous
    cycle's eval + this cycle's self-play + train + start-up gaps. Only for
    consecutive cycles, and not for a cycle with a resume / stage failure /
    fork / rollback / config change in it."""
    cyc = _tables(v).get("cycles") or {}
    ev = _tables(v).get("events") or {}
    broken = {c for n, c in zip(ev.get("name", []), ev.get("cycle", [])) if n in _WALL_BREAKS}
    ts = {}
    for c, te, tr in zip(cyc.get("cycle", []), cyc.get("ts_epoch", []), cyc.get("ts_round", [])):
        t = te if _ok(te) else tr
        if _ok(t):
            ts[c] = float(t)
    return {c: ts[c] - ts[c - 1] for c in ts if c - 1 in ts and c not in broken
            and ts[c] > ts[c - 1]}


def stage_seconds(v: Any) -> dict[int, dict[str, float]]:
    """Per cycle: self-play (round minutes), train (the epoch's timing.*_s
    summed), eval and dash (the driver's 'cycle_time' event; 0 for a stage
    that did not run) and 'other' = cycle wall - the rest (process start-up).
    The wall runs from epoch end to epoch end (cycle_wall_s), so cycle c
    holds the eval and dash stages that ran after cycle c - 1's epoch. No
    eval / dash entry when that cycle has no event: 'other' then includes
    both."""
    wall = cycle_wall_s(v)
    st = _tables(v).get("stages") or {}
    after = {c + 1: {"eval": float(e or 0.0), "dash": float(d or 0.0)} for c, e, d in
             zip(st.get("cycle", []), st.get("eval_s", []), st.get("dash_s", []))}
    sp = {c: 60.0 * val for c, _x, val in key_pts(v, "minutes")}
    cyc = _tables(v).get("cycles") or {}
    tkeys = [k for k in cyc if k.startswith("timing.") and k.endswith("_s")]
    out: dict[int, dict[str, float]] = {}
    for i, c in enumerate(cyc.get("cycle", [])):
        tr = sum(float(cyc[k][i]) for k in tkeys if _ok(cyc[k][i]))
        if c not in wall:
            continue
        s = sp.get(c, 0.0)
        ed = after.get(c, {})
        out[c] = {"self-play": s, "train": tr, **ed,
                  "other": max(0.0, wall[c] - s - tr - sum(ed.values())), "wall": wall[c]}
    return out


def batch_fill(v: Any, x: str) -> dict:
    """Mean inference batch size per forward: perf.server.items / forwards
    (exact), else the mean of the perf.server.fill histogram's buckets (an
    upper bound: a bucket is the next power of 2)."""
    fw = {c: val for c, _x, val in key_pts(v, "perf.server.forwards") if val > 0}
    pts = [(c, xv, it / fw[c]) for c, xv, it in key_pts(v, "perf.server.items", x) if c in fw]
    if pts:
        return {"": pts}
    acc: dict[int, list] = {}
    for b, bp in dim_pts(v, "perf.server.fill", "bucket", x).items():
        try:
            size = float(b)
        except ValueError:
            continue
        for c, xv, n in bp:
            a = acc.setdefault(c, [xv, 0.0, 0.0])
            a[1] += size * n
            a[2] += n
    return {"": [(c, a[0], a[1] / a[2]) for c, a in sorted(acc.items()) if a[2] > 0]}


def _n_games(v: Any) -> dict[str, dict[int, float]]:
    """{'3p': {cycle: games}} per table size (per_family.games summed over
    the size's families), or per family when no size is declared."""
    fam_n = family_n(v)
    out: dict[str, dict[int, float]] = {}
    for fam, pts in dim_pts(v, "per_family.games", "family").items():
        lv = f"{fam_n[fam]}p" if fam in fam_n else (None if fam_n else fam)
        if lv is None:
            continue
        for c, _x, g in pts:
            out.setdefault(lv, {})[c] = out.get(lv, {}).get(c, 0.0) + g
    return out


def _per_n(v: Any, key: str, x: str) -> dict:
    """A per_family key merged into table sizes, games-weighted (per family
    when the config declares no sizes)."""
    lv = dim_pts(v, key, "family", x)
    fam_n = family_n(v)
    return _by_n(lv, fam_n, dim_pts(v, "per_family.games", "family")) if fam_n else lv


def game_length(v: Any, x: str) -> dict:
    """Median game length per N (per_family.median_len: logged steps = the
    learner seats' decisions; a games-weighted mean over the size's
    families)."""
    return _per_n(v, "per_family.median_len", x)


def length_spread(v: Any, x: str) -> dict:
    """p90 / p10 of game length per N (per_family.p90_len / p10_len)."""
    hi, lo = dim_pts(v, "per_family.p90_len", "family", x), dim_pts(v, "per_family.p10_len",
                                                                     "family", x)
    ratio = {}
    for fam, pts in hi.items():
        low = {c: val for c, _x, val in lo.get(fam, [])}
        r = [(c, xv, val / low[c]) for c, xv, val in pts if low.get(c, 0) > 0]
        if r:
            ratio[fam] = r
    fam_n = family_n(v)
    return _by_n(ratio, fam_n, dim_pts(v, "per_family.games", "family")) if fam_n else ratio


def tie_share(v: Any, x: str) -> dict:
    """Share of finished games whose best primary result is shared
    (per_family.tie_frac; null in coop games)."""
    return _per_n(v, "per_family.tie_frac", x)


NOT_LOGGED = {
    # sub-panels without data in any shown run: a note that names the missing
    # key, not an empty chart
    "length_spread": "Game length p90 / p10 per N: not logged in these runs (no "
                     "per_family.p10_len / p90_len in the round summary).",
    "ties": "Tie share per N: not logged in these runs (no per_family.tie_frac in the round "
            "summary; a cooperative game never has one).",
    "bias": "Value bias mean(v − y): not logged in these runs (no held_out.<stream>.bias).",
    "tokens": "Token distinctness: not logged in these runs (no metrics.tokens in the epoch "
              "event: an older run, a custom network that does not report its tokens, or one "
              "without entity sets and grids).",
    "stages": "Stage wall times: some cycles have no cycle_time event, so their 'other' also "
              "holds the eval and dash stages.",
}


def _stage_notes(ctx: PanelCtx) -> list[str]:
    """The 'stages' note, when a drawn cycle has no logged eval / dash time."""
    return ([NOT_LOGGED["stages"]] if any("eval" not in s for r in ctx.runs
                                          for s in stage_seconds(ctx.views[r]).values()) else [])


def gpu_series(v: Any, x: str = "step") -> dict[str, list[tuple]]:
    """Per cycle: the max dedicated and shared MB over the cycle's samples."""
    g = _tables(v).get("gpu") or {}
    cx = _cycle_x(v, x)
    ded: dict[int, float] = {}
    sh: dict[int, float] = {}
    for c, d, dm, s, sm in zip(g.get("cycle", []), g.get("dedicated_mb", []),
                               g.get("dedicated_max_mb", []), g.get("shared_mb", []),
                               g.get("shared_max_mb", [])):
        if c not in cx:
            continue
        dv = dm if _ok(dm) else d
        sv = sm if _ok(sm) else s
        if _ok(dv):
            ded[c] = max(ded.get(c, 0.0), float(dv))
        if _ok(sv):
            sh[c] = max(sh.get(c, 0.0), float(sv))
    out = {}
    if ded:
        out["dedicated"] = [(c, cx[c], ded[c]) for c in sorted(ded)]
    if sh:
        out["shared"] = [(c, cx[c], sh[c]) for c in sorted(sh)]
    return out


def gpu_baseline(v: Any, n: int = 3) -> float | None:
    """Median of the first n cycles' lowest shared_mb (= episodes.gpu_baseline)."""
    g = _tables(v).get("gpu") or {}
    lows: dict[int, float] = {}
    for c, s in zip(g.get("cycle", []), g.get("shared_mb", [])):
        if _ok(s):
            lows[c] = min(lows.get(c, float("inf")), float(s))
    vals = [lows[c] for c in sorted(lows)[:n]]
    return float(np.median(vals)) if vals else None


def _gpu_band(v: Any) -> tuple | None:
    b = gpu_baseline(v)
    return None if b is None else (b + GPU_SPILL_MB, ">", "hard", "spill: baseline + 200 MB")


def _gpu_part(part: str) -> Callable[[Any, str], dict]:
    return lambda v, x: {"": gpu_series(v, x).get(part) or []}


def _gpu_refs(v: Any) -> list[tuple]:
    b = gpu_baseline(v)
    return [] if b is None else [(b, "shared baseline")]


def _phase_ms(v: Any, x: str) -> dict:
    acc: dict[str, dict[int, list]] = {}
    for part in ("encode_ms", "apply_ms", "cells_ms"):
        for ph, pts in dim_pts(v, f"per_phase.{part}", "phase", x).items():
            for c, xv, val in pts:
                acc.setdefault(ph, {}).setdefault(c, [xv, 0.0])[1] += val
    return {ph: [(c, a[0], a[1]) for c, a in sorted(d.items())] for ph, d in sorted(acc.items())}


def _loss_parts(v: Any, x: str) -> dict:
    cyc = _tables(v).get("cycles") or {}
    keys = sorted(k for k in cyc if k.startswith("parts_median.L_") or k == "parts_median.loss")
    return {k.split(".", 1)[1]: key_pts(v, k, x) for k in keys}


# ---------------------------------------------------------------------------
# strength sub-panels (dynamic: they depend on the runs' anchors)
def primary_anchor(views: Sequence[Any]) -> str | None:
    """The strongest bot of the first run with a refit (highest refit Elo):
    the anchor the health grid shows."""
    for v in views:
        ref = (v.strength or {}).get("refit") or {}
        bots = [o for o in ref.get("others") or [] if str(o.get("entrant", "")).startswith(
            "bot:") and _ok(o.get("elo"))]
        if bots:
            return max(bots, key=lambda o: o["elo"])["entrant"]
    for v in views:
        anchors = sorted({a["points"][0].get("anchor") for a in
                          ((v.strength or {}).get("anchors") or {}).values()
                          if a.get("points") and a["points"][0].get("design") ==
                          "bot_vs_learners"})
        if anchors:
            return anchors[0]
    return None


def _fair_ref(v: Any, sid: str) -> list[tuple[float, str]]:
    """The 1.0 fair-share line, only for a scaled anchor series (an
    unscaled mix share has no fair line; strength.py)."""
    a = ((v.strength or {}).get("anchors") or {}).get(sid) or {}
    return [(1.0, "fair share")] if (a.get("points") or [{}])[0].get("scaled", True) else []


def anchor_pts(v: Any, sid: str, x: str, a: Mapping[str, Any] | None = None
               ) -> dict[str, list[tuple]]:
    """(cycle, x, score, lo, hi, games) of one anchor series (or of the
    given series `a`)."""
    if a is None:
        a = ((v.strength or {}).get("anchors") or {}).get(sid) or {}
    cx = _cycle_x(v, x)
    pts = []
    for p in a.get("points") or []:
        if not _ok(p.get("score")):
            continue
        xv = p.get("cycle") if x == "cycle" else p.get("step")
        if xv is None:
            xv = cx.get(p.get("cycle"))
        if xv is not None:
            pts.append((p.get("cycle"), xv, float(p["score"]),
                        p["lo"] if _ok(p.get("lo")) else None,
                        p["hi"] if _ok(p.get("hi")) else None,
                        p.get("n_games")))
    return {"": pts}


def vs_prev_pts(v: Any, sid: str, x: str) -> dict[str, list[tuple]]:
    """The newest checkpoint vs the previous one at one N (strength
    ['vs_prev_n']): (cycle, x, score, lo, hi, games)."""
    a = ((v.strength or {}).get("vs_prev_n") or {}).get(sid) or {}
    return anchor_pts(v, sid, x, a)


def _vs_prev_subs(ctx: PanelCtx) -> list[Sub]:
    """Policy area: "vs previous checkpoint (fair = 1)" per N > 2; the title
    carries the streak flag (upper CI < 1 at each of the last 3+ evals)."""
    if ctx is None:
        return []
    sids: dict[str, Any] = {}
    flags: dict[str, list[str]] = {}
    for r in ctx.runs:
        for sid, a in ((ctx.views[r].strength or {}).get("vs_prev_n") or {}).items():
            sids.setdefault(sid, a.get("n"))
            st = a.get("streak") or {}
            if st.get("flagged"):
                flags.setdefault(sid, []).append(
                    f"{r + ' ' if len(ctx.runs) > 1 else ''}below 1 for {st['streak']} evals")
    subs = []
    for sid in sorted(sids, key=lambda s: int(sids[s]) if str(sids[s]).isdigit() else 99):
        title = " · ".join([f"vs previous checkpoint (fair = 1) · {sids[sid]}p", *flags.get(sid, [])])
        subs.append(Sub(title, sid, (lambda s: lambda v, x: vs_prev_pts(v, s, x))(sid),
                        dots=True, refs=_fair_prev, n_hover=True))
    return subs


def _fair_prev(v: Any) -> list[tuple]:
    return [(1.0, "as strong as previous")]


def vs_prev_flags(v: Any) -> list[str]:
    """'4p (5 evals)' per flagged vs-prev series of one run."""
    out = []
    for a in ((v.strength or {}).get("vs_prev_n") or {}).values():
        st = a.get("streak") or {}
        if st.get("flagged"):
            out.append(f"{a.get('n')}p ({st['streak']} evals)")
    return out


def _strength_subs(ctx: PanelCtx) -> list[Sub]:
    views = [ctx.views[r] for r in ctx.runs]
    subs: list[Sub] = []
    anchor = primary_anchor(views)
    sids: dict[str, tuple] = {}
    for v in views:
        for sid, a in ((v.strength or {}).get("anchors") or {}).items():
            p0 = (a.get("points") or [{}])[0]
            if p0.get("design") == "bot_vs_learners" and p0.get("anchor") == anchor:
                sids[sid] = (0, str(p0.get("n")), sid)
            elif p0.get("design") == "learner_vs_bots":
                sids[sid] = (1, str(p0.get("n")), sid)
    # the HEADLINE score per N only (the Runs table's): 1 learner vs bots when
    # logged, else the primary anchor vs learners; the full set and the Elo
    # live on Strength
    design = 1 if any(d == 1 for d, _n, _s in sids.values()) else 0
    for sid, (d, n, _s) in sorted(sids.items(), key=lambda kv: kv[1]):
        if d != design:
            continue
        nn = n if n.endswith("p") or n == "mix" else f"{n}p"
        title = (f"fair share vs {anchor} · {nn}" if d == 0
                 else f"fair share among bots · {nn} (learner vs bots)")
        subs.append(Sub(title, sid, (lambda s: lambda v, x: anchor_pts(v, s, x))(sid),
                        fmt=lambda val: fmt.num(val), dots=True,
                        refs=(lambda s: lambda v: _fair_ref(v, s))(sid), n_hover=True))
    return subs


# ---------------------------------------------------------------------------
# cells
@dataclass
class Cell:
    id: str
    title: str
    subs: Callable[[PanelCtx], list[Sub]]
    empty: tuple[str, str, str]
    alarms: tuple[str, ...] = ()
    summary: Callable[[Any], str] = lambda v: ""
    more: bool = False
    # a status beyond the alarm episodes (view -> status | None),
    # page notes (ctx -> lines) and extra figures drawn under the cell
    # (panel ids of /api/figure/health/<id>, with their titles)
    status: Callable[[Any], dict | None] | None = None
    notes: Callable[[PanelCtx], list[str]] | None = None
    extras: tuple[tuple[str, str], ...] = ()


def _fixed(*subs: Sub) -> Callable[[PanelCtx], list[Sub]]:
    return lambda ctx: list(subs)


def _policy_subs(ctx: PanelCtx) -> list[Sub]:
    """Entropy and action-mix TV; plus the retreat-to-inaction sub-panels
    when a shown run's game declares passive moves (DashDecl.passive):
    passive share per phase, decisions per game and margin per seating entry
    (vs-bots games show retreat as fewer decisions and a smaller margin)."""
    subs = [Sub("normalised entropy per phase", "unit", _split("entropy_norm", "phase"),
                band=_entropy_band, refs=_entropy_refs),
            Sub("action-mix TV to previous cycle", "tv", action_tv)]
    from bgrl.dash.views import game as G
    runs = ctx.runs if ctx is not None else []
    passive = [r for r in runs if G.decl_of(ctx.views[r]).dash.passive]
    if passive:
        subs += [Sub("passive share per phase (declared passive moves)", "prob",
                     G.passive_share, fmt.prob, pct=True, runs=passive),
                 Sub("decisions per game, per seating entry", "key:per_entry.decisions_mean",
                     G.entry_series("per_entry.decisions_mean"), runs=passive),
                 Sub("margin per game, per seating entry (vs bots: margin vs bots)",
                     "key:per_entry.margin_mean", G.entry_series("per_entry.margin_mean"),
                     runs=passive)]
    return subs + _vs_prev_subs(ctx)


ELO_WINDOW = 5                  # = the refit table's rolling window (dash.strength)


def elo_headline(s: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The Strength headline: the refit Elo's ROLLING median over the last
    ELO_WINDOW own checkpoints with its IQR, "median +528 (IQR 487–554, last 5)" -- never the newest
    checkpoint's Elo (one checkpoint is mostly noise). {median, q25, q75, n,
    cycle, text} or None before the first mini-eval."""
    ref = (s or {}).get("refit") or {}
    own = list(ref.get("checkpoints") or [])
    i = next((j for j in range(len(own) - 1, -1, -1) if _ok(own[j].get("median"))), None)
    if i is None:
        return None
    p = own[i]
    n = sum(1 for q in own[max(0, i - ELO_WINDOW + 1): i + 1] if _ok(q.get("elo")))
    inner = ", ".join(b for b in (fmt.iqr(p.get("q25"), p.get("q75"), fmt.elo), f"last {n}") if b)
    return {"median": p["median"], "q25": p.get("q25"), "q75": p.get("q75"), "n": n,
            "cycle": ref.get("cycle"), "step": p.get("step"),
            "text": f"median {fmt.elo(p['median'])} ({inner})"}


def _sum_strength(v: Any) -> str:
    s = v.strength or {}
    ref = s.get("refit") or {}
    own = [p for p in ref.get("checkpoints") or [] if _ok(p.get("elo"))]
    hd = elo_headline(s)
    if not own or hd is None:
        return "no mini-eval yet"
    tr = (ref.get("trend") or {}).get("verdict")
    # the rolling median, never the newest checkpoint
    bits = [hd["text"]]
    # the subjects by name, "Elo flat · bot:greedy 4p down", and
    # "k of n series down (expected by chance: x)"
    g = gating.strength_verdict(s)
    if not g["bits"] and tr and tr != "unknown":
        bits.append(f"Elo {tr}")
    bits += g["bits"]
    return " · ".join(bits)


def _sum_data(v: Any) -> str:
    bits = []
    r = _last(v, "resolved_frac")
    if r is not None:
        bits.append(f"resolved {fmt.prob(r)}")
    cov = _last(v, "derived.window_coverage.p10")
    if cov is not None:
        bits.append(f"coverage p10 {fmt.num(cov)}")
    rung = _last(v, "plan.rung")
    if rung is not None:
        bits.append(f"rung {int(rung)}")
    return " · ".join(bits)


def _sum_learner(v: Any) -> str:
    bits = []
    kl = _kl_x(v, "step")[""]
    if kl:
        bits.append(f"probe KL {kl[-1][2]:.1f}× target")
    mode = _cfg(v, "learner.kl_stop.mode")
    if mode:
        bits.append(f"kl_stop {mode}")
    r = _last(v, "ratio.p95")
    if r is not None:
        bits.append(f"ratio p95 {fmt.num(r)}")
    r5 = _last(v, "ratio.p05")             # the low tail too
    if r5 is not None:
        bits.append(f"p05 {fmt.num(r5)}")
    return " · ".join(bits)


def _sum_value(v: Any) -> str:
    bits = [f"BSS {k} {fmt.prob(p[-1][2])}" for k, p in _held_out("bss")(v, "step").items() if p]
    bits += [f"EV {k} {fmt.num(p[-1][2])}" for k, p in
             _held_out("explained_variance")(v, "step").items() if p]
    return " · ".join(bits)


def _sum_policy(v: Any) -> str:
    ent = dim_pts(v, "entropy_norm", "phase")
    last = {ph: p[-1][2] for ph, p in ent.items() if p}
    if not last:
        return ""
    ph = min(last, key=last.get)
    bits = [f"min entropy {fmt.num(last[ph])} ({ph})"]
    fl = vs_prev_flags(v)
    if fl:
        bits.append("vs previous below 1: " + ", ".join(fl))
    return " · ".join(bits)


def _policy_status(v: Any) -> dict | None:
    """warn when a vs-previous series has its streak flag up (the newest
    checkpoint lost to its predecessor beyond noise at 3+ evals in a row),
    unless the alarms already say more."""
    fl = vs_prev_flags(v)
    if not fl:
        return None
    return {"level": "warn", "word": "vs previous below 1: " + ", ".join(fl), "alarms": []}


def _sum_system(v: Any) -> str:
    bits = []
    g = _games_per_min(v, "step").get("per round minute") or []
    if g:
        bits.append(f"{fmt.count(g[-1][2])} games/min")
    bf = batch_fill(v, "step")[""]
    if bf:
        bits.append(f"batch {fmt.num(bf[-1][2])}")
    gs = gpu_series(v)
    if gs.get("dedicated"):
        bits.append(f"GPU {fmt.mb(gs['dedicated'][-1][2])}")
    if gs.get("shared"):
        bits.append(f"shared {fmt.mb(gs['shared'][-1][2])}")
    return " · ".join(bits)


CELLS: dict[str, Cell] = {c.id: c for c in [
    Cell("strength", "Strength", _strength_subs,
         ("no mini-eval yet in the selected runs",
          "the first mini-eval runs after a run's first training cycle",
          "bgrl-run <run file>  (eval.enabled = true)"),
         summary=_sum_strength),
    Cell("data", "Data", _fixed(
        Sub("resolved %", "prob", _one("resolved_frac"), fmt.prob, band=_res_band, pct=True,
            alarms=("abandoned",)),
        Sub("truncated share per N", "prob", _trunc, fmt.prob, pct=True),
        Sub("window coverage p10", "unit", _one("derived.window_coverage.p10")),
        Sub("shortfall rung", "count", _one("plan.rung"), band=_rung_band,
            alarms=("shortfall",)),
        # framework defaults: length, spread, ties, seat share
        Sub("median game length per N (logged decisions)", "key:per_family.median_len",
            game_length),
        Sub("game length p90 / p10 per N", "key:length_spread", length_spread,
            absent="length_spread"),
        Sub("tie share per N", "prob", tie_share, fmt.prob, pct=True, absent="ties"),
        Sub("seat share × N per N (declared per_seat_share keys; 1 = fair)", "per_seat_share",
            seat_share, dots=True, refs=_fair_one, n_hover=True),
        # one panel per GAME role (role_of),
        # runs overlaid; past 4 roles the role x cycle heatmap under the cell
        Sub("win share × N per role (self-play; 1 = an equal share)", "role_share",
            role_share, dots=True, refs=_equal_one, n_hover=True)),
        ("no self-play round summaries logged yet", "they appear after the first round", ""),
        alarms=("shortfall", "abandoned"), summary=_sum_data),
    Cell("learner", "Learner", _fixed(
        Sub("probe KL × kl_target", "kl_x_target", _kl_x, band=_kl_band,
            alarms=("probe_kl",), ratio=True),
        Sub("ratio p95 (π/μ)", "key:ratio.p95", _one("ratio.p95"),
            band=_max_band("ratio_p95_max"), alarms=("ratio",), ratio=True),
        # the low tail; near 0 = stale or over-tempered data
        Sub("ratio p05 (π/μ; near 0 = stale or over-tempered rows)", "key:ratio.p05",
            _one("ratio.p05"), band=_max_band("ratio_p05_min"), alarms=("ratio_p05",),
            ratio=True),
        Sub("sign agreement", "key:metrics.sign_agreement.agreement",
            _one("metrics.sign_agreement.agreement"), band=_max_band("sign_agreement_min"),
            alarms=("sign_agreement",)),
        Sub("magnet KL", "key:metrics.ref_kl", _split("metrics.ref_kl", "ref")),
        Sub("effective lag", "key:metrics.effective_lag",
            _split("metrics.effective_lag", "ref")),
        # spans orders of magnitude: log y by default, like the ratio panels
        Sub("token distinctness (worst set; 0 = all tokens alike)", "key:metrics.tokens.worst",
            token_std, band=_max_band("token_std_min"), alarms=("token_std",), ratio=True,
            absent="tokens")),
        ("no learner epochs logged yet", "they appear after the first training epoch", ""),
        alarms=("probe_kl", "ratio", "sign_agreement", "grad_norm", "neurd", "token_std"),
        summary=_sum_learner),
    Cell("value", "Value", _fixed(
        Sub("held-out BSS (prob streams)", "bss", _held_out("bss"), fmt.prob, pct=True),
        Sub("held-out BSS early vs late in the game (progress deciles 1-3 / 8-10)", "bss",
            _bss_phase, fmt.prob, pct=True),
        Sub("held-out explained variance (real streams)", "ev",
            _held_out("explained_variance")),
        Sub("value bias mean(v − y)", "key:held_out.bias", _held_out("bias"),
            absent="bias")),
        ("no held_out value metrics logged",
         "the learner logs held_out.<stream>.bss / explained_variance when its "
         "held-out split is on; the in-window vs fresh-set gap needs the value job",
         "bgrl-dash compute value --game <pkg>"),
        alarms=("brier",), summary=_sum_value,
        notes=lambda ctx: [n for n in (value_mix_note(ctx),) if n],
        extras=(("value_reliability", "Reliability, latest epoch (held-out, 10 bins)"),)),
    Cell("policy", "Policy", lambda ctx: _policy_subs(ctx),
        ("no entropy or action-mix metrics logged", "they appear after the first round", ""),
        alarms=("entropy",), summary=_sum_policy, status=_policy_status),
    Cell("system", "System", _fixed(
        Sub("games / min (self-play round; whole cycle wall)", "rate:games_per_min",
            _games_per_min, fmt.count),
        # where the time goes, and is the window over-used
        Sub("inference batch size (mean per forward)", "key:perf.server.batch", batch_fill),
        Sub("sample reuse: value presentations per seat-game", "key:value_presentations",
            _one("derived.value_presentations_per_seat_game")),
        Sub("GPU dedicated MB (max per cycle)", "mb", _gpu_part("dedicated"), fmt.mb),
        Sub("GPU shared MB (max per cycle)", "mb", _gpu_part("shared"), fmt.mb,
            band=_gpu_band, refs=_gpu_refs, alarms=("gpu",))),
        ("no throughput or GPU samples logged", "they appear after the first round", ""),
        alarms=("gpu", "stage_fail", "crash"), summary=_sum_system,
        notes=_stage_notes,
        extras=(("stage_time", "Wall time per cycle by stage (minutes)"),)),
    Cell("more", "More health", _fixed(
        Sub("loss parts (median)", "loss", _loss_parts),
        Sub("grad norm p99", "key:grad_norm.p99", _one("grad_norm.p99"),
            band=_max_band("grad_norm_p99_max"), alarms=("grad_norm",)),
        Sub("per-phase ms (encode + apply + cells)", "ms", _phase_ms, fmt.ms)),
        ("no learner epochs logged yet", "", ""), alarms=("grad_norm",),
        summary=lambda v: " · ".join(b for b in (
            f"loss {fmt.num(_last(v, 'parts_median.loss'))}"
            if _last(v, "parts_median.loss") is not None else "",
            f"grad norm p99 {fmt.num(_last(v, 'grad_norm.p99'))}"
            if _last(v, "grad_norm.p99") is not None else "") if b),
        more=True),
]}
GRID = ("strength", "data", "learner", "value", "policy", "system")


# ---------------------------------------------------------------------------
# figures
def _title_ann(fig: dict, text: str) -> None:
    t = theme.tokens()
    fig["layout"]["annotations"].append({
        "xref": "paper", "x": 0, "xanchor": "left", "yref": "paper", "y": 1.0,
        "yanchor": "bottom", "text": text, "showarrow": False,
        "font": {"color": t["text2"], "size": t["annot_size"]}})


def _ref_line(fig: dict, y: float, label: str) -> None:
    """A reference value: dotted hairline, label in the right margin."""
    t = theme.tokens()
    fig["layout"]["shapes"].append({
        "type": "line", "xref": "paper", "x0": 0, "x1": 1, "yref": "y", "y0": y, "y1": y,
        "line": {"color": t["axis"], "width": 1, "dash": "dot"}, "layer": "below"})
    lay.queue_label(fig, y, label)
    lay.add_key(fig, "dotted", "reference value")


YSCALES = ("log", "linear", "clip")     # x-target ratio panels


def _levels_of(ctx: PanelCtx, sub: Sub, x: str) -> list[str]:
    levels: list[str] = []
    for r in ctx.runs:
        if sub.runs is None or r in sub.runs:
            levels += [lv for lv, pts in sub.series(ctx.views[r], x).items() if pts]
    return list(dict.fromkeys(lv for lv in levels if lv))


def split_levels(ctx: PanelCtx, subs: Sequence[Sub], x: str) -> list[Sub]:
    """A split (phase, N, family, loss part, ...) shares its sub-panel, dash
    keyed by the level VALUE (layout.dash_map), for at most 3 levels; past
    that the sub-panel becomes small multiples, one per level, titled with
    the level first. Colour is always the run."""
    out: list[Sub] = []
    for sub in subs:
        levels = _levels_of(ctx, sub, x)
        # dots (estimates with CIs) cannot take a dash: every level is its own
        # sub-panel (e.g. seat share per N)
        if not lay.needs_facets(levels) and not (sub.dots and len(levels) > 1):
            out.append(sub)
            continue
        for lv in sorted(levels, key=lay.natural_key):
            out.append(dataclasses.replace(
                sub, title=f"{lv} · {sub.title}", help_id=sub.help_id or sub_help_id(sub.title),
                series=(lambda f, keep: lambda v, xx: {keep: f(v, xx).get(keep) or []})(
                    sub.series, lv)))
    return out


def _yscale(ctx: PanelCtx, sub: Sub) -> str | None:
    """The y axis of an x-target ratio panel: log (default; the threshold
    is a ratio), linear, or linear clipped at the 99th percentile."""
    if not sub.ratio:
        return None
    ys = ctx.p("ys", "log") or "log"
    if ys not in YSCALES:
        raise HttpError("bad_request", f"ys must be one of {', '.join(YSCALES)}, got {ys!r}",
                        {"field": "ys"})
    return ys


def _clip_p99(fig: dict, extra: Sequence[float]) -> str | None:
    vals = lay.axis_values(fig, "y", roles=("series", "dots"))
    if vals.size < 5:
        return None
    p99 = float(np.quantile(vals, 0.99))
    lo = float(min(vals.min(), *extra)) if extra else float(vals.min())
    hi = max(p99, *extra) if extra else p99
    if vals.max() <= hi:
        return None
    pad = 0.05 * (hi - lo if hi > lo else 1.0)
    fig["layout"]["yaxis"].update(range=[lo - pad, hi + pad], autorange=False)
    return "clipped at p99"


def _sub_figure(ctx: PanelCtx, sub: Sub, x: str, x_range: Sequence[float] | None = None
                ) -> dict | None:
    fig = base.figure(x=x, scale=sub.scale)
    fig["meta"]["plot_px"] = multiples.panel_plot_px(SUB_HEIGHT)   # labels fit the panel
    fig["meta"]["defer_labels"] = True          # placed with its grid (shared y)
    if x_range:
        fig["layout"]["xaxis"]["range"] = list(x_range)
    ys = _yscale(ctx, sub)
    if ys == "log":
        # labelled ticks: lay.log_ticks below, once the series are drawn
        fig["layout"]["yaxis"].update(type="log")
    drawn = []
    runs = [r for r in ctx.runs if sub.runs is None or r in sub.runs]
    dmap = lay.dash_map(_levels_of(ctx, sub, x))     # <= 3 levels here (split_levels)
    for run in runs:
        st = ctx.styles[run]
        v = ctx.views[run]
        levels = {lv: p for lv, p in sub.series(v, x).items() if p}
        for lv, pts in levels.items():
            name = f"{run} · {lv}" if lv else run      # hover; the end label is the run
            xs = [p[1] for p in pts]
            ys_ = [p[2] for p in pts]
            cd = [[sub.fmt(p[2]), str(p[0]) if p[0] is not None else fmt.MISSING]
                  for p in pts]
            tmpl = "%{fullData.name}: %{customdata[0]} · c%{customdata[1]}<extra></extra>"
            if sub.n_hover:
                # games per point in every win-share hover
                for row, p in zip(cd, pts):
                    n = p[5] if len(p) > 5 else None
                    row.append(f" · {fmt.count(n)} games" if _ok(n) else "")
                tmpl = ("%{fullData.name}: %{customdata[0]} · c%{customdata[1]}"
                        "%{customdata[2]}<extra></extra>")
            if sub.dots:
                series.rolling_band(fig, style=st, x=xs, y=ys_, scale=sub.scale)
                lo = [p[3] if len(p) > 3 and p[3] is not None else float("nan") for p in pts]
                hi = [p[4] if len(p) > 4 and p[4] is not None else float("nan") for p in pts]
                tr = series.dots_ci(fig, style=st, x=xs, y=ys_, lo=lo, hi=hi, name=name,
                                    scale=sub.scale, customdata=cd)
                tr["marker"]["size"] = max(6, theme.tokens()["marker_size"] - 2)
            else:
                tr = series.line(fig, style=st, x=xs, y=ys_, name=name, scale=sub.scale,
                                 customdata=cd)
                tr["line"]["dash"] = dmap.get(lv, "solid")
                if len(pts) == 1:
                    tr["mode"] = "lines+markers"
            tr["hovertemplate"] = tmpl
            tr["legendgroup"] = run
            tr["meta"]["split"] = lv
            drawn.append((run, lv, xs[-1], ys_[-1]))
    if not drawn:
        return None
    if not sub.dots:
        lay.key_dashes(fig, dmap)                  # dash = split value (2-3 values)
    first = ctx.views[runs[0]]
    refs = sub.refs(first) if sub.refs else []
    for y, label in refs:
        _ref_line(fig, y, label)
    b = sub.band(first) if sub.band else None
    if ys == "clip":
        note = _clip_p99(fig, [y for y, _ in refs] + ([b[0]] if b else []))
        if note:
            fig["meta"].setdefault("notes", []).append(note)
    if b is not None:
        series.threshold_band(fig, threshold=b[0], op=b[1], tier=b[2], label=b[3])
    if ys == "log":                    # labelled ticks over the data + threshold
        tv = lay.log_ticks(list(lay.axis_values(fig, "y", roles=("series", "dots")))
                           + [y for y, _ in refs] + ([b[0]] if b else []))
        if tv:
            fig["layout"]["yaxis"].update(tickvals=tv, ticktext=[f"{v:g}" for v in tv])
    # legend rules, tight range for a constant series, thin marks past 2 runs,
    # x-unified hover, and ONE label pass: run end labels with the threshold /
    # reference labels
    base.finalize(fig, ctx.styles, fmt_value=(lambda v: f"{v:.0%}") if sub.pct else sub.fmt,
                  header=sub.title)
    if sub.pct:
        fig["layout"]["yaxis"]["tickformat"] = ".0%"
    if ys:
        fig["meta"]["yscale"] = ys
    return fig


def _sub_title(sub: Sub, fig: dict) -> str:
    return " · ".join([sub.title, *(fig["meta"].get("notes") or [])])


def cell_figure(ctx: PanelCtx, cell_id: str) -> dict:
    x = _x_of(ctx)
    cell = CELLS[cell_id]
    xr = x_range(ctx, x)
    subs = split_levels(ctx, cell.subs(ctx), x)
    pairs = [(s, f) for s, f in ((s, _sub_figure(ctx, s, x, xr)) for s in subs)
             if f is not None]
    if not pairs:
        return empty(*cell.empty, x=x)
    figs = [f for _s, f in pairs]
    if cell.alarms:
        # an episode tints the sub-panel(s) of its own alarm; an alarm that no
        # sub-panel claims (stage_fail, abandoned, ...) tints the whole cell.
        # The runs' spans are drawn once as a union, and not at all when they
        # cover > 80% of the range
        spans = [s for r in ctx.runs for s in episode_spans(ctx.views[r], cell.alarms, x)]
        claimed = tuple(p for s in subs for p in s.alarms)
        for s, f in pairs:
            series.episode_tints(f, [sp for sp in spans
                                     if any(sp["alarm"].startswith(p) for p in s.alarms)
                                     or not any(sp["alarm"].startswith(p) for p in claimed)],
                                 x_range=xr)
    titles = [_sub_title(s, f) for s, f in pairs]
    if len(figs) > 1:
        fig = multiples.combine(figs, titles=titles, panel_height=SUB_HEIGHT, html_titles=True)
    else:
        fig = figs[0]
        lay.flush_labels(fig)
        _title_ann(fig, titles[0])
        fig["layout"]["annotations"][-1].update({"visible": False, "name": "panel-title"})
        fig["meta"]["panel_titles"] = [{"i": 0, "x": "x", "y": "y", "text": titles[0],
                                        "full": None}]
        m = fig["layout"].setdefault("margin", {})
        m.update({"l": 52, "t": 24, "b": 40, "r": max(16, int(m.get("r") or 0))})
    # each sub-panel's title is HTML with its own info icon (lib.js)
    for pt in fig["meta"].get("panel_titles") or []:
        s = pairs[pt["i"]][0]
        sid = s.help_id or sub_help_id(s.title)
        pt["help"] = f"@health.sub.{sid}" if sid else None
    fig["meta"]["cell"] = cell_id
    fig["meta"]["x_range"] = xr
    ys = {f["meta"].get("yscale") for f in figs} - {None}
    if ys:
        fig["meta"]["yscale"] = ys.pop()
    # the event lane row + config / fork / rollback guides
    lane.attach(fig, ctx, x, alarms=cell.alarms)
    return fig


for _cid in CELLS:
    panel("health", _cid)((lambda c: lambda ctx: cell_figure(ctx, c))(_cid))


# ---------------------------------------------------------------------------
# extra figures under a cell
def calibration(v: Any) -> dict[str, dict[str, Any]]:
    """The LATEST epoch's reliability bins per prob stream, from
    held_out.<stream>.calibration.{v, y, n} (bin = one of 10 equal-width
    forecast bins; v = mean forecast, y = observed rate, n = rows; empty bins
    are skipped): {stream: {cycle, v, y, n}}."""
    cat = _tables(v).get("keys") or {}
    out: dict[str, dict[str, Any]] = {}
    for k, d in zip(cat.get("key") or [], cat.get("dims") or []):
        m = re.match(r"^held_out\.([^.]+)\.calibration\.v$", k)
        if not m or list(d or []) != ["bin"]:
            continue
        s = m.group(1)
        parts = {f: dim_pts(v, f"held_out.{s}.calibration.{f}", "bin", "cycle")
                 for f in ("v", "y", "n")}
        last = max((p[-1][0] for p in parts["v"].values() if p), default=None)
        if last is None:
            continue
        rows = []
        for b in sorted(parts["v"], key=lambda b: int(b) if b.isdigit() else 0):
            at = {f: next((val for c, _x, val in parts[f].get(b, []) if c == last), None)
                  for f in ("v", "y", "n")}
            if _ok(at["v"]) and _ok(at["y"]) and (at["n"] is None or at["n"] > 0):
                rows.append(at)
        if rows:
            out[s] = {"cycle": last, "v": [r["v"] for r in rows], "y": [r["y"] for r in rows],
                      "n": [r["n"] for r in rows]}
    return out


@panel("health", "value_reliability")
def reliability_figure(ctx: PanelCtx) -> dict:
    """Reliability diagram of the latest epoch: observed rate vs mean
    forecast per bin, per run and prob stream, with the diagonal."""
    fig = base.figure(x="step", x_title="forecast (mean per bin)", y_title="observed rate",
                      scale="prob")
    for run in ctx.runs:
        for s, c in calibration(ctx.views[run]).items():
            cd = [[fmt.prob(v_), fmt.prob(y_), fmt.count(n_) if _ok(n_) else fmt.MISSING]
                  for v_, y_, n_ in zip(c["v"], c["y"], c["n"])]
            tr = series.line(fig, style=ctx.styles[run], x=c["v"], y=c["y"],
                             name=f"{run} · {s} · c{c['cycle']}", scale="prob", customdata=cd)
            tr["mode"] = "lines+markers"
            tr["hovertemplate"] = ("%{fullData.name}: forecast %{customdata[0]} · observed "
                                   "%{customdata[1]} · %{customdata[2]} rows<extra></extra>")
    if not fig["data"]:
        return empty("no reliability bins logged",
                     "these runs have no held_out.<stream>.calibration; the value "
                     "job's calibration curves are on the Gallery tab",
                     "bgrl-dash compute <run> --game <pkg> --jobs value --missing")
    t = theme.tokens()
    fig["layout"]["shapes"].append({"type": "line", "xref": "x", "yref": "y", "x0": 0, "y0": 0,
                                    "x1": 1, "y1": 1, "layer": "below",
                                    "line": {"color": t["axis"], "width": 1, "dash": "dot"}})
    lay.add_key(fig, "dotted", "perfectly calibrated")
    fig["layout"]["xaxis"].update(range=[0, 1], tickformat=".0%")
    fig["layout"]["yaxis"].update(range=[0, 1], tickformat=".0%")
    base.finalize(fig, ctx.styles, fmt_value=fmt.prob, header="reliability")
    return fig


@panel("health", "stage_time")
def stage_figure(ctx: PanelCtx) -> dict:
    """Wall minutes per cycle split by stage, a stacked bar per cycle and run
    (one sub-panel per run): self-play, train, eval, dash and 'other'
    (start-up; also eval and dash in cycles without a 'cycle_time' event).
    Eval and dash are drawn only for a run in which they took time. Colour =
    the run; the stage is the shade."""
    x = _x_of(ctx)
    xr = x_range(ctx, x)
    figs, titles = [], []
    shades = {"self-play": 1.0, "train": 0.7, "eval": 0.5, "dash": 0.35, "other": 0.2}
    for run in ctx.runs:
        v = ctx.views[run]
        st = stage_seconds(v)
        cx = _cycle_x(v, x)
        cs = [c for c in sorted(st) if c in cx]
        if not cs:
            continue
        fig = base.figure(x=x, y_title="minutes", scale="minutes")
        if xr:
            fig["layout"]["xaxis"]["range"] = list(xr)
        logged = any("eval" in st[c] for c in cs)
        shade = {p: op for p, op in shades.items() if p not in ("eval", "dash")
                 or any(st[c].get(p) for c in cs)}
        for part, op in shade.items():
            ys = [st[c].get(part, 0.0) / 60.0 for c in cs]
            cd = [[fmt.num(y_, 1), str(c), fmt.num(st[c]["wall"] / 60.0, 1)]
                  for y_, c in zip(ys, cs)]
            base.add(fig, {"type": "bar", "x": [cx[c] for c in cs], "y": ys, "name": part,
                           "marker": {"color": ctx.styles[run].colour, "opacity": op},
                           "customdata": cd, "legendgroup": run,
                           "hovertemplate": f"{part}: %{{customdata[0]}} min · c%{{customdata[1]}}"
                                            f" · cycle %{{customdata[2]}} min<extra></extra>"},
                     scale="minutes", run=run, role="bars")
            lay.add_key(fig, "band", f"{part} (shade {int(op * 100)}%)")
        fig["layout"]["barmode"] = "stack"
        fig["meta"]["plot_px"] = multiples.panel_plot_px(SUB_HEIGHT)
        fig["meta"]["defer_labels"] = True
        base.finalize(fig, ctx.styles, fmt_value=lambda m: f"{m:.1f} min", header=run)
        figs.append(fig)
        titles.append(f"{run} · {' / '.join(shade)} "
                      + ("(start-up)" if logged else "(eval, dash, start-up)"))
    if not figs:
        return empty("no cycle wall times yet",
                     "a cycle's wall time needs two consecutive cycles without a restart", x=x)
    if len(figs) == 1:
        fig = figs[0]
        lay.flush_labels(fig)
        _title_ann(fig, titles[0])
    else:
        fig = multiples.combine(figs, titles=titles, panel_height=SUB_HEIGHT)
    fig["layout"]["barmode"] = "stack"
    fig["meta"]["x_range"] = xr
    lane.attach(fig, ctx, x)                       # event lane row
    return fig


# ---------------------------------------------------------------------------
# subtitles: current value + status per run
def cell_status(v: Any, prefixes: Sequence[str]) -> dict[str, Any]:
    """{level: ok|warn|bad|muted, word, alarms}: an active HARD episode ->
    bad; a NEW (or escalated) one -> warn; only chronic / acked -> muted
    (shown, never red); none -> ok."""
    eps = [e for e in v.episodes if e.state != "CLEARED"
           and any(e.alarm.startswith(p) for p in prefixes)]
    names = [e.alarm for e in eps]
    hard = [e for e in eps if e.tier == "hard"]
    new = [e for e in eps if e.state == "NEW"]
    if hard:
        return {"level": "bad", "word": "hard: " + ", ".join(e.alarm for e in hard),
                "alarms": names}
    # kind new / chronic: the glyph differs in shape AND weight
    if new:
        return {"level": "warn", "word": f"{len(new)} new: " + ", ".join(e.alarm for e in new),
                "alarms": names, "kind": "new"}
    # a CHRONIC episode beyond 3x its threshold stays amber
    standing = [e for e in eps if e.state == "CHRONIC" and getattr(e, "grade", "") == "standing"]
    if standing:
        return {"level": "warn", "word": "standing violation, not noise: " + ", ".join(
            f"{e.alarm} {max(r for r in (e.worst_ratio, e.current_ratio, 0.0) if r is not None):.0f}×"
            for e in standing), "alarms": names, "kind": "chronic"}
    if eps:
        kinds = sorted({e.state.lower() for e in eps})
        return {"level": "muted", "word": "/".join(kinds) + ": " + ", ".join(names),
                "alarms": names}
    return {"level": "ok", "word": "ok", "alarms": []}


def _strength_status(v: Any) -> dict[str, Any]:
    # the primary series or a BH-adjusted family (dash.gating)
    g = gating.strength_verdict(v.strength)
    if g["level"] != "ok":
        return {"level": g["level"], "word": g["word"], "alarms": []}
    return {"level": "ok", "word": "ok", "alarms": []}


LEVEL_RANK = {"bad": 0, "warn": 1, "muted": 2, "ok": 3}


def area_status(cid: str, v: Any) -> dict[str, Any]:
    """One run's status in one area: the Strength rule, else the alarm
    episodes, made worse (never better) by the cell's own status rule
    (Policy: the vs-previous streak)."""
    cell = CELLS[cid]
    st = _strength_status(v) if cid == "strength" else (
        cell_status(v, cell.alarms) if cell.alarms else {"level": "ok", "word": "", "alarms": []})
    extra = cell.status(v) if cell.status else None
    if extra and LEVEL_RANK.get(extra["level"], 3) < LEVEL_RANK.get(st["level"], 3):
        return {**extra, "alarms": st.get("alarms") or []}
    return st


def cell_notes(ctx: PanelCtx, cid: str, x: str = "step") -> list[str]:
    """The cell's notes: its own (cell.notes) plus one line per declared
    sub-panel that waits for logging and has no data in any shown run
    (NOT_LOGGED)."""
    cell = CELLS[cid]
    out = list(cell.notes(ctx)) if cell.notes else []
    for sub in cell.subs(ctx):
        if sub.absent and not any(pts for r in ctx.runs
                                  for pts in sub.series(ctx.views[r], x).values()):
            out.append(NOT_LOGGED[sub.absent])
    return out


def promoted_drawn_in_data(ctx: PanelCtx, prom: Any) -> bool:
    """The game's Health panel only shows declared per_seat_share keys, which
    the Data area already draws with Wilson bands: it is not promoted again,
    it stays on the Game tab."""
    from fnmatch import fnmatchcase
    globs = list(getattr(prom, "series", None) or [])
    keys = {k for r in ctx.runs for k in seat_share_keys(ctx.views[r])}
    return bool(globs and keys) and all(any(fnmatchcase(k, g) for k in keys) for g in globs)


def _reason(st: Mapping[str, Any], summary: str) -> str:
    """One line per matrix cell: the status word when it is not OK, else the
    current values -- never both saying the same thing."""
    word = st.get("word") or ""
    if st.get("level") != "ok" and word:
        return word
    return summary or ("ok" if st.get("level") == "ok" else word)


_EP_ORDER = {"NEW": 0, "CHRONIC": 1, "ACKED": 2}


def _num_or_none(x: Any) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if _ok(f) else None


def episode_fact(e: Any) -> str:
    """'probe_kl_max 1.82 (limit 0.1)': the episode's sub-metric, its value
    (current, else worst) and the threshold it is held against."""
    val = _num_or_none(e.current_value)
    if val is None:
        val = _num_or_none(e.worst_value)
    th = _num_or_none(e.threshold)
    if val is None or th is None:
        return f"{e.alarm} ({e.state.lower()})"
    word = "floor" if str(e.op or "").startswith("<") else "limit"
    return f"{e.alarm} {fmt.num(val)} ({word} {fmt.num(th)})"


def area_fact(cid: str, v: Any, st: Mapping[str, Any], summary: str) -> str:
    """The ONE fact a status-matrix cell holds: not OK
    -> the worst sub-metric against its threshold (hard first, then new,
    then standing, then the largest ratio; "+n more" when several), or the
    family-gated Strength verdict (dash.gating); OK -> Strength's rolling-median
    headline, else the area's first current value. Everything else stays
    in the area subtitle."""
    level = st.get("level")
    if cid == "strength":
        if level != "ok":
            return st.get("word") or "no eval"
        hd = elo_headline(getattr(v, "strength", None))
        return hd["text"] if hd else (summary.split(" · ")[0] if summary else "ok")
    if level == "ok":
        return summary.split(" · ")[0] if summary else "ok"
    cell = CELLS[cid]
    # the cell's own status rule decided the level (Policy: vs previous)
    own = cell.status(v) if cell.status else None
    if own and own.get("word") == st.get("word"):
        return own["word"]
    eps = [e for e in getattr(v, "episodes", None) or [] if e.state != "CLEARED"
           and any(e.alarm.startswith(p) for p in cell.alarms)]
    if not eps:
        return st.get("word") or level or ""

    def rank(e: Any) -> tuple:
        ratio = max((r for r in (e.current_ratio, e.worst_ratio) if _ok(r)), default=0.0)
        return (e.tier != "hard", _EP_ORDER.get(e.state, 3),
                getattr(e, "grade", "") != "standing", -ratio, e.alarm)
    eps.sort(key=rank)
    more = f" +{len(eps) - 1} more" if len(eps) > 1 else ""
    return episode_fact(eps[0]) + more


def area_collapse(ctx: PanelCtx, cid: str, x: str = "step") -> dict | None:
    """An area whose series are all within bounds (status ok for every run)
    and constant collapses to one OK line with sparklines."""
    cell = CELLS[cid]
    if not cell.alarms and cid == "strength":
        return None
    for r in ctx.runs:
        if area_status(cid, ctx.views[r])["level"] != "ok":
            return None
    parts, sparks, any_pts = [], [], False
    for sub in cell.subs(ctx):
        vals: list[float] = []
        for r in ctx.runs:
            if sub.runs is not None and r not in sub.runs:
                continue
            for lv, pts in sub.series(ctx.views[r], x).items():
                ys = [p[2] for p in pts if p[2] is not None]
                if not ys:
                    continue
                any_pts = True
                if lay.tight_range(ys) is None:
                    return None                    # a series moves: draw the charts
                vals.append(ys[-1])
                sparks.append({"label": sub.title + (f" · {lv}" if lv else ""), "run": r,
                               "spark": ys[-24:]})
        if vals:
            v0 = vals[0]
            same = all(abs(v - v0) <= max(1e-9, 1e-3 * abs(v0)) for v in vals)
            txt = (f"{v0:.0%}" if sub.pct else sub.fmt(v0)) if same else "constant per run"
            parts.append(f"{sub.title} {txt}")
    if not any_pts:
        return None
    return {"line": "All within bounds and constant: " + " · ".join(parts), "sparks": sparks}


def matrix(ctx: PanelCtx, cells: Sequence[Mapping[str, Any]]) -> dict:
    """The status matrix: rows = runs, columns = the
    six areas; a cell = level (shape + colour class) and a one-line reason.
    The worst area (by its worst run) is the default one to open."""
    areas = [c for c in cells if not c["more"]]
    rows = []
    for i, r in enumerate(ctx.runs):
        rc = {}
        for c in areas:
            line = c["lines"][i]
            st = line["status"]
            # ONE untruncated fact per cell; the rest is the
            # area subtitle, and the cell's hover
            word = st.get("word") or ""
            detail = line["text"] + (f" · {word}" if st.get("level") != "ok" and word
                                     and word not in line["text"] else "")
            rc[c["id"]] = {"level": st["level"],
                           "reason": line.get("fact") or _reason(st, line["text"]),
                           "detail": detail, "alarms": st.get("alarms") or [],
                           "kind": st.get("kind") or ""}
        rows.append({"run": r, "cells": rc})

    def worst(cid: str) -> tuple:
        lv = min((LEVEL_RANK.get(row["cells"][cid]["level"], 3) for row in rows), default=3)
        # among 'muted', chronic alarms come before "no eval"
        al = -sum(len(row["cells"][cid]["alarms"]) for row in rows)
        return lv, al, GRID.index(cid)
    w = min((c["id"] for c in areas), key=worst) if areas and rows else None
    return {"areas": [{"id": c["id"], "title": c["title"]} for c in areas], "rows": rows,
            "worst": w}


# The Health glossary: the abbreviations the subtitles and
# panel titles use, each defined by its metric key's help text through the
# Curves picker label (views.curves.picker_label), so the two never disagree.
GLOSSARY: tuple[tuple[str, str], ...] = (
    ("kl_stop", "kl_stop.kl_target"),
    ("BSS", "held_out.win.bss"),
    ("EV", "held_out.margin.explained_variance"),
    ("rung", "plan.rung"),
    ("coverage p10", "derived.window_coverage.p10"),
    ("magnet", "metrics.ref_kl"),
)


def glossary() -> list[dict[str, str]]:
    """[{term, key, text}]: one line per Health abbreviation (text = the
    key's picker label: its help text's first sentence, sentence-cased)."""
    from bgrl.dash import keys as K
    from bgrl.dash.views.curves import picker_label
    return [{"term": t, "key": k, "text": picker_label({"key": k, "help": K.help_of(k)})["label"]}
            for t, k in GLOSSARY]


# sub-panel title prefix -> its help id in bgrl.dash.helptext (first match wins;
# each title is drawn as HTML above its sub-panel with this icon)
SUB_HELP: tuple[tuple[str, str], ...] = (
    ("vs previous checkpoint", "vs_prev"), ("fair share vs ", "anchor_vs_bot"),
    ("fair share among bots", "anchor_among_bots"), ("resolved %", "resolved"),
    ("truncated share", "truncated"), ("window coverage p10", "coverage_p10"),
    ("shortfall rung", "rung"), ("median game length", "game_length"),
    ("game length p90", "length_spread"), ("tie share", "ties"),
    ("seat share", "seat_share"), ("win share", "role_share"), ("probe KL", "probe_kl"),
    ("ratio p95", "ratio_p95"), ("ratio p05", "ratio_p05"),
    ("sign agreement", "sign_agreement"), ("magnet KL", "magnet_kl"),
    ("effective lag", "effective_lag"), ("token distinctness", "token_std"), ("held-out BSS early", "bss_early_late"),
    ("held-out BSS", "bss"), ("held-out explained", "ev"), ("value bias", "value_bias"),
    ("normalised entropy", "entropy"), ("action-mix TV", "action_tv"),
    ("passive share", "passive"), ("decisions per game", "entry_decisions"),
    ("margin per game", "entry_margin"), ("games / min", "games_per_min"),
    ("inference batch", "batch"), ("sample reuse", "reuse"),
    ("GPU dedicated", "gpu_dedicated"), ("GPU shared", "gpu_shared"),
    ("loss parts", "loss_parts"), ("grad norm", "grad_norm"), ("per-phase ms", "phase_ms"),
)


def sub_help_id(title: str) -> str | None:
    """The help id suffix of a Health sub-panel (health.sub.<id>), by its title."""
    return next((i for p, i in SUB_HELP if title.startswith(p)), None)


def sub_help(title: str) -> str:
    """The help text of a Health sub-panel, by its title ('' when unknown)."""
    sid = sub_help_id(title)
    return helptext.ui(f"health.sub.{sid}") if sid else ""


def cell_help(ctx: PanelCtx, cid: str) -> dict:
    """An area's info: the area's text only. Each sub-panel and extra has its
    own icon (meta.panel_titles[].help, health.extra.<id>)."""
    return {"text": helptext.ui(f"health.area.{cid}")}


@payload("health", "grid")
def grid(ctx: PanelCtx) -> dict:
    """The cells with one subtitle line per run, the status matrix, and the
    areas that collapse to an OK line."""
    cells = []
    for cid in GRID + ("more",):
        c = CELLS[cid]
        lines = []
        for run in ctx.runs:
            v = ctx.views[run]
            text, st = c.summary(v) or "no data", area_status(cid, v)
            lines.append({"run": run, "text": text, "status": st,
                          # the matrix cell's one fact
                          "fact": area_fact(cid, v, st, text) if not c.more else None})
        cells.append({"id": cid, "title": c.title, "more": c.more, "lines": lines,
                      "help": cell_help(ctx, cid),            # the area's info
                      # notes (not-logged panels, the data-mix caveat) and
                      # extra figures under the cell
                      "notes": cell_notes(ctx, cid),
                      "extras": [{"id": i, "title": t} for i, t in c.extras]
                      + roles.health_extras(ctx, cid)})     # a heatmap past 4 roles
    notes = []
    if any((ctx.views[r].strength or {}).get("pooled_over_n") for r in ctx.runs):
        # the refit Elo has one scale over all N
        notes.append("Refit Elo is pooled over table sizes (N); the per-N fair-share "
                     "scores are computed from the mini-eval ledgers.")
    for c in cells:
        c["collapsed"] = area_collapse(ctx, c["id"]) if c["id"] != "more" else None
    from bgrl.dash.views import game as G
    prom, pnotes = G.promoted(ctx)
    if prom is not None and promoted_drawn_in_data(ctx, prom):
        pnotes = pnotes + [f"The game's panel {prom.id!r} is drawn in the Data area (seat share "
                           f"× N with Wilson bands); it stays on the Game tab."]
        prom = None
    return {"runs": ctx.runs, "cells": cells, "notes": notes + pnotes,
            "anchor": primary_anchor([ctx.views[r] for r in ctx.runs]),
            "matrix": matrix(ctx, cells),
            # areas with x-target ratio panels: the page offers the y axis toggle
            "ratio_areas": [cid for cid in GRID + ("more",)
                            if any(s.ratio for s in CELLS[cid].subs(ctx))],
            "yscales": list(YSCALES),
            "glossary": glossary(),
            # the game panel promoted to Health (GameHooks.dash, tab 'health')
            "game_panel": {"id": prom.id, "title": prom.title or prom.id, "help": prom.help}
            if prom else None}


__all__ = ["CELLS", "GRID", "Sub", "Cell", "cell_figure", "grid", "cell_status", "key_pts",
           "dim_pts", "action_tv", "gpu_series", "gpu_baseline", "episode_spans",
           "primary_anchor", "anchor_pts", "kl_target", "area_status", "cell_notes",
           "seat_share", "game_length", "length_spread", "tie_share", "batch_fill",
           "cycle_wall_s", "stage_seconds", "spec_mix", "value_mix_note", "calibration",
           "vs_prev_pts", "vs_prev_flags", "NOT_LOGGED", "elo_headline", "area_fact",
           "episode_fact", "GLOSSARY", "glossary"]

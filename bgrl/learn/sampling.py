"""Draw plan, value rows, shortfall ladder, TrajectoryPool.

Pure numpy; every random choice comes from an injected numpy Generator, so a
plan is a pure function of (records, cfg, rng state, need_rows).

Records are GameRecord dicts (bgrl.core.records): only ``meta`` and the
``steps`` columns player / role / phase / turn_id / sampled / behavior_prob
(and cell_head when ``balance`` is on) are read. Games are addressed by
GameRef = (shard_idx, game_idx).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from bgrl.core.errors import ConfigError
from bgrl.learn import strata as ST

GameRef = tuple  # (shard_idx, game_idx)

ROLE_LEARNER, ROLE_OTHER = 0, 1
WINDOW_UNITS = ("all", "own_steps", "turns", "fraction")
LOG_OTHERS = ("none", "value", "value+policy")
CAP_UNITS = ("game", "seat")


# ---------------------------------------------------------------------------
# window
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WindowSpec:
    unit: str = "all"      # 'all' | 'own_steps' | 'turns' | 'fraction'
    size: float = 0        # steps, turns, or a fraction in (0, 1]

    def __post_init__(self):
        if self.unit not in WINDOW_UNITS:
            raise ConfigError(f"window unit {self.unit!r} not in {WINDOW_UNITS}")
        s = self.size
        if self.unit == "own_steps" and not (s >= 1 and float(s).is_integer()):
            raise ConfigError(f"window unit {self.unit!r} needs an integer size >= 1, got {s!r}")
        if self.unit == "turns" and not (s >= 0 and float(s).is_integer()):
            raise ConfigError(f"window unit 'turns' needs an integer size >= 0, got {s!r}")
        if self.unit == "fraction" and not (0 < s <= 1):
            raise ConfigError(f"window unit 'fraction' needs size in (0, 1], got {s!r}")

    def widened(self) -> "WindowSpec":
        """The x2 window of ladder rung 5."""
        if self.unit == "all":
            return self
        if self.unit == "fraction":
            return WindowSpec("fraction", min(1.0, 2 * self.size))
        return WindowSpec(self.unit, max(1, int(2 * self.size)))


def as_window(w: Any) -> WindowSpec:
    if isinstance(w, WindowSpec):
        return w
    if isinstance(w, Mapping):
        return WindowSpec(**dict(w))
    raise ConfigError(f"window must be a WindowSpec or {{unit, size}} mapping, got {w!r}")


def _cols(record: Mapping[str, Any]) -> Mapping[str, np.ndarray]:
    return record["steps"]


def window_lo(record: Mapping[str, Any], seat: int, spec: WindowSpec) -> int:
    """Index (into the record's step arrays) of `seat`'s first eligible step;
    T (no eligible step) when the seat has none. A seat's eligible steps are
    its own steps with index >= the returned value."""
    spec = as_window(spec)
    st = _cols(record)
    player = np.asarray(st["player"])
    T = int(player.shape[0])
    own = np.flatnonzero(player == seat)
    if own.size == 0:
        return T
    if spec.unit == "all":
        return int(own[0])
    if spec.unit == "own_steps":
        return int(own[-int(spec.size):][0])
    if spec.unit == "fraction":
        m = max(1, math.ceil(spec.size * own.size))
        return int(own[-m:][0])
    tid = np.asarray(st["turn_id"])                  # 'turns'
    final = int(tid.max())                           # last logged step's turn
    sel = own[tid[own] >= final - int(spec.size)]
    return int(sel[0]) if sel.size else T


# ---------------------------------------------------------------------------
# config (LearnerConfig fields read here; any object with these attrs works)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SamplingConfig:
    window: Any = field(default_factory=WindowSpec)
    value_window: Any = None
    cap: int = 64
    cap_unit: str = "game"                       # 'game' | 'seat': what `cap` counts per
    other_cap: int = 16                          # per game, whatever cap_unit is
    value_rows_per_seat_game: int = 12
    unsampled_value_rows: bool = False
    phase_weight: Mapping[Any, float] = field(default_factory=dict)
    phase_cap: Mapping[Any, int] = field(default_factory=dict)   # per game
    family_weight: Mapping[str, float] = field(default_factory=dict)
    other_row_weight: float = 1.0
    balance: Any = field(default_factory=lambda: dataclasses.asdict(ST.BalanceSpec()))
    min_pool_ratio: float = 4
    window_shards: int = 1
    max_window_shards: int = 1
    shortfall_widen_window: bool = False
    log_others: str = "none"                     # copied from play.log_others


_DEFAULTS = SamplingConfig()


def _get(cfg: Any, name: str) -> Any:
    return getattr(cfg, name, getattr(_DEFAULTS, name))


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GameDraw:
    game: GameRef
    steps: np.ndarray        # int32 drawn step indices (sorted; may repeat)
    policy_w: np.ndarray     # float32, 1 = policy row
    value_w: np.ndarray      # float32, 1 = value row (k per seat); a weight with
                             # balance.value_rows 'balanced'
    row_w: np.ndarray        # float32 phase / family / other weights
    lo: int                  # min(steps), for targets
    balance_w: np.ndarray | None = None   # float32 importance weights; None: balance off


@dataclass(frozen=True)
class DrawPlan:
    draws: list
    cap: int
    rung: int
    admit_truncated: bool
    with_replacement: bool
    window_shards_used: int
    widened_window: bool
    notes: list
    pool_games: int = 0       # games considered (admitted or not)
    admitted_games: int = 0
    rows: int = 0
    shortfall: int = 0
    cap_unit: str = "game"
    eligible_rows: int = 0    # learner rows of the admitted games before any cap
    discarded_frac: float | None = None   # share of those no draw took (None: none eligible)
    balance: list | None = None   # one dict per stratum (_rebalance); None: balance off

    @property
    def total_rows(self) -> int:
        return self.rows


def _as_map(records: Any) -> dict:
    if isinstance(records, Mapping):
        return {tuple(k): v for k, v in records.items()}
    return {(0, i): r for i, r in enumerate(records)}


def _phase_key(key: Any, phases: Sequence[str] | None) -> int:
    if isinstance(key, str):
        if not phases or key not in phases:
            raise ConfigError(f"phase {key!r} needs plan_draws(phases=...) naming it")
        return list(phases).index(key)
    return int(key)


@dataclass
class _Eligible:
    learner: np.ndarray       # step indices
    other: np.ndarray
    pol_ok: np.ndarray        # bool (T,)
    val_ok: np.ndarray        # bool (T,)


def _eligible(record, cfg, spec: WindowSpec, vspec: WindowSpec) -> _Eligible:
    st = _cols(record)
    player = np.asarray(st["player"])
    role = np.asarray(st["role"])
    sampled = np.asarray(st["sampled"]).astype(bool)
    T = player.shape[0]
    idx = np.arange(T)
    in_w = np.zeros(T, bool)
    in_v = np.zeros(T, bool)
    for s in np.unique(player):
        mine = player == s
        in_w |= mine & (idx >= window_lo(record, int(s), spec))
        in_v |= mine & (idx >= window_lo(record, int(s), vspec))
    log_others = _get(cfg, "log_others")
    if log_others not in LOG_OTHERS:
        raise ConfigError(f"log_others {log_others!r} not in {LOG_OTHERS}")
    role_ok = (role == ROLE_LEARNER) | ((role == ROLE_OTHER) & (log_others != "none"))
    pol_role = role == ROLE_LEARNER
    if log_others == "value+policy":
        mu = np.asarray(st["behavior_prob"], dtype=np.float64)
        pol_role = pol_role | ((role == ROLE_OTHER) & np.isfinite(mu))
    pol_ok = in_w & sampled & pol_role & role_ok
    val_ok = in_v & role_ok & (sampled | bool(_get(cfg, "unsampled_value_rows")))
    elig = pol_ok | val_ok
    return _Eligible(np.flatnonzero(elig & (role == ROLE_LEARNER)),
                     np.flatnonzero(elig & (role == ROLE_OTHER)), pol_ok, val_ok)


def _learner_pools(el: _Eligible, player: np.ndarray, unit: str) -> list[np.ndarray]:
    """The step pools `cap` applies to: one per game, or one per learner seat
    (cap_unit 'seat'). Shared by the draw, the self-play quota and rung 4."""
    if unit not in CAP_UNITS:
        raise ConfigError(f"cap_unit {unit!r} not in {CAP_UNITS}")
    if unit == "game":
        return [el.learner]
    seat = np.asarray(player)[el.learner]
    return [el.learner[seat == s] for s in np.unique(seat)]


def _choose(rng: np.random.Generator, pool: np.ndarray, cap: int, replace_: bool) -> np.ndarray:
    if pool.size == 0 or cap <= 0:
        return pool[:0]
    if replace_:
        return rng.choice(pool, size=cap, replace=True)
    if pool.size <= cap:
        return rng.permutation(pool)
    return rng.choice(pool, size=cap, replace=False)


def _draw_game(ref, record, cfg, el: _Eligible, cap: int, other_cap: int,
               replace_: bool, rng, phases) -> GameDraw:
    st = _cols(record)
    player = np.asarray(st["player"])
    role = np.asarray(st["role"])
    phase = np.asarray(st["phase"]).astype(np.int64)
    pcap = {_phase_key(k, phases): int(v) for k, v in dict(_get(cfg, "phase_cap")).items()}
    pools = _learner_pools(el, player, _get(cfg, "cap_unit"))
    mine = [_choose(rng, pool, cap, replace_) for pool in pools]
    if pcap and len(mine) > 1:
        # phase_cap keeps the first rows: without this the low seats win
        mine = [rng.permutation(np.concatenate(mine))]
    drawn = np.concatenate([*mine, _choose(rng, el.other, other_cap, replace_)]).astype(np.int64)
    # per-phase caps drop excess rows of that phase (drawn order is random)
    if pcap and drawn.size:
        keep = np.ones(drawn.size, bool)
        seen: dict[int, int] = {}
        for i, t in enumerate(drawn):
            p = int(phase[t])
            if p in pcap:
                seen[p] = seen.get(p, 0) + 1
                keep[i] = seen[p] <= pcap[p]
        drawn = drawn[keep]
    steps = np.sort(drawn).astype(np.int32)
    n = steps.size
    policy_w = el.pol_ok[steps].astype(np.float32)
    value_w = np.zeros(n, np.float32)
    k = int(_get(cfg, "value_rows_per_seat_game"))
    for pos in _value_groups(el.val_ok[steps], player[steps]):
        # by position: repeated steps keep exactly k
        if k == 0 or pos.size <= k:
            value_w[pos] = 1
        else:
            value_w[rng.choice(pos, size=k, replace=False)] = 1
    lo = int(steps.min()) if n else int(player.shape[0])
    return GameDraw(ref, steps, policy_w, value_w, _row_weights(record, cfg, steps, phases), lo)


def _value_groups(vok: np.ndarray, seat: np.ndarray) -> list[np.ndarray]:
    """Positions of the drawn rows that share one budget of k value rows."""
    return [np.flatnonzero(vok & (seat == s)) for s in np.unique(seat)]


def _row_weights(record, cfg, steps: np.ndarray, phases) -> np.ndarray:
    role = np.asarray(_cols(record)["role"])
    phase = np.asarray(_cols(record)["phase"]).astype(np.int64)
    pw = dict(_get(cfg, "phase_weight"))
    pw = {_phase_key(a, phases): float(b) for a, b in pw.items()}
    fam = record["meta"].get("spec_family")
    fw = float(dict(_get(cfg, "family_weight")).get(fam, 1.0))
    ow = float(_get(cfg, "other_row_weight"))
    return np.array([pw.get(int(phase[t]), 1.0) * fw *
                     (ow if role[t] == ROLE_OTHER else 1.0) for t in steps], np.float32)


def _rebalance(draws: list[GameDraw], records: Mapping, eligible: Mapping, cfg: Any,
               spec: ST.BalanceSpec, rng: np.random.Generator, phases
               ) -> tuple[list[GameDraw], list[dict]]:
    """The balanced pass over a finished uniform draw (learn/strata.py), and
    one dict per stratum: {phase, head, seat, eligible, drawn, weight_min,
    weight_max, repeat}, counting learner policy rows. Rows are only exchanged
    within a cap pool, and within a phase that has a phase_cap, so every cap
    still holds. Role-other rows and value-only rows stay as drawn."""
    # strata and their boosts, from every eligible learner policy row
    cand = {r: el.learner[el.pol_ok[el.learner]] for r, el in eligible.items()}
    cand = {r: c for r, c in cand.items() if c.size}
    if not cand:
        return draws, []
    keys = {r: ST.stratum_keys(_cols(records[r]), spec.by_seat)[c] for r, c in cand.items()}
    seat_games = sum(np.unique(np.asarray(_cols(records[r])["player"])[c]).size
                     for r, c in cand.items())
    strata, natural = np.unique(np.concatenate(list(keys.values())), return_counts=True)
    boost = ST.boosts(spec, natural, seat_games)
    capped = {_phase_key(k, phases) for k in dict(_get(cfg, "phase_cap"))}
    out, hit_s, hit_w, uniq = [], [], [], np.zeros(strata.size, np.int64)
    for d in draws:
        rec, el = records[d.game], eligible[d.game]
        player = np.asarray(_cols(rec)["player"]).astype(np.int64)
        phase = np.asarray(_cols(rec)["phase"]).astype(np.int64)
        learner = np.asarray(_cols(rec)["role"]) == ROLE_LEARNER
        steps, weight = d.steps.copy(), np.ones(player.size)
        moved = el.pol_ok & learner
        pool = cand.get(d.game, el.learner[:0])
        s_of = np.searchsorted(strata, keys[d.game]) if pool.size else pool
        # rows may move inside a group: the cap pool, split by capped phase
        group = np.array([p + 1 if p in capped else 0 for p in phase.tolist()], np.int64)
        if _get(cfg, "cap_unit") == "seat":
            group = group * (player.max(initial=0) + 1) + player
        # the uniform draw treats steps with the same seat and value eligibility alike
        klass = 2 * player + el.val_ok
        fixed = (d.value_w > 0) & (spec.value_rows == "uniform")
        for g in np.unique(group[steps[moved[steps]]]):
            at = np.flatnonzero(moved[steps] & (group[steps] == g))
            mine = group[pool] == g
            sub = pool[mine]
            steps[at], weight[sub] = ST.redraw(rng, sub, steps[at], fixed[at], klass[sub],
                                               boost[s_of[mine]])
        if spec.weight_cap is not None:
            weight = np.minimum(weight, spec.weight_cap)
        value_w = d.value_w
        if spec.value_rows == "balanced":
            value_w = _weighted_value_rows(rng, cfg, d, steps, weight, el.val_ok, player)
        order = np.argsort(steps, kind="stable")
        steps = steps[order]
        out.append(GameDraw(d.game, steps, el.pol_ok[steps].astype(np.float32), value_w[order],
                            _row_weights(rec, cfg, steps, phases), int(steps.min()),
                            weight[steps].astype(np.float32)))
        mine = steps[moved[steps]]
        s = s_of[np.searchsorted(pool, mine)]
        hit_s.append(s)
        hit_w.append(weight[mine])
        np.add.at(uniq, s_of[np.isin(pool, mine)], 1)
    s = np.concatenate(hit_s) if hit_s else np.zeros(0, np.int64)
    w = np.concatenate(hit_w) if hit_w else np.zeros(0)
    stats = []
    for i, key in enumerate(strata):
        wi = w[s == i]
        ph, head, seat = ST.split_key(key)
        stats.append({"phase": ph, "head": head, "seat": seat, "eligible": int(natural[i]),
                      "drawn": int(wi.size),
                      "weight_min": float(wi.min()) if wi.size else None,
                      "weight_max": float(wi.max()) if wi.size else None,
                      "repeat": wi.size / int(uniq[i]) if wi.size else None})
    return out, stats


def _weighted_value_rows(rng, cfg, d: GameDraw, steps: np.ndarray, weight: np.ndarray,
                         val_ok: np.ndarray, player: np.ndarray) -> np.ndarray:
    """balance.value_rows 'balanced': k value rows per seat from the balanced
    rows. The weight also corrects for the changed number of rows per seat."""
    k = int(_get(cfg, "value_rows_per_seat_game"))
    out = np.zeros(steps.size, np.float32)
    share = {}                       # value rows / value-eligible rows of the uniform draw
    for pos in _value_groups(val_ok[d.steps], player[d.steps]):
        if pos.size:
            share[int(player[d.steps[pos[0]]])] = float(d.value_w[pos].mean())
    for pos in _value_groups(val_ok[steps], player[steps]):
        if not pos.size:
            continue
        was = share[int(player[steps[pos[0]]])]
        take = pos if k == 0 or pos.size <= k else rng.choice(pos, size=k, replace=False)
        out[take] = weight[steps[take]] * was * pos.size / take.size
    return out


def plan_draws(records: Any, cfg: Any, rng: np.random.Generator, need_rows: int,
               clocks: Any = None, *, batch_size: int | None = None,
               more_records: Callable[[int], Mapping] | None = None,
               phases: Sequence[str] | None = None) -> DrawPlan:
    """Draw plan for one epoch, climbing the shortfall ladder until
    `need_rows` rows are drawn. Each rung keeps the changes of the rungs below:
      0  finished games, at most `cap` learner rows per cap_unit
      1  admit truncated games
      2  double the cap
      3  more shards (max_window_shards, needs more_records)
      4  sample with replacement, at the cap that covers need_rows
      5  double the window (only with shortfall_widen_window)

    records       Mapping[GameRef, record] or a sequence (refs (0, i)).
    batch_size    enables the thin-pool rule: the ladder stops after rung 1 or
                  3 when games < min_pool_ratio * batch_size.
    more_records  rung 3 callback: more_records(n_shards) -> Mapping[GameRef,
                  record] of the EXTRA records for a window of n_shards.
    phases        phase names, when phase_weight / phase_cap use names.
    `clocks` is accepted for the caller's bookkeeping and not read.
    """
    del clocks
    recs = {r: rec for r, rec in _as_map(records).items()
            if not rec["meta"].get("abandoned", False)}
    spec = as_window(_get(cfg, "window"))
    vw = _get(cfg, "value_window")
    vspec = spec if vw is None else as_window(vw)
    cap = int(_get(cfg, "cap"))
    unit = _get(cfg, "cap_unit")
    other_cap = int(_get(cfg, "other_cap"))
    shards = int(_get(cfg, "window_shards"))
    need = int(need_rows)
    st = dict(rung=0, admit=False, replace=False, widened=False)
    balance = ST.BalanceSpec.of(_get(cfg, "balance"))
    notes: list[str] = []
    elig_cache: dict = {}

    def pool():
        return {r: rec for r, rec in recs.items()
                if st["admit"] or not rec["meta"].get("truncated", False)}

    def attempt():
        p = pool()
        draws = []
        for ref in sorted(p):
            key = (ref, spec, vspec)
            if key not in elig_cache:
                elig_cache[key] = _eligible(p[ref], cfg, spec, vspec)
            g = _draw_game(ref, p[ref], cfg, elig_cache[key], cap, other_cap,
                           st["replace"], rng, phases)
            if g.steps.size:
                draws.append(g)
        return p, draws, sum(int(g.steps.size) for g in draws)

    def done(p, draws, rows):
        if rows < need:
            notes.append(f"shortfall: {rows} rows < need {need} at rung {st['rung']}")
        elig = sum(int(elig_cache[(r, spec, vspec)].learner.size) for r in p)
        strata = None
        if balance.mode != "off":
            draws, strata = _rebalance(draws, p, {r: elig_cache[(r, spec, vspec)] for r in p},
                                       cfg, balance, rng, phases)
        # distinct learner steps drawn (rung 4 repeats steps)
        kept = sum(int((np.asarray(_cols(p[g.game])["role"])[np.unique(g.steps)]
                        == ROLE_LEARNER).sum()) for g in draws)
        return DrawPlan(draws=draws, cap=cap, rung=st["rung"], admit_truncated=st["admit"],
                        with_replacement=st["replace"], window_shards_used=shards,
                        widened_window=st["widened"], notes=notes, pool_games=len(recs),
                        admitted_games=len(p), rows=rows, shortfall=max(0, need - rows),
                        cap_unit=unit, eligible_rows=elig,
                        discarded_frac=1.0 - kept / elig if elig else None, balance=strata)

    def thin(p) -> bool:
        if batch_size is None:
            return False
        lim = float(_get(cfg, "min_pool_ratio")) * batch_size
        if len(p) < lim:
            notes.append(f"thin pool: {len(p)} games < min_pool_ratio * batch = {lim:g}; "
                         f"ladder stops at rung {st['rung']}")
            return True
        return False

    p, draws, rows = attempt()                                   # rung 0
    if rows >= need:
        return done(p, draws, rows)
    st.update(rung=1, admit=True)                                # rung 1
    notes.append("rung 1: admit truncated games (bootstrap targets)")
    p, draws, rows = attempt()
    if rows >= need or thin(p):
        return done(p, draws, rows)
    st["rung"] = 2                                               # rung 2
    cap *= 2
    notes.append(f"rung 2: cap x2 -> {cap}")
    p, draws, rows = attempt()
    if rows >= need:
        return done(p, draws, rows)
    max_shards = int(_get(cfg, "max_window_shards"))             # rung 3
    if max_shards > shards and more_records is not None:
        st["rung"] = 3
        extra = _as_map(more_records(max_shards))
        recs.update({r: rec for r, rec in extra.items()
                     if not rec["meta"].get("abandoned", False)})
        notes.append(f"rung 3: window_shards {shards} -> {max_shards} "
                     f"(+{len(extra)} games)")
        shards = max_shards
        p, draws, rows = attempt()
        if rows >= need or thin(p):
            return done(p, draws, rows)
    st.update(rung=4, replace=True)                              # rung 4
    # need / games (or learner seat-games), counting only those that can yield
    # a row (one with no eligible step draws nothing even with replacement)
    p = pool()
    live = 0
    for r in p:
        e = elig_cache[(r, spec, vspec)]          # filled by the previous attempt
        if unit == "seat":
            live += len(_learner_pools(e, _cols(p[r])["player"], unit))
        else:
            live += bool(e.learner.size or e.other.size)
    cap = max(1, math.ceil(need / max(1, live or len(p))))
    notes.append(f"rung 4: sample with replacement at cap {cap}")
    p, draws, rows = attempt()
    if rows >= need or not _get(cfg, "shortfall_widen_window"):
        return done(p, draws, rows)
    st.update(rung=5, widened=True)                              # rung 5
    spec, vspec = spec.widened(), vspec.widened()
    notes.append(f"rung 5: draw-time window x2 -> {spec.unit} {spec.size:g}")
    p, draws, rows = attempt()
    return done(p, draws, rows)


def usable_rows(record: Mapping[str, Any], cfg: Any) -> dict[str, int]:
    """Self-play quota accounting for one record, with the learner's OWN
    eligibility rule, so that self-play and learner cannot disagree.
    learner = min(cap, eligible learner steps under the windows), summed over
    the learner seats with cap_unit 'seat': exactly the learner rows a rung-0
    draw without phase_cap takes; raw = eligible learner steps before the
    cap; other = eligible role-other steps (a bonus, never quota)."""
    spec = as_window(_get(cfg, "window"))
    vw = _get(cfg, "value_window")
    el = _eligible(record, cfg, spec, spec if vw is None else as_window(vw))
    cap = int(_get(cfg, "cap"))
    pools = _learner_pools(el, _cols(record)["player"], _get(cfg, "cap_unit"))
    return {"learner": sum(min(cap, int(p.size)) for p in pools), "raw": int(el.learner.size),
            "other": int(el.other.size)}


# ---------------------------------------------------------------------------
# pool
# ---------------------------------------------------------------------------
class TrajectoryPool:
    """One queue per game; a batch takes at most one row from each."""

    def __init__(self, rows_by_game: Mapping[Any, list], rng: np.random.Generator):
        self.rng = rng
        self.q: dict = {}
        for g, r in rows_by_game.items():
            if r:
                r = list(r)
                self.q[g] = [r[i] for i in rng.permutation(len(r))]
        self.keys = list(self.q)

    def __len__(self) -> int:
        return len(self.keys)

    def rows(self) -> int:
        return sum(len(r) for r in self.q.values())

    def sample(self, k: int) -> list:
        """One row from each of k DISTINCT games (fewer if fewer games remain)."""
        k = min(int(k), len(self.keys))
        if k <= 0:
            return []
        picked = [self.keys[i] for i in self.rng.choice(len(self.keys), size=k, replace=False)]
        out, drained = [], False
        for key in picked:
            q = self.q[key]
            out.append(q.pop())
            if not q:
                del self.q[key]
                drained = True
        if drained:
            self.keys = list(self.q)
        return out


# ---------------------------------------------------------------------------
# derived quantities
# ---------------------------------------------------------------------------
def _pct(xs: list, q: float) -> float:
    return float(np.percentile(xs, q)) if xs else math.nan


def derived_quantities(plan: DrawPlan, records: Any, cfg: Any) -> dict:
    """Cycle-report quantities of a plan."""
    recs = _as_map(records)
    spec = as_window(_get(cfg, "window"))
    if plan.widened_window:
        spec = spec.widened()
    cov: list[float] = []
    fam_cov: dict[str, list[int]] = {}
    tot_e = tot_o = 0
    lengths: dict[str, list[int]] = {}
    for d in plan.draws:
        rec = recs[d.game]
        player = np.asarray(_cols(rec)["player"])
        fam = str(rec["meta"].get("spec_family"))
        lengths.setdefault(fam, []).append(int(player.shape[0]))
        for s in np.unique(player):
            own = np.flatnonzero(player == s)
            e = int((own >= window_lo(rec, int(s), spec)).sum())
            cov.append(e / own.size)
            tot_e += e
            tot_o += own.size
            fc = fam_cov.setdefault(fam, [0, 0])
            fc[0] += e
            fc[1] += own.size
    presentations: list[float] = []
    by_phase: dict[int, int] = {}
    by_family: dict[str, int] = {}
    by_role: dict[str, int] = {}
    for d in plan.draws:
        rec = recs[d.game]
        st = _cols(rec)
        player = np.asarray(st["player"])[d.steps]
        role = np.asarray(st["role"])[d.steps]
        phase = np.asarray(st["phase"])[d.steps]
        fam = str(rec["meta"].get("spec_family"))
        by_family[fam] = by_family.get(fam, 0) + int(d.steps.size)
        for p in phase:
            by_phase[int(p)] = by_phase.get(int(p), 0) + 1
        for r in role:
            name = "learner" if r == ROLE_LEARNER else "other"
            by_role[name] = by_role.get(name, 0) + 1
        for s in np.unique(player[role == ROLE_LEARNER]):     # learner seats only
            presentations.append(float(d.value_w[(player == s) & (role == ROLE_LEARNER)].sum()))
    admitted_fraction = (plan.admitted_games / plan.pool_games) if plan.pool_games else 0.0
    k = int(_get(cfg, "value_rows_per_seat_game"))
    return {
        "window_coverage": {
            "median": _pct(cov, 50), "p10": _pct(cov, 10), "p90": _pct(cov, 90),
            "overall": (tot_e / tot_o) if tot_o else math.nan,
            "per_family": {f: (a / b if b else math.nan) for f, (a, b) in fam_cov.items()},
        },
        "value_rows": int(sum(float(d.value_w.sum()) for d in plan.draws)),
        "value_presentations_per_seat_game": (float(np.mean(presentations))
                                              if presentations else math.nan),
        "lifetime_presentations_est": k * plan.window_shards_used * admitted_fraction,
        "admitted_fraction": admitted_fraction,
        "rows_by_phase": by_phase,
        "rows_by_family": by_family,
        "rows_by_role": by_role,
        "median_logged_length": {f: float(np.median(v)) for f, v in lengths.items()},
    }


__all__ = ["WindowSpec", "as_window", "window_lo", "SamplingConfig", "GameDraw", "DrawPlan",
           "plan_draws", "TrajectoryPool", "derived_quantities", "usable_rows", "GameRef"]

"""Studies: the evaluation ledgers the dashboard rates.

DISCOVERY  discover() lists study dirs by directory listing and stat()
           only; it never opens a ledger. Three kinds of root:
             run    <run>/eval/<study>/        every run in scope (mini-evals,
                                                matches, typed studies)
             eval   <runs_root>/_eval/<study>/
             root   each user eval root (dash.json 'eval_roots', relative to
                    the runs root or absolute): a tournament tree
           A typed study (crossplay_*, abr*, heldout_*, or a plan.json 'kind')
           is marked; it can be viewed on its own but is never pooled into a
           ladder (eval.ledger.read_pool's include_typed rule).

TARGETS    what one fit rates: a single study, a run's mini-eval ledgers
           (run_target: the run-local refit of Pick checkpoint, per N), or a
           NAMED POOL from
           dash.json 'pools': {name: {PoolSpec fields (roots relative to the
           runs root) | "file": <a pool file shared with `bgrl-eval ratings
           --pool`>, plus fit options anchor / n_boot / prior / truncated_as /
           cluster_by}}.

FIT KEY    fit_key(target, options): a hash over the selected ledgers' paths,
           sizes and mtimes, the pool spec and the options. A new or grown
           ledger gives a new key, so a cached fit is never served for data
           it did not see (computed/studies/<key>/fit.json, fitworker).

ANALYSIS   analyse(rows, prov) runs in the background fit worker. PER PLAYER
           COUNT, NEVER POOLED ACROSS N (a 3-player and a 4-player Elo are
           different scales):
             health    games, truncated share, length, ties, the score of
                       each absolute seat (a rotation check: 0.5 is fair);
                       with game roles in the slots (GameModule.role_of)
                       also seat_roles, role_names and by_role; when every
                       seat has one fixed role the seat scores measure
                       FACTION BALANCE, not the rotation
             ratings   Plackett-Luce Elo with a cluster-bootstrap CI over
                       deals (default cluster_by ["study", "cell",
                       "game_in_cell"]: a deal's seat rotations resample
                       together; a pool may set cluster_by: [] to
                       resample games, or ["study", "cell"] for whole cells),
                       anchored on one entrant; d(Elo) and its SE between
                       consecutive checkpoints of a run
             vs step   each run's checkpoints on the study scale
             pick      per run: P(best) of each of its checkpoints = the
                       share of bootstrap draws in which it has the run's
                       highest Elo (within the component of the run's top
                       checkpoint), "tied with #1" (its CI reaches the
                       run's #1's lower bound), and each checkpoint's
                       finished-ahead score vs each bot (Pick checkpoint)
             pairwise  finished-ahead score matrix; cells of pairs never
                       seated together are filled from the fit and marked
             context   for each pair, A's score vs B split by the third
                       parties at the table, with a chi-square heterogeneity
                       test (the N-player analogue of the 3-cycle audit)
             audit     the transitivity audit vs a re-simulated null, only
                       when asked (n_sim > 0)
Torch-free; numpy only.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from bgrl.core.errors import ConfigError
from bgrl.eval import ratings, stats
from bgrl.eval.ledger import (LEDGER_NAME, TYPED_PREFIXES, PoolSpec, select_study_dirs)

ANALYSIS_VERSION = 2          # bump when analyse() output changes: old fits re-run
EVAL_DIR = "_eval"
MINI_PREFIX = "mini_c"
MATRIX_MAX = 40               # entrants in a pairwise matrix (top by Elo)
CONTEXT_MIN = 10              # games of a pair in one third-party group to test it
CONTEXT_TOP = 20              # pairs listed in the context panel
FDR_Q = 0.05
FIT_OPTIONS = ("anchor", "n_boot", "prior", "truncated_as", "cluster_by")
# cluster_by defaults to one DEAL: the seat rotations of one game_in_cell
# share a seed (common random numbers), so they are one independent unit, not
# k games; resampling games makes the Pick CIs and P(best) too optimistic.
# The cluster is (study, cell, game_in_cell), as eval.stats.fair_share_score
# uses ('study' keeps equal cell numbers of different studies apart in a
# pool). NOT whole cells: a cell bootstrap measures the schedule and collapses
# for an entrant seen in one cell. cluster_by: [] resamples games (as
# `bgrl-eval ratings`).
DEAL_CLUSTER = ["study", "cell", "game_in_cell"]
DEFAULT_OPTIONS: dict[str, Any] = {"anchor": None, "n_boot": 200, "prior": 0.0,
                                   "truncated_as": "tie", "cluster_by": list(DEAL_CLUSTER)}
AUDIT_SIMS = 200


# =============================================================================
# DISCOVERY (stat only)
# =============================================================================
@dataclass(frozen=True)
class Study:
    id: str                    # "<root label>/<dir name>"
    name: str                  # the study dir name
    root: str                  # root label: a run id, "_eval" or an eval root's name
    root_kind: str             # "run" | "eval" | "root"
    path: Path                 # the study dir
    kind: str | None           # typed study kind, None for a ladder / match study
    size: int                  # ledger bytes
    mtime_ns: int

    @property
    def mini(self) -> bool:
        return self.name.startswith(MINI_PREFIX)

    def to_json(self) -> dict:
        return {"id": self.id, "name": self.name, "root": self.root,
                "root_kind": self.root_kind, "kind": self.kind, "mini": self.mini,
                "size": self.size, "mtime": self.mtime_ns / 1e9}


_plan_kind_cache: dict[str, tuple[int, str | None]] = {}


def _kind_of(d: Path) -> str | None:
    """eval.ledger.study_kind, with plan.json read only when it changed (a
    tournament plan lists every rotation and can be large)."""
    for prefix, kind in TYPED_PREFIXES.items():
        if d.name.startswith(prefix):
            return kind
    p = d / "plan.json"
    try:
        mt = p.stat().st_mtime_ns
    except OSError:
        return None
    hit = _plan_kind_cache.get(str(p))
    if hit and hit[0] == mt:
        return hit[1]
    kind = None
    try:
        plan = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(plan, Mapping) and plan.get("kind"):
            kind = str(plan["kind"])
    except (OSError, ValueError):
        pass
    _plan_kind_cache[str(p)] = (mt, kind)
    return kind


def _scan(base: Path, label: str, root_kind: str) -> list[Study]:
    out = []
    try:
        entries = list(os.scandir(base))
    except OSError:
        return out
    for e in entries:
        if not e.is_dir() or e.name.startswith("."):
            continue
        d = Path(e.path)
        try:
            st = (d / LEDGER_NAME).stat()
        except OSError:
            continue                     # a dir without a ledger is not a study
        out.append(Study(f"{label}/{e.name}", e.name, label, root_kind, d, _kind_of(d),
                         int(st.st_size), int(st.st_mtime_ns)))
    return sorted(out, key=lambda s: s.name)


def root_path(runs_root: Path, root: str) -> Path:
    p = Path(root)
    return p if p.is_absolute() else Path(runs_root) / p


def eval_root_labels(runs_root: Path, eval_roots: Sequence[str]) -> list[tuple[str, Path]]:
    """(label, path) per user eval root; the label is the dir name, made
    unique (and distinct from run ids and '_eval') with a ~n suffix."""
    out, used = [], {EVAL_DIR}
    for r in eval_roots:
        p = root_path(runs_root, str(r))
        lab, k = p.name or str(r), 2
        while lab in used:
            lab, k = f"{p.name}~{k}", k + 1
        used.add(lab)
        out.append((lab, p))
    return out


def discover(runs_root: str | os.PathLike, run_dirs: Mapping[str, Path],
             eval_roots: Sequence[str] = ()) -> list[Study]:
    """Every study under the scope's runs, <runs_root>/_eval and the user
    eval roots. Listing and stat() only (no ledger is opened)."""
    runs_root = Path(runs_root)
    out: list[Study] = []
    for run in sorted(run_dirs):
        out += _scan(Path(run_dirs[run]) / "eval", run, "run")
    out += _scan(runs_root / EVAL_DIR, EVAL_DIR, "eval")
    taken = set(run_dirs)
    for lab, p in eval_root_labels(runs_root, eval_roots):
        if lab in taken:
            lab = f"{lab}~root"
        out += _scan(p, lab, "root")
    return out


# =============================================================================
# TARGETS AND FIT KEYS
# =============================================================================
@dataclass(frozen=True)
class Target:
    id: str                    # "s:<study id>" | "p:<pool name>"
    label: str
    spec: PoolSpec
    options: dict = field(default_factory=dict)
    kind: str | None = None    # typed study kind (single studies only)
    pool: bool = False
    study_dir: Path | None = None   # a single study: its dir (fit_key stats one file)

    def to_json(self) -> dict:
        return {"id": self.id, "label": self.label, "pool": self.pool, "kind": self.kind,
                "spec": _spec_json(self.spec), "options": self.options}


def _spec_json(spec: PoolSpec) -> dict:
    d = asdict(spec)
    return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}


def options_of(raw: Mapping[str, Any] | None = None) -> dict:
    """Fit options with defaults filled; ConfigError for a bad value."""
    o = {**DEFAULT_OPTIONS, **{k: v for k, v in (raw or {}).items() if k in FIT_OPTIONS}}
    if o["truncated_as"] not in ("tie", "exclude"):
        raise ConfigError("pool option truncated_as must be 'tie' or 'exclude'",
                          context={"value": o["truncated_as"]})
    try:
        o["n_boot"] = int(o["n_boot"])
        o["prior"] = float(o["prior"])
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"bad pool option: {exc}") from None
    o["cluster_by"] = [str(f) for f in (o["cluster_by"] or [])]
    o["anchor"] = None if o["anchor"] in (None, "") else str(o["anchor"])
    return o


def study_target(s: Study) -> Target:
    """A single study as a fit target. A typed study is admitted by name
    (shown on its own; it never enters a pool unless the pool says so)."""
    spec = PoolSpec(name=s.id, roots=(str(s.path.parent),), include=(s.name,),
                    include_typed=(s.name,) if s.kind else (), exclude_derived=False)
    return Target(f"s:{s.id}", s.id, spec, options_of(), s.kind, study_dir=s.path)


def run_target(run_id: str, run_path: Path, anchor: str | None = None) -> Target:
    """The run-local refit: every mini-eval ledger of one run (mini_c*),
    deduplicated, fitted per N like any study (id 'r:<run>'). anchor None =
    the most-played bot (default_anchor), as for a study."""
    spec = PoolSpec(name=f"{run_id} mini-evals", roots=(str(Path(run_path) / "eval"),),
                    include=(f"{MINI_PREFIX}*",))
    return Target(f"r:{run_id}", f"{run_id} · run-local refit (mini-evals)", spec,
                  options_of({"anchor": anchor}), None, pool=True)


def pool_targets(runs_root: str | os.PathLike, pools: Mapping[str, Any]) -> list[Target]:
    """The named pools of dash.json. A bad entry raises ConfigError naming it."""
    out = []
    for name in sorted(pools):
        raw = pools[name]
        if not isinstance(raw, Mapping):
            raise ConfigError(f"dash.json pools[{name!r}] must be an object")
        opts = options_of(raw)
        body = {k: v for k, v in raw.items() if k not in FIT_OPTIONS}
        try:
            if "file" in body:
                spec = PoolSpec.load(root_path(Path(runs_root), str(body["file"])))
                spec = PoolSpec(**{**asdict(spec), "name": name})
            else:
                spec = PoolSpec.from_dict({"name": name, **body}, base=runs_root)
        except ConfigError as exc:
            raise ConfigError(f"dash.json pools[{name!r}]: {exc}") from None
        out.append(Target(f"p:{name}", name, spec, opts, None, pool=True))
    return out


def ledger_files(spec: PoolSpec, study_dir: Path | None = None) -> list[tuple[str, int, int]]:
    """(path, size, mtime_ns) of every ledger the spec selects (stat only).
    study_dir: a single study's dir -- stat that one ledger instead of
    listing its root (the list view keys hundreds of studies)."""
    out = []
    for d in ([study_dir] if study_dir is not None else select_study_dirs(spec)):
        try:
            st = (d / LEDGER_NAME).stat()
        except OSError:
            continue
        out.append((d.resolve().as_posix(), int(st.st_size), int(st.st_mtime_ns)))
    return out


def fit_key(target: Target, *, n_sim: int = 0) -> str:
    """Content key of a fit: the selected ledgers (path, size, mtime), the
    spec and the options. Anything that changes the answer changes the key;
    how a path is spelled (relative or absolute runs root) does not."""
    spec = {k: v for k, v in _spec_json(target.spec).items() if k != "name"}
    spec["roots"] = sorted(Path(r).resolve().as_posix() for r in spec["roots"])
    doc = {"v": ANALYSIS_VERSION, "spec": spec,
           "files": ledger_files(target.spec, target.study_dir), "options": target.options,
           "n_sim": int(n_sim)}
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# =============================================================================
# ANALYSIS (background worker)
# =============================================================================
def chi2_sf(x: float, k: int) -> float:
    """P(X > x) for a chi-square with k degrees of freedom (the regularised
    upper incomplete gamma Q(k/2, x/2); series / continued fraction)."""
    if k <= 0 or not math.isfinite(x):
        return float("nan")
    if x <= 0:
        return 1.0
    a, z = 0.5 * k, 0.5 * x
    gln = math.lgamma(a)
    if z < a + 1.0:                       # series for P, then Q = 1 - P
        term = s = 1.0 / a
        ap = a
        for _ in range(1000):
            ap += 1.0
            term *= z / ap
            s += term
            if abs(term) < abs(s) * 1e-15:
                break
        return max(0.0, 1.0 - s * math.exp(-z + a * math.log(z) - gln))
    b = z + 1.0 - a                       # Lentz continued fraction for Q
    c, d = 1.0 / 1e-300, 1.0 / b
    hval = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        delta = d * c
        hval *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return min(1.0, math.exp(-z + a * math.log(z) - gln) * hval)


def bh_qvalues(p: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (q), in input order."""
    m = len(p)
    if not m:
        return []
    order = sorted(range(m), key=lambda i: p[i])
    q = [0.0] * m
    best = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        best = min(best, p[i] * m / rank)
        q[i] = best
    return q


def _seats(row: Mapping[str, Any]) -> list[str]:
    by = {int(s["seat"]): str(s["entrant"]) for s in row["slots"]}
    return [by[s] for s in range(len(by))]


def _seat_ranks(row: Mapping[str, Any], n: int) -> list[int] | None:
    """Block rank per seat (0 = best) of a finished game, None if truncated."""
    if not row.get("finished", True):
        return None
    rk = [0] * n
    for r, blk in enumerate(ratings.ranking_of(row)):
        for s in blk:
            rk[s] = r
    return rk


def _health(rows: Sequence[Mapping[str, Any]], n: int) -> dict:
    games = len(rows)
    trunc = sum(1 for r in rows if not r.get("finished", True))
    turns = [int(r.get("turns") or 0) for r in rows if r.get("turns")]
    decisions = [int(r.get("decisions") or 0) for r in rows if r.get("decisions")]
    ties = 0
    seat_sum = np.zeros(n)
    seat_sq = np.zeros(n)
    seat_n = 0
    for r in rows:
        rk = _seat_ranks(r, n)
        if rk is None:
            continue
        if len(set(rk)) < n:
            ties += 1
        sc = np.array([(sum(1 for v in range(n) if rk[v] > rk[u]) +
                        0.5 * sum(1 for v in range(n) if v != u and rk[v] == rk[u])) / (n - 1)
                       for u in range(n)])
        seat_sum += sc
        seat_sq += sc * sc
        seat_n += 1
    seats = []
    for u in range(n):
        if seat_n:
            m = seat_sum[u] / seat_n
            var = max(0.0, seat_sq[u] / seat_n - m * m)
            half = 1.96 * math.sqrt(var / seat_n) if seat_n > 1 else float("nan")
            seats.append({"seat": u, "score": m, "lo": m - half, "hi": m + half,
                          "off": bool(seat_n > 1 and abs(m - 0.5) > half)})
        else:
            seats.append({"seat": u, "score": None, "lo": None, "hi": None, "off": False})
    finished = games - trunc
    out = {"games": games, "truncated": trunc,
           "truncated_share": trunc / games if games else None,
           "turns_median": float(np.median(turns)) if turns else None,
           "decisions_median": float(np.median(decisions)) if decisions else None,
           "ties": ties, "tie_share": ties / finished if finished else None,
           "seats": seats, "seat_games": seat_n,
           "rotation_ok": not any(s["off"] for s in seats)}
    out.update(_role_health(rows))
    return out


def _role_health(rows: Sequence[Mapping[str, Any]]) -> dict:
    """The tournament's roles (ledger slots log 'role' when the game declares
    GameModule.role_of): {} without roles, else
    seat_roles ({seat: role} when every row fixes each seat's role: 'seat =
    role', the seat check then reads FACTION BALANCE, not rotation),
    role_names, and by_role [{role, entrant, mean, lo, hi, n, stream}]: the
    mean primary return per role and entrant (eval.tournament.summarize's
    by_role, boundary-safe CI) over finished games."""
    from bgrl.dash.roles import ledger_seat_roles
    fixed, names = ledger_seat_roles(rows)
    if not names:
        return {}
    streams = [k for r in rows[:1] for k in (r.get("returns") or {})]
    stream = "win" if "win" in streams else (streams[0] if streams else None)
    by: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        if not r.get("finished", True) or stream is None:
            continue
        vals = (r.get("returns") or {}).get(stream) or []
        for s in r["slots"]:
            seat = int(s["seat"])
            if s.get("role") and seat < len(vals):
                by[(s["role"], str(s["entrant"]))].append(float(vals[seat]))
    bounds = (0.0, 1.0) if stream == "win" else None
    by_role = []
    for (role, ent), vs in sorted(by.items()):
        m, lo, hi, n = stats.mean_ci(vs, bounds=bounds)
        by_role.append({"role": role, "entrant": ent, "mean": m, "lo": lo, "hi": hi, "n": n,
                        "stream": stream})
    return {"seat_roles": {str(k): v for k, v in fixed.items()} if fixed else None,
            "role_names": names, "by_role": by_role}


def default_anchor(rows: Iterable[Mapping[str, Any]]) -> str | None:
    """The most-played bot ('bot:*'), else None (ratings.fit then anchors on
    each component's first entrant)."""
    c = Counter(s["entrant"] for r in rows for s in r["slots"]
                if str(s["entrant"]).startswith("bot:"))
    return c.most_common(1)[0][0] if c else None


def _games(rows: Sequence[Mapping[str, Any]], ix: Mapping[str, int], n: int,
           truncated_as: str) -> list[tuple[tuple[int, ...], ...]]:
    out = []
    for r in rows:
        seats = _seats(r)
        if not r.get("finished", True):
            if truncated_as == "exclude":
                continue
            out.append((tuple(ix[e] for e in seats),))
            continue
        out.append(tuple(tuple(ix[seats[s]] for s in blk) for blk in ratings.ranking_of(r)))
    return out


def _entrant_rows(fit_n: Mapping[str, Any]) -> list[dict]:
    rows = []
    for e, d in fit_n["entrants"].items():
        so = ratings.step_of(e)
        rows.append({"id": e, "elo": d["elo"], "lo": d["lo"], "hi": d["hi"],
                     "games": d["games"], "bound": d["bound"], "component": d["component"],
                     "anchor": d["anchor"], "run": so[0] if so else None,
                     "step": so[1] if so else None})
    rows.sort(key=lambda r: (-(r["elo"] if r["elo"] is not None else -1e18), r["id"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def _se(r: Mapping[str, Any]) -> float | None:
    if r["lo"] is None or r["hi"] is None:
        return None
    return (r["hi"] - r["lo"]) / (2 * 1.96)


def _deltas(ents: Sequence[Mapping[str, Any]]) -> dict[str, dict]:
    """Per checkpoint: d(Elo) to the previous checkpoint of the same run (in
    the same component) and its SE, sqrt(se_a^2 + se_b^2) -- the
    independent-errors approximation; d / SE is the shift in SE units."""
    by_run: dict[str, list] = defaultdict(list)
    for r in ents:
        if r["run"] is not None:
            by_run[r["run"]].append(r)
    out = {}
    for run, rs in by_run.items():
        rs = sorted(rs, key=lambda r: r["step"])
        for a, b in zip(rs, rs[1:]):
            if a["component"] != b["component"]:
                continue
            d = b["elo"] - a["elo"]
            sa, sb = _se(a), _se(b)
            se = math.sqrt(sa * sa + sb * sb) if sa is not None and sb is not None else None
            out[b["id"]] = {"prev": a["id"], "d": d, "se": se,
                            "z": d / se if se else None}
    return out


def p_best(boot: Sequence[Mapping[str, Any]], ents: Sequence[Mapping[str, Any]]
           ) -> dict[str, float]:
    """P(best) per checkpoint, per run: the share of bootstrap draws in
    which it has the highest Elo among its run's checkpoints. Only the
    component holding the run's top checkpoint counts (Elo does not compare
    across components); the others get no value. Every run's values sum to
    1 (an argmax tie splits its draw evenly)."""
    out: dict[str, float] = {}
    by_run: dict[str, list] = defaultdict(list)
    for e in ents:
        if e["run"] is not None:
            by_run[e["run"]].append(e)
    comp_of = {b["component"]: b for b in boot}
    for run, rs in by_run.items():
        top = max(rs, key=lambda e: e["elo"])
        b = comp_of.get(top["component"])
        if b is None:
            continue
        cols = [i for i, eid in enumerate(b["ids"])
                if eid in {e["id"] for e in rs if e["component"] == top["component"]}]
        draws = np.asarray(b["elo"], float)[:, cols]
        if draws.size == 0:
            continue
        mx = draws.max(axis=1, keepdims=True)
        win = (draws >= mx - 1e-9).astype(float)
        win /= win.sum(axis=1, keepdims=True)
        share = win.mean(axis=0)
        for c, s in zip(cols, share):
            out[b["ids"][c]] = float(s)
    return out


def tied_with_best(ents: Sequence[Mapping[str, Any]]) -> dict[str, bool]:
    """Per run: a checkpoint is tied with the run's #1 (highest Elo) when its
    95% CI reaches #1's lower bound (the CIs overlap); #1 is tied with
    itself. A checkpoint without a CI is tied only when it is #1."""
    out: dict[str, bool] = {}
    by_run: dict[str, list] = defaultdict(list)
    for e in ents:
        if e["run"] is not None:
            by_run[e["run"]].append(e)
    for rs in by_run.values():
        top = max(rs, key=lambda e: e["elo"])
        for e in rs:
            out[e["id"]] = e is top or (
                e["component"] == top["component"] and e["hi"] is not None
                and top["lo"] is not None and e["hi"] >= top["lo"])
    return out


def _pairwise(rows: Sequence[Mapping[str, Any]], ents: Sequence[Mapping[str, Any]],
              n: int, truncated_as: str) -> dict:
    ids = sorted({e for r in rows for e in _seats(r)})
    ix = {e: i for i, e in enumerate(ids)}
    games = _games(rows, ix, n, truncated_as)
    A, Nc = ratings.pairwise_scores(len(ids), games)
    bots = [e for e in ids if e.startswith("bot:")]
    for r in ents:                            # each checkpoint's score vs each bot
        if r["run"] is None or r["id"] not in ix:
            continue
        i = ix[r["id"]]
        r["vs_bots"] = {b: [float(A[i, ix[b]]), int(Nc[i, ix[b]])] for b in bots
                        if Nc[i, ix[b]] > 0 and np.isfinite(A[i, ix[b]])}
    shown = [r["id"] for r in ents][:MATRIX_MAX]
    comp = {r["id"]: r["component"] for r in ents}
    elo = {r["id"]: r["elo"] for r in ents}

    def model(a: str, b: str) -> float:          # p_a / (p_a + p_b), overflow-safe
        x = max(-700.0, min(700.0, (elo[b] - elo[a]) / ratings.ELO_PER_NAT))
        return 1.0 / (1.0 + math.exp(x))
    k = len(shown)
    z = [[None] * k for _ in range(k)]
    cnt = [[0.0] * k for _ in range(k)]
    filled = [[False] * k for _ in range(k)]
    for a_i, a in enumerate(shown):
        for b_i, b in enumerate(shown):
            if a == b:
                continue
            i, j = ix[a], ix[b]
            if Nc[i, j] > 0 and np.isfinite(A[i, j]):
                z[a_i][b_i] = float(A[i, j])
                cnt[a_i][b_i] = float(Nc[i, j])
            elif comp.get(a) == comp.get(b):
                z[a_i][b_i] = model(a, b)
                filled[a_i][b_i] = True
    return {"ids": shown, "total": len(ents), "score": z, "games": cnt, "filled": filled}


def _context(rows: Sequence[Mapping[str, Any]], n: int, min_games: int = CONTEXT_MIN,
             top: int = CONTEXT_TOP) -> dict | None:
    """For each pair (a, b): a's score vs b split by the other entrants at
    the table; chi-square test of equal score across those groups. Finished
    games without repeated entrants only (copies have no single seat)."""
    if n < 3:
        return None
    acc: dict[tuple[str, str], dict[tuple[str, ...], list[float]]] = defaultdict(
        lambda: defaultdict(lambda: [0.0, 0]))
    used = 0
    for r in rows:
        seats = _seats(r)
        if len(set(seats)) < n:
            continue
        rk = _seat_ranks(r, n)
        if rk is None:
            continue
        used += 1
        for u in range(n):
            for v in range(u + 1, n):
                a, b = seats[u], seats[v]
                s = 1.0 if rk[u] < rk[v] else 0.5 if rk[u] == rk[v] else 0.0
                if b < a:
                    a, b, s = b, a, 1.0 - s
                others = tuple(sorted(seats[w] for w in range(n) if w not in (u, v)))
                cell = acc[(a, b)][others]
                cell[0] += s
                cell[1] += 1
    tested = []
    for (a, b), groups in acc.items():
        g = [(o, sc, m) for o, (sc, m) in groups.items() if m >= min_games]
        if len(g) < 2:
            continue
        tot_s = sum(sc for _o, sc, _m in g)
        tot_m = sum(m for _o, _sc, m in g)
        rate = tot_s / tot_m
        if rate <= 0.0 or rate >= 1.0:
            continue                      # no variation possible: nothing to test
        chi = 0.0
        for _o, sc, m in g:
            e_a, e_b = m * rate, m * (1 - rate)
            chi += (sc - e_a) ** 2 / e_a + ((m - sc) - e_b) ** 2 / e_b
        df = len(g) - 1
        tested.append({"a": a, "b": b, "score": rate, "games": tot_m, "chi2": chi, "df": df,
                       "p": chi2_sf(chi, df),
                       "groups": sorted(({"others": list(o), "games": m, "score": sc / m}
                                         for o, sc, m in g), key=lambda x: -x["games"])})
    qs = bh_qvalues([t["p"] for t in tested])
    for t, q in zip(tested, qs):
        t["q"] = q
    tested.sort(key=lambda t: (t["p"], -t["games"]))
    return {"games_used": used, "pairs_tested": len(tested),
            "heterogeneous": sum(1 for t in tested if t["q"] < FDR_Q),
            "min_games": min_games, "fdr": FDR_Q, "pairs": tested[:top]}


def ci_method(options: Mapping[str, Any]) -> str:
    cb = options.get("cluster_by") or []
    if list(cb) == DEAL_CLUSTER:
        # the default: say what a cluster is, not its field names
        unit = "deals (a deal's seat rotations resample together: cluster bootstrap)"
    else:
        unit = (f"clusters of games with equal {' + '.join(cb)} (cluster bootstrap)" if cb
                else "games")
    return (f"95% percentile bootstrap CI, {options.get('n_boot')} resamples of {unit}; "
            f"Plackett-Luce fit, ties marginalised")


def analyse(rows: Sequence[Mapping[str, Any]], prov: Mapping[str, Any], *,
            options: Mapping[str, Any] | None = None, n_sim: int = 0,
            seed: int = 0) -> dict:
    """The study answer, per player count (never pooled across N)."""
    o = options_of(options)
    rows = [r for r in rows if r.get("duplicate_of") is None]
    if "game_in_cell" in o["cluster_by"]:
        # a ledger row without game_in_cell (optional in the schema) is its
        # own deal (game_idx), never one cluster per cell
        rows = [r if r.get("game_in_cell") is not None else
                {**r, "game_in_cell": f"idx{r.get('game_idx')}"} for r in rows]
    anchor = o["anchor"] or default_anchor(rows)
    by_n: dict[int, list] = defaultdict(list)
    for r in rows:
        by_n[int(r["num_players"])].append(r)
    out: dict[str, Any] = {"version": ANALYSIS_VERSION, "provenance": dict(prov),
                           "options": o, "anchor": anchor, "n_sim": int(n_sim),
                           "ci_method": ci_method(o), "ns": sorted(by_n), "by_n": {}}
    for n in sorted(by_n):
        rn = by_n[n]
        block: dict[str, Any] = {"n": n, "health": _health(rn, n)}
        fit = ratings.fit(rn, split_by=("num_players",), anchor=anchor,
                          truncated_as=o["truncated_as"], n_boot=o["n_boot"], n_sim=int(n_sim),
                          prior=o["prior"], seed=seed, cluster_by=o["cluster_by"],
                          keep_draws=True)
        fn = fit[f"num_players={n}"]
        ents = _entrant_rows(fn)
        deltas = _deltas(ents)
        pb = p_best(fn.get("boot") or [], ents)
        tied = tied_with_best(ents)
        for e in ents:
            e["delta"] = deltas.get(e["id"])
            if e["run"] is not None:
                e["p_best"] = pb.get(e["id"])
                e["tied"] = tied.get(e["id"], False)
        block["ratings"] = {"entrants": ents, "components": fn["components"],
                            "not_converged": fn["not_converged"], "games": fn["games"],
                            "fit_check": fn["fit_check"],
                            "anchor": anchor if anchor in fn["entrants"] else
                            (ents[0]["anchor"] if ents else None)}
        block["audit"] = ({"null_p": fn["null_p"], **{k: fn["null"][k] for k in
                                                      ("observed", "triangles", "null_mean",
                                                       "null_sd", "z")},
                           "cycles": [list(c) for c in fn["null"]["cycles"][:10]]}
                          if n_sim > 0 else None)
        block["pairwise"] = _pairwise(rn, ents, n, o["truncated_as"])
        block["context"] = _context(rn, n)
        out["by_n"][str(n)] = block
    return out


# ---- fit state of a dashboard's targets --------------------------------------------------
REFIT_EVERY = 5             # run-local targets refit every K cycles ...
REFIT_AFTER_S = 3600.0      # ... or once the shown fit is this old


def targets(app: Any) -> tuple[list[Study], dict[str, Target], str | None]:
    """(studies, {target id: Target}, pools error) of a dashboard app:
    every study (s:), every run's run-local refit over its mini-evals (r:,
    Pick checkpoint) and the named pools in dash.json (p:)."""
    metas = app.metas()
    found = discover(app.runs_root, {r: m.path for r, m in metas.items()},
                     app.settings.get("eval_roots") or [])
    out = {f"s:{s.id}": study_target(s) for s in found}
    for run, m in metas.items():
        t = run_target(run, m.path)
        out[t.id] = t
    err = None
    try:
        for t in pool_targets(app.runs_root, app.settings.get("pools") or {}):
            out[t.id] = t
    except ConfigError as exc:
        err = str(exc)
    return found, out, err


def fit_option(app: Any, name: str, default: int) -> int:
    """dash.json {"fits": {"max_fits": 1, "refit_every": 5}} (optional,
    hand-edited): a positive int, else the default."""
    try:
        v = (app.settings.get("fits") or {}).get(name)
    except (AttributeError, TypeError):
        v = None
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else default


def run_cycle(app: Any, t: Target) -> int | None:
    """The newest cycle of a run-local target's run (r:<run>); None for any
    other target or a run not read in this process."""
    if not t.id.startswith("r:"):
        return None
    run = t.id[2:]
    if run not in (getattr(app, "views", None) or {}):
        return None
    try:
        return app.collector.state(run).top()
    except (AttributeError, KeyError, ValueError):
        return None


def fit_state(app: Any, t: Target, *, n_sim: int = 0) -> dict:
    """The fit state of a target as the pages show it (dash.fitworker):
    fresh / stale / fitting / queued / debounced / failed / none, the key
    of the current fit and the one shown. n_sim > 0: the audit job's state.
    A run-local target is 'debounced' while its shown fit is fewer than
    fits.refit_every cycles behind and younger than REFIT_AFTER_S."""
    from bgrl.dash import fitworker
    key = fit_key(t, n_sim=n_sim)
    if n_sim:
        js = fitworker.job_state(app.store, key)
        out = {"state": {"done": "fresh", "running": "fitting", "queued": "fitting"}.get(
            js["state"], js["state"]), "key": key, "error": js.get("error")}
        if js["state"] == "queued":
            out.update(queued=True, ahead=js["ahead"], text=f"queued ({js['ahead']} ahead)")
        return out
    cyc = run_cycle(app, t)
    every = fit_option(app, "refit_every", REFIT_EVERY) if cyc is not None else None
    return fitworker.state(app.store, t.id, key, cycle=cyc, every=every,
                           max_age_s=REFIT_AFTER_S)


def digest(obj: Any) -> str:
    """A short stable hash of a JSON-able object (a payload's '_etag' part)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


__all__ = ["Study", "Target", "discover", "eval_root_labels", "root_path", "study_target",
           "run_target", "pool_targets", "p_best", "tied_with_best", "options_of", "ledger_files", "fit_key", "analyse", "chi2_sf",
           "bh_qvalues", "default_anchor", "ci_method", "ANALYSIS_VERSION", "DEFAULT_OPTIONS",
           "AUDIT_SIMS", "MATRIX_MAX", "CONTEXT_MIN", "EVAL_DIR", "targets", "fit_state",
           "fit_option", "run_cycle", "digest", "REFIT_EVERY"]

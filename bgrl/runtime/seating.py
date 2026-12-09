"""Seating mixture at run time: validation, pools, PFSP, the OpponentSampler
and pairing.

The per-game draw is core.mixture.draw_seating. This module adds what needs the run directory:

  parse_seating(entries, gm, max_resident)   once per stage, BEFORE any spawn:
      external ids -> ConfigError, unknown bot ->
      ConfigError, pool selectors parsed, residency upper bound
      (learner + fixed checkpoints + sum of pool n) <= max_resident_models.
  resolve_round(plan, ...)                   once per round: fixed ids
      canonicalised ('run/latest' -> 'run/<step>', schema_hash checked for
      other runs), every pool's members drawn ONCE (recent / spread / band,
      PFSP-weighted from the run's ledgers), exact residency checked; the
      result is written to pool_manifest.jsonl by the stage parent.
  OpponentSampler.assign(game_idx, family, num_players, rng) -> SeatPlan
      one game's seating from its 'seating' stream.
  SeatPlan.rotated(j)                        pairing: the same table with
      every seat shifted by j (the learner slots rotate over the group).
  SeatPlan.seating(log_others)               the token's seating dict (every
      seat logged unless 'none').
  check_log_others / mu_kind                 'value+policy' refuses bots that
      report no mu (behaviour probability).
  bot_routing -> BotRouting.route(seating)   'slow:<bot>' actor groups.

Layering: runtime may not import bgrl.eval, so the ledger (eval/<study>/
results.jsonl) and the latest ratings (the metrics 'eval' event) are read
here as plain JSON lines.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bgrl.core.agents import BOT_PREFIX, AgentBase, make_agent
from bgrl.core.errors import ConfigError
from bgrl.core.io import append_line, read_json
from bgrl.core.mixture import MIRROR, SeatingEntry, draw_seating, entry_weight, validate_seating
from bgrl.core.resolve import list_checkpoints, resolve
from bgrl.runtime.mixture import WeightedEntries

log = logging.getLogger("bgrl.seating")

EXTERNAL_PREFIX = "external:"
POOL_SELECTS = ("recent", "spread", "band")
PFSP_MODES = ("hard", "var", "linear")
POOL_KEYS = frozenset({"select", "n", "pfsp", "run", "study", "ratings_study", "elo_lo",
                       "elo_hi"})
DEFAULT_RATINGS_STUDY = "mini"
PFSP_UNSEEN_P = 0.5
LEARNER, OTHER = "learner", "other"
LOG_OTHERS = ("none", "value", "value+policy")
DEFAULT_GROUP = "default"
SLOW_PREFIX = "slow:"


# ----------------------------------------------------------------------------
# pool selectors and PFSP
# ----------------------------------------------------------------------------
def pool_key(pool: Mapping[str, Any]) -> str:
    """Identity of a pool selector: equal selectors share one member draw."""
    return json.dumps(dict(pool), sort_keys=True, default=str)


@dataclass(frozen=True)
class PoolSpec:
    """A parsed OtherSource.pool:
      select   'recent' (newest n checkpoints), 'spread' (n spread uniformly
               over the archive steps), 'band' (rated entrants with elo in
               [elo_lo, elo_hi] in the latest 'eval' event of ratings_study)
      n        members per round (>= 1)
      pfsp     None | 'hard' (1-p)^2 | 'var' p(1-p) | 'linear' (1-p), p = the
               learner's primary-stream mean result vs the member (ledger)
      run      the run whose archive recent / spread select from (default:
               this run; another run must have the same schema_hash)
      study    ledger study read for PFSP (None: every study of this run)"""
    select: str
    n: int
    pfsp: str | None = None
    run: str | None = None
    study: str | None = None
    ratings_study: str = DEFAULT_RATINGS_STUDY
    elo_lo: float = -math.inf
    elo_hi: float = math.inf

    @property
    def source(self) -> str:
        return f"pool:{self.select}"

    @classmethod
    def parse(cls, d: Any, where: str) -> PoolSpec:
        if not isinstance(d, Mapping):
            raise ConfigError(f"{where}: pool must be a dict, got {d!r}")
        unknown = sorted(set(d) - POOL_KEYS)
        if unknown:
            raise ConfigError(f"{where}: unknown pool keys {unknown} (known: "
                              f"{sorted(POOL_KEYS)})", context={"pool": dict(d)})
        sel = d.get("select")
        if sel not in POOL_SELECTS:
            raise ConfigError(f"{where}: pool select must be one of {POOL_SELECTS}, "
                              f"got {sel!r}")
        n = d.get("n")
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ConfigError(f"{where}: pool n must be an int >= 1, got {n!r}")
        pfsp = d.get("pfsp")
        if pfsp is not None and pfsp not in PFSP_MODES:
            raise ConfigError(f"{where}: pfsp must be None or one of {PFSP_MODES}, "
                              f"got {pfsp!r}")
        run = d.get("run")
        if run is not None and (not isinstance(run, str) or not run
                                or any(c in run for c in "/\\:")):
            raise ConfigError(f"{where}: pool run must be a run id, got {run!r}")
        lo, hi = d.get("elo_lo", -math.inf), d.get("elo_hi", math.inf)
        try:
            lo, hi = float(lo), float(hi)
        except (TypeError, ValueError):
            raise ConfigError(f"{where}: elo_lo / elo_hi must be numbers") from None
        if sel == "band" and not (math.isfinite(lo) or math.isfinite(hi)):
            raise ConfigError(f"{where}: a 'band' pool needs elo_lo and/or elo_hi")
        if sel != "band" and ("elo_lo" in d or "elo_hi" in d):
            raise ConfigError(f"{where}: elo_lo / elo_hi apply to select='band' only")
        if lo > hi:
            raise ConfigError(f"{where}: elo_lo {lo} > elo_hi {hi}")
        study = d.get("study")
        rs = d.get("ratings_study", DEFAULT_RATINGS_STUDY)
        for k, v in (("study", study), ("ratings_study", rs)):
            if v is not None and (not isinstance(v, str) or not v):
                raise ConfigError(f"{where}: pool {k} must be a non-empty str")
        return cls(select=sel, n=n, pfsp=pfsp, run=run, study=study, ratings_study=rs,
                   elo_lo=lo, elo_hi=hi)


def pfsp_weight(mode: str | None, p: float | None) -> float:
    """PFSP weight of a member the learner scores p against (unseen: 0.5)."""
    if mode is None:
        return 1.0
    p = PFSP_UNSEEN_P if p is None else min(1.0, max(0.0, float(p)))
    if mode == "hard":
        return (1.0 - p) ** 2
    if mode == "var":
        return p * (1.0 - p)
    if mode == "linear":
        return 1.0 - p
    raise ConfigError(f"unknown pfsp mode {mode!r} (one of {PFSP_MODES})")


def read_jsonl(path: Path) -> list[dict]:
    """Every parseable JSON object line of an append-only file (a torn
    trailing line is skipped, as the ledger reader does)."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except ValueError:
            log.warning("%s: skipping an unparseable line", path)
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def ledger_rows(run_path: Path, study: str | None = None) -> list[dict]:
    """Ledger rows of a run: eval/<study>/results.jsonl, or every study."""
    root = Path(run_path) / "eval"
    if study is not None:
        return read_jsonl(root / study / "results.jsonl")
    rows: list[dict] = []
    for p in sorted(root.glob("*/results.jsonl")):
        rows.extend(read_jsonl(p))
    return rows


def _step_of(entrant: str, run_id: str) -> int | None:
    head, _, tail = entrant.rpartition("/")
    return int(tail) if head == run_id and tail.isdigit() else None


def pfsp_p(rows: Sequence[Mapping[str, Any]], learner_run: str, member: str,
           primary: str) -> float | None:
    """The learner's mean primary-stream result vs `member`: over finished,
    non-duplicate ledger games seating the member and a checkpoint of the
    learner's run (not the member itself), using the NEWEST such checkpoint
    (closest to the current learner). Per game: the mean over that
    checkpoint's seats. None when unseen."""
    by_step: dict[int, list[float]] = {}
    for row in rows:
        if row.get("finished") is False or row.get("duplicate_of") is not None:
            continue
        slots = row.get("slots") or []
        if member not in {s.get("entrant") for s in slots}:
            continue
        ret = (row.get("returns") or {}).get(primary)
        if ret is None:
            continue
        seats: dict[int, list[int]] = {}
        for s in slots:
            e = s.get("entrant")
            if e == member or not isinstance(e, str):
                continue
            step = _step_of(e, learner_run)
            if step is not None:
                seats.setdefault(step, []).append(int(s["seat"]))
        for step, ss in seats.items():
            by_step.setdefault(step, []).append(float(np.mean([ret[i] for i in ss])))
    if not by_step:
        return None
    return float(min(1.0, max(0.0, np.mean(by_step[max(by_step)]))))


def latest_ratings(metrics_path: Path, study: str) -> dict[str, dict]:
    """ratings {id: {elo, lo, hi}} of the newest 'eval' event of `study`
    ({} if none): kind 'event' with name 'eval' (eval.mini), or kind 'eval'
    (the other evaluation jobs)."""
    out: dict[str, dict] = {}
    for ev in read_jsonl(Path(metrics_path)):
        is_eval = ev.get("kind") == "eval" or (ev.get("kind") == "event"
                                               and ev.get("name") == "eval")
        if is_eval and ev.get("study") == study and isinstance(ev.get("ratings"), dict):
            out = ev["ratings"]
    return out


# ----------------------------------------------------------------------------
# validation (stage start, before any spawn)
# ----------------------------------------------------------------------------
def check_agent_id(gm: Any, agent: Any, where: str) -> str:
    """Validate a fixed seating agent id; returns its kind. External ids,
    unknown bots and malformed checkpoint ids -> ConfigError."""
    if not isinstance(agent, str) or not agent:
        raise ConfigError(f"{where}: agent id must be a non-empty str, got {agent!r}")
    if agent.startswith(EXTERNAL_PREFIX):
        raise ConfigError(f"{where}: external agent {agent!r} is eval / play only",
                          context={"agent": agent})
    if agent.startswith(BOT_PREFIX):
        make_agent(gm, agent)                    # unknown bot -> ConfigError
        return "bot"
    run, _, tail = agent.rpartition("/")
    if not run or not (tail == "latest" or tail.isdigit()):
        raise ConfigError(f"{where}: {agent!r} is neither 'bot:<name>' nor a checkpoint "
                          f"id '<run>/<step>' | '<run>/latest'", context={"agent": agent})
    return "ckpt"


@dataclass(frozen=True)
class SeatingPlan:
    """selfplay.seating validated for one game module."""
    entries: tuple[SeatingEntry, ...]
    pools: dict[str, PoolSpec]
    fixed_ckpts: tuple[str, ...]
    bound: int                                  # distinct checkpoint ids, upper bound

    @property
    def is_mirror(self) -> bool:
        return all(e.is_mirror for e in self.entries)

    def entry(self, name: str) -> SeatingEntry | None:
        for e in self.entries:
            if e.name == name:
                return e
        return None

    def weights_at(self, clocks: Any) -> dict[str, float]:
        """Resolved entry weights for the round event, normalised over ALL
        entries (the per-game family / player-count filters renormalise
        over the applicable ones). No entries / all zero -> {'mirror': 1}."""
        if not self.entries or not sum(entry_weight(e, clocks) for e in self.entries) > 0:
            return {MIRROR: 1.0}
        return WeightedEntries(self.entries, lambda e: e.name).weights_at(clocks)


def parse_seating(entries: Sequence[SeatingEntry] | None, gm: Any, *,
                  max_resident: int) -> SeatingPlan:
    """Validate the seating mixture. ConfigError on:
    external ids, unknown bots, malformed checkpoint ids, bad pool selectors,
    `paired` on a mirror entry, or when learner + distinct fixed checkpoints
    + the members of every distinct pool could exceed max_resident."""
    es = tuple(entries or ())
    validate_seating(es)
    pools: dict[str, PoolSpec] = {}
    fixed: set[str] = set()
    for e in es:
        where = f"seating entry {e.name!r}"
        if e.paired and e.is_mirror:
            raise ConfigError(f"{where}: paired needs `others` (a mirror game has nothing "
                              f"to rotate)")
        for o in e.others:
            if o.agent is not None:
                if check_agent_id(gm, o.agent, where) == "ckpt":
                    fixed.add(o.agent)
            else:
                pools.setdefault(pool_key(o.pool), PoolSpec.parse(o.pool, where))
    bound = 1 + len(fixed) + sum(p.n for p in pools.values())
    if bound > max_resident:
        raise ConfigError(
            f"selfplay.seating may need {bound} resident models (learner + {len(fixed)} "
            f"fixed checkpoints + pool members {sum(p.n for p in pools.values())}) > "
            f"selfplay.server.max_resident_models {max_resident}",
            context={"bound": bound, "max_resident_models": max_resident,
                     "fixed": sorted(fixed)})
    return SeatingPlan(entries=es, pools=pools, fixed_ckpts=tuple(sorted(fixed)), bound=bound)


# ----------------------------------------------------------------------------
# per round: canonical ids, pool members, manifest
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Member:
    agent: str
    w: float
    source: str
    pfsp_p: float | None = None


def _run_schema(runs_root: Path, run_id: str, meta: Mapping[str, Any]) -> str | None:
    if meta.get("schema_hash"):
        return str(meta["schema_hash"])
    st = runs_root / run_id / "state.json"
    try:
        return read_json(st).get("schema_hash")
    except (FileNotFoundError, ValueError, AttributeError):
        return None


@dataclass
class RoundSeating:
    """The round's seating: entries with canonical fixed ids, pool members
    (drawn once), checkpoint dirs the server must hold, resolved weights."""
    round: int
    learner: str
    plan: SeatingPlan
    entries: tuple[SeatingEntry, ...]
    members: dict[str, tuple[Member, ...]]
    models: dict[str, str]                      # non-learner checkpoint id -> dir
    weights: dict[str, float]

    def pool_resolver(self, pool: Mapping[str, Any], clocks: Any) -> list[tuple[str, float]]:
        return [(m.agent, m.w) for m in self.members[pool_key(pool)]]

    def manifest_lines(self, clocks: Mapping[str, Any]) -> list[dict]:
        """pool_manifest.jsonl lines: one per non-mirror entry;
        member w = the probability one other-seat draw picks that agent."""
        out = []
        for e in self.entries:
            if e.is_mirror:
                continue
            tot = sum(o.w for o in e.others)
            mem: list[dict] = []
            for o in e.others:
                sw = o.w / tot
                if o.agent is not None:
                    mem.append({"agent": o.agent, "w": sw, "source": "fixed", "pfsp_p": None})
                    continue
                ms = self.members[pool_key(o.pool)]
                mt = sum(m.w for m in ms)
                mem.extend({"agent": m.agent, "w": sw * m.w / mt, "source": m.source,
                            "pfsp_p": m.pfsp_p} for m in ms)
            out.append({"round": self.round, "entry": e.name,
                        "weight": self.weights.get(e.name, 0.0), "members": mem,
                        "clock": dict(clocks)})
        return out

    def write_manifest(self, path: Path, clocks: Mapping[str, Any]) -> int:
        """Append this round's lines (the stage parent is the only writer)."""
        lines = self.manifest_lines(clocks)
        for d in lines:
            append_line(path, json.dumps(d, sort_keys=True))
        return len(lines)


def _canonical_ckpt(agent: str, *, runs_root: Path, own_run: str, schema_hash: str
                    ) -> tuple[str, str]:
    """(canonical id, checkpoint dir) of a fixed checkpoint id; another run
    must carry the same schema_hash."""
    r = resolve(agent, runs_root)
    if r.run_id != own_run:
        theirs = _run_schema(runs_root, r.run_id, r.meta)
        if theirs != schema_hash:
            raise ConfigError(f"seating checkpoint {agent!r}: schema_hash {theirs!r} differs "
                              f"from this run's {schema_hash!r}",
                              context={"agent": agent, "theirs": theirs, "ours": schema_hash})
    return r.canonical_id, str(r.path)


def _select(spec: PoolSpec, *, runs_root: Path, own_run: str, learner: str,
            schema_hash: str, metrics_path: Path | None, rng: np.random.Generator
            ) -> list[tuple[str, str | None]]:
    """[(agent id, checkpoint dir | None for bots)] chosen by the selector."""
    if spec.select == "band":
        ratings = latest_ratings(metrics_path, spec.ratings_study) if metrics_path else {}
        cands = []
        for aid, r in sorted(ratings.items()):
            elo = r.get("elo") if isinstance(r, Mapping) else None
            if (aid == learner or not isinstance(elo, (int, float))
                    or aid.startswith(EXTERNAL_PREFIX)
                    or not spec.elo_lo <= float(elo) <= spec.elo_hi):
                continue
            if aid.startswith(BOT_PREFIX):
                cands.append((aid, None))
                continue
            try:
                cid, path = _canonical_ckpt(aid, runs_root=runs_root, own_run=own_run,
                                            schema_hash=schema_hash)
            except ConfigError as exc:
                log.warning("band pool: skipping %s (%s)", aid, exc)
                continue
            if cid != learner:
                cands.append((cid, path))
        if len(cands) > spec.n:
            idx = sorted(int(i) for i in rng.choice(len(cands), size=spec.n, replace=False))
            cands = [cands[i] for i in idx]
        return cands
    run = spec.run or own_run
    ckpts = [c for c in list_checkpoints(run, runs_root) if c.canonical_id != learner]
    if run != own_run and ckpts:
        theirs = _run_schema(runs_root, run, ckpts[-1].meta)
        if theirs != schema_hash:
            raise ConfigError(f"pool run {run!r}: schema_hash {theirs!r} differs from this "
                              f"run's {schema_hash!r}", context={"run": run})
    if spec.select == "recent":
        chosen = ckpts[-spec.n:]
    else:                                        # spread: uniform over archive steps
        chosen = ckpts
        if len(ckpts) > spec.n:
            steps = np.asarray([c.step for c in ckpts], np.float64)
            left = list(range(len(ckpts)))
            pick = []
            for t in np.linspace(steps[0], steps[-1], spec.n):
                j = min(left, key=lambda i: (abs(steps[i] - t), i))
                left.remove(j)
                pick.append(j)
            chosen = [ckpts[i] for i in sorted(pick)]
    return [(c.canonical_id, str(c.path)) for c in chosen]


def resolve_round(plan: SeatingPlan, *, round_: int, run_id: str, runs_root: Path,
                  learner: str, schema_hash: str, primary: str, max_resident: int,
                  rng: np.random.Generator, clocks: Any,
                  metrics_path: Path | None = None) -> RoundSeating:
    """Draw the round's pool members ONCE and canonicalise fixed ids.
    An empty pool falls back to the learner itself (source
    '<pool>:empty'), so a league entry works from round 0. Exact residency
    (learner + every distinct checkpoint) is checked against max_resident."""
    runs_root = Path(runs_root)
    run_path = runs_root / run_id
    models: dict[str, str] = {}
    canon: dict[str, str] = {}
    for a in plan.fixed_ckpts:
        cid, path = _canonical_ckpt(a, runs_root=runs_root, own_run=run_id,
                                    schema_hash=schema_hash)
        canon[a] = cid
        if cid != learner:
            models[cid] = path
    entries = tuple(
        dataclasses.replace(e, others=tuple(
            dataclasses.replace(o, agent=canon.get(o.agent, o.agent)) if o.agent else o
            for o in e.others)) if not e.is_mirror else e
        for e in plan.entries)
    rows: dict[str | None, list[dict]] = {}
    members: dict[str, tuple[Member, ...]] = {}
    for key, spec in plan.pools.items():
        chosen = _select(spec, runs_root=runs_root, own_run=run_id, learner=learner,
                         schema_hash=schema_hash, metrics_path=metrics_path, rng=rng)
        if not chosen:
            members[key] = (Member(learner, 1.0, spec.source + ":empty"),)
            continue
        ps: list[float | None] = [None] * len(chosen)
        ws = [1.0] * len(chosen)
        if spec.pfsp is not None:
            if spec.study not in rows:
                rows[spec.study] = ledger_rows(run_path, spec.study)
            ps = [pfsp_p(rows[spec.study], run_id, a, primary) for a, _ in chosen]
            ws = [pfsp_weight(spec.pfsp, p) for p in ps]
            if not sum(ws) > 0:
                log.warning("pool %s: every PFSP weight is 0 (%s); using uniform weights",
                            spec.source, spec.pfsp)
                ws = [1.0] * len(chosen)
        members[key] = tuple(Member(a, w, spec.source, p)
                             for (a, _), w, p in zip(chosen, ws, ps))
        for a, path in chosen:
            if path is not None and a != learner:
                models[a] = path
    if 1 + len(models) > max_resident:
        raise ConfigError(f"round {round_}: {1 + len(models)} distinct checkpoints "
                          f"(learner + {sorted(models)}) > max_resident_models {max_resident}",
                          context={"models": sorted(models)})
    return RoundSeating(round=int(round_), learner=learner, plan=plan, entries=entries,
                        members=members, models=models, weights=plan.weights_at(clocks))


# ----------------------------------------------------------------------------
# log_others: rows of the non-learner seats
# ----------------------------------------------------------------------------
def mu_kind(agent: Any) -> str:
    """How an agent reports mu (its behaviour probability):
      'exact'    NN agents, and bots that sample from a policy (RandomBot,
                 @bot(policy=...)): mu is the probability of the chosen move
      'one_hot'  a policy bot that declares `deterministic = True` (mu == 1
                 always; a ratio correction against it is large and one-sided)
      'none'     plain move-function bots (behavior_prob NaN)
    A bot may declare it outright with an attribute `mu` in those three."""
    declared = getattr(agent, "mu", None)
    if declared in ("exact", "one_hot", "none"):
        return declared
    if getattr(agent, "models", None):
        return "exact"
    if getattr(agent, "_policy", "absent") is None:        # BotAgent without a policy
        return "none"
    if type(agent).policy is AgentBase.policy:            # no policy() override
        return "none"
    return "one_hot" if getattr(agent, "deterministic", False) else "exact"


def check_log_others(gm: Any, agents: Sequence[str], log_others: str) -> list[str]:
    """Validate selfplay.play.log_others against the non-learner agents that
    can sit in self-play (stage start, before any spawn). 'value+policy'
    refuses a mu-less bot (ConfigError) and warns for a one-hot mu bot;
    checkpoints always supply mu. Returns the warnings logged."""
    if log_others not in LOG_OTHERS:
        raise ConfigError(f"selfplay.play.log_others {log_others!r} not in {LOG_OTHERS}")
    if log_others != "value+policy":
        return []
    warns = []
    for aid in sorted(set(agents)):
        if not aid.startswith(BOT_PREFIX):
            continue
        kind = mu_kind(make_agent(gm, aid))
        if kind == "none":
            raise ConfigError(
                f"log_others='value+policy' needs mu from every other agent; {aid} supplies "
                f"none (a move-function bot). Use log_others='value', give the bot a "
                f"policy, or imitate it with the 'teacher' reference policy",
                context={"agent": aid, "log_others": log_others})
        if kind == "one_hot":
            msg = (f"log_others='value+policy': {aid} gives a one-hot mu; its policy rows' "
                   f"ratio correction is large and one-sided")
            log.warning(msg)
            warns.append(msg)
    return warns


def round_agents(rs: RoundSeating) -> list[str]:
    """Every non-learner agent id that can sit in this round (fixed + pool members)."""
    out = {o.agent for e in rs.entries for o in e.others if o.agent is not None}
    out |= {m.agent for ms in rs.members.values() for m in ms}
    out.discard(rs.learner)
    return sorted(out)


# ----------------------------------------------------------------------------
# slow-bot actor groups
# ----------------------------------------------------------------------------
def _bot_id(b: str) -> str:
    return b if b.startswith(BOT_PREFIX) else BOT_PREFIX + b


def slow_group(bot_id: str) -> str:
    """Actor group name of a routed bot: 'slow:<name>'."""
    return SLOW_PREFIX + bot_id[len(BOT_PREFIX):]


@dataclass(frozen=True)
class BotRouting:
    """Which bots get a dedicated actor group, and how many actors each.
    route(seating) -> the group of one token (default: the shared actors)."""
    groups: dict[str, str]                      # bot id -> group name
    sizes: dict[str, int]                       # group name -> n actors

    def route(self, seating: Mapping[str, Any]) -> str:
        """The group of a token: the first routed bot (seat order) it seats.
        Every game of a paired group seats the same agents, so a group is
        never split across actor groups."""
        for a in seating.get("agents") or ():
            g = self.groups.get(a)
            if g is not None:
                return g
        return DEFAULT_GROUP


def bot_routing(plan: SeatingPlan, gm: Any, bot_actors: Mapping[str, int] | None = None
                ) -> BotRouting:
    """Groups for the bots of the seating mixture: selfplay.bot_actors
    {bot: n} first, then every fixed seating bot declared cost='slow'
    (1 actor). A bot_actors key that is no known bot -> ConfigError; one
    that no seating entry names is skipped with a warning (an idle group
    would only cost a process). Bots that enter through a 'band' pool are
    not known before the round and run on the shared actors."""
    seated = {o.agent for e in plan.entries for o in e.others
              if o.agent is not None and o.agent.startswith(BOT_PREFIX)}
    groups: dict[str, str] = {}
    sizes: dict[str, int] = {}
    for b, n in sorted(dict(bot_actors or {}).items()):
        bid = _bot_id(str(b))
        make_agent(gm, bid)                      # unknown bot -> ConfigError
        if bid not in seated:
            log.warning("selfplay.bot_actors: %s sits in no seating entry; no actor group",
                        bid)
            continue
        groups[bid] = slow_group(bid)
        sizes[groups[bid]] = int(n)
    for bid in sorted(seated - set(groups)):
        if getattr(make_agent(gm, bid), "cost", "fast") == "slow":
            groups[bid] = slow_group(bid)
            sizes[groups[bid]] = 1
    return BotRouting(groups=groups, sizes=sizes)


# ----------------------------------------------------------------------------
# per game
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class SeatPlan:
    """One game's seating as agent ids (the actor builds the Agent objects
    and core.agents.SeatAssignment from it). Slots == seats (ffa)."""
    entry: str
    agents: tuple[str, ...]
    learner_seats: tuple[int, ...]
    paired: bool = False

    @property
    def num_players(self) -> int:
        return len(self.agents)

    @property
    def is_mirror(self) -> bool:
        return len(self.learner_seats) == len(self.agents)

    def rotated(self, j: int) -> SeatPlan:
        """Every agent moved j seats on (seat s -> (s + j) % n)."""
        n = len(self.agents)
        j %= n
        agents = tuple(self.agents[(s - j) % n] for s in range(n))
        return dataclasses.replace(self, agents=agents, learner_seats=tuple(
            sorted((s + j) % n for s in self.learner_seats)))

    def seating(self, log_others: str = "none") -> dict:
        """The WorkToken 'seating' dict. log_seats = the learner seats, or
        every seat when log_others != 'none' (play_game applies the
        same rule, so the token and the record agree). roles name every seat."""
        if log_others not in LOG_OTHERS:
            raise ConfigError(f"log_others {log_others!r} not in {LOG_OTHERS}")
        ls = list(self.learner_seats)
        log_seats = ls if log_others == "none" else list(range(len(self.agents)))
        return {"entry": self.entry, "agents": list(self.agents), "learner_seats": ls,
                "log_seats": log_seats,
                "roles": {s: LEARNER if s in self.learner_seats else OTHER
                          for s in range(len(self.agents))}}


class OpponentSampler:
    """Seating per game from the round's RoundSeating.
    Without seating entries every game is mirror."""

    def __init__(self, rs: RoundSeating, clocks: Any):
        self.rs = rs
        self.clocks = clocks
        self._paired = {e.name for e in rs.entries if e.paired and not e.is_mirror}

    @property
    def learner(self) -> str:
        return self.rs.learner

    def assign(self, game_idx: int, family: str, num_players: int,
               rng: np.random.Generator) -> SeatPlan:
        """Consumes only `rng` (the game's 'seating' stream): entry filters
        (families, num_players), learner_slots clipped to [1, n-1] for
        non-mirror entries, fill mode, random learner seat placement."""
        d = draw_seating(self.rs.entries, family=family, num_players=num_players,
                         rng_seating=rng, clocks=self.clocks,
                         pool_resolver=self.rs.pool_resolver)
        agents = tuple(self.rs.learner if s in d.learner_seats else d.others[s]
                       for s in range(int(num_players)))
        return SeatPlan(entry=d.entry, agents=agents, learner_seats=tuple(d.learner_seats),
                        paired=d.entry in self._paired and bool(d.others))


def mirror_round(learner: str, round_: int = 0) -> RoundSeating:
    """A RoundSeating with no entries (every game mirror)."""
    plan = SeatingPlan(entries=(), pools={}, fixed_ckpts=(), bound=1)
    return RoundSeating(round=round_, learner=learner, plan=plan, entries=(), members={},
                        models={}, weights={MIRROR: 1.0})


__all__ = ["PoolSpec", "pool_key", "pfsp_weight", "pfsp_p", "ledger_rows", "latest_ratings",
           "read_jsonl", "check_agent_id", "SeatingPlan", "parse_seating",
           "Member", "RoundSeating", "resolve_round", "SeatPlan", "OpponentSampler",
           "mirror_round", "PFSP_MODES", "POOL_SELECTS", "LEARNER", "OTHER", "LOG_OTHERS",
           "mu_kind", "check_log_others", "round_agents", "BotRouting", "bot_routing",
           "slow_group", "DEFAULT_GROUP", "SLOW_PREFIX"]

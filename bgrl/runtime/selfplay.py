"""Self-play stage: one round = supervisor + actors + server -> one shard.

  python -m bgrl.runtime.selfplay --run-dir D --round N
  (reads D/config.json and D/state.json; never takes overrides directly)

Round loop: resolve game / schema hash / generator checkpoint
(cold start: archive/0 built in a spawned child, so this process stays
torch-free), clocks, spec-mixture weights; start the supervisor; open
experience/shard_N.bgrl.gz.partial; issue tokens GATED ON USABLE ROWS (a
game-count gate starves the round when games truncate, because their rows
do not count); append records as they arrive;
stop at quota (usable_rows >= target_rows and games >= min_games) or a
budget (wall minutes / max games, event 'budget'); shut down; close the
shard (trailer + rename) ONLY if the stage succeeded -- a failed round
leaves the .partial, which the train stage never reads.

Spec drawing: the stage draws each game's (family, spec) from the game's
'spec' stream (core.mixture.draw_spec) and puts the spec in the token. The
token's seating lists one agent per seat, so the stage must know the player
count before the actor runs. A token without a spec is drawn by the actor
from the same stream (derive_key(seeds_key, 'spec')).

Seating (runtime/seating.py): parse_seating before any spawn; the
round's pool members drawn once (resolve_round, rng purpose 'pool'); each
game's seating from its 'seating' stream after its spec; paired entries are
issued as whole groups and their records held (PairBuffer) until the group
is complete, then written with meta.pair_incomplete. pool_manifest.jsonl is
appended by this process (the run's one writer) when the round succeeds.

play.log_others != 'none' puts every seat in the token's log_seats
(other seats' rows carry role 'other' and never fill the quota;
'value+policy' refuses mu-less bots before spawn). Games seating a slow bot
(selfplay.bot_actors or @bot(cost='slow')) are routed to a dedicated actor
group 'slow:<name>' with K = selfplay.slow_K; records carry actor_id /
actor_group. Per-bot timing is summarised per group; a bot whose p99 on the
shared actors exceeds bot_inline_budget_ms logs a warning and an event
'bot_budget'.

Exit codes: 0 ok, 2 Schema/Config (before spawn), 3 Infra,
4 abandoned games over selfplay.max_abandoned.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import logging
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from bgrl.core import metrics
from bgrl.core.agents import BOT_PREFIX
from bgrl.core.config import to_dict
from bgrl.core.errors import BgrlError, ConfigError, InfraError
from bgrl.core.game import RETURNS_ATOL, load_game
from bgrl.core.io import atomic_write_json
from bgrl.core.metrics import PerfCounters
from bgrl.core.mixture import MIRROR, entry_params
from bgrl.core.records import ShardWriter, make_header
from bgrl.core.rng import derive, derive_key, seeds_key
from bgrl.core import wire_ipc as w
from bgrl.learn.sampling import usable_rows
from bgrl.learn.targets import check_k_shape
from bgrl.runtime.actor import ActorConfig
from bgrl.runtime.codehash import check_stage
from bgrl.runtime.config import (RunConfig, clocks_dict, derived, game_config, hashes,
                                 load_run_config, stage_clocks)
from bgrl.runtime.mixture import SpecMixture
from bgrl.runtime.rundir import RunDir
from bgrl.runtime.seating import (DEFAULT_GROUP, OpponentSampler, RoundSeating, SeatPlan,
                                  bot_routing, check_log_others, parse_seating,
                                  resolve_round, round_agents)
from bgrl.runtime.supervisor import (ActorGroup, Crash, Record, Supervisor,
                                     SupervisorConfig, exit_code)

log = logging.getLogger("bgrl.selfplay")
STAGE = "selfplay"


# ----------------------------------------------------------------------------
# per-record accounting and the round summary
# ----------------------------------------------------------------------------
_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)


def legal_counts(steps: Mapping[str, np.ndarray], heads: Sequence[str]) -> np.ndarray:
    """(T,) number of legal cells per step over all heads, from the packed
    'legal:<head>:bits' / ':n' columns (packbits pads each step to a byte)."""
    T = int(np.asarray(steps["player"]).shape[0])
    total = np.zeros(T, np.int64)
    for h in heads:
        n = np.asarray(steps.get(f"legal:{h}:n", np.zeros(T)), np.int64)
        bits = np.asarray(steps.get(f"legal:{h}:bits", np.zeros(0, np.uint8)), np.uint8)
        if not T or not bits.size:
            continue
        nbytes = (n + 7) // 8
        cs = np.concatenate([np.zeros(1, np.int64),
                             np.cumsum(_POPCOUNT[bits], dtype=np.int64)])
        ends = np.cumsum(nbytes)
        total += cs[ends] - cs[ends - nbytes]
    return total


def _pct(xs: Sequence[float], q: float) -> float | None:
    return float(np.percentile(np.asarray(xs, np.float64), q)) if len(xs) else None


def _seat_bucket() -> dict:
    return {"games": 0, "results": [], "margins": [], "decisions": [], "rows": 0}


def _bucket_add(b: dict, rows: int, decisions: int, result: float | None,
                margin: float | None) -> None:
    b["games"] += 1
    b["rows"] += rows
    b["decisions"].append(decisions)
    if result is not None:
        b["results"].append(result)
    if margin is not None:
        b["margins"].append(margin)


def _mean_ci(xs: Sequence[float]) -> tuple[float | None, list[float] | None]:
    """Mean and a normal 95% CI (None below 2 values)."""
    if not xs:
        return None, None
    a = np.asarray(xs, np.float64)
    mu = float(a.mean())
    if a.size < 2:
        return mu, None
    h = 1.96 * float(a.std(ddof=1)) / math.sqrt(a.size)
    return mu, [mu - h, mu + h]


def _bucket_summary(b: dict) -> dict:
    res, res_ci = _mean_ci(b["results"])
    mar, mar_ci = _mean_ci(b["margins"])
    return {"games": b["games"], "rows": b["rows"], "result_mean": res, "result_ci": res_ci,
            "margin_mean": mar, "margin_ci": mar_ci,
            "decisions_mean": float(np.mean(b["decisions"])) if b["decisions"] else None}


class RoundAccount:
    """Quota accounting + the framework part of the round summary."""

    def __init__(self, gm: Any, lopts: Any, count_truncated: bool):
        self.gm = gm
        self.lopts = lopts
        self.count_truncated = bool(count_truncated)
        self.heads = [h.name for h in gm.encoder.actions.heads]
        self.phases = list(gm.phases)
        self.primary = gm.primary_stream
        self.games = self.resolved = 0
        self.rows_usable = self.rows_truncated = self.rows_other = self.rows_raw = 0
        self.steps_logged = 0
        self.abandoned = 0
        self.trunc: dict[str, int] = {}
        self.dpt: list[int] = []
        self.mix: dict[str, int] = {}
        self.ent: dict[int, list[float]] = {}
        self.ph: dict[int, list[int]] = {}                  # phase -> [steps, legal sum]
        self.roles: dict[str, list[float]] = {}             # learner role -> results
        self.mu: list[float] = []
        self.fam: dict[str, dict] = {}
        self.entry: dict[str, dict] = {}
        self.other: dict[str, dict] = {}                    # per other agent
        self.margin_of: str | None = None
        self.pairs = {"groups": 0, "complete": 0, "incomplete": 0}
        self.diags: list[tuple[dict, Any, str]] = []        # (spec, diag, family)

    @property
    def quota_rows(self) -> int:
        return self.rows_usable

    def add(self, rec: Mapping[str, Any]) -> int:
        """Account one finished record; returns the rows it adds to the quota."""
        m = rec["meta"]
        st = rec["steps"]
        u = usable_rows(rec, self.lopts)
        resolved = bool(m.get("finished")) and not m.get("truncated")
        self.games += 1
        self.resolved += resolved
        T = int(np.asarray(st["player"]).shape[0])
        self.steps_logged += T
        self.rows_other += u["other"]
        self.rows_raw += u["raw"]
        if resolved:
            q = u["learner"]
        else:
            reason = str(m.get("truncation_reason") or "unknown")
            self.trunc[reason] = self.trunc.get(reason, 0) + 1
            self.rows_truncated += u["learner"]
            q = u["learner"] if self.count_truncated else 0
        self.rows_usable += q
        if T:
            _, counts = np.unique(np.asarray(st["turn_id"]), return_counts=True)
            self.dpt.extend(int(c) for c in counts)
            phase = np.asarray(st["phase"]).astype(np.int64)
            head = np.asarray(st["cell_head"]).astype(np.int64)
            for p, h in zip(phase, head):
                key = f"{self._phase(p)}/{self.heads[h] if 0 <= h < len(self.heads) else h}"
                self.mix[key] = self.mix.get(key, 0) + 1
            mu = np.asarray(st["behavior_prob"], np.float64)
            sampled = np.asarray(st["sampled"], bool) & np.isfinite(mu) & (mu > 0)
            self.mu.extend(mu[sampled].tolist())
            lc = legal_counts(st, self.heads)
            for p, n in zip(phase, lc):
                a = self.ph.setdefault(int(p), [0, 0])
                a[0] += 1
                a[1] += int(n)
            ok = sampled & (lc > 1)
            for p, a, n in zip(phase[ok], mu[ok], lc[ok]):
                self.ent.setdefault(int(p), []).append((-math.log(a), math.log(n)))
        fam = str(m.get("spec_family"))
        f = self.fam.setdefault(fam, {"games": 0, "rows": 0, "lens": [], "resolved": 0,
                                      "ties": 0})
        f["games"] += 1
        f["rows"] += q
        f["lens"].append(T)
        f["resolved"] += resolved
        f["ties"] += resolved and self._tied(rec)
        self._add_seating(rec, q, T)
        if "diag" in rec and rec["diag"] is not None:
            self.diags.append((dict(m.get("spec") or {}), rec["diag"], fam))
        return q

    def _tied(self, rec: Mapping[str, Any]) -> bool:
        """Is the best primary-stream return shared by two or more seats?"""
        r = np.asarray(rec["returns"][self.primary], np.float64)
        return int((r >= r.max() - RETURNS_ATOL).sum()) > 1

    def _add_seating(self, rec: Mapping[str, Any], q: int, T: int) -> None:
        """Per seating entry and per other agent: games, the learner seats'
        mean primary-stream result, the raw margin (learner seats' mean minus
        the others' / that agent's, on the first raw_outcome key, else the
        primary stream), decisions, rows."""
        m = rec["meta"]
        seats = [int(s) for s in (m.get("learner_seats") or [])]
        n = int(m.get("num_players") or 0)
        agents = list(m.get("seat_agents") or [])
        dec = int(m.get("n_decisions") or T)
        ret = rec.get("returns", {}).get(self.primary)
        r = np.asarray(ret, np.float64) if ret is not None else None
        raw = rec.get("raw_outcome") or {}
        if raw:
            self.margin_of = self.margin_of or next(iter(raw))
        mk = self.margin_of if self.margin_of in raw else None
        mv = np.asarray(raw[mk], np.float64) if mk is not None else r
        others = [s for s in range(n) if s not in seats]
        res = float(np.mean(r[seats])) if r is not None and seats else None
        if r is not None and bool(m.get("finished")) \
                and getattr(self.gm, "role_of", None) is not None:
            roles = self.gm.roles(m.get("spec") or {})
            for s in seats:                         # learner result per game role
                if s < len(roles):
                    self.roles.setdefault(roles[s], []).append(float(r[s]))
        ent = str(m.get("seating_entry") or MIRROR)
        e = self.entry.setdefault(ent, _seat_bucket())
        _bucket_add(e, q, dec, res, float(np.mean(mv[seats]) - np.mean(mv[others]))
                    if mv is not None and seats and others else None)
        by_agent: dict[str, list[int]] = {}
        for s in others:
            if s < len(agents):
                by_agent.setdefault(str(agents[s]), []).append(s)
        for aid, ss in by_agent.items():
            b = self.other.setdefault(aid, _seat_bucket())
            _bucket_add(b, q, dec, res, float(np.mean(mv[seats]) - np.mean(mv[ss]))
                        if mv is not None and seats else None)

    def _phase(self, p: int) -> str:
        return self.phases[p] if 0 <= p < len(self.phases) else str(p)

    def summary(self) -> dict[str, Any]:
        n_mix = sum(self.mix.values()) or 1
        ent = {}
        for p, pairs in self.ent.items():
            a = np.asarray(pairs, np.float64)
            ent[self._phase(p)] = float(a[:, 0].mean() / a[:, 1].mean()) if a.size else None
        n_steps = sum(a[0] for a in self.ph.values()) or 1
        per_phase = {self._phase(p): {"decisions_frac": a[0] / n_steps,
                                      "legal_mean": a[1] / a[0] if a[0] else None}
                     for p, a in sorted(self.ph.items())}
        per_role = {}
        for r, vals in sorted(self.roles.items()):
            mu_, ci = _mean_ci(vals)
            per_role[r] = {"games": len(vals), "result_mean": mu_, "result_ci": ci}
        return {
            "games": self.games, "resolved_frac": self.resolved / self.games if self.games
            else None,
            "rows_usable": self.rows_usable, "rows_truncated": self.rows_truncated,
            "rows_other": self.rows_other, "rows_eligible": self.rows_raw,
            "steps_logged": self.steps_logged,
            "trunc_by_reason": {k: v / self.games for k, v in self.trunc.items()},
            "abandoned": self.abandoned,
            "decisions_per_turn": {"max": max(self.dpt) if self.dpt else None,
                                   "p99": _pct(self.dpt, 99)},
            "action_mix": {k: v / n_mix for k, v in sorted(self.mix.items())},
            "entropy_norm": ent,
            "per_phase": per_phase,
            "per_role": per_role,
            "behavior_prob": {"mean": float(np.mean(self.mu)) if self.mu else None,
                              "p05": _pct(self.mu, 5), "p95": _pct(self.mu, 95)},
            "per_family": {k: {"games": v["games"], "rows": v["rows"],
                               "median_len": float(np.median(v["lens"])),
                               "p10_len": _pct(v["lens"], 10), "p90_len": _pct(v["lens"], 90),
                               "resolved": v["resolved"] / v["games"],
                               # share of finished games; a coop table always shares its result
                               "tie_frac": v["ties"] / v["resolved"]
                               if v["resolved"] and self.gm.outcome != "coop" else None}
                           for k, v in sorted(self.fam.items())},
            "per_entry": {k: _bucket_summary(v) for k, v in sorted(self.entry.items())},
            "per_other_agent": {k: _bucket_summary(v) for k, v in sorted(self.other.items())},
            "margin_of": self.margin_of or self.primary,
            "pairs": dict(self.pairs),
        }

    def game_diag(self) -> dict[str, Any] | None:
        """hooks.summarize_round(diags), overall, by spec_family and by each
        hooks.summary_splits spec key (one warning for keys no spec of the
        round has). A failing hook is reported, not fatal (the shard is
        fine). Called once per round."""
        hooks = getattr(self.gm, "hooks", None)
        fn = getattr(hooks, "summarize_round", None)
        if fn is None or not self.diags:
            return None

        def run(ds: list) -> Any:
            try:
                return fn([d for _s, d, _f in ds])
            except Exception as exc:  # noqa: BLE001 -- game hook code is untrusted
                return {"error": f"{type(exc).__name__}: {exc}"}
        out: dict[str, Any] = {"all": run(self.diags), "by_family": {}}
        for fam in sorted({f for _s, _d, f in self.diags}):
            out["by_family"][fam] = run([x for x in self.diags if x[2] == fam])
        splits = getattr(hooks, "summary_splits", None) or []
        if callable(splits):
            splits = splits()
        dead = [k for k in splits if all(s.get(k) is None for s, _d, _f in self.diags)]
        if dead:
            log.warning("GameHooks.summary_splits %s: no spec of this round has a value for "
                        "it, so its only split is 'None' (spec keys: %s)", dead,
                        sorted({k for s, _d, _f in self.diags for k in s}))
        for key in splits:
            vals = sorted({str(s.get(key)) for s, _d, _f in self.diags})
            out.setdefault("by_split", {})[key] = {
                v: run([x for x in self.diags if str(x[0].get(key)) == v]) for v in vals}
        return out


# ----------------------------------------------------------------------------
# tokens
# ----------------------------------------------------------------------------
def make_token(gm: Any, mix: SpecMixture, cfg: RunConfig, game_cfg: Any, clocks: Any,
               run_id: str, round_: int, game_idx: int, agent: str,
               sampler: OpponentSampler | None = None) -> dict:
    """A WorkToken: (family, spec) from the game's 'spec' stream, then the
    seating (mirror, or sampler.assign from the game's 'seating' stream),
    the play limits of the config. A paired seating yields only the group's
    first game here; make_tokens builds the whole group."""
    return make_tokens(gm, mix, cfg, game_cfg, clocks, run_id, round_, game_idx, agent,
                       sampler, group=False)[0]


def make_tokens(gm: Any, mix: SpecMixture, cfg: RunConfig, game_cfg: Any, clocks: Any,
                run_id: str, round_: int, game_idx: int, agent: str,
                sampler: OpponentSampler | None = None, *, group: bool = True) -> list[dict]:
    """The token(s) starting at game_idx: one, or for a paired seating entry a
    GROUP of n (= seats) games game_idx .. game_idx+n-1 sharing the explicit
    spec and the seeds_key of game_idx (common random numbers), with the
    table rotated one seat per game so the learner slots visit every seat.
    pair_id = game_idx, pair_pos = j; positions j >= 1 salt only the action
    stream (as eval rotations do)."""
    key = seeds_key(run_id, round_, game_idx)
    rng = np.random.Generator(np.random.PCG64(derive_key(key, "spec")))
    family, gen, spec = mix.draw_spec(rng, game_cfg, clocks)
    n = gm.num_players(spec)
    play = cfg.selfplay.play
    if sampler is None:
        plan = SeatPlan(entry=MIRROR, agents=(agent,) * n, learner_seats=tuple(range(n)))
    else:
        srng = np.random.Generator(np.random.PCG64(derive_key(key, "seating")))
        plan = sampler.assign(game_idx, family, n, srng)
    common = dict(round=round_, seeds_key=key, family=family, gen=gen,
                  gen_params=entry_params(mix.gen_of(family), clocks), spec=spec,
                  limits={"turn_cap": play.turn_cap, "max_decisions": play.max_decisions},
                  opening_plies=play.random_opening_plies)
    lo = play.log_others
    if not (group and plan.paired):
        return [w.make_token(game_idx=game_idx, seating=plan.seating(lo), **common)]
    toks = []
    for j in range(n):
        tok = w.make_token(game_idx=game_idx + j, seating=plan.rotated(j).seating(lo),
                           pair_id=game_idx, pair_pos=j, **common)
        if j:
            tok["action_salt"] = j
        toks.append(tok)
    return toks


class PairBuffer:
    """Holds the records of paired groups until every game of the group is
    accounted for (record or crash), then releases them with
    meta.pair_incomplete set; flush() releases what is left at round end
    (incomplete). Unpaired records pass straight through."""

    def __init__(self) -> None:
        self.size: dict[int, int] = {}
        self.of_game: dict[int, int] = {}
        self.recs: dict[int, list] = {}
        self.crashed: dict[int, int] = {}
        self.counts = {"groups": 0, "complete": 0, "incomplete": 0}

    def register(self, toks: Sequence[dict]) -> None:
        for t in toks:
            pid = t.get("pair_id")
            if pid is None:
                continue
            self.size[pid] = self.size.get(pid, 0) + 1
            self.of_game[int(t["game_idx"])] = pid
            self.recs.setdefault(pid, [])
            self.crashed.setdefault(pid, 0)

    def forget(self, toks: Sequence[dict]) -> None:
        """Tokens never submitted (a group backlog at round end): a group
        none of whose games ran is dropped, not counted as incomplete."""
        for t in toks:
            pid = t.get("pair_id")
            if pid is None or pid not in self.size:
                continue
            self.of_game.pop(int(t["game_idx"]), None)
            self.size[pid] -= 1
            if self.size[pid] == 0 and not self.recs[pid] and not self.crashed[pid]:
                for d in (self.size, self.recs, self.crashed):
                    d.pop(pid)

    def _done(self, pid: int) -> list:
        if len(self.recs[pid]) + self.crashed[pid] < self.size[pid]:
            return []
        return self._release(pid)

    def _release(self, pid: int) -> list:
        incomplete = self.crashed.pop(pid) > 0 or len(self.recs[pid]) < self.size.pop(pid)
        out = self.recs.pop(pid)
        self.counts["groups"] += 1
        self.counts["incomplete" if incomplete else "complete"] += 1
        for r in out:
            r["meta"]["pair_incomplete"] = bool(incomplete)
        return out

    def record(self, rec: dict) -> list:
        pid = rec["meta"].get("pair_id")
        if pid is None or pid not in self.recs:
            return [rec]
        self.recs[pid].append(rec)
        return self._done(pid)

    def crash(self, game_idx: Any) -> list:
        pid = self.of_game.get(int(game_idx)) if game_idx is not None else None
        if pid is None or pid not in self.recs:
            return []
        self.crashed[pid] += 1
        return self._done(pid)

    def flush(self) -> list:
        out = []
        for pid in sorted(self.recs):
            out.extend(self._release(pid))
        return out


# ----------------------------------------------------------------------------
# generator checkpoint and cold start
# ----------------------------------------------------------------------------
@contextlib.contextmanager
def _env(extra: Mapping[str, str]) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in extra}
    os.environ.update(extra)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def ensure_generator(rd: RunDir, cfg: RunConfig, timeout_s: float = 600.0
                     ) -> tuple[str, Path | None]:
    """(model id, checkpoint dir) of the generating model: the latest
    checkpoint; cold start (selfplay.cold_start) builds archive/0 in a
    spawned CPU child first. Without a checkpoint and cold_start off the id
    is '<run>/0' with no files (stub servers only)."""
    step = rd.latest_step()
    if step is None and cfg.selfplay.cold_start:
        ctx = mp.get_context("spawn")
        from bgrl.runtime.train import cold_start_process
        p = ctx.Process(target=cold_start_process, name="bgrl-cold-start",
                        args=(str(rd.runs_root), rd.run_id))
        with _env({"CUDA_VISIBLE_DEVICES": "-1"}):  # not "": Windows would unset it
            p.start()
        p.join(timeout_s)
        if p.is_alive():
            p.terminate()
            p.join(5.0)
            raise InfraError("cold start timed out", context={"timeout_s": timeout_s})
        if p.exitcode == 2:
            raise ConfigError("cold start refused (see the log above)")
        if p.exitcode != 0:
            raise InfraError(f"cold start failed (exit {p.exitcode})")
        step = rd.latest_step()
        if step is None:
            raise InfraError("cold start wrote no latest.json")
    if step is None:
        return f"{rd.run_id}/0", None
    return f"{rd.run_id}/{step}", rd.checkpoint_dir(step)


# ----------------------------------------------------------------------------
# the round
# ----------------------------------------------------------------------------
@dataclass
class RoundResult:
    exit_code: int
    reason: str
    summary: dict | None
    shard: Path | None
    report: dict | None = None


def _timer_stats(perf: PerfCounters, prefix: str) -> dict:
    """{name without prefix: {calls, mean_ms, p99_ms}} for timers named prefix*."""
    out = {}
    for name, s in perf.snapshot().items():
        if name.startswith(prefix) and s["calls"]:
            out[name[len(prefix):]] = {"calls": s["calls"],
                                       "mean_ms": s["total_ns"] / s["calls"] / 1e6,
                                       "p99_ms": perf.percentile(name, 99) / 1e6}
    return out


PHASE_TIMERS = ("encode", "cells", "apply")
"""Per-phase timers 'encode@<phase>', 'cells@<phase>' (core.policy.observe)
and 'apply@<phase>' (core.play.play_game) merged into summary['per_phase']
as <name>_ms means."""


def add_phase_timers(per_phase: dict, perf: PerfCounters) -> dict:
    """Add {encode,cells,apply}_ms (mean per call) to each phase's entry,
    creating entries for phases seen only by the timers."""
    for kind in PHASE_TIMERS:
        for phase, s in _timer_stats(perf, f"{kind}@").items():
            per_phase.setdefault(phase, {})[f"{kind}_ms"] = s["mean_ms"]
    return per_phase


def _bot_stats(perf: PerfCounters) -> dict:
    return _timer_stats(perf, "bot:")


def group_bot_stats(snaps_by_group: Mapping[str, Sequence[Mapping[str, Any]]]
                    ) -> dict[str, dict]:
    """{group: {bot name: {calls, mean_ms, p99_ms}}} from each actor's last
    perf snapshot (decide() times every bot call under 'bot:<name>')."""
    out = {}
    for g, snaps in sorted(snaps_by_group.items()):
        pc = PerfCounters()
        for snap in snaps:
            if isinstance(snap, Mapping) and isinstance(snap.get("timers"), dict):
                pc.merge(snap["timers"])
        stats = _bot_stats(pc)
        if stats:
            out[g] = stats
    return out


def bot_budget_overruns(bots_by_group: Mapping[str, Mapping[str, Mapping[str, Any]]],
                        budget_ms: float) -> list[dict]:
    """Bots whose p99 decision time on the SHARED actors exceeds the
    budget: they stall every game multiplexed with them. Dedicated groups are
    exempt (that is what they are for)."""
    out = []
    for name, s in sorted((bots_by_group.get(DEFAULT_GROUP) or {}).items()):
        p99 = s.get("p99_ms")
        if p99 is not None and p99 > budget_ms:
            out.append({"bot": BOT_PREFIX + name, "group": DEFAULT_GROUP,
                        "p99_ms": float(p99), "mean_ms": float(s.get("mean_ms") or 0.0),
                        "calls": int(s.get("calls") or 0), "budget_ms": float(budget_ms)})
    return out


def _no_hist(x: Any) -> Any:
    """A perf snapshot without its histogram lists (summary size)."""
    if isinstance(x, dict):
        return {k: _no_hist(v) for k, v in x.items() if k != "hist"}
    return x


def run_round(rd: RunDir, round_: int, *, cfg: RunConfig | None = None) -> RoundResult:
    """One self-play round into experience/shard_<round>.bgrl.gz. This
    process is the stage parent: it is the run's metrics writer."""
    t0 = time.monotonic()
    metrics.configure(rd.metrics_path, stage=STAGE)
    cfg = cfg or load_run_config(rd.config_json)
    st = rd.read_state()
    if st is None:
        raise ConfigError(f"run {rd.run_id}: no state.json (start it with bgrl-run)")
    sp = cfg.selfplay
    gm = load_game(st.game)
    check_stage(rd.path, st.game, STAGE)                    # code edited mid-run?
    mix = SpecMixture.from_config(sp.specs, gm)             # ConfigError before spawn
    plan = parse_seating(sp.seating, gm, max_resident=sp.server.max_resident_models)
    check_log_others(gm, [o.agent for e in plan.entries for o in e.others
                          if o.agent is not None], sp.play.log_others)
    routing = bot_routing(plan, gm, sp.bot_actors)
    game_cfg = game_config(gm, cfg)
    clocks = stage_clocks(rd)
    weights = mix.weights_at(clocks)
    data_hash, full_hash = hashes(cfg, gm)
    d = derived(cfg)
    lopts = cfg.learner.as_options(sp.play.log_others)
    check_k_shape(lopts.k_shape, gm.streams)     # the learner would refuse it after the round
    if rd.shard_path(round_).exists():
        raise ConfigError(f"round {round_} already has a finished shard",
                          context={"shard": str(rd.shard_path(round_))})
    gen_id, ckpt = ensure_generator(rd, cfg)
    # seating: pool members drawn ONCE for the round, before any spawn
    rs: RoundSeating = resolve_round(
        plan, round_=round_, run_id=rd.run_id, runs_root=rd.runs_root, learner=gen_id,
        schema_hash=st.schema_hash, primary=gm.primary_stream,
        max_resident=sp.server.max_resident_models, clocks=clocks,
        rng=np.random.Generator(np.random.PCG64(derive(rd.run_id, round_, 0, "pool"))),
        metrics_path=rd.metrics_path)
    check_log_others(gm, round_agents(rs), sp.play.log_others)     # 'band' pool bots
    sampler = OpponentSampler(rs, clocks)
    if sp.server.device.split(":")[0] == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"       # inherited by the spawned server
    models = {gen_id: str(ckpt)} if ckpt is not None else {}
    models.update(rs.models)
    server_cfg = {"server": to_dict(sp.server), "game": st.game, "models": models,
                  "pinned": [gen_id], **dict(sp.server_extra)}
    acfg = ActorConfig(k=d["k"], play=sp.play, game_cfg=game_cfg, clocks=clocks_dict(clocks),
                       generator=gen_id, bootstrap_model=gen_id,
                       perf_interval_s=sp.perf_interval_s)
    # actor groups: the shared actors + one dedicated group per routed slow
    # bot, with a smaller K, so a slow bot stalls only its own games
    groups = {DEFAULT_GROUP: ActorGroup(d["actors"], acfg)}
    for g, n in routing.sizes.items():
        groups[g] = ActorGroup(n, dataclasses.replace(acfg, k=sp.slow_K, group=g))
    cap = {g: grp.n * 2 * grp.cfg.k for g, grp in groups.items()}
    if routing.sizes:
        log.info("slow-bot actor groups: %s (K=%d)", routing.sizes, sp.slow_K)
    sup = Supervisor(SupervisorConfig(max_abandoned=sp.max_abandoned,
                                      tolerate_actor_loss=sp.tolerate_actor_loss,
                                      ready_timeout_s=sp.ready_timeout_s),
                     st.game, {"entry": sp.server_entry, "cfg": server_cfg},
                     groups, rd, expect_schema_hash=st.schema_hash)
    header = make_header(game=st.game, encoder_version=gm.encoder.encoder_version,
                         schema_hash=st.schema_hash, data_hash=data_hash, full_hash=full_hash,
                         config_segment=st.config_segment, generator=gen_id,
                         run_id=rd.run_id, round=round_, streams=gm.streams,
                         phases=gm.phases, mixture=weights, seating=rs.weights)
    acc = RoundAccount(gm, lopts, sp.count_truncated)
    pairs = PairBuffer()
    acc.pairs = pairs.counts
    perf = PerfCounters()
    log.info("round %d: game %s, generator %s, target_rows %d, min_games %d, P=%d K=%d, "
             "mixture %s", round_, st.game, gen_id, d["target_rows"], d["min_games"],
             d["actors"], d["k"], weights)
    writer: ShardWriter | None = None
    error: BaseException | None = None
    reason = "quota"
    report = None
    issued = 0
    cap_out = sum(cap.values())
    backlog: dict[str, list[dict]] = {g: [] for g in groups}   # drawn, not yet submitted
    last_progress = time.monotonic()
    t_up: float | None = None            # children ready: start of steady state
    try:
        sup.start()
        t_up = time.monotonic()
        writer = ShardWriter(rd.shard_path(round_), header)
        while True:
            if acc.quota_rows >= d["target_rows"] and acc.games >= d["min_games"]:
                reason = "quota"
                break
            if sp.wall_minutes is not None and time.monotonic() - t_up >= 60 * sp.wall_minutes:
                reason = "budget:wall_minutes"
                break
            held = sum(len(b) for b in backlog.values())
            if (sp.max_games is not None and issued >= sp.max_games
                    and sup.in_flight + held == 0):
                reason = "budget:max_games"
                break
            # issue, gated on projected usable rows (and min_games). Tokens are
            # drawn in game_idx order and routed to their actor group; a group
            # that is full keeps its tokens in `backlog` (bounded by cap_out)
            free = sum(max(0, cap[g] - sup.group_in_flight(g) - len(backlog[g]))
                       for g in groups)
            room = min(free, cap_out - held)
            if sp.max_games is not None:
                room = min(room, sp.max_games - issued)
            est = acc.quota_rows / acc.games if acc.games else math.inf
            out = sup.in_flight + held
            projected = acc.quota_rows + out * est
            need = projected < d["target_rows"] or acc.games + out < d["min_games"]
            if room > 0 and need:
                # a paired group is issued whole (it may overshoot room /
                # max_games by < its size) so its games are dispatched together
                toks: list[dict] = []
                while len(toks) < room:
                    toks.extend(make_tokens(gm, mix, cfg, game_cfg, clocks, rd.run_id,
                                            round_, issued + len(toks), gen_id, sampler))
                pairs.register(toks)
                for t in toks:
                    backlog[routing.route(t["seating"])].append(t)
                issued += len(toks)
            for g, b in backlog.items():
                k = cap[g] - sup.group_in_flight(g)
                if b and k > 0:
                    # never split a paired group across submits (same actor batch)
                    while k < len(b) and b[k - 1].get("pair_id") is not None \
                            and b[k].get("pair_id") == b[k - 1].get("pair_id"):
                        k += 1
                    sup.submit(b[:k], group=g)
                    del b[:k]
            for ev in sup.poll(0.25):
                if isinstance(ev, Record):
                    acc.add(ev.record)                  # quota counts on arrival
                    for r in pairs.record(ev.record):
                        writer.append(r)
                elif isinstance(ev, Crash):
                    acc.abandoned += 1
                    for r in pairs.crash(ev.dump.get("game_idx")):
                        writer.append(r)
                    log.warning("game %s abandoned (%s): dump %s", ev.dump.get("game_idx"),
                                ev.dump.get("kind"), ev.dump.get("crash_dump"))
            if time.monotonic() - last_progress >= sp.progress_s:
                last_progress = time.monotonic()
                log.info("round %d: %d games, %d/%d usable rows, %d in flight, %d abandoned",
                         round_, acc.games, acc.quota_rows, d["target_rows"], sup.in_flight,
                         acc.abandoned)
    except BgrlError as exc:
        error = exc
        reason = f"{type(exc).__name__}: {exc}"
        log.error("round %d failed: %s", round_, reason)
    except KeyboardInterrupt:
        error = InfraError("interrupted")
        reason = "interrupted"
    finally:
        if sup.started and not sup.stopped:
            report = sup.stop(reason)
    code = exit_code(report, error, sp.max_abandoned)
    unsent = [t for b in backlog.values() for t in b]
    pairs.forget(unsent)
    issued -= len(unsent)
    if writer is not None:
        if code == 0:
            for r in pairs.flush():                     # groups cut by the round end
                writer.append(r)
            writer.close()
        else:
            writer.abort()
    rep_d = report.to_dict() if report is not None else None
    if code != 0:
        if error is None and report is not None:
            reason = (f"abandoned {report.abandoned} > max_abandoned {sp.max_abandoned}"
                      if report.abandoned > sp.max_abandoned else
                      f"children failed: {report.failures}")
        metrics.log("event", None, name="stage_fail", stage=STAGE, round=round_, exit=code,
                    reason=reason, shutdown=rep_d)
        return RoundResult(code, reason, None, None, rep_d)

    actor_perf = {k: v for k, v in sup.perf_last.items() if k != "server"}
    for snap in actor_perf.values():
        if isinstance(snap, dict) and isinstance(snap.get("timers"), dict):
            perf.merge(snap["timers"])
    bots_by_group = group_bot_stats(sup.perf_by_group())
    over = bot_budget_overruns(bots_by_group, sp.bot_inline_budget_ms)
    for o in over:
        log.warning("bot %s: p99 %.1f ms per decision > bot_inline_budget_ms %.1f on the "
                    "shared actors (%d calls); route it to its own actor group with "
                    "selfplay.bot_actors or @bot(cost='slow')", o["bot"], o["p99_ms"],
                    o["budget_ms"], o["calls"])
        metrics.log("event", None, name="bot_budget", stage=STAGE, round=round_, **o)
    summary = acc.summary()
    add_phase_timers(summary["per_phase"], perf)
    summary.update({
        "round": round_, "config_segment": st.config_segment, "generator": gen_id,
        "stop_reason": reason, "target_rows": d["target_rows"], "min_games": d["min_games"],
        "issued": issued, "surplus": report.surplus if report else 0,
        "abandoned": acc.abandoned, "mixture": weights, "seating": rs.weights,
        "clocks": clocks_dict(clocks), "actors": d["actors"], "k": d["k"],
        "perf": {"actor": {k: v.get("counts") for k, v in actor_perf.items()
                           if isinstance(v, dict)},
                 "actor_timers": _timer_stats(perf, "actor:"),
                 "server": _no_hist(sup.perf_last.get("server")), "bots": _bot_stats(perf),
                 "bots_by_group": bots_by_group},
        "actor_groups": {g: {"actors": grp.n, "k": grp.cfg.k} for g, grp in groups.items()},
        "bot_budget": over,
        "game_diag": acc.game_diag(), "shutdown": rep_d,
        "minutes": (time.monotonic() - t0) / 60, "shard": rd.shard_path(round_).name,
        "steady_s": (time.monotonic() - t_up) if t_up is not None else None})
    if reason.startswith("budget"):
        metrics.log("event", None, name="budget", stage=STAGE, round=round_, reason=reason,
                    games=acc.games, rows_usable=acc.rows_usable)
    metrics.log("round", None, **summary)
    rs.write_manifest(rd.pool_manifest, clocks_dict(clocks))   # non-mirror entries only
    atomic_write_json(rd.summary_path(round_), metrics._jsonable(summary))
    log.info("round %d done (%s): %d games, %d usable of %d eligible rows (cap %d per %s), "
             "%.2f min", round_, reason, acc.games, acc.rows_usable, acc.rows_raw, lopts.cap,
             lopts.cap_unit, summary["minutes"])
    return RoundResult(0, reason, summary, rd.shard_path(round_), rep_d)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bgrl.runtime.selfplay")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--cycle", type=int, default=None)
    a = ap.parse_args(argv)
    metrics.setup_logging(STAGE)
    p = Path(a.run_dir).resolve()
    rd = RunDir(p.name, p.parent)
    try:
        metrics.configure(rd.metrics_path, stage=STAGE)
        r = rd.next_round() if a.round is None else int(a.round)
        return run_round(rd, r).exit_code
    except BgrlError as exc:
        log.error("self-play stage refused: %s: %s", type(exc).__name__, exc)
        with contextlib.suppress(BgrlError, OSError):
            metrics.log("event", None, name="stage_fail", stage=STAGE,
                        error=type(exc).__name__, message=str(exc))
        return exit_code(None, exc)


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["run_round", "RoundResult", "RoundAccount", "make_token", "make_tokens",
           "PairBuffer", "group_bot_stats", "bot_budget_overruns",
           "ensure_generator", "legal_counts", "main"]

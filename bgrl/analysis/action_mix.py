"""Action-mix drift across rounds, no model needed.

Two sources of the per-round mix over (phase, head):
  * 'events' -- the round events of logs/metrics.jsonl (action_mix
    {"<phase>/<head>": frac} and entropy_norm {phase: x});
  * 'rows'   -- recomputed from the shards through analysis.rows, which
    honours the role default (learner rows only).
The mix is compared WITHIN each phase (the head distribution conditional on
the phase), so a change in how often a phase occurs is reported separately
(phase_share) and does not read as drift. Drift = total variation distance
0.5 * sum |p - q| to the previous round (tv_prev) and to the first round
in the series (tv_first).
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from bgrl.analysis.discover import ShardSelection, round_events, run_info, select
from bgrl.analysis.rows import RowTable, rows
from bgrl.core.errors import ConfigError


def _split_key(key: str) -> tuple[str, str]:
    phase, sep, head = str(key).rpartition("/")
    return (phase, head) if sep else ("", str(key))


def mix_from_table(table: RowTable, heads: Sequence[str] | None = None) -> dict[int, dict]:
    """{round: {"<phase>/<head>": frac}} from a RowTable's rows."""
    out: dict[int, dict[str, float]] = {}
    rnd = np.asarray(table.cols["round"])
    for r in sorted({int(x) for x in rnd if x is not None}):
        m = rnd == r
        ph, hd = table.cols["phase"][m], table.cols["cell_head"][m]
        counts: dict[str, int] = {}
        for p, h in zip(ph, hd):
            hn = heads[int(h)] if heads is not None and 0 <= int(h) < len(heads) else str(h)
            k = f"{table.phase_name(p)}/{hn}"
            counts[k] = counts.get(k, 0) + 1
        n = sum(counts.values()) or 1
        out[r] = {k: v / n for k, v in sorted(counts.items())}
    return out


def _conditional(mix: Mapping[str, float]) -> tuple[dict[str, dict[str, float]],
                                                     dict[str, float]]:
    """(per-phase head distribution, phase share)."""
    by: dict[str, dict[str, float]] = {}
    for k, v in mix.items():
        ph, hd = _split_key(k)
        d = by.setdefault(ph, {})
        d[hd] = d.get(hd, 0.0) + float(v or 0.0)
    share = {ph: sum(d.values()) for ph, d in by.items()}
    cond = {ph: {h: (x / share[ph] if share[ph] > 0 else 0.0) for h, x in d.items()}
            for ph, d in by.items()}
    return cond, share


def tv(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    """Total variation distance between two distributions given as dicts."""
    keys = set(p) | set(q)
    return 0.5 * float(sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys))


def drift(mixes: Mapping[int, Mapping[str, float]],
          entropy: Mapping[int, Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """One row per round: per-phase conditional mix, phase share, tv_prev,
    tv_first (per phase) and the round's entropy_norm when known."""
    out = []
    first = prev = None
    for r in sorted(mixes):
        cond, share = _conditional(mixes[r])
        row: dict[str, Any] = {"round": r, "mix": cond, "phase_share": share,
                               "tv_prev": {}, "tv_first": {}}
        for ph, d in cond.items():
            row["tv_prev"][ph] = tv(d, prev[ph]) if prev is not None and ph in prev else None
            row["tv_first"][ph] = (tv(d, first[ph]) if first is not None and ph in first
                                   else None)
        if entropy is not None and r in entropy:
            row["entropy_norm"] = dict(entropy[r] or {})
        out.append(row)
        prev = cond
        if first is None:
            first = cond
    return out


def action_mix_drift(run: Any, *, source: str = "events",
                     shards: ShardSelection | Sequence[Any] | None = None,
                     role: str = "learner", gm: Any = None, cross_segment: bool = False,
                     games_per_shard: int | None = None, seed: int = 0,
                     runs_root_: str | os.PathLike | None = None) -> dict[str, Any]:
    """Drift table of a run (module docstring). source 'rows' reads the
    shards (default: all finished shards of the run)."""
    ri = run_info(run, runs_root_)
    if source == "events":
        evs = round_events(ri)
        mixes = {int(e["round"]): dict(e.get("action_mix") or {}) for e in evs
                 if e.get("action_mix")}
        ent = {int(e["round"]): e.get("entropy_norm") for e in evs}
        if not mixes:
            raise ConfigError(f"run {ri.run_id!r}: no round events with action_mix in "
                              "logs/metrics.jsonl (try source='rows')")
        return {"run_id": ri.run_id, "source": "events", "role": "as logged",
                "rounds": drift(mixes, ent)}
    if source != "rows":
        raise ConfigError(f"source {source!r} not in ('events', 'rows')")
    if gm is None:
        from bgrl.core.game import load_game
        gm = load_game(ri.game)
    sel = shards if shards is not None else select(ri, "all")
    table = rows(sel, role=role, cross_segment=cross_segment, games_per_shard=games_per_shard,
                 seed=seed, keep_records=False, gm=gm)
    heads = [h.name for h in gm.encoder.actions.heads]
    return {"run_id": ri.run_id, "source": "rows", "role": role, "header": table.describe(),
            "rounds": drift(mix_from_table(table, heads))}


def used_heads(rounds: Sequence[Mapping[str, Any]]) -> set[tuple[str, str]]:
    """(phase, head) pairs chosen at least once in the series."""
    return {(ph, h) for row in rounds for ph, d in row["mix"].items()
            for h, x in d.items() if x > 0}


def report_action_mix(res: Mapping[str, Any]) -> str:
    """The drift table as text. Heads with no decision in any round are left
    out: a schema shared by several variants has heads that are never legal
    in this one. The data in `res` keeps them."""
    used = used_heads(res["rounds"])
    lines = [f"action-mix drift, run {res['run_id']} (source {res['source']}, role "
             f"{res['role']})"]
    if res.get("header"):
        lines.insert(0, res["header"])
    for row in res["rounds"]:
        for ph in sorted(row["mix"]):
            mix = ", ".join(f"{h} {x:.3f}" for h, x in sorted(row["mix"][ph].items())
                            if (ph, h) in used)
            tp, tf = row["tv_prev"].get(ph), row["tv_first"].get(ph)
            fmt = (lambda x: "-" if x is None else f"{x:.3f}")
            lines.append(f"  round {row['round']:>5} {ph or '-':>10} share "
                         f"{row['phase_share'][ph]:.3f}  tv_prev {fmt(tp)}  tv_first "
                         f"{fmt(tf)}  [{mix}]")
    return "\n".join(lines)


__all__ = ["mix_from_table", "tv", "drift", "action_mix_drift", "used_heads",
           "report_action_mix"]

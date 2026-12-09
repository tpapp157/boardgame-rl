"""Metric keys: normalisation, fan-out dimensions, groups, help text and
default scales.

normalise(event) turns one round / epoch event into (key, dims, value)
triples of SCALARS:
  * metadata is not a metric (kind, pid, stage, ts, step, clocks, cycle,
    round, config_segment, shard(s), generator, ...);
  * DENIED subtrees (per-actor perf, shutdown, decile lists, alarms, the
    probe_kl list, ...) are skipped unless allowed explicitly;
  * FAN-OUT containers (per_family.<family>, entropy_norm.<phase>,
    metrics.entropy.<phase>.<head>, per_other_agent.<agent>, ...) do not make
    one key per id: their ids become DIMENSIONS of one key
    ('per_family.games' with dims {family: '3p'}), so the key set does not
    grow with checkpoints, families or actors and every fan-out is a
    split-by option. game_diag.all.<k> is the 'all' value of game_diag.<k>;
    game_diag.by_family.<f>.<k> and game_diag.by_split.<field>.<v>.<k> are
    its family / <field> splits.
  * LIST fan-outs (LIST_DIMS): a numeric list at a matching path becomes
    one key with the list index as a dimension ('held_out.win.bss_by_decile'
    with dims {decile: '0'..'9'}; 'held_out.<s>.calibration.<field>' with
    {bin: ...}); None / NaN entries are skipped;
  * strings, nulls and other lists are dropped; bools become 0 / 1.
  * GAME-DECLARED fan-out and allow (GameHooks.dash fanout / allow):
    normalise(ev, allow=globs, fanout={container glob: dims}) un-denies
    the subtrees the globs match and turns the ids under a declared container
    (matched on the normalised key's leading segments) into dimensions, after
    the framework's own fan-out.
  * DIMENSION NAMES: 'role' is the GAME role of a seat
    (round.per_role.<role>: the learner's result per role, GameModule.role_of);
    'row_role' is learner vs other training rows (metrics.trained_rows.by_role,
    derived.rows_by_role). No key has a 'seat' dimension.
group_of(key) files a key under Self-play, Learner, Value, Strength,
Throughput, GPU, Game, Seating or Other; help_of(key) gives its help text
(what it measures and how to read it; the text lives in bgrl.dash.helptext,
and a game's declared label help wins); scale_of(key) its default scale id.
Torch-free.
"""

from __future__ import annotations

import math
import re
from fnmatch import fnmatchcase
from functools import lru_cache
from typing import Any, Iterator, Mapping

from bgrl.dash import helptext, scales

META_KEYS = {"kind", "name", "pid", "stage", "ts", "step", "clocks", "cycle", "round",
             "config_segment", "shard", "shards", "generator", "stop_reason", "margin_of",
             "stopped", "prox", "epoch"}

# subtrees that make no metric keys (per-process detail, bookkeeping, lists)
DENY = ("perf.actor.", "perf.actor_timers.", "perf.bots_by_group.", "perf.server.timers.",
        "shutdown.", "alarms", "probe_kl", "plan.notes", "bot_budget",
        "held_out.margin.by_decile", "actor_groups.", "perf.server.pid", "kl_stop.mode",
        "metrics.refs.")

# numeric lists kept as one key with the index as a dimension (regex on the
# path -> dimension name); every other list is dropped
LIST_DIMS: tuple[tuple[str, str], ...] = (
    (r"^held_out\.[^.]+\.bss_by_decile$", "decile"),
    (r"^held_out\.[^.]+\.calibration\.[^.]+$", "bin"),
)

# container path -> dimension names consumed after it (longest prefix wins;
# '*' = any one segment, e.g. the stream of held_out.<stream>)
FANOUT: dict[str, tuple[str, ...]] = {
    "game_diag.by_family": ("family",),
    "per_family": ("family",),
    "mixture": ("family",),
    "per_phase": ("phase",),
    "entropy_norm": ("phase",),
    "action_mix": ("move",),
    "seating": ("entry",),
    "per_entry": ("entry",),
    "per_other_agent": ("agent",),
    "metrics.entropy": ("phase", "head"),
    "metrics.tokens": ("token_set",),                    # entity set or grid of the trunk
    "metrics.trunk": ("block", "token_set"),             # token_set: also 'global'
    "metrics.policy_width": ("phase", "head", "width"),  # width: legal-count bucket | all
    "metrics.balance": ("stratum",),                     # kind of decision: phase/head[/seat]
    "metrics.trained_rows.by_family": ("family",),
    "metrics.trained_rows.by_phase": ("phase",),
    "metrics.trained_rows.by_role": ("row_role",),   # learner / other rows
    "derived.rows_by_family": ("family",),
    "derived.rows_by_phase": ("phase",),
    "derived.rows_by_role": ("row_role",),
    "per_role": ("role",),                # the game's role (GameModule.role_of)
    "derived.median_logged_length": ("family",),
    "derived.window_coverage.per_family": ("family",),
    "metrics.ref_kl": ("ref",),
    "metrics.effective_lag": ("ref",),
    "held_out.*.bias_by_n": ("num_players",),
    "held_out.*.bias_by_role": ("role",),
    "perf.actor": ("actor",),
    "perf.bots": ("bot",),
    "perf.server.fill": ("bucket",),      # forwards per batch-size bucket (power of 2)
    "trunc_by_reason": ("reason",),
}
SPLIT_DIMS = ("family", "phase", "head", "width", "token_set", "block", "stratum", "num_players",
              "role", "row_role", "entry", "agent",
              "move", "ref", "reason", "decile", "bin", "bucket")

Triple = tuple[str, tuple[tuple[str, str], ...], float]


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return float(v)
    return None


@lru_cache(maxsize=1 << 16)           # a log repeats its paths every cycle
def _denied(path: str, allow: tuple[str, ...]) -> bool:
    def under(p: str, root: str) -> bool:
        root = root.rstrip(".")
        return p == root or p.startswith(root + ".")
    if any(under(path, a) or fnmatchcase(path, a.rstrip(".")) or
           fnmatchcase(path, a.rstrip(".") + ".*") for a in allow):
        return False
    return any(under(path, d) for d in DENY)


def _walk(d: Any, path: str) -> Iterator[tuple[str, Any]]:
    if isinstance(d, Mapping):
        for k, v in d.items():
            yield from _walk(v, f"{path}.{k}" if path else str(k))
    else:
        yield path, d


def normalise(ev: Mapping[str, Any], *, allow: tuple[str, ...] = (),
              fanout: Mapping[str, tuple[str, ...]] | None = None) -> list[Triple]:
    """(key, dims, value) scalars of one round / epoch event (module doc).
    allow / fanout: the game's declared globs (GameHooks.dash)."""
    out: list[Triple] = []
    allow = tuple(allow)
    for path, v in _walk({k: v for k, v in ev.items() if k not in META_KEYS}, ""):
        if _denied(path, allow):
            continue
        if isinstance(v, (list, tuple)):
            dim = _list_dim(path)
            if dim is not None:
                out.extend((path, ((dim, str(i)),), x) for i, x in
                           ((i, _num(e)) for i, e in enumerate(v)) if x is not None)
            continue
        val = _num(v)
        if val is None:
            continue
        t = (*_template(path), val)
        out.append(declared_fanout(t, fanout) if fanout else t)
    return out


def declared_fanout(t: Triple, fanout: Mapping[str, tuple[str, ...]]) -> Triple:
    """A game-declared fan-out on a normalised (key, dims, value): the
    longest container glob matching the key's leading segments takes the
    next segments as its dimensions (the key keeps the container and the
    rest). A dimension the key already has, or a key too short to hold every
    id plus a leaf, is left alone."""
    key, dims, val = t
    parts = key.split(".")
    best = None
    for g, names in fanout.items():
        k = g.count(".") + 1
        if len(parts) > k + len(names) and fnmatchcase(".".join(parts[:k]), g) and \
                not ({n for n, _ in dims} & set(names)) and (best is None or k > best[0]):
            best = (k, names)
    if best is None:
        return t
    k, names = best
    ids = parts[k:k + len(names)]
    new_key = ".".join(parts[:k] + parts[k + len(names):])
    return (new_key, tuple(sorted(tuple(dims) + tuple(zip(names, ids)))), val)


def _list_dim(path: str) -> str | None:
    for rx, dim in LIST_DIMS:
        if re.match(rx, path):
            return dim
    return None


@lru_cache(maxsize=1 << 16)
def _template(path: str) -> tuple[str, tuple]:
    """(key, dims) of a scalar's path."""
    parts = path.split(".")
    if parts[0] == "game_diag" and len(parts) >= 3:
        if parts[1] == "all":
            return ("game_diag." + ".".join(parts[2:]), ())
        if parts[1] == "by_split" and len(parts) >= 5:
            return ("game_diag." + ".".join(parts[4:]), ((parts[2], parts[3]),))
    best = None
    for c, dims in FANOUT.items():
        cp = c.split(".")
        if len(parts) > len(cp) + len(dims) - 1 and \
                all(c_ in ("*", p) for c_, p in zip(cp, parts)) and \
                (best is None or len(cp) > len(best[0])):
            best = (parts[:len(cp)], dims)
    if best is None:
        return path, ()
    cp, dims = best
    ids = parts[len(cp):len(cp) + len(dims)]
    rest = parts[len(cp) + len(dims):]
    base = cp[:-1] if cp[0] == "game_diag" else cp            # game_diag.by_family -> game_diag
    key = ".".join(base + rest) if rest else ".".join(cp)
    return key, tuple(sorted(zip(dims, ids)))


# ----------------------------------------------------------------------------
# groups, help, scales
# ----------------------------------------------------------------------------
GROUPS = ("Self-play", "Learner", "Value", "Strength", "Throughput", "GPU", "Game",
          "Seating", "Other")
_GROUP_RULES: tuple[tuple[str, str], ...] = (
    ("game_diag.", "Game"),
    ("held_out.", "Value"), ("parts_median.L_v", "Value"), ("derived.value_", "Value"),
    ("seating", "Seating"), ("per_entry.", "Seating"), ("per_other_agent.", "Seating"),
    ("timing.", "Throughput"), ("perf.", "Throughput"), ("minutes", "Throughput"),
    ("steady_s", "Throughput"), ("per_phase.", "Throughput"),
    ("gpu.", "GPU"), ("shared_", "GPU"), ("dedicated_", "GPU"),
    ("eval.", "Strength"), ("anchor.", "Strength"),
    ("ratio.", "Learner"), ("grad_norm.", "Learner"), ("parts_median.", "Learner"),
    ("metrics.", "Learner"), ("kl_stop.", "Learner"), ("plan.", "Learner"),
    ("counters.", "Learner"), ("derived.", "Learner"), ("adv_scales.", "Learner"),
    ("steps_logged", "Self-play"), ("steps", "Learner"),
    ("games", "Self-play"), ("issued", "Self-play"), ("resolved_frac", "Self-play"),
    ("rows_", "Self-play"), ("steps_logged", "Self-play"), ("abandoned", "Self-play"),
    ("trunc_by_reason", "Self-play"), ("decisions_per_turn", "Self-play"),
    ("per_family.", "Self-play"), ("mixture", "Self-play"), ("behavior_prob", "Self-play"),
    ("per_role.", "Self-play"),
    ("action_mix", "Self-play"), ("entropy_norm", "Self-play"), ("pairs.", "Self-play"),
    ("min_games", "Self-play"), ("target_rows", "Self-play"), ("surplus", "Self-play"),
    ("actors", "Self-play"), ("k", "Self-play"),
)


def group_of(key: str) -> str:
    for prefix, g in _GROUP_RULES:
        if key == prefix or key.startswith(prefix):
            return g
    return "Other"


# key -> help text (bgrl.dash.helptext is the one source)
HELP: dict[str, str] = helptext.METRICS


def help_of(key: str, labels: Mapping[str, Any] | None = None) -> str:
    """What the key measures and how to read it (a declared label help wins)."""
    return helptext.key_help(key, labels)


_SCALE_RULES: tuple[tuple[str, str], ...] = (
    (r"(^|\.)(resolved_frac|mixture|seating|action_mix|admitted_fraction)$", scales.PROB),
    (r"(^|\.)result_mean$", scales.PROB),
    (r"behavior_prob\.", scales.PROB),
    (r"(_frac|_share|_rate)$", scales.PROB),
    (r"^(entropy_norm|metrics\.entropy)$", scales.UNIT),
    (r"^metrics\.tokens\.token_std", scales.UNIT),
    (r"^metrics\.tokens\.items", scales.COUNT),
    (r"^metrics\.trunk\.(self|bridge|relation)_", scales.UNIT),
    (r"^metrics\.policy_width\.(p_top|p_top_p90|gate_top)$", scales.PROB),
    (r"^metrics\.policy_width\.legal_", scales.COUNT),
    (r"window_coverage", scales.UNIT),
    (r"(^|\.)(games|issued|rows|rows_\w+|steps_logged|abandoned|records|n|calls|items)$",
     scales.COUNT),
    (r"(trained_rows\.by_\w+|_games|_rows)$",
     scales.COUNT),
    (r"_ms$", scales.MS),
    (r"_s$", scales.SECONDS),
    (r"_mb$", scales.MB),
)


def scale_of(key: str, labels: Mapping[str, Any] | None = None) -> str:
    """Default scale id: a declared label kind (GameHooks.dash) wins; then
    the generic rules; else the key's own scale."""
    if labels:
        from fnmatch import fnmatchcase
        for glob, lab in labels.items():
            get = lab.get if isinstance(lab, Mapping) else (lambda k: getattr(lab, k, None))
            kind = get("kind")
            if kind and fnmatchcase(key, glob):
                return {"rate": scales.PROB, "per_seat_share": "per_seat_share",
                        "game_units": scales.game_units(get("unit") or "units"),
                        "count": scales.COUNT}[kind]
    for rx, sc in _SCALE_RULES:
        if re.search(rx, key):
            return sc
    return scales.key(key)


__all__ = ["normalise", "declared_fanout", "group_of", "help_of", "scale_of", "FANOUT", "DENY", "LIST_DIMS",
           "META_KEYS",
           "GROUPS", "SPLIT_DIMS", "HELP"]

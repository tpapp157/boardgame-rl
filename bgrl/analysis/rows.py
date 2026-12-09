"""The one shard loader of the analysis tools.

rows(shards, ...) -> RowTable: a columnar dict of per-step arrays plus a
per-game index. Defaults (every generic and game-specific tool uses them):
  * ROLE      learner rows only; role='other' | 'all' on request, and with
              'all' every split also splits by role (a bot's moves must never
              leak into the learner's numbers).
  * SPLITS    spec_family and seating_entry (the round-summary keys), plus
              the game's hooks.summary_splits spec keys when gm is given.
  * MISSING MU rows with behavior_prob NaN (agents without mu) are kept and
              flagged (column 'mu_nan'); ratio / KL helpers drop them and
              return the dropped count.
  * WINDOW    whole games by default; window={unit, size} applies the
              learner's draw-time window (learn.sampling.window_lo) per seat.
  * PROVENANCE the table carries the shard selection's provenance (shards,
              config segments, generators); pooling shards of different
              config segments raises unless cross_segment=True.

Games inside a shard are RESERVOIR-sampled (games_per_shard): shards are
written in completion order, so the head of a file over-represents short
games (and under-represents truncated ones).
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from bgrl.analysis.discover import ShardInfo, ShardSelection, select, shard_info
from bgrl.core.errors import ConfigError
from bgrl.core.records import ROLE_LEARNER, ROLE_OTHER, ShardReader, decode_moves
from bgrl.learn.sampling import as_window, window_lo

ROLES = ("learner", "other", "all")
ROLE_NAMES = {ROLE_LEARNER: "learner", ROLE_OTHER: "other"}
DEFAULT_SPLIT = ("spec_family", "seating_entry")
MIRROR = "mirror"
STEP_COLUMNS = ("player", "role", "phase", "turn_id", "ply", "cell_head", "cell_flat",
                "behavior_prob", "temperature", "sampled", "sym_id")
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)


# ---------------------------------------------------------------------------
# reservoir sampling
# ---------------------------------------------------------------------------
def reservoir_sample(items: Iterable[Any], k: int, rng: np.random.Generator
                     ) -> list[tuple[int, Any]]:
    """Algorithm R: k items uniform over the whole stream in one pass,
    without knowing its length; returns (position, item) in stream order.
    Peak memory is k items (a displaced item is dropped immediately)."""
    if k < 1:
        raise ConfigError(f"reservoir size must be >= 1, got {k}")
    res: list[tuple[int, Any]] = []
    n = 0
    for item in items:
        if n < k:
            res.append((n, item))
        else:
            j = int(rng.integers(0, n + 1))       # item n survives with p = k / (n + 1)
            if j < k:
                res[j] = (n, item)
        n += 1
    res.sort(key=lambda x: x[0])
    return res


def _shard_rng(seed: int, shard: ShardInfo) -> np.random.Generator:
    r = shard.round if shard.round is not None else -1
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), r + 1])))


def sample_games(shard: ShardInfo | str | os.PathLike, k: int | None = None, *,
                 seed: int = 0, schema: Any = None) -> list[dict]:
    """Records of one finished shard: all (k=None) or k reservoir-sampled
    uniformly over the shard's games, in file order."""
    info = shard if isinstance(shard, ShardInfo) else shard_info(shard)
    reader = ShardReader(info.path, schema=schema)
    if k is None:
        return list(reader)
    return [rec for _, rec in reservoir_sample(reader, k, _shard_rng(seed, info))]


# ---------------------------------------------------------------------------
# selection helpers
# ---------------------------------------------------------------------------
def as_selection(shards: Any) -> ShardSelection:
    """ShardSelection from a selection, ShardInfo list, path list or run."""
    if isinstance(shards, ShardSelection):
        return shards
    if isinstance(shards, (list, tuple)):
        infos = tuple(s if isinstance(s, ShardInfo) else shard_info(s) for s in shards)
        return ShardSelection(infos, "explicit", len(infos))
    if isinstance(shards, (str, Path)) and Path(shards).is_file():
        info = shard_info(shards)
        return ShardSelection((info,), "explicit", 1)
    return select(shards, "newest", 1)


def check_segments(sel: ShardSelection, cross_segment: bool = False) -> None:
    """Refuse to pool config segments or schema hashes silently."""
    segs = sel.segments
    if len(segs) > 1 and not cross_segment:
        raise ConfigError(f"the selected shards span config segments {segs}; pooling them "
                          f"needs cross_segment=True (--cross-segment)",
                          context={"segments": segs,
                                   "shards": [s.name for s in sel.shards]})
    hashes = sorted({str(s.schema_hash) for s in sel.shards})
    if len(hashes) > 1:
        raise ConfigError(f"the selected shards have different schema hashes {hashes}; "
                          "they cannot be pooled", context={"schema_hashes": hashes})


# ---------------------------------------------------------------------------
# RowTable
# ---------------------------------------------------------------------------
@dataclass
class RowTable:
    """Columnar rows (cols[name][i]) + per-game index.

    cols: 'game' (index into games), 't' (step index in the record), the
    step columns (STEP_COLUMNS), 'mu_nan', 'n_legal' (legal cells over all
    heads), 'progress' (ply / (moves - 1)), 'finished', 'value:<s>' (the
    logged value, model units), 'ret:<s>' (the acting seat's return, game
    units; NaN for truncated games), and per-game strings 'spec_family',
    'seating_entry', 'generator', 'config_segment', 'round', 'game_idx',
    'num_players', 'spec:<key>' for the game's summary_splits.
    games[g]: {shard, round, game_idx, meta, returns, finished, n_moves};
    records[g] is the record (keep_records=True)."""
    cols: dict[str, np.ndarray]
    games: list[dict]
    records: list[dict] | None
    streams: tuple[str, ...]
    role: str
    split_keys: tuple[str, ...]
    provenance: dict[str, Any] = field(default_factory=dict)
    phases: tuple[str, ...] = ()

    def __len__(self) -> int:
        return int(self.cols["game"].shape[0])

    @property
    def n_games(self) -> int:
        return int(np.unique(self.cols["game"]).size)

    @property
    def n_mu_nan(self) -> int:
        return int(np.count_nonzero(self.cols["mu_nan"]))

    def __getitem__(self, name: str) -> np.ndarray:
        return self.cols[name]

    def filter(self, mask: np.ndarray) -> RowTable:
        """Rows where mask is True (games / records shared)."""
        m = np.asarray(mask, dtype=bool)
        if m.shape != (len(self),):
            raise ConfigError(f"mask shape {m.shape} != ({len(self)},)")
        return replace(self, cols={k: v[m] for k, v in self.cols.items()})

    def key_values(self, key: str) -> np.ndarray:
        if key == "role":
            return np.array([ROLE_NAMES.get(int(r), str(r)) for r in self.cols["role"]],
                            dtype=object)
        if key == "phase" and self.phases:
            return np.array([self.phase_name(p) for p in self.cols["phase"]], dtype=object)
        if key not in self.cols:
            raise ConfigError(f"unknown split key {key!r}; columns: {sorted(self.cols)}")
        return self.cols[key]

    def phase_name(self, p: int) -> str:
        p = int(p)
        return self.phases[p] if 0 <= p < len(self.phases) else str(p)

    def split(self, keys: Sequence[str] | None = None) -> dict[tuple, RowTable]:
        """{(value, ...): sub-table} over `keys` (default: the table's split
        keys -- with role='all' these start with 'role')."""
        keys = tuple(self.split_keys if keys is None else keys)
        if not keys:
            return {(): self}
        vals = [self.key_values(k) for k in keys]
        combos: dict[tuple, list[int]] = {}
        for i, combo in enumerate(zip(*vals)):
            combos.setdefault(tuple(_plain(v) for v in combo), []).append(i)
        out = {}
        for combo in sorted(combos, key=lambda c: tuple(str(x) for x in c)):
            m = np.zeros(len(self), dtype=bool)
            m[combos[combo]] = True
            out[combo] = self.filter(m)
        return out

    def record_of(self, i: int) -> dict:
        if self.records is None:
            raise ConfigError("rows(..., keep_records=False): no records kept")
        return self.records[int(self.cols["game"][i])]

    def describe(self) -> str:
        """Report header: provenance + what the table holds."""
        p = self.provenance
        lines = [f"shards: {', '.join(p.get('shards', []))} [policy={p.get('shard_policy')}]",
                 f"config segments: {p.get('segments')}",
                 f"generators: {', '.join(map(str, p.get('generators', [])))}",
                 f"games: {self.n_games}, rows: {len(self)} (role={self.role}, "
                 f"window={p.get('window')}); behavior_prob NaN rows: {self.n_mu_nan}"]
        return "\n".join(lines)


def _plain(v: Any) -> Any:
    return v.item() if isinstance(v, np.generic) else v


# ---------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------
def legal_counts(steps: Mapping[str, np.ndarray], heads: Sequence[str]) -> np.ndarray:
    """(T,) legal cells over all heads from the packed legal columns
    (packbits pads each step with zero bits, so a byte popcount is exact)."""
    T = int(np.asarray(steps["player"]).shape[0])
    total = np.zeros(T, np.int64)
    for h in heads:
        n = np.asarray(steps[f"legal:{h}:n"], np.int64)
        bits = np.asarray(steps[f"legal:{h}:bits"], np.uint8)
        if not T or not bits.size:
            continue
        nbytes = (n + 7) // 8
        cs = np.concatenate([np.zeros(1, np.int64), np.cumsum(_POPCOUNT[bits])])
        ends = np.cumsum(nbytes)
        total += cs[ends] - cs[ends - nbytes]
    return total


def _heads(steps: Mapping[str, Any]) -> list[str]:
    return sorted(k[6:-2] for k in steps if k.startswith("legal:") and k.endswith(":n"))


def _summary_split_keys(gm: Any) -> list[str]:
    splits = getattr(getattr(gm, "hooks", None), "summary_splits", None) or []
    if callable(splits):
        splits = splits()
    return [str(k) for k in splits]


def rows(shards: Any, *, role: str = "learner", window: Any = None,
         split: Sequence[str] = DEFAULT_SPLIT, cross_segment: bool = False,
         games_per_shard: int | None = None, seed: int = 0, gm: Any = None,
         keep_records: bool = True) -> RowTable:
    """Load rows of the selected shards with the defaults of the module
    docstring. shards: ShardSelection, list of ShardInfo / paths, one
    shard path, or a run id (its newest shard)."""
    if role not in ROLES:
        raise ConfigError(f"role {role!r} not in {ROLES}")
    sel = as_selection(shards)
    check_segments(sel, cross_segment)
    wspec = as_window(window) if window is not None else None
    extra = [f"spec:{k}" for k in _summary_split_keys(gm)] if gm is not None else []
    split_keys = tuple(split) + tuple(k for k in extra if k not in split)
    if role == "all":
        split_keys = ("role",) + tuple(k for k in split_keys if k != "role")
    streams: list[str] = []
    phases: tuple[str, ...] = ()
    if sel.shards:
        streams = [str(s) for s in sel.shards[0].header.get("streams", [])]
        phases = tuple(sel.shards[0].header.get("phases", ()))
    parts: dict[str, list[np.ndarray]] = {}
    games: list[dict] = []
    records: list[dict] = []
    spec_keys = [k[5:] for k in extra]

    def add(name: str, arr: np.ndarray) -> None:
        parts.setdefault(name, []).append(arr)

    for si, info in enumerate(sel.shards):
        for rec in sample_games(info, games_per_shard, seed=seed):
            st = rec["steps"]
            m = rec["meta"]
            T = int(st["player"].shape[0])
            g = len(games)
            n_moves = _n_moves(rec)
            finished = bool(m.get("finished")) and not m.get("truncated")
            games.append({"shard": si, "round": info.round, "game_idx": m.get("game_idx"),
                          "meta": m, "returns": rec.get("returns", {}),
                          "finished": finished, "n_moves": n_moves})
            if keep_records:
                records.append(rec)
            if T == 0:
                continue
            keep = np.ones(T, dtype=bool)
            r = np.asarray(st["role"])
            if role == "learner":
                keep &= r == ROLE_LEARNER
            elif role == "other":
                keep &= r == ROLE_OTHER
            if wspec is not None:
                player = np.asarray(st["player"])
                t_idx = np.arange(T)
                for seat in np.unique(player):
                    lo = window_lo(rec, int(seat), wspec)
                    keep &= ~((player == seat) & (t_idx < lo))
            idx = np.flatnonzero(keep)
            k = idx.size
            if k == 0:
                continue
            add("game", np.full(k, g, np.int64))
            add("t", idx.astype(np.int64))
            for c in STEP_COLUMNS:
                add(c, np.asarray(st[c])[idx])
            mu = np.asarray(st["behavior_prob"], np.float64)[idx]
            add("mu_nan", ~np.isfinite(mu))
            add("n_legal", legal_counts(st, _heads(st))[idx])
            ply = np.asarray(st["ply"], np.float64)[idx]
            add("progress", np.clip(ply / max(n_moves - 1, 1), 0.0, 1.0))
            add("finished", np.full(k, finished))
            players = np.asarray(st["player"], np.int64)[idx]
            for s in streams:
                v = st.get(f"value:{s}")
                add(f"value:{s}", (np.asarray(v, np.float64)[idx] if v is not None
                                   else np.full(k, np.nan)))
                ret = rec.get("returns", {}).get(s)
                if ret is None or not finished:
                    add(f"ret:{s}", np.full(k, np.nan))
                else:
                    add(f"ret:{s}", np.asarray(ret, np.float64)[players])
            spec = m.get("spec") or {}
            for name, val in (("spec_family", str(m.get("spec_family"))),
                              ("seating_entry", str(m.get("seating_entry") or MIRROR)),
                              ("generator", str(m.get("generator") or info.generator)),
                              ("config_segment", info.config_segment),
                              ("round", info.round), ("game_idx", m.get("game_idx")),
                              ("num_players", m.get("num_players"))):
                add(name, _full(k, val))
            for key in spec_keys:
                add(f"spec:{key}", _full(k, str(spec.get(key))))
    cols = {k: np.concatenate(v) for k, v in parts.items()}
    if not cols:
        cols = _empty_cols(streams, spec_keys)
    prov = dict(sel.provenance())
    prov["window"] = None if wspec is None else {"unit": wspec.unit, "size": wspec.size}
    prov["games_per_shard"] = games_per_shard
    prov["seed"] = seed
    return RowTable(cols, games, records if keep_records else None, tuple(streams), role,
                    split_keys, prov, phases)


def _full(k: int, val: Any) -> np.ndarray:
    if isinstance(val, str) or val is None:
        a = np.empty(k, dtype=object)
        a[:] = val
        return a
    return np.full(k, val)


def _n_moves(rec: Mapping[str, Any]) -> int:
    return len(decode_moves(rec["moves"]))


def _empty_cols(streams: Sequence[str], spec_keys: Sequence[str]) -> dict[str, np.ndarray]:
    names = ["game", "t", *STEP_COLUMNS, "mu_nan", "n_legal", "progress", "finished",
             *[f"value:{s}" for s in streams], *[f"ret:{s}" for s in streams],
             "spec_family", "seating_entry", "generator", "config_segment", "round",
             "game_idx", "num_players", *[f"spec:{k}" for k in spec_keys]]
    return {n: np.zeros(0) for n in names}


# ---------------------------------------------------------------------------
# NaN-mu aware helpers
# ---------------------------------------------------------------------------
def drop_nan_mu(table: RowTable, *arrays: np.ndarray) -> tuple[tuple[np.ndarray, ...], int]:
    """(arrays restricted to rows with a finite behavior_prob, dropped count).
    The arrays are row-aligned with the table; behavior_prob itself is the
    first array returned."""
    ok = ~table.cols["mu_nan"]
    mu = np.asarray(table.cols["behavior_prob"], np.float64)
    out = (mu[ok],) + tuple(np.asarray(a)[ok] for a in arrays)
    return out, int(np.count_nonzero(~ok))


def pi_mu_ratio(table: RowTable, pi: np.ndarray) -> tuple[np.ndarray, int]:
    """pi(a|s) / mu(a|s) per row with a finite mu (rows with mu NaN or 0 are
    dropped); returns (ratios, dropped count)."""
    (mu, p), dropped = drop_nan_mu(table, np.asarray(pi, np.float64))
    pos = mu > 0
    return p[pos] / mu[pos], dropped + int(np.count_nonzero(~pos))


def kl_behaviour_estimate(table: RowTable, pi: np.ndarray) -> tuple[float, int]:
    """Sample estimate of KL(mu || pi) = E_mu[log mu - log pi] over the
    sampled actions with a finite mu; (estimate, dropped count)."""
    (mu, p, sampled), dropped = drop_nan_mu(table, np.asarray(pi, np.float64),
                                            table.cols["sampled"])
    ok = sampled.astype(bool) & (mu > 0) & (p > 0)
    dropped += int(np.count_nonzero(~ok))
    if not ok.any():
        return float("nan"), dropped
    return float(np.mean(np.log(mu[ok]) - np.log(p[ok]))), dropped


__all__ = ["ROLES", "DEFAULT_SPLIT", "reservoir_sample", "sample_games", "as_selection",
           "check_segments", "RowTable", "rows", "legal_counts", "drop_nan_mu",
           "pi_mu_ratio", "kl_behaviour_estimate"]

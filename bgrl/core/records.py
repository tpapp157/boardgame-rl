"""Game records, the wire format, shards and replay.

A GameRecord is PLAIN DATA: dicts of numpy arrays and primitives, built by
StepBuffer + make_record and checked by to_wire / from_wire with a format
version. No framework class is ever pickled, so a shard is read with a
RESTRICTED unpickler that only rebuilds builtin containers and numpy arrays.

Layout of record['steps'] (length T over LOGGED steps; columnar):
  player int8, role int8 (0 learner, 1 other), phase int8, turn_id int32,
  ply int32 (index into moves), cell_head int8, cell_flat int32,
  behavior_prob float32 (nan = no mu), temperature float32, sampled bool,
  sym_id int8 (-1 none)
  value:<stream>        float32 (T,)  acting seat's value (nan = none)
  size:<axis>           int32 (T,)    per-step ragged sizes
  legal:<head>:bits     uint8         concat of np.packbits(flat mask)
  legal:<head>:n        int32 (T,)    flat cell count; byte offsets are the
                                      cumsum of ceil(n / 8)
  enc:<t>               (T, *shape)   fixed-shape tensor, store dtype
  enc:<t>:data          1-D           ragged: concat of each step's ravel
  enc:<t>:shape         (T, ndim)     int32, each step's shape
  enc:<t>:ref           int32 (T,)    store='dedup' only: entry index; the
                                      entries above then have U <= T rows
  tp:head/flat/prob, tp:offsets (T+1)            optional target_policy
  ref_policy:<name>:head/flat/prob/offsets       optional teacher refs
  target_value:<stream> float32 (T,)             optional (nan = none)
  phi:<stream>          float32 (T,)  optional: the acting seat's shaping
                                      potential Phi(s_t), GAME units
                                      (GameHooks.shaping_potential)
  game_time             float64 (T,)  optional: the engine's clock before the
                                      move; meta['game_time_end'] at the end
Static tensors are stored once in record['static']. record['phi_end']
{stream: (N,)} (optional, game units): Phi at the last state of a
TRUNCATED game (a terminal's Phi is 0 by definition).

Shards: experience/shard_{round:06d}.bgrl.gz, written as '<name>.partial'
then os.replace'd; a gzip stream of pickle protocol-5 frames HEADER,
RECORD..., TRAILER. The trailer holds the counts, so a truncated file is an
error, not a short shard.

Moves: core.records owns the ONE canonical move codec: tuples encode
as JSON lists and decode back to tuples, recursively; moves are compared
after this normalisation (move_key).
"""

from __future__ import annotations

import gzip
import io
import json
import math
import os
import pickle
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from bgrl import framework_version as FRAMEWORK_VERSION
from bgrl.core.errors import EngineError, InfraError, SchemaError
from bgrl.core.io import list_complete, with_retry
from bgrl.core.schema import ActionSchema, TensorSchema

WIRE_FORMAT_VERSION = 1
SHARD_KIND = "bgrl-shard"
TRAILER_KIND = "bgrl-shard-trailer"
SHARD_PATTERN = "shard_*.bgrl.gz"
PARTIAL_SUFFIX = ".partial"
DEFAULT_GZIP_LEVEL = 3
ROLE_LEARNER, ROLE_OTHER = 0, 1
TRUNCATION_REASONS = ("turn_cap", "decision_cap", "game", None)

Json = Any

# ---------------------------------------------------------------------------
# move codec
# ---------------------------------------------------------------------------


def move_to_json(move: Any) -> Json:
    """A move as JSON primitives: tuples / lists -> lists, numpy scalars and
    arrays -> Python values, dict keys must be str. TypeError otherwise."""
    if move is None or isinstance(move, (bool, str, int, float)):
        return move
    if isinstance(move, np.generic):
        return move.item()
    if isinstance(move, np.ndarray):
        return [move_to_json(x) for x in move.tolist()]
    if isinstance(move, (tuple, list)):
        return [move_to_json(x) for x in move]
    if isinstance(move, Mapping):
        out = {}
        for k, v in move.items():
            if not isinstance(k, str):
                raise TypeError(f"move dict key {k!r} is not a str")
            out[k] = move_to_json(v)
        return out
    raise TypeError(f"move part {move!r} ({type(move).__name__}) is not JSON-encodable")


def move_from_json(j: Json) -> Any:
    """Inverse of move_to_json: lists decode as tuples, recursively."""
    if isinstance(j, list):
        return tuple(move_from_json(x) for x in j)
    if isinstance(j, dict):
        return {k: move_from_json(v) for k, v in j.items()}
    return j


def move_key(move: Any) -> str:
    """Canonical JSON text of a move after normalisation (for equality)."""
    return json.dumps(move_to_json(move), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)


def moves_equal(a: Any, b: Any) -> bool:
    return move_key(a) == move_key(b)


def encode_moves(moves: Sequence[Sequence[Any]]) -> str:
    """[[seat, move], ...] -> JSON text (record['moves'])."""
    try:
        return json.dumps([[int(s), move_to_json(m)] for s, m in moves],
                          separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"move list is not JSON-encodable: {exc}") from exc


def decode_moves(moves: str | Sequence[Any]) -> list[tuple[int, Any]]:
    """JSON text (or an already-parsed list) -> [(seat, move-with-tuples)]."""
    raw = json.loads(moves) if isinstance(moves, str) else moves
    out = []
    for i, pair in enumerate(raw):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise SchemaError(f"moves[{i}] is not a [seat, move] pair: {pair!r}")
        out.append((int(pair[0]), move_from_json(move_to_json(pair[1]))))
    return out


# ---------------------------------------------------------------------------
# step buffer
# ---------------------------------------------------------------------------
_CORE_COLUMNS: dict[str, np.dtype] = {
    "player": np.dtype(np.int8), "role": np.dtype(np.int8), "phase": np.dtype(np.int8),
    "turn_id": np.dtype(np.int32), "ply": np.dtype(np.int32),
    "cell_head": np.dtype(np.int8), "cell_flat": np.dtype(np.int32),
    "behavior_prob": np.dtype(np.float32), "temperature": np.dtype(np.float32),
    "sampled": np.dtype(bool), "sym_id": np.dtype(np.int8),
}
_SPARSE_FIELDS = (("head", np.int8), ("flat", np.int32), ("prob", np.float32))


def _names(xs: Sequence[Any]) -> list[str]:
    return [x if isinstance(x, str) else x.name for x in xs]


def _sparse_policy(tp: Any, what: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cells, probs) with cells a sequence of (head, flat) or an (L, 2) int
    array -> (head int8, flat int32, prob float32)."""
    try:
        cells, probs = tp
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"{what} must be (cells, probs)") from exc
    c = np.asarray(cells, dtype=np.int64).reshape(-1, 2) if len(cells) else \
        np.zeros((0, 2), dtype=np.int64)
    p = np.asarray(probs, dtype=np.float32).reshape(-1)
    if c.shape[0] != p.shape[0]:
        raise SchemaError(f"{what}: {c.shape[0]} cells vs {p.shape[0]} probs")
    return c[:, 0].astype(np.int8), c[:, 1].astype(np.int32), p


class _Sparse:
    """Per-step sparse (head, flat, prob) lists with T+1 offsets."""

    def __init__(self) -> None:
        self.parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.counts: list[int] = []
        self.used = False

    def add(self, item: tuple | None) -> None:
        if item is None:
            self.counts.append(0)
            return
        self.used = True
        self.parts.append(item)
        self.counts.append(len(item[0]))

    def pad_to(self, n: int) -> None:
        self.counts.extend([0] * (n - len(self.counts)))

    def columns(self, prefix: str) -> dict[str, np.ndarray]:
        out = {}
        for k, (fld, dt) in enumerate(_SPARSE_FIELDS):
            arrs = [p[k] for p in self.parts]
            out[f"{prefix}:{fld}"] = (np.concatenate(arrs).astype(dt) if arrs
                                      else np.zeros(0, dtype=dt))
        off = np.zeros(len(self.counts) + 1, dtype=np.int64)
        np.cumsum(self.counts, out=off[1:])
        out[f"{prefix}:offsets"] = off
        return out


class StepBuffer:
    """In-memory, per-game columnar store of logged steps.

    Static tensors: the first logged value is kept for the whole game. With
    check_static=True (debug / conformance) every later step is compared and
    a change raises SchemaError; production skips the compare.
    store='dedup' tensors: a step's array is stored only when it
    differs from the SAME SEAT's previous step, else by reference.
    """

    def __init__(self, schema: TensorSchema, actions: ActionSchema,
                 streams: Sequence[Any], phases: Sequence[str] = (), *,
                 check_static: bool = False):
        self.schema = schema
        self.actions = actions
        self.streams = _names(streams)
        self.phases = list(phases)
        self.check_static = check_static
        self.static: dict[str, np.ndarray] = {}
        self._specs = {t.name: t for t in schema.tensors}
        self._cols: dict[str, list] = {k: [] for k in _CORE_COLUMNS}
        self._values: dict[str, list[float]] = {s: [] for s in self.streams}
        self._tv: dict[str, list[float]] = {s: [] for s in self.streams}
        self._tv_used = False
        self._phi: dict[str, list[float]] = {s: [] for s in self.streams}
        self._phi_streams: set[str] = set()
        self._time: list[float] = []
        self._sizes: dict[str, list[int]] | None = None
        self._enc_names: list[str] | None = None
        self._enc: dict[str, list[np.ndarray]] = {}
        self._dedup_ref: dict[str, list[int]] = {}
        self._dedup_last: dict[tuple[str, int], int] = {}
        self._legal_bits: dict[str, list[np.ndarray]] = {h.name: [] for h in actions.heads}
        self._legal_n: dict[str, list[int]] = {h.name: [] for h in actions.heads}
        self._tp = _Sparse()
        self._ref: dict[str, _Sparse] = {}
        self.n = 0

    def __len__(self) -> int:
        return self.n

    # ---- append ------------------------------------------------------------
    def append(self, *, player: int, role: int, phase: int | str, turn_id: int,
               ply: int, cell: tuple[int, int], behavior_prob: float,
               temperature: float, sampled: bool, values: Mapping[str, float],
               enc: Mapping[str, np.ndarray], legal: Mapping[str, np.ndarray],
               sizes: Mapping[str, int], sym_id: int = -1,
               target_policy: Any = None, target_value: Mapping[str, float] | None = None,
               ref_policy: Mapping[str, Any] | None = None,
               phi: Mapping[str, float] | None = None,
               game_time: float | None = None) -> None:
        t = self.n
        if t and (game_time is None) != (not self._time):
            raise SchemaError(f"step {t}: game_time must be given for every step or for none")
        if role not in (ROLE_LEARNER, ROLE_OTHER):
            raise SchemaError(f"step {t}: role must be 0 (learner) or 1 (other), got {role!r}")
        if isinstance(phase, str):
            if phase not in self.phases:
                raise SchemaError(f"step {t}: phase {phase!r} not in {self.phases}")
            phase = self.phases.index(phase)
        head, flat = int(cell[0]), int(cell[1])
        if not 0 <= head < len(self.actions.heads):
            raise SchemaError(f"step {t}: cell head {head} out of range")
        self._legal(t, legal, head, flat)
        self._encode(t, int(player), enc)
        self._record_sizes(t, sizes)
        for k, v in (("player", player), ("role", role), ("phase", phase),
                     ("turn_id", turn_id), ("ply", ply), ("cell_head", head),
                     ("cell_flat", flat), ("behavior_prob", behavior_prob),
                     ("temperature", temperature), ("sampled", bool(sampled)),
                     ("sym_id", sym_id)):
            self._cols[k].append(v)
        self._stream_values(t, values, self._values, "values")
        if target_value is not None:
            self._tv_used = True
        self._stream_values(t, target_value or {}, self._tv, "target_value")
        if phi:
            self._phi_streams |= set(phi)
        self._stream_values(t, phi or {}, self._phi, "phi")
        if game_time is not None:
            self._time.append(float(game_time))
        self._tp.add(None if target_policy is None
                     else _sparse_policy(target_policy, f"step {t} target_policy"))
        for name in (ref_policy or {}):
            if name not in self._ref:
                self._ref[name] = _Sparse()
                self._ref[name].pad_to(t)
        for name, sp in self._ref.items():
            item = (ref_policy or {}).get(name)
            sp.add(None if item is None else _sparse_policy(item, f"step {t} ref_policy:{name}"))
        self.n += 1

    def _stream_values(self, t: int, values: Mapping[str, float],
                       out: dict[str, list[float]], what: str) -> None:
        unknown = sorted(set(values) - set(self.streams))
        if unknown:
            raise SchemaError(f"step {t}: {what} has undeclared streams {unknown}")
        for s in self.streams:
            v = values.get(s)
            out[s].append(math.nan if v is None else float(v))

    def _legal(self, t: int, legal: Mapping[str, np.ndarray], head: int, flat: int) -> None:
        missing = [h.name for h in self.actions.heads if h.name not in legal]
        if missing:
            raise SchemaError(f"step {t}: legal masks missing heads {missing}")
        for h in self.actions.heads:
            m = np.asarray(legal[h.name], dtype=bool).reshape(-1)
            self._legal_bits[h.name].append(np.packbits(m))
            self._legal_n[h.name].append(m.size)
            if h is self.actions.heads[head] and not (0 <= flat < m.size and m[flat]):
                raise SchemaError(f"step {t}: chosen cell ({head}, {flat}) is not legal "
                                  f"in head {h.name!r}")

    def _encode(self, t: int, player: int, enc: Mapping[str, np.ndarray]) -> None:
        unknown = sorted(set(enc) - set(self._specs))
        if unknown:
            raise SchemaError(f"step {t}: enc has undeclared tensors {unknown}")
        names = [n for n in self._specs if n in enc and not self._specs[n].static]
        if self._enc_names is None:
            self._enc_names = names
            for n in names:
                self._enc[n] = []
                if self._specs[n].store == "dedup":
                    self._dedup_ref[n] = []
        elif names != self._enc_names:
            raise SchemaError(f"step {t}: enc tensors {names} differ from the first "
                              f"step's {self._enc_names}")
        for n, spec in self._specs.items():
            if not spec.static:
                continue
            if n not in enc:
                if n not in self.static:
                    raise SchemaError(f"step {t}: static tensor {n!r} missing")
                continue
            if n not in self.static:
                self.static[n] = np.array(enc[n], dtype=spec.disk_dtype)
            elif self.check_static:
                new = np.asarray(enc[n]).astype(spec.disk_dtype)
                if not np.array_equal(new, self.static[n]):
                    raise SchemaError(f"static tensor {n!r} changed at step {t} "
                                      f"(declared static: constant for the whole game "
                                      f"and every player; see conformance check T5)")
        for n in self._enc_names:
            spec = self._specs[n]
            arr = np.array(enc[n], dtype=spec.disk_dtype)
            if arr.ndim != len(spec.shape):
                raise SchemaError(f"step {t}: tensor {n!r} ndim {arr.ndim}, schema "
                                  f"{spec.shape}")
            if spec.store == "dedup":
                last = self._dedup_last.get((n, player))
                if last is not None and np.array_equal(self._enc[n][last], arr):
                    self._dedup_ref[n].append(last)
                    continue
                self._dedup_last[(n, player)] = len(self._enc[n])
                self._dedup_ref[n].append(len(self._enc[n]))
            self._enc[n].append(arr)

    def _record_sizes(self, t: int, sizes: Mapping[str, int]) -> None:
        if self._sizes is None:
            self._sizes = {a: [] for a in sizes}
        elif set(sizes) != set(self._sizes):
            raise SchemaError(f"step {t}: size axes {sorted(sizes)} differ from the "
                              f"first step's {sorted(self._sizes)}")
        for a, v in sizes.items():
            self._sizes[a].append(int(v))

    # ---- finalize ----------------------------------------------------------
    def finalize(self) -> dict[str, np.ndarray]:
        """The steps dict (columnar arrays); static tensors are in .static."""
        T = self.n
        out: dict[str, np.ndarray] = {k: np.asarray(self._cols[k], dtype=dt).reshape(T)
                                      for k, dt in _CORE_COLUMNS.items()}
        for s in self.streams:
            out[f"value:{s}"] = np.asarray(self._values[s], dtype=np.float32).reshape(T)
            if self._tv_used:
                out[f"target_value:{s}"] = np.asarray(self._tv[s], dtype=np.float32).reshape(T)
            if s in self._phi_streams:
                out[f"phi:{s}"] = np.asarray(self._phi[s], dtype=np.float32).reshape(T)
        if self._time:
            out["game_time"] = np.asarray(self._time, dtype=np.float64)
        for a, v in (self._sizes or {}).items():
            out[f"size:{a}"] = np.asarray(v, dtype=np.int32)
        for h in self.actions.heads:
            bits = self._legal_bits[h.name]
            out[f"legal:{h.name}:bits"] = (np.concatenate(bits) if bits
                                           else np.zeros(0, dtype=np.uint8))
            out[f"legal:{h.name}:n"] = np.asarray(self._legal_n[h.name], dtype=np.int32)
        names = self._enc_names
        if names is None:     # empty buffer: every non-static tensor, zero rows
            names = [t.name for t in self.schema.tensors_for("infoset") if not t.static]
        for n in names:
            spec = self._specs[n]
            arrs = self._enc.get(n, [])
            if spec.store == "dedup":
                out[f"enc:{n}:ref"] = np.asarray(self._dedup_ref.get(n, []), dtype=np.int32)
            if self.schema.is_ragged(spec):
                out[f"enc:{n}:data"] = (np.concatenate([a.reshape(-1) for a in arrs]) if arrs
                                        else np.zeros(0, dtype=spec.disk_dtype))
                out[f"enc:{n}:shape"] = np.asarray([a.shape for a in arrs], dtype=np.int32
                                                   ).reshape(len(arrs), len(spec.shape))
            else:
                out[f"enc:{n}"] = (np.stack(arrs) if arrs else
                                   np.zeros((0, *spec.shape), dtype=spec.disk_dtype))
        if self._tp.used:
            out.update(self._tp.columns("tp"))
        for name, sp in self._ref.items():
            out.update(sp.columns(f"ref_policy:{name}"))
        return out


# ---------------------------------------------------------------------------
# record assembly and wire format
# ---------------------------------------------------------------------------
META_KEYS = ("game", "spec", "spec_family", "seed", "context", "game_idx",
             "num_players", "slots", "seat_agents", "learner_seats", "log_seats",
             "seating_entry", "generator", "finished", "truncated",
             "truncation_reason", "n_decisions", "n_turns", "opening_plies",
             "encoder_version")
RECORD_KEYS = ("format", "meta", "moves", "returns", "static", "steps")


def make_record(*, meta: Mapping[str, Any], moves: Sequence[Sequence[Any]] | str,
                returns: Mapping[str, Any], buffer: StepBuffer | None = None,
                steps: Mapping[str, np.ndarray] | None = None,
                static: Mapping[str, np.ndarray] | None = None,
                bootstrap: Mapping[str, Any] | None = None,
                raw_outcome: Mapping[str, Any] | None = None,
                diag: Mapping[str, Any] | None = None,
                phi_end: Mapping[str, Any] | None = None) -> dict:
    """Assemble a GameRecord dict (steps from `buffer.finalize()` unless
    `steps` is given). `meta.abandoned` defaults to False."""
    if buffer is not None:
        steps, static = buffer.finalize(), buffer.static
    rec: dict[str, Any] = {
        "format": WIRE_FORMAT_VERSION,
        "meta": {"abandoned": False, **dict(meta)},
        "moves": moves if isinstance(moves, str) else encode_moves(moves),
        "returns": {k: np.asarray(v, dtype=np.float32) for k, v in returns.items()},
        "static": dict(static or {}),
        "steps": dict(steps or {}),
    }
    if bootstrap is not None:
        rec["bootstrap"] = {k: np.asarray(v, dtype=np.float32) for k, v in bootstrap.items()}
    rec["raw_outcome"] = {k: np.asarray(v, dtype=np.float64)
                          for k, v in (raw_outcome or {}).items()}
    if diag is not None:
        rec["diag"] = dict(diag)
    if phi_end is not None:
        rec["phi_end"] = {k: np.asarray(v, dtype=np.float32) for k, v in phi_end.items()}
    return rec


def to_wire(record: Mapping[str, Any]) -> dict:
    """The dict that goes into a shard: validated, 'diag' removed (it was
    moved to the round summary), abandoned records refused."""
    if record.get("meta", {}).get("abandoned"):
        raise SchemaError("abandoned games never reach a shard; write a crash dump")
    d = {k: v for k, v in record.items() if k != "diag"}
    try:
        json.dumps(d.get("meta"))
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"record meta is not plain JSON data: {exc}") from exc
    validate_record(d)
    return d


def from_wire(d: Mapping[str, Any], *, schema: TensorSchema | None = None) -> dict:
    """Validate a decoded record and return it (arrays as-is, no copies)."""
    if not isinstance(d, Mapping):
        raise SchemaError(f"record is a {type(d).__name__}, not a dict")
    validate_record(d, schema=schema)
    return dict(d)


def _arr(d: Mapping, key: str, where: str) -> np.ndarray:
    a = d.get(key)
    if not isinstance(a, np.ndarray):
        raise SchemaError(f"{where}: {key!r} missing or not an ndarray")
    if a.dtype == object:
        raise SchemaError(f"{where}: {key!r} has object dtype")
    return a


def _check_offsets(off: np.ndarray, n: int, total: int, what: str) -> None:
    if off.shape != (n + 1,) or off[0] != 0 or off[-1] != total or np.any(np.diff(off) < 0):
        raise SchemaError(f"steps: bad offsets for {what}")


def validate_record(d: Mapping[str, Any], *, schema: TensorSchema | None = None) -> None:
    """Format version, required keys, column dtypes and lengths, legal bit
    counts, ragged / dedup / sparse offsets. SchemaError on any mismatch."""
    if d.get("format") != WIRE_FORMAT_VERSION:
        raise SchemaError(f"record format {d.get('format')!r}, this build reads "
                          f"{WIRE_FORMAT_VERSION}")
    missing = [k for k in RECORD_KEYS if k not in d]
    if missing:
        raise SchemaError(f"record lacks keys {missing}")
    meta = d["meta"]
    if not isinstance(meta, Mapping):
        raise SchemaError("record meta is not a dict")
    lacking = [k for k in META_KEYS if k not in meta]
    if lacking:
        raise SchemaError(f"record meta lacks {lacking}")
    if meta["truncation_reason"] not in TRUNCATION_REASONS:
        raise SchemaError(f"bad truncation_reason {meta['truncation_reason']!r}")
    if not isinstance(d["moves"], str):
        raise SchemaError("record moves must be JSON text")
    N = meta["num_players"]
    for block in ("returns", "bootstrap", "raw_outcome", "phi_end"):
        for k, v in (d.get(block) or {}).items():
            if not isinstance(v, np.ndarray) or v.shape != (N,):
                raise SchemaError(f"{block}[{k!r}] must be an ndarray of shape ({N},)")
    if not isinstance(d["static"], Mapping):
        raise SchemaError("record static is not a dict")
    for k in d["static"]:
        _arr(d["static"], k, "static")
    steps = d["steps"]
    if not isinstance(steps, Mapping):
        raise SchemaError("record steps is not a dict")
    T = None
    for k, dt in _CORE_COLUMNS.items():
        a = _arr(steps, k, "steps")
        if a.dtype != dt or a.ndim != 1:
            raise SchemaError(f"steps[{k!r}]: dtype {a.dtype} ndim {a.ndim}, want {dt} (T,)")
        T = a.shape[0] if T is None else T
        if a.shape[0] != T:
            raise SchemaError(f"steps[{k!r}]: length {a.shape[0]}, want {T}")
    T = int(T or 0)
    groups: dict[str, set[str]] = {}
    for k in steps:
        if k in _CORE_COLUMNS:
            continue
        a = _arr(steps, k, "steps")
        kind, _, rest = k.partition(":")
        if k == "game_time":
            if a.shape != (T,) or a.dtype != np.float64:
                raise SchemaError(f"steps['game_time']: want float64 ({T},)")
        elif kind in ("value", "size", "target_value", "phi"):
            want = np.int32 if kind == "size" else np.float32
            if a.shape != (T,) or a.dtype != want:
                raise SchemaError(f"steps[{k!r}]: want {np.dtype(want)} ({T},)")
        elif kind in ("legal", "enc", "tp", "ref_policy"):
            name, _, suffix = rest.rpartition(":")
            if kind == "tp":
                name, suffix = "tp", rest
            elif kind == "enc" and suffix not in ("data", "shape", "ref"):
                name, suffix = rest, ""
            if not name:
                raise SchemaError(f"steps: malformed column name {k!r}")
            groups.setdefault(f"{kind}:{name}", set()).add(suffix)
        else:
            raise SchemaError(f"steps: unknown column {k!r}")
    for g, suffixes in groups.items():
        kind, _, name = g.partition(":")
        if kind == "legal":
            bits, n = _arr(steps, f"{g}:bits", "steps"), _arr(steps, f"{g}:n", "steps")
            if bits.dtype != np.uint8 or n.shape != (T,) or n.dtype != np.int32:
                raise SchemaError(f"steps: legal columns of head {name!r} malformed")
            if int(((n.astype(np.int64) + 7) // 8).sum()) != bits.size:
                raise SchemaError(f"steps: legal bit count of head {name!r} does not match "
                                  f"its per-step cell counts")
        elif kind == "enc":
            _check_enc(steps, name, suffixes, T, schema)
        else:
            prefix = "tp" if kind == "tp" else g
            arrs = [_arr(steps, f"{prefix}:{f}", "steps") for f in ("head", "flat", "prob")]
            off = _arr(steps, f"{prefix}:offsets", "steps")
            L = arrs[0].size
            if any(a.shape != (L,) for a in arrs):
                raise SchemaError(f"steps: {prefix} columns have unequal lengths")
            _check_offsets(off, T, L, prefix)


def _check_enc(steps: Mapping, name: str, suffixes: set[str], T: int,
               schema: TensorSchema | None) -> None:
    g = f"enc:{name}"
    rows = T
    if "ref" in suffixes:
        ref = _arr(steps, f"{g}:ref", "steps")
        if ref.shape != (T,) or ref.dtype != np.int32:
            raise SchemaError(f"steps[{g}:ref]: want int32 ({T},)")
        rows = None
    if "data" in suffixes or "shape" in suffixes:
        data, shp = _arr(steps, f"{g}:data", "steps"), _arr(steps, f"{g}:shape", "steps")
        if data.ndim != 1 or shp.ndim != 2 or shp.dtype != np.int32:
            raise SchemaError(f"steps: ragged tensor {name!r} malformed")
        n_rows = shp.shape[0]
        if int(np.prod(shp.astype(np.int64), axis=1).sum()) != data.size:
            raise SchemaError(f"steps: ragged tensor {name!r} data length does not match "
                              f"its shapes")
        dtype, ndim = data.dtype, shp.shape[1]
    else:
        arr = _arr(steps, g, "steps")
        n_rows, dtype, ndim = arr.shape[0], arr.dtype, arr.ndim - 1
    if rows is not None and n_rows != rows:
        raise SchemaError(f"steps: tensor {name!r} has {n_rows} rows, want {rows}")
    if rows is None:
        ref = steps[f"{g}:ref"]
        if T and (ref.min() < 0 or ref.max() >= n_rows):
            raise SchemaError(f"steps: dedup refs of {name!r} out of range")
    if schema is not None:
        spec = schema.tensor(name)
        if dtype != np.dtype(spec.disk_dtype) or ndim != len(spec.shape):
            raise SchemaError(f"steps: tensor {name!r} stored as {dtype} ndim {ndim}, schema "
                              f"says {spec.disk_dtype} {spec.shape}")


# ---------------------------------------------------------------------------
# step views
# ---------------------------------------------------------------------------
class RecordIndex:
    """Per-step offsets of a record's ragged columns, computed once so that
    step_view is O(1) per step."""

    def __init__(self, record: Mapping[str, Any]):
        steps = record["steps"]
        self.T = int(steps["player"].shape[0])
        self.legal: dict[str, np.ndarray] = {}
        self.ragged: dict[str, np.ndarray] = {}
        self.fixed: list[str] = []
        self.dedup: dict[str, np.ndarray] = {}
        for k in steps:
            if k.startswith("legal:") and k.endswith(":n"):
                n = steps[k].astype(np.int64)
                off = np.zeros(n.size + 1, dtype=np.int64)
                np.cumsum((n + 7) // 8, out=off[1:])
                self.legal[k[6:-2]] = off
            elif k.startswith("enc:") and k.endswith(":shape"):
                shp = steps[k].astype(np.int64)
                off = np.zeros(shp.shape[0] + 1, dtype=np.int64)
                np.cumsum(np.prod(shp, axis=1), out=off[1:])
                self.ragged[k[4:-6]] = off
            elif k.startswith("enc:") and k.endswith(":ref"):
                self.dedup[k[4:-4]] = steps[k]
            elif k.startswith("enc:") and k.count(":") == 1:
                self.fixed.append(k[4:])
        self.ref_names = sorted({k.split(":")[1] for k in steps if k.startswith("ref_policy:")})


def _sparse_at(steps: Mapping, prefix: str, t: int) -> tuple | None:
    off = steps[f"{prefix}:offsets"]
    a, b = int(off[t]), int(off[t + 1])
    if a == b:
        return None
    return (steps[f"{prefix}:head"][a:b], steps[f"{prefix}:flat"][a:b],
            steps[f"{prefix}:prob"][a:b])


def _head_shape(actions: ActionSchema, hi: int, sizes: Mapping[str, int], n: int):
    h = actions.heads[hi]
    if h.kind != "seat" and any(isinstance(d, str) and d not in sizes for d in h.shape) \
            and n == 0:
        return tuple(int(sizes.get(d, 0)) if isinstance(d, str) else d for d in h.shape)
    shape = actions.head_shape(hi, dict(sizes))
    if int(np.prod(shape, dtype=np.int64)) != n:
        raise SchemaError(f"legal mask of head {h.name!r} has {n} cells, head shape "
                          f"{shape}")
    return shape


def step_view(record: Mapping[str, Any], t: int, *, schema: TensorSchema | None = None,
              actions: ActionSchema | None = None, index: RecordIndex | None = None) -> dict:
    """Reconstruct logged step t: enc (static merged in, cast store dtype ->
    dtype when `schema` is given), legal masks (head-shaped with `actions`,
    else flat), sizes, cell and the scalar columns. Pass a RecordIndex when
    viewing many steps of one record."""
    steps = record["steps"]
    ix = index or RecordIndex(record)
    if not 0 <= t < ix.T:
        raise IndexError(f"step {t} out of range [0, {ix.T})")
    sizes = {k[5:]: int(v[t]) for k, v in steps.items() if k.startswith("size:")}
    enc: dict[str, np.ndarray] = {}
    for n in ix.fixed:
        j = int(ix.dedup[n][t]) if n in ix.dedup else t
        enc[n] = steps[f"enc:{n}"][j]
    for n, off in ix.ragged.items():
        j = int(ix.dedup[n][t]) if n in ix.dedup else t
        shape = tuple(int(x) for x in steps[f"enc:{n}:shape"][j])
        enc[n] = steps[f"enc:{n}:data"][off[j]:off[j + 1]].reshape(shape)
    for n, a in record.get("static", {}).items():
        enc[n] = a
    if schema is not None:
        enc = {n: a.astype(schema.tensor(n).dtype, copy=False) for n, a in enc.items()}
    legal: dict[str, np.ndarray] = {}
    for h, off in ix.legal.items():
        n = int(steps[f"legal:{h}:n"][t])
        m = np.unpackbits(steps[f"legal:{h}:bits"][off[t]:off[t + 1]], count=n).astype(bool)
        if actions is not None:
            m = m.reshape(_head_shape(actions, actions.index(h), sizes, n))
        legal[h] = m
    view = {k: steps[k][t].item() for k in _CORE_COLUMNS}
    view.update(
        enc=enc, legal=legal, sizes=sizes, cell=(view["cell_head"], view["cell_flat"]),
        values={k[6:]: float(v[t]) for k, v in steps.items() if k.startswith("value:")},
        target_value=({k[13:]: float(v[t]) for k, v in steps.items()
                       if k.startswith("target_value:")} or None),
        target_policy=_sparse_at(steps, "tp", t) if "tp:offsets" in steps else None,
        ref_policy={nm: _sparse_at(steps, f"ref_policy:{nm}", t) for nm in ix.ref_names},
    )
    return view


def iter_steps(record: Mapping[str, Any], *, schema: TensorSchema | None = None,
               actions: ActionSchema | None = None) -> Iterator[dict]:
    ix = RecordIndex(record)
    for t in range(ix.T):
        yield step_view(record, t, schema=schema, actions=actions, index=ix)


# ---------------------------------------------------------------------------
# shards
# ---------------------------------------------------------------------------
HEADER_KEYS = ("game", "encoder_version", "schema_hash", "data_hash", "full_hash",
               "config_segment", "generator", "run_id", "round", "streams", "phases")
EXPECT_KEYS = ("schema_hash", "data_hash", "game", "config_segment")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def shard_name(round_: int) -> str:
    return f"shard_{int(round_):06d}.bgrl.gz"


def shard_path(experience_dir: str | os.PathLike, round_: int) -> Path:
    return Path(experience_dir) / shard_name(round_)


def list_shards(experience_dir: str | os.PathLike) -> list[Path]:
    """Finished shards, oldest first ('.partial' never listed)."""
    return list_complete(experience_dir, SHARD_PATTERN)


def make_header(*, game: str, encoder_version: str, schema_hash: str, data_hash: str,
                full_hash: str, config_segment: int, generator: str, run_id: str,
                round: int, streams: Sequence[Any], phases: Sequence[str],
                **extra: Any) -> dict:
    """A shard HEADER dict."""
    if isinstance(config_segment, bool) or not isinstance(config_segment, int):
        raise SchemaError(f"config_segment must be an int, got {config_segment!r}")
    h = {"kind": SHARD_KIND, "framework_version": FRAMEWORK_VERSION,
         "wire_format_version": WIRE_FORMAT_VERSION, "game": game,
         "encoder_version": encoder_version, "schema_hash": schema_hash,
         "data_hash": data_hash, "full_hash": full_hash,
         "config_segment": config_segment, "generator": generator, "run_id": run_id,
         "round": int(round), "created": _now(), "streams": _names(streams),
         "phases": list(phases)}
    h.update(extra)
    return h


class ShardWriter:
    """Context manager writing '<path>.partial', renamed to `path` on a
    clean close(). On an exception the '.partial' is left and never read."""

    def __init__(self, path: str | os.PathLike, header: Mapping[str, Any], *,
                 level: int = DEFAULT_GZIP_LEVEL, overwrite: bool = False):
        self.path = Path(path)
        if self.path.name.endswith(PARTIAL_SUFFIX):
            raise InfraError(f"pass the final shard path, not {self.path.name!r}")
        if not overwrite and self.path.exists():
            raise InfraError(f"shard {self.path} already exists")
        lacking = [k for k in HEADER_KEYS if k not in header]
        if lacking:
            raise SchemaError(f"shard header lacks {lacking}")
        self.partial = self.path.with_name(self.path.name + PARTIAL_SUFFIX)
        self.header = {"kind": SHARD_KIND, "wire_format_version": WIRE_FORMAT_VERSION,
                       "framework_version": FRAMEWORK_VERSION, **dict(header)}
        self.n_games = 0
        self.n_steps = 0
        self.n_steps_by_role = {"learner": 0, "other": 0}
        self.closed = False
        self._raw = with_retry(lambda: open(self.partial, "wb"), what=f"open {self.partial}")
        self._gz = gzip.GzipFile(filename="", mode="wb", fileobj=self._raw,
                                 compresslevel=level, mtime=0)
        self._frame(self.header)

    def _frame(self, obj: Any) -> None:
        pickle.dump(obj, self._gz, protocol=5)

    def append(self, record: Mapping[str, Any]) -> int:
        """Validate and write one record; returns its step count."""
        if self.closed:
            raise InfraError(f"shard {self.path} is closed")
        d = to_wire(record)
        role = d["steps"]["role"]
        n = int(role.shape[0])
        self._frame(d)
        self.n_games += 1
        self.n_steps += n
        nl = int(np.count_nonzero(role == ROLE_LEARNER))
        self.n_steps_by_role["learner"] += nl
        self.n_steps_by_role["other"] += n - nl
        return n

    def close(self) -> Path:
        """Trailer, flush, fsync, rename '.partial' -> final."""
        if self.closed:
            return self.path
        self._frame({"kind": TRAILER_KIND, "n_games": self.n_games, "n_steps": self.n_steps,
                     "n_steps_by_role": dict(self.n_steps_by_role), "closed": _now()})
        self._gz.close()
        self._raw.flush()
        os.fsync(self._raw.fileno())
        self._raw.close()
        self.closed = True
        with_retry(lambda: os.replace(self.partial, self.path), what=f"replace {self.path}")
        return self.path

    def abort(self) -> None:
        """Close the file handles WITHOUT a trailer; the .partial stays."""
        if self.closed:
            return
        self.closed = True
        for f in (self._gz, self._raw):
            try:
                f.close()
            except Exception:  # noqa: BLE001 - best effort on the failure path
                pass

    def __enter__(self) -> ShardWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()


_NUMPY_MODULES = ("numpy._core.multiarray", "numpy.core.multiarray",
                  "numpy._core.numeric", "numpy.core.numeric", "numpy")
_NUMPY_NAMES = {"_reconstruct", "ndarray", "dtype", "_frombuffer", "scalar"}
_BUILTIN_NAMES = {"set", "frozenset", "bytearray", "complex"}


class RestrictedUnpickler(pickle.Unpickler):
    """Only builtin containers and numpy array / dtype reconstructors;
    anything else -> SchemaError, so reading a shard cannot run code."""

    def find_class(self, module: str, name: str) -> Any:
        if (module == "builtins" and name in _BUILTIN_NAMES) or \
                (module in _NUMPY_MODULES and name in _NUMPY_NAMES) or \
                (module.startswith("numpy.dtypes") and name.endswith("DType")):
            return super().find_class(module, name)
        raise SchemaError(f"shard contains a forbidden pickled class {module}.{name} "
                          f"(records are plain data)")


def restricted_loads(data: bytes) -> Any:
    return RestrictedUnpickler(io.BytesIO(data)).load()


class ShardReader:
    """Read a finished shard. Refuses '.partial' paths; verifies the trailer
    after the last record (a truncated file -> InfraError); `expect`
    mismatches (schema_hash, data_hash, game, config_segment, or any other
    header key) -> SchemaError naming the field."""

    def __init__(self, path: str | os.PathLike, *, expect: Mapping[str, Any] | None = None,
                 schema: TensorSchema | None = None):
        self.path = Path(path)
        if self.path.name.endswith(PARTIAL_SUFFIX) or self.path.name.endswith(".tmp"):
            raise InfraError(f"refusing to read an unfinished shard {self.path.name!r}")
        self.schema = schema
        self.trailer: dict | None = None
        with self._open() as (_, load):
            self.header = self._read_header(load)
        for k, want in (expect or {}).items():
            got = self.header.get(k)
            if not _same(got, want):
                raise SchemaError(f"shard {self.path.name}: {k} mismatch (header {got!r}, "
                                  f"expected {want!r})",
                                  context={"field": k, "header": _plain(got),
                                           "expected": _plain(want)})

    class _Ctx:
        def __init__(self, path: Path):
            self.raw = with_retry(lambda: open(path, "rb"), what=f"open {path}")
            self.gz = gzip.GzipFile(fileobj=self.raw, mode="rb")
        def load(self) -> Any:
            # a fresh unpickler per frame: each frame was pickled with its
            # own memo, and a reused unpickler's memo would leak across them
            return RestrictedUnpickler(self.gz).load()

        def __enter__(self):
            return self, self.load

        def __exit__(self, *a) -> None:
            self.gz.close()
            self.raw.close()

    def _open(self) -> ShardReader._Ctx:
        return ShardReader._Ctx(self.path)

    def _load(self, load) -> Any:
        try:
            return load()
        except EOFError:
            raise
        except SchemaError:
            raise
        except (pickle.UnpicklingError, OSError, ValueError, AttributeError,
                ImportError, IndexError, TypeError) as exc:
            raise InfraError(f"shard {self.path.name}: corrupt stream ({exc})") from exc

    def _read_header(self, load) -> dict:
        try:
            h = self._load(load)
        except EOFError as exc:
            raise InfraError(f"shard {self.path.name}: empty or truncated (no header)") from exc
        if not isinstance(h, dict) or h.get("kind") != SHARD_KIND:
            raise SchemaError(f"{self.path.name} is not a bgrl shard")
        if h.get("wire_format_version") != WIRE_FORMAT_VERSION:
            raise SchemaError(f"shard {self.path.name}: wire_format_version "
                              f"{h.get('wire_format_version')!r}, this build reads "
                              f"{WIRE_FORMAT_VERSION}",
                              context={"field": "wire_format_version"})
        return h

    def __iter__(self) -> Iterator[dict]:
        with self._open() as (_, load):
            self._read_header(load)
            n_games = n_steps = 0
            while True:
                try:
                    obj = self._load(load)
                except EOFError as exc:
                    raise InfraError(f"shard {self.path.name}: trailer missing (file "
                                     f"truncated after {n_games} records)") from exc
                if isinstance(obj, dict) and obj.get("kind") == TRAILER_KIND:
                    break
                rec = from_wire(obj, schema=self.schema)
                n_games += 1
                n_steps += int(rec["steps"]["player"].shape[0])
                yield rec
            if obj.get("n_games") != n_games or obj.get("n_steps") != n_steps:
                raise InfraError(f"shard {self.path.name}: trailer counts "
                                 f"({obj.get('n_games')}, {obj.get('n_steps')}) != read "
                                 f"({n_games}, {n_steps})")
            try:
                self._load(load)
            except EOFError:
                pass
            else:
                raise InfraError(f"shard {self.path.name}: data after the trailer")
            self.trailer = obj

    def read_all(self) -> list[dict]:
        return list(self)


def _plain(x: Any) -> Any:
    return x if isinstance(x, (str, int, float, bool, type(None))) else repr(x)


def _same(got: Any, want: Any) -> bool:
    if got == want:
        return True
    # a 16-char short hash matches the full hash it abbreviates
    return (isinstance(got, str) and isinstance(want, str) and min(len(got), len(want)) >= 16
            and (got.startswith(want) or want.startswith(got)))


def read_shard(path: str | os.PathLike, *, expect: Mapping[str, Any] | None = None,
               schema: TensorSchema | None = None) -> tuple[dict, list[dict], dict]:
    """(header, records, trailer) of one finished shard."""
    r = ShardReader(path, expect=expect, schema=schema)
    recs = r.read_all()
    return r.header, recs, r.trailer or {}


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------
def _new_state(gm: Any, spec: Mapping[str, Any], seed: int, game_cfg: Any) -> Any:
    if game_cfg is None:
        cls = getattr(gm, "config_cls", None)
        game_cfg = cls() if cls is not None else None
    return gm.new_state(dict(spec), int(seed), game_cfg)


def replay(gm: Any, spec: Mapping[str, Any], seed: int, moves: str | Sequence[Any],
           game_cfg: Any = None) -> Iterator[tuple[Any, int, Any]]:
    """Rebuild a game via new_state + apply. Yields (state, seat, move) with
    the LIVE state BEFORE each move (do not mutate it). The engine's own legal
    move object is applied (matched by move_key). EngineError if a
    recorded seat is not to move, a move is illegal, or apply raises; its
    context carries 'ply'."""
    state = _new_state(gm, spec, seed, game_cfg)
    for ply, (seat, move) in enumerate(decode_moves(moves)):
        if state.is_terminal():
            raise EngineError(f"replay: game is terminal before ply {ply}",
                              context={"ply": ply})
        if int(state.current_player) != seat:
            raise EngineError(f"replay: ply {ply} recorded seat {seat}, engine says "
                              f"{state.current_player}", context={"ply": ply})
        key = move_key(move)
        legal = [m for m in state.legal_moves() if move_key(m) == key]
        if not legal:
            raise EngineError(f"replay: recorded move {move!r} is illegal at ply {ply}",
                              context={"ply": ply, "move": move_to_json(move)})
        yield state, seat, legal[0]
        try:
            state.apply(legal[0])
        except EngineError as exc:
            exc.context.setdefault("ply", ply)
            raise
        except Exception as exc:  # noqa: BLE001 - engine bugs become EngineError
            raise EngineError(f"replay: apply raised {type(exc).__name__}: {exc}",
                              context={"ply": ply, "move": move_to_json(move)}) from exc


def replay_to(gm: Any, spec: Mapping[str, Any], seed: int, moves: str | Sequence[Any],
              game_cfg: Any = None, *, upto: int | None = None) -> Any:
    """The state after applying the first `upto` recorded moves (all when
    None)."""
    decoded = decode_moves(moves)
    if upto is not None:
        if not 0 <= upto <= len(decoded):
            raise ValueError(f"upto={upto} out of [0, {len(decoded)}]")
        decoded = decoded[:upto]
    if not decoded:
        return _new_state(gm, spec, seed, game_cfg)
    gen = replay(gm, spec, seed, decoded, game_cfg)
    state = None
    for state, _, _ in gen:
        pass
    return state


__all__ = ["WIRE_FORMAT_VERSION", "SHARD_KIND", "TRAILER_KIND", "ROLE_LEARNER",
           "ROLE_OTHER", "move_to_json", "move_from_json", "move_key", "moves_equal",
           "encode_moves", "decode_moves", "StepBuffer", "META_KEYS", "make_record",
           "to_wire", "from_wire", "validate_record", "RecordIndex", "step_view",
           "iter_steps", "shard_name", "shard_path", "list_shards", "make_header",
           "ShardWriter", "ShardReader", "RestrictedUnpickler", "restricted_loads",
           "read_shard", "replay", "replay_to"]

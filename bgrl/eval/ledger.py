"""The evaluation ledger eval/<study>/results.jsonl.

Append-only JSON lines, one game per line, ONE writer per file (the eval
supervisor). Each row is written with a single write + flush + fsync
(core.io.append_line), so a crash leaves at most a torn last line, which
read() skips with a warning. Ratings are always recomputed from here.

Entrant identity is canonical id + weights_hash: a run that was moved or
renamed still matches its rows by weights_hash, and two different weights
under one id stay distinct (merge_entrants). Numpy only.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections import Counter
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from bgrl import framework_version
from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.io import append_line, ensure_dir, read_bytes

log = logging.getLogger(__name__)

LEDGER_VERSION = 1
LEDGER_NAME = "results.jsonl"
REQUIRED = ("v", "study", "game", "game_idx", "num_players", "slots", "returns",
            "finished")
HASH_TAG = "@"            # disambiguates one id carrying different weights


def _plain(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return _plain(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        raise SchemaError("ledger rows must not contain NaN / inf", context={"value": repr(x)})
    return x


def composition_of(slots: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(str(s["entrant"]) for s in slots).items()))


def validate_row(row: Mapping[str, Any]) -> None:
    missing = [k for k in REQUIRED if k not in row]
    if missing:
        raise SchemaError(f"ledger row lacks {missing}",
                          context={"missing": missing, "game_idx": row.get("game_idx")})
    if row["v"] != LEDGER_VERSION:
        raise SchemaError(f"unsupported ledger row version {row['v']!r}",
                          context={"v": row["v"], "supported": LEDGER_VERSION})
    slots = row["slots"]
    seats = sorted(int(s["seat"]) for s in slots) if isinstance(slots, list) else None
    if seats != list(range(int(row["num_players"]))):
        raise SchemaError("ledger row slots must cover seats 0..num_players-1 once",
                          context={"game_idx": row.get("game_idx"), "seats": seats})
    for s in slots:
        if "entrant" not in s:
            raise SchemaError("ledger slot lacks 'entrant'", context={"slot": dict(s)})


def make_row(*, study: str, game: str, game_idx: int, slots: Sequence[Mapping[str, Any]],
             returns: Mapping[str, Sequence[float]], finished: bool,
             cell: int = 0, rotation: int = 0, spec: Mapping[str, Any] | None = None,
             spec_family: str = "default", seed_key: Sequence[int] = (),
             raw_outcome: Mapping[str, Sequence[Any]] | None = None,
             rank_key: Sequence[Sequence[Any]] | None = None, turns: int = 0,
             decisions: int = 0, truncation_reason: str | None = None,
             duplicate_of: int | None = None, moves_hash: str = "",
             **extra: Any) -> dict:
    """A ledger row with v, framework_version, composition and created
    filled in. slots: [{seat, entrant, weights_hash[,
    role]}] -- role (the game role of the seat, GameModule.role_of) only
    when the game declares roles."""
    slots = [{"seat": int(s["seat"]), "entrant": str(s["entrant"]),
              "weights_hash": s.get("weights_hash"),
              **({"role": str(s["role"])} if s.get("role") is not None else {})}
             for s in slots]
    slots.sort(key=lambda s: s["seat"])
    row = {"v": LEDGER_VERSION, "study": study, "game": game,
           "framework_version": framework_version, "game_idx": int(game_idx),
           "cell": int(cell), "rotation": int(rotation), "spec": dict(spec or {}),
           "spec_family": spec_family, "seed_key": list(seed_key),
           "num_players": len(slots), "slots": slots, "composition": composition_of(slots),
           "returns": {k: list(v) for k, v in returns.items()},
           "raw_outcome": {k: list(v) for k, v in (raw_outcome or {}).items()},
           "rank_key": None if rank_key is None else [list(r) for r in rank_key],
           "turns": int(turns), "decisions": int(decisions), "finished": bool(finished),
           "truncation_reason": truncation_reason, "duplicate_of": duplicate_of,
           "moves_hash": moves_hash,
           "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), **extra}
    row = _plain(row)
    validate_row(row)
    return row


class Ledger:
    """Append-only writer for one results.jsonl. There must be ONE writer
    per file (the eval supervisor); nothing here locks."""

    def __init__(self, path: str | os.PathLike, *, fsync: bool = True):
        self.path = Path(path)
        self.fsync = fsync
        self.n_written = 0

    def append(self, rows: Iterable[Mapping[str, Any]]) -> int:
        """Validate and append rows, one line each; returns how many."""
        ensure_dir(self.path.parent)
        n = 0
        for row in rows:
            row = _plain(row)
            validate_row(row)
            append_line(self.path, json.dumps(row, sort_keys=True, allow_nan=False,
                                              separators=(",", ":")), fsync=self.fsync)
            n += 1
        self.n_written += n
        return n

    def read(self, **kw: Any) -> list[dict]:
        return read(self.path, **kw)


def _parse(path: Path) -> list[dict]:
    try:
        data = read_bytes(path)
    except FileNotFoundError:
        return []
    lines = data.split(b"\n")
    tail = lines.pop()                      # b"" when the file ends in "\n"
    if tail.strip():
        log.warning("%s: skipping a partial last line (%d bytes)", path, len(tail))
    rows = []
    for i, ln in enumerate(lines, 1):
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
        except (ValueError, UnicodeDecodeError):
            # a torn line followed by later appends (append_line terminated it)
            log.warning("%s:%d: skipping a corrupt line", path, i)
            continue
        if not isinstance(row, dict):
            raise SchemaError(f"{path}:{i}: ledger line is not an object")
        try:
            validate_row(row)
        except SchemaError as exc:
            exc.context.update(path=str(path), line=i)
            raise
        rows.append(row)
    return rows


def ledger_paths(root: str | os.PathLike) -> list[Path]:
    """Every eval/<study>/results.jsonl under an eval root (or a run dir)."""
    root = Path(root)
    base = root / "eval" if (root / "eval").is_dir() else root
    return sorted(base.glob(f"*/{LEDGER_NAME}"))


def read(paths: str | os.PathLike | Iterable[str | os.PathLike], *,
         studies: Iterable[str] | None = None, merge_by_hash: bool = True) -> list[dict]:
    """Rows of one or more ledgers (a directory means every study ledger
    under it), in file order. A trailing partial line is skipped with a
    warning; a wrong version -> SchemaError. `studies` filters by row
    study. merge_by_hash applies merge_entrants."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    files: list[Path] = []
    for p in paths:
        p = Path(p)
        files.extend(ledger_paths(p) if p.is_dir() else [p])
    want = None if studies is None else set(studies)
    rows = [r for f in files for r in _parse(f) if want is None or r["study"] in want]
    return merge_entrants(rows) if merge_by_hash else rows


def entrant_key(slot: Mapping[str, Any]) -> tuple[str, str]:
    """Identity of a slot's entrant: ('hash', weights_hash) when known,
    else ('id', canonical id)."""
    wh = slot.get("weights_hash")
    return ("hash", str(wh)) if wh else ("id", str(slot["entrant"]))


def merge_entrants(rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Rewrite slot entrants so identity follows weights_hash:
      * one weights_hash under several ids (a moved / renamed run) -> the
        first-seen id for all of them;
      * one id carrying different weights_hashes -> later ones become
        '<id>@<hash[:8]>'.
    The id as logged is kept in slot['logged_entrant'] when it changes;
    composition is recomputed. Rows are copied, never mutated."""
    name_of: dict[tuple[str, str], str] = {}
    owner: dict[str, tuple[str, str]] = {}
    out = []
    for row in rows:
        new_slots = []
        for s in row["slots"]:
            key = entrant_key(s)
            name = name_of.get(key)
            if name is None:
                name = str(s["entrant"])
                if name in owner and owner[name] != key:
                    name = f"{name}{HASH_TAG}{key[1][:8]}"
                name_of[key] = name
                owner.setdefault(name, key)
            s2 = dict(s)
            if name != s["entrant"]:
                s2["logged_entrant"] = s["entrant"]
                s2["entrant"] = name
            new_slots.append(s2)
        r2 = dict(row)
        r2["slots"] = new_slots
        r2["composition"] = composition_of(new_slots)
        out.append(r2)
    return out


# ----------------------------------------------------------------------------
# pooling ledgers across studies
# ----------------------------------------------------------------------------
# study dirs whose name starts with one of these (or whose plan.json has a
# 'kind') are TYPED studies: not ladder evidence, kept out of pools unless
# a PoolSpec.include_typed glob names them
TYPED_PREFIXES = {"crossplay_": "crossplay", "abr": "abr", "heldout_": "heldout"}


def game_identity(row: Mapping[str, Any]) -> str:
    """A stable identity for the game a ledger row records, the same in
    every file that holds a copy of the row (a concatenated *_tall ledger,
    a copied study dir):

      game module, seed_key, moves_hash, the seats' entrant keys in seat
      order (entrant_key: weights_hash when known, else the id), spec

    Rows without a moves_hash fall back to (study, game_idx), which a copy
    also preserves. Two genuinely separate plays of one seed by the same
    entrants that produce the same move sequence share an identity: they
    are the same sample and count once."""
    mh = row.get("moves_hash")
    if not mh:
        key: list[Any] = ["idx", str(row.get("study")), row.get("game_idx")]
    else:
        seats = [list(entrant_key(s)) for s in sorted(row["slots"], key=lambda s: int(s["seat"]))]
        key = ["game", str(row.get("game")), row.get("seed_key") or [], str(mh), seats,
               row.get("spec") or {}]
    return json.dumps(key, sort_keys=True, separators=(",", ":"), default=str)


def study_kind(study_dir: str | os.PathLike) -> str | None:
    """'crossplay' / 'abr' / 'heldout' / plan.json 'kind' for a typed study
    dir, None for an ordinary (ladder / match) study."""
    d = Path(study_dir)
    try:
        plan = json.loads((d / "plan.json").read_text(encoding="utf-8"))
        if isinstance(plan, Mapping) and plan.get("kind"):
            return str(plan["kind"])
    except (OSError, ValueError):
        pass
    for prefix, kind in TYPED_PREFIXES.items():
        if d.name.startswith(prefix):
            return kind
    return None


@dataclass(frozen=True)
class PoolSpec:
    """Which study ledgers one pooled fit reads.

    roots           eval roots or run dirs (ledger_paths of each)
    include         globs on the study dir name (default every study)
    exclude         globs on the study dir name
    include_typed   globs naming typed studies to admit (study_kind)
    exclude_derived drop a dir whose every game is also in another kept dir
                    (a concatenation such as *_tall), reported as derived

    A pool file is JSON with these keys (plus 'name'); relative roots are
    resolved against the file's directory."""
    name: str = "pool"
    roots: tuple[str, ...] = ()
    include: tuple[str, ...] = ("*",)
    exclude: tuple[str, ...] = ()
    include_typed: tuple[str, ...] = ()
    exclude_derived: bool = True

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], *, base: str | os.PathLike | None = None
                  ) -> "PoolSpec":
        known = {f.name for f in fields(cls)}
        bad = sorted(set(d) - known)
        if bad:
            raise ConfigError("unknown pool field(s)", context={"fields": bad,
                                                                 "known": sorted(known)})
        kw: dict[str, Any] = {}
        for k in ("roots", "include", "exclude", "include_typed"):
            if k in d:
                v = d[k]
                if isinstance(v, str) or not isinstance(v, (list, tuple)):
                    raise ConfigError(f"pool field {k!r} must be a list of strings",
                                      context={"value": v})
                kw[k] = tuple(str(x) for x in v)
        if base is not None and "roots" in kw:
            kw["roots"] = tuple(str(Path(base) / r) if not Path(r).is_absolute() else r
                                for r in kw["roots"])
        if "name" in d:
            kw["name"] = str(d["name"])
        if "exclude_derived" in d:
            kw["exclude_derived"] = bool(d["exclude_derived"])
        return cls(**kw)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "PoolSpec":
        p = Path(path)
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"cannot read pool file {p}: {exc}") from exc
        if not isinstance(d, Mapping):
            raise ConfigError(f"pool file {p} is not a JSON object")
        return cls.from_dict({"name": p.stem, **d}, base=p.parent)


def _match(name: str, globs: Iterable[str]) -> bool:
    return any(fnmatchcase(name, g) for g in globs)


def select_study_dirs(spec: PoolSpec) -> list[Path]:
    """The study dirs a spec selects (include / exclude globs; each dir once),
    in path order. Directory listing only: no ledger is opened, so callers
    can key a cache on the selected files' stat()."""
    dirs: list[Path] = []
    seen_dirs: set[str] = set()
    for root in spec.roots:
        for lp in ledger_paths(root):
            d = lp.parent
            key = str(d.resolve())
            if key in seen_dirs or not _match(d.name, spec.include) or \
                    _match(d.name, spec.exclude):
                continue
            seen_dirs.add(key)
            dirs.append(d)
    dirs.sort(key=lambda d: d.as_posix())
    return dirs


def read_pool(spec: PoolSpec, *, merge_by_hash: bool = True) -> tuple[list[dict], dict]:
    """Rows of every study ledger the spec selects, each game ONCE.

    Dirs are read in path order. With exclude_derived, a dir whose every
    game also appears in another kept dir is dropped whole (largest first,
    so of two identical copies one stays). Then rows are deduplicated by
    game_identity, first occurrence wins. Rows with duplicate_of set (a
    deliberate replay inside a study) pass through; ratings.fit drops them.

    Returns (rows, provenance): provenance = {'name', 'rows', 'unique',
    'dropped', 'dirs': [{'dir', 'study', 'status', 'rows', 'unique',
    'dropped'[, 'kind']}]} with status 'used' | 'derived' | 'typed'."""
    dirs = select_study_dirs(spec)
    info: list[dict] = []
    per_dir: dict[int, list[tuple[str | None, dict]]] = {}
    for i, d in enumerate(dirs):
        kind = study_kind(d)
        ent: dict[str, Any] = {"dir": str(d), "study": d.name, "status": "used"}
        info.append(ent)
        if kind is not None and not _match(d.name, spec.include_typed):
            ent.update(status="typed", kind=kind, rows=0, unique=0, dropped=0)
            continue
        if kind is not None:
            ent["kind"] = kind
        rows = _parse(d / LEDGER_NAME)
        per_dir[i] = [(None if r.get("duplicate_of") is not None else game_identity(r), r)
                      for r in rows]
        ent["rows"] = len(rows)

    if spec.exclude_derived:
        holders: Counter = Counter()
        ids_of = {i: {g for g, _ in rs if g is not None} for i, rs in per_dir.items()}
        for ids in ids_of.values():
            holders.update(ids)
        for i in sorted(ids_of, key=lambda i: (-len(ids_of[i]), dirs[i].as_posix())):
            ids = ids_of[i]
            if ids and all(holders[g] >= 2 for g in ids):
                info[i].update(status="derived", unique=0, dropped=info[i]["rows"])
                holders.subtract(ids)
                del per_dir[i]

    out: list[dict] = []
    taken: set[str] = set()
    for i in sorted(per_dir):
        kept = 0
        for g, r in per_dir[i]:
            if g is not None:
                if g in taken:
                    continue
                taken.add(g)
            out.append(r)
            kept += 1
        info[i].update(unique=kept, dropped=info[i]["rows"] - kept)
    prov = {"name": spec.name, "rows": sum(e.get("rows", 0) for e in info),
            "unique": len(out), "dirs": info}
    prov["dropped"] = prov["rows"] - prov["unique"]
    return (merge_entrants(out) if merge_by_hash else out), prov


def format_provenance(prov: Mapping[str, Any]) -> str:
    """The header `bgrl-eval ratings --pool` prints before the ratings."""
    dirs = prov.get("dirs") or []
    used = [e for e in dirs if e["status"] == "used"]
    der = [e for e in dirs if e["status"] == "derived"]
    typ = [e for e in dirs if e["status"] == "typed"]
    lines = [f"pool {prov.get('name')}: {len(used)} studies, {prov['unique']} unique games "
             f"of {prov['rows']} rows ({prov['dropped']} duplicate rows dropped)"]
    if der:
        lines.append(f"  derived: {len(der)} dirs dropped (every game also in another dir): "
                     + ", ".join(e["study"] for e in der))
    if typ:
        lines.append(f"  typed: {len(typ)} dirs excluded (pass include_typed to pool them): "
                     + ", ".join(f"{e['study']} ({e['kind']})" for e in typ))
    for e in used:
        if e.get("dropped"):
            lines.append(f"  {e['study']}: {e['dropped']} of {e['rows']} rows already pooled")
    return "\n".join(lines)


__all__ = ["LEDGER_VERSION", "LEDGER_NAME", "Ledger", "make_row", "validate_row", "read",
           "ledger_paths", "entrant_key", "merge_entrants", "composition_of",
           "game_identity", "study_kind", "PoolSpec", "select_study_dirs", "read_pool",
           "format_provenance",
           "TYPED_PREFIXES"]

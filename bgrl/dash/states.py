"""Gallery state sets: sample, freeze, verify.

A STATE SET is a frozen list of game positions, each rebuilt by replaying a
move list. It is keyed by (module, encoder schema): a set from one module is
never replayed under another, and gallery results are keyed by the set's
content hash.

  file     computed/sets/<module>/<schema12>/<kind>_<label>.json (next to
           the probe set) or user/states/*.json (hand-written):
           {kind: "bgrl.dash.stateset", version, set_kind: labelled |
            stratified | contested | user, label, module, schema_hash,
            game_source_hash, created, source {...}, hash, entries: [ENTRY]}
  ENTRY    {name, spec, seed, moves: [[seat, move], ...] (as JSON), viewer
           (null = the omniscient principal, else a seat list), labels?,
           meta?}; the position is the state AFTER the moves, a decision.
  hash     sha256 over (set_kind, module, schema_hash, entries): stable,
           independent of when or by whom the set was frozen.

KINDS
  labelled    the game's GameHooks.dash.states, normalised (freeze_declared):
              dict entries {name, spec, seed, moves, viewer?, labels?} or
              (spec, seed, moves) tuples (generated names); moves may be
              plain moves (seats are filled in by replay) or [seat, move]
              pairs. Labels are kept as given: "expected" / "dominated" /
              "suspect" lists of moves are checked for legality by verify();
              other keys (a "note") are shown, not scored.
  stratified  sample(): drawn from the run's available shards across phase x
              progress (early / late half of the game) x num_players x
              family. n (24 by default) is split evenly over the
              phases, each share evenly over progress, then num_players,
              then family; so with fewer states than cells every phase is
              still covered (an uneven remainder goes to random groups).
              Or `per` per cell. Frozen once; never silent (CLI / UI button).
              Eval ledgers store no move lists, so when every shard is
              pruned there is nothing to sample from (ConfigError says so).
  contested   the probe items the newest checkpoints disagree on
              (views.cycling freeze_contested), resolved to entries from
              the shard each item came from (unresolved while pruned).
  user        files under user/states/ written by hand in this format.

verify(gm, set) replays every entry with the current engine: ok, or
diverged (with the ply and the reason), never fatal; a labelled move that is
no longer legal is a warning. Torch-free.
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from bgrl.core.errors import ConfigError, EngineError, SchemaError
from bgrl.core.gamelog import canonical_json
from bgrl.core.io import atomic_write_json, ensure_dir, read_json
from bgrl.core.records import (ShardReader, decode_moves, list_shards, move_key,
                               move_to_json, replay, shard_path)

SET_KIND = "bgrl.dash.stateset"
SET_VERSION = 1
KINDS = ("labelled", "stratified", "contested", "user")
STRATA = ("phase", "progress", "num_players", "family")
DEFAULT_N = 24                     # e.g. 3 phases x 2 progress halves x 4 states
GAMES_PER_SHARD = 64               # records read per shard when sampling
LABEL_MOVE_KEYS = ("expected", "dominated", "suspect")
USER_DIR = "states"
_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _safe(s: Any) -> str:
    return _NAME.sub("_", str(s)).strip("_") or "x"


# ---- paths -----------------------------------------------------------------------------
def sets_dir(store: Any, module: str, schema_hash: str | None) -> Path:
    """computed/sets/<module>/<schema12>/ (the probe set's directory)."""
    return (Path(store.computed) / "sets" / _safe(module)
            / _safe((schema_hash or "noschema")[:12]))


def user_dir(store: Any) -> Path:
    return Path(store.user) / USER_DIR


# ---- entries and sets ---------------------------------------------------------------------
def _pairs(moves: Any) -> list[list]:
    """[[seat, move_json], ...] from a record's move string or pair list."""
    return [[int(s), move_to_json(m)] for s, m in decode_moves(moves)]


def make_entry(name: str, spec: Mapping[str, Any], seed: int, moves: Any, *,
               viewer: Sequence[int] | None = None, labels: Mapping[str, Any] | None = None,
               meta: Mapping[str, Any] | None = None) -> dict:
    """One entry; `moves` are (seat, move) pairs (a record's move string or a
    list)."""
    e = {"name": str(name), "spec": dict(spec), "seed": int(seed), "moves": _pairs(moves),
         "viewer": None if viewer is None else [int(v) for v in viewer]}
    if labels:
        e["labels"] = _json(labels)
    if meta:
        e["meta"] = _json(meta)
    return e


def _json(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def set_hash(s: Mapping[str, Any]) -> str:
    body = {k: s.get(k) for k in ("set_kind", "module", "schema_hash", "entries")}
    return hashlib.sha256(canonical_json(body).encode()).hexdigest()[:16]


def make_set(set_kind: str, label: str, module: str, schema_hash: str | None,
             entries: Sequence[Mapping[str, Any]], *, game_source_hash: str = "",
             source: Mapping[str, Any] | None = None) -> dict:
    if set_kind not in KINDS:
        raise ConfigError(f"state set kind {set_kind!r} is not one of {', '.join(KINDS)}")
    names = [e["name"] for e in entries]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ConfigError(f"state set {label!r}: duplicate entry names {dup[:5]}")
    s = {"kind": SET_KIND, "version": SET_VERSION, "set_kind": set_kind, "label": str(label),
         "module": module, "schema_hash": schema_hash, "game_source_hash": game_source_hash,
         "created": time.time(), "source": _json(dict(source or {})),
         "entries": [_json(dict(e)) for e in entries]}
    s["hash"] = set_hash(s)
    return s


def check_set(s: Any, where: str = "state set") -> dict:
    """A loaded set dict, validated; SchemaError names what is wrong."""
    if not isinstance(s, Mapping) or s.get("kind") != SET_KIND:
        raise SchemaError(f"{where} is not a bgrl state set")
    if s.get("version") != SET_VERSION:
        raise SchemaError(f"{where}: state set version {s.get('version')!r}, this bgrl "
                          f"reads {SET_VERSION}")
    if s.get("set_kind") not in KINDS:
        raise SchemaError(f"{where}: set_kind {s.get('set_kind')!r}")
    for i, e in enumerate(s.get("entries") or []):
        miss = [k for k in ("name", "spec", "seed", "moves") if k not in e]
        if miss:
            raise SchemaError(f"{where}: entry {i} lacks {miss}")
    return dict(s)


def write_set(path: Path, s: Mapping[str, Any]) -> Path:
    ensure_dir(path.parent)
    atomic_write_json(path, dict(s))
    return path


def read_set(path: str | Path) -> dict:
    p = Path(path)
    try:
        raw = read_json(p)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read state set {p}: {exc}") from exc
    s = check_set(raw, str(p))
    if s.get("hash") != set_hash(s):
        s["hash_mismatch"] = True        # hand-edited: keep, but say so
    s["path"] = str(p)
    return s


# ---- replay -------------------------------------------------------------------------------
def _engine_moves(gm: Any, spec: Mapping[str, Any], seed: int, moves: Sequence[Any],
                  game_cfg: Any = None) -> tuple[Any, list[list]]:
    """Replay PLAIN moves (no seats): (final state, [[seat, move], ...])."""
    from bgrl.core.records import _new_state
    st = _new_state(gm, spec, seed, game_cfg)
    out = []
    for ply, m in enumerate(moves):
        if st.is_terminal():
            raise EngineError(f"terminal before ply {ply}", context={"ply": ply})
        key = move_key(m)
        legal = [x for x in st.legal_moves() if move_key(x) == key]
        if not legal:
            raise EngineError(f"move {m!r} is illegal at ply {ply}", context={"ply": ply})
        out.append([int(st.current_player), move_to_json(legal[0])])
        st.apply(legal[0])
    return st, out


def state_of(gm: Any, entry: Mapping[str, Any], game_cfg: Any = None) -> Any:
    """The entry's position (EngineError when it no longer replays)."""
    from bgrl.core.records import _new_state
    st = None
    for st, _seat, _m in replay(gm, entry["spec"], int(entry["seed"]), entry["moves"],
                                game_cfg):
        pass
    if st is None:                                 # no moves: the initial state
        return _new_state(gm, entry["spec"], int(entry["seed"]), game_cfg)
    return st                                      # replay mutated it through the last move


def verify(gm: Any, s: Mapping[str, Any], game_cfg: Any = None) -> list[dict]:
    """Per entry {name, status: ok | diverged, ply?, reason?, warnings}."""
    out = []
    for e in s.get("entries") or []:
        row: dict[str, Any] = {"name": e["name"], "status": "ok", "warnings": []}
        try:
            st = state_of(gm, e, game_cfg)
        except EngineError as exc:
            row.update(status="diverged", ply=exc.context.get("ply"), reason=str(exc))
            out.append(row)
            continue
        except Exception as exc:                   # noqa: BLE001 - a bad spec, say which
            row.update(status="diverged", reason=f"{type(exc).__name__}: {exc}")
            out.append(row)
            continue
        if st.is_terminal():
            row.update(status="diverged", reason="the position is terminal (no decision)")
            out.append(row)
            continue
        legal = {move_key(m) for m in st.legal_moves()}
        for k in LABEL_MOVE_KEYS:
            for m in (e.get("labels") or {}).get(k) or []:
                if move_key(m) not in legal:
                    row["warnings"].append(f"labels.{k} move {m!r} is not legal here")
        out.append(row)
    return out


# ---- declared (labelled) sets ------------------------------------------------------------
def _seated(gm: Any, spec: Mapping[str, Any], seed: int, mv: list, name: str) -> list:
    """[seat, move] pairs for a declared move list. A list that looks like
    pairs ([int, move] each) is taken as pairs when it replays so; otherwise
    the items are plain moves (a game whose moves are [int, int] lists is
    ambiguous only in shape: the replay decides)."""
    looks_paired = bool(mv) and all(isinstance(m, (list, tuple)) and len(m) == 2
                                    and isinstance(m[0], (int, np.integer))
                                    and not isinstance(m[0], bool) for m in mv)
    if looks_paired:
        try:
            for _ in replay(gm, spec, seed, [[int(s), m] for s, m in mv]):
                pass
            return [[int(s), move_to_json(m)] for s, m in mv]
        except EngineError:
            pass
    try:
        return _engine_moves(gm, spec, seed, mv)[1]
    except EngineError as exc:
        raise ConfigError(f"dash.states entry {name!r} does not replay: {exc}") from None


def normalise_declared(gm: Any, declared: Iterable[Any]) -> list[dict]:
    """GameHooks.dash.states output -> entries. Accepts dicts {name, spec, seed,
    moves, viewer?, labels?, meta?} and (spec, seed, moves) tuples; moves as
    plain moves or [seat, move] pairs. ConfigError names the bad entry."""
    out, seen = [], set()
    for i, d in enumerate(declared):
        if isinstance(d, Mapping):
            miss = [k for k in ("spec", "seed", "moves") if k not in d]
            if miss:
                raise ConfigError(f"dash.states entry {i}: missing {miss}")
            name, spec, seed, moves = d.get("name") or f"state_{i:03d}", d["spec"], d["seed"], \
                d["moves"]
            viewer, labels, meta = d.get("viewer"), d.get("labels"), d.get("meta")
        elif isinstance(d, (tuple, list)) and len(d) == 3:
            (spec, seed, moves), name, viewer, labels, meta = d, f"state_{i:03d}", None, None, None
        else:
            raise ConfigError(f"dash.states entry {i}: expected a dict or (spec, seed, "
                              f"moves), got {type(d).__name__}")
        name = _safe(name)
        if name in seen:
            raise ConfigError(f"dash.states: duplicate name {name!r}")
        seen.add(name)
        mv = list(moves if not isinstance(moves, str) else decode_moves(moves))
        mv = _seated(gm, spec, int(seed), mv, name)
        out.append(make_entry(name, spec, int(seed), mv, viewer=viewer, labels=labels,
                              meta=meta))
    return out


def declared_set(meta: Any, gm: Any = None) -> dict | None:
    """The run's module's declared states as an (unsaved) labelled set, or
    None when the game declares none."""
    from bgrl.core.game import load_game
    from bgrl.dash import decl as D
    from bgrl.dash.jobs import game_source_hash
    d = D.decl_for(meta.game)
    if d.error:
        raise ConfigError(f"{meta.game}: GameHooks.dash is invalid: {d.error}")
    ref = d.dash.states if d.declared else None
    if ref is None:
        return None
    gm = gm or load_game(meta.game)
    try:
        raw = D.resolve(ref)()
    except ConfigError:
        raise
    except Exception as exc:                         # noqa: BLE001 - the game's code
        raise ConfigError(f"{meta.game}: dash.states {ref!r} raised "
                          f"{type(exc).__name__}: {exc}") from exc
    entries = normalise_declared(gm, raw)
    return make_set("labelled", "declared", meta.module, meta.schema_hash, entries,
                    game_source_hash=game_source_hash(meta.path),
                    source={"states": str(ref)})


def freeze_declared(store: Any, meta: Any, gm: Any = None) -> tuple[Path | None, bool]:
    """Freeze the declared set (file named by its hash, so a changed
    declaration is a new set and old results stay valid). (path, created)."""
    s = declared_set(meta, gm)
    if s is None:
        return None, False
    path = sets_dir(store, meta.module, meta.schema_hash) / f"labelled_declared_{s['hash']}.json"
    if path.is_file():
        return path, False
    return write_set(path, s), True


# ---- stratified sampling -----------------------------------------------------------------
def _progress(ply: int, total: int) -> str:
    return "early" if total and ply / total < 0.5 else "late"


def candidates(meta: Any, gm: Any, *, games_per_shard: int = GAMES_PER_SHARD
               ) -> tuple[list[dict], list[dict], dict]:
    """(candidate decisions, games, provenance) over the run's available
    shards that share the newest shard's schema. A candidate is one logged
    decision: {game, ply, phase, progress, num_players, family}."""
    shards = list_shards(Path(meta.path) / "experience")
    if not shards:
        raise ConfigError(f"{meta.run_id}: no experience shard left to sample states from "
                          f"(eval ledgers keep no move lists)")
    newest = ShardReader(shards[-1]).header
    schema = newest.get("schema_hash")
    games: list[dict] = []
    cands: list[dict] = []
    used, skipped = [], []
    phases = list(gm.phases)
    for p in shards:
        rd = ShardReader(p)
        if rd.header.get("schema_hash") != schema:
            skipped.append(p.name)
            continue
        used.append(p.name)
        for k, rec in enumerate(rd):
            if k >= games_per_shard:
                break
            m = rec.get("meta") or {}
            moves = decode_moves(rec["moves"])
            gi = len(games)
            spec = dict(m.get("spec") or {})
            n = int(m.get("num_players") or spec.get("num_players") or 0)
            games.append({"spec": spec, "seed": int(m["seed"]), "moves": rec["moves"],
                          "round": m.get("round"), "game_idx": m.get("game_idx"),
                          "shard": p.name})
            steps = rec["steps"]
            for ply, ph in zip(np.asarray(steps["ply"]).tolist(),
                               np.asarray(steps["phase"]).tolist()):
                if not 0 <= ply < len(moves):
                    continue
                cands.append({"game": gi, "ply": int(ply), "plies": len(moves),
                              "phase": phases[ph] if 0 <= ph < len(phases) else str(ph),
                              "progress": _progress(ply, len(moves)), "num_players": n,
                              "family": str(m.get("spec_family") or "")})
    prov = {"run": meta.run_id, "schema_hash": schema, "shards": used,
            "skipped_other_schema": skipped, "games_per_shard": games_per_shard,
            "games": len(games), "decisions": len(cands)}
    return cands, games, prov


def _cell(c: Mapping[str, Any], strata: Sequence[str]) -> str:
    return "|".join(f"{s}={c[s]}" for s in strata)


def _quotas(sizes: Sequence[int], k: int, rng: np.random.Generator) -> list[int]:
    """k split as evenly as possible over groups of the given sizes, no group
    above its size (water-filling); the remainder of an uneven split goes to
    groups chosen at random, never by sort order."""
    q = [0] * len(sizes)
    left = min(int(k), int(sum(sizes)))
    while left > 0:
        open_ = [i for i, s in enumerate(sizes) if q[i] < s]
        share, rem = divmod(left, len(open_))
        lucky = set(rng.choice(open_, size=rem, replace=False).tolist()) if rem else set()
        for i in open_:
            give = min(share + (i in lucky), sizes[i] - q[i])
            q[i] += give
            left -= give
    return q


def _alloc(cands: Sequence[Mapping[str, Any]], pool: np.ndarray, strata: Sequence[str], k: int,
           rng: np.random.Generator) -> list[int]:
    """k of the candidate indices in `pool`: split over the values of the
    FIRST stratum, then each share over the next one, and so on (so with
    fewer states than cells every phase is still covered before any finer
    stratum is), uniform within the last level."""
    if k <= 0 or len(pool) == 0:
        return []
    if not strata:
        return rng.choice(pool, size=min(k, len(pool)), replace=False).tolist()
    keys = [str(cands[i][strata[0]]) for i in pool]
    vals = sorted(set(keys))
    groups = [pool[[j for j, kk in enumerate(keys) if kk == v]] for v in vals]
    out = []
    for g, qk in zip(groups, _quotas([len(g) for g in groups], k, rng)):
        out += _alloc(cands, g, strata[1:], qk, rng)
    return out


def pick(cands: Sequence[Mapping[str, Any]], strata: Sequence[str], *, n: int | None,
         per: int | None, seed: int) -> list[int]:
    """Indices into cands: `per` per stratum cell, else n split
    hierarchically over the strata in their order (_alloc)."""
    bad = [s for s in strata if s not in STRATA]
    if bad:
        raise ConfigError(f"unknown strata {bad}; choose from {', '.join(STRATA)}")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), 29])))
    groups = np.asarray([_cell(c, strata) for c in cands]) if strata else \
        np.zeros(len(cands), dtype="<U1")
    if per is not None:
        if per < 1:
            raise ConfigError(f"--per must be >= 1, got {per}")
        out = []
        for g in sorted(set(groups.tolist())):
            pool = np.flatnonzero(groups == g)
            out += rng.choice(pool, size=min(per, len(pool)), replace=False).tolist()
        return sorted(int(i) for i in out)
    n = DEFAULT_N if n is None else int(n)
    if n < 1:
        raise ConfigError(f"--n must be >= 1, got {n}")
    return sorted(int(i) for i in _alloc(cands, np.arange(len(cands)), tuple(strata), n, rng))


def _label(n: int | None, per: int | None, seed: int) -> str:
    """The requested size, not the drawn one (a short run may give fewer)."""
    return (f"n{DEFAULT_N if n is None else int(n)}" if per is None else f"per{int(per)}") \
        + f"_s{int(seed)}"


def stratified_set(meta: Any, gm: Any = None, *, n: int | None = None, per: int | None = None,
                   strata: Sequence[str] = STRATA, seed: int = 0,
                   games_per_shard: int = GAMES_PER_SHARD) -> dict:
    from bgrl.core.game import load_game
    from bgrl.dash.jobs import game_source_hash
    gm = gm or load_game(meta.game)
    cands, games, prov = candidates(meta, gm, games_per_shard=games_per_shard)
    if not cands:
        raise ConfigError(f"{meta.run_id}: the shards hold no logged decision to sample")
    idx = pick(cands, tuple(strata), n=n, per=per, seed=seed)
    entries, counter = [], {}
    for i in idx:
        c = cands[i]
        g = games[c["game"]]
        base = _safe("_".join(str(c[s]) for s in ("phase", "progress"))
                     + f"_{c['num_players']}p" + (f"_{c['family']}" if c["family"] else ""))
        counter[base] = counter.get(base, 0) + 1
        moves = decode_moves(g["moves"])[:c["ply"]]
        entries.append(make_entry(f"{base}_{counter[base]}", g["spec"], g["seed"], moves,
                                  meta={**{s: c[s] for s in STRATA}, "round": g["round"],
                                        "game_idx": g["game_idx"], "ply": c["ply"],
                                        "plies": c["plies"], "shard": g["shard"]}))
    return make_set("stratified", _label(n, per, seed), meta.module, prov["schema_hash"],
                    entries,
                    game_source_hash=game_source_hash(meta.path),
                    source={**prov, "strata": list(strata), "n": n, "per": per,
                            "seed": int(seed)})


def sample(store: Any, meta: Any, gm: Any = None, *, n: int | None = None,
           per: int | None = None, strata: Sequence[str] = STRATA, seed: int = 0,
           games_per_shard: int = GAMES_PER_SHARD) -> tuple[Path, bool, dict]:
    """Draw and freeze a stratified set; an existing set with the same
    (n | per, seed) is kept as it is (frozen). (path, created, set)."""
    path = (sets_dir(store, meta.module, meta.schema_hash)
            / f"stratified_{_safe(_label(n, per, seed))}.json")
    if path.is_file():
        return path, False, read_set(path)
    s = stratified_set(meta, gm, n=n, per=per, strata=strata, seed=seed,
                       games_per_shard=games_per_shard)
    if meta.schema_hash and s["schema_hash"] and s["schema_hash"] != meta.schema_hash:
        raise ConfigError(f"{meta.run_id}: the newest shard's schema {s['schema_hash'][:12]} "
                          f"is not the run's {meta.schema_hash[:12]}")
    return write_set(path, s), True, s


# ---- contested items -> entries -----------------------------------------------------------
def resolve_items(meta: Any, items: Sequence[Mapping[str, Any]]) -> tuple[list[dict], list]:
    """Probe items {item, round, game_idx, t, ...} -> entries rebuilt from the
    shard of their round; items whose shard is gone are returned unresolved."""
    exp = Path(meta.path) / "experience"
    by_round: dict[Any, list[Mapping[str, Any]]] = {}
    for it in items:
        by_round.setdefault(it.get("round"), []).append(it)
    entries, unresolved = [], []
    for rnd, its in sorted(by_round.items(), key=lambda kv: str(kv[0])):
        p = shard_path(exp, int(rnd)) if rnd is not None else None
        if p is None or not p.is_file():
            unresolved += [it.get("item") for it in its]
            continue
        found = set()
        for rec in ShardReader(p):
            m = rec.get("meta") or {}
            gi = m.get("game_idx")
            for it in (x for x in its if x.get("game_idx") == gi):
                ply = int(np.asarray(rec["steps"]["ply"])[int(it["t"])])
                entries.append(make_entry(f"contested_{it['item']}", m.get("spec") or {},
                                          int(m["seed"]), decode_moves(rec["moves"])[:ply],
                                          meta={"item": it["item"], "round": rnd,
                                                "game_idx": gi, "ply": ply,
                                                "tv": it.get("tv")}))
                found.add(it["item"])
            if len(found) == len(its):
                break
        unresolved += [it.get("item") for it in its if it.get("item") not in found]
    return entries, unresolved


# ---- listing ------------------------------------------------------------------------------
def list_sets(store: Any, meta: Any) -> list[dict]:
    """Summaries of every frozen and user set for the run's (module, schema);
    a declared set not frozen yet is listed with frozen False."""
    out = []
    d = sets_dir(store, meta.module, meta.schema_hash)
    files = sorted(d.glob("*.json")) if d.is_dir() else []
    files += sorted(user_dir(store).glob("*.json")) if user_dir(store).is_dir() else []
    for p in files:
        try:
            s = read_set(p)
        except (ConfigError, SchemaError) as exc:
            if p.name.startswith("contested_") and p.parent == d:
                continue                      # contested items without entries: not a set
            out.append({"path": str(p), "error": str(exc)})
            continue
        if s.get("module") != meta.module or (s.get("schema_hash") or None) != \
                (meta.schema_hash or None):
            continue                          # another module / schema: never offered
        out.append({"path": str(p), "set_kind": s["set_kind"], "label": s["label"],
                    "hash": s["hash"], "n": len(s["entries"]), "frozen": True,
                    "hash_mismatch": bool(s.get("hash_mismatch"))})
    return out


__all__ = ["SET_KIND", "SET_VERSION", "KINDS", "STRATA", "DEFAULT_N", "sets_dir", "user_dir",
           "make_entry", "make_set", "set_hash", "check_set", "read_set", "write_set",
           "state_of", "verify", "normalise_declared", "declared_set", "freeze_declared",
           "candidates", "pick", "stratified_set", "sample", "resolve_items", "list_sets"]

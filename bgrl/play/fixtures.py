"""bgrl-fixture: canonical GameLog fixtures with per-ply snapshots.

    bgrl-fixture record --game mod:GAME --controllers bot:random,bot:random
                        --seed N --name X [--spec JSON | --preset P] [--root DIR]
    bgrl-fixture verify (--name X | --all) [--game mod:GAME] [--update] [--root DIR]

A fixture is two files under <root>/<game name>/ (root default
tests/fixtures/gamelogs):
  <name>.json            the FULL GameLog (volatile fields stripped);
  <name>.snapshots.json  {format, game, name, principals, plies: [{ply,
                         <principal>: {field: hash}}]}: the LIVE Session
                         snapshot before each ply k = 0..N (k = N: the final
                         position) for each principal kind (host,
                         the spectator, one seat principal per slot),
                         volatile fields stripped, as a short sha256 of the
                         canonical JSON of each top-level field, plus
                         'render' = the hash of the principal's dynamic SVG
                         board when the game renders. Rows store only the
                         fields whose hash changed since the previous ply
                         ('-' = field gone); expand_snapshots() restores
                         the full maps. (Hashes, not values: a long game
                         would otherwise take several MB.)
Both files are written one ply per line so a fixture diff reads per ply.

VERIFY = (1) verify_replay of the stored log (digests + returns): an engine
change is reported with the ply and the digest fields; (2) the log rebuilt
from the stored moves under the current code (labels, notation, phases,
undo flags, digests) equals the stored one; (3) every snapshot equals the
stored one. The first mismatch names the ply, the principal and the dotted
field paths with (expected, got).

UPDATE rewrites the selected fixtures that fail (only those): the stored
MOVES are the fixture; everything derived from them is recomputed. A move
that is no longer legal cannot be updated (re-record instead).

Snapshots are taken from a Session with every slot external (no agents
run) and explicit default capabilities, so they depend on the game code
only, not on the recording controllers or the capability-check budget.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bgrl.core.errors import BgrlError, ConfigError, EngineError
from bgrl.core.game import CHANCE_PLAYER, GameModule, load_game
from bgrl.core.gamelog import GameLog, canonical_json, to_jsonable, verify_replay
from bgrl.core.io import atomic_write_text, read_json
from bgrl.core.play import game_path
from bgrl.play.session import Session
from bgrl.play.types import Capabilities, Playback, SessionSettings

log = logging.getLogger(__name__)

DEFAULT_ROOT = Path("tests") / "fixtures" / "gamelogs"
SNAPSHOT_FORMAT = "bgrl.fixture-snapshots/1"
# volatile fields, never compared: GameLog top level / snapshot top level /
# agent_info timing keys
VOLATILE_LOG = ("created", "framework_version")
VOLATILE_SNAPSHOT = ("version", "history_epoch", "device", "capabilities", "warnings",
                     "playback")
VOLATILE_INFO = ("timings", "time_ms", "elapsed_ms", "elapsed_s", "think_ms", "created")
MAX_DIFFS = 12
HASH_LEN = 16
ABSENT = "-"
_NAME_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")


# ---------------------------------------------------------------- report
@dataclass
class FixtureReport:
    """ok, or the first mismatch: stage ('replay' | 'gamelog' |
    'snapshots' | 'missing'), ply, principal (snapshots), fields {dotted
    path: (expected, got)}, message. updated: rewritten by --update."""
    name: str
    game: str
    ok: bool
    stage: str | None = None
    ply: int | None = None
    principal: str | None = None
    fields: dict = field(default_factory=dict)
    message: str = ""
    updated: bool = False

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["fields"] = {k: list(v) for k, v in self.fields.items()}
        return to_jsonable(d)


# ---------------------------------------------------------------- paths
def _check_name(name: str) -> str:
    if not name or not set(name) <= _NAME_OK or name.startswith("."):
        raise ConfigError(f"fixture name {name!r}: use [A-Za-z0-9_.-]")
    return name


def fixture_paths(root: str | Path, game: str, name: str) -> tuple[Path, Path]:
    d = Path(root) / _check_name(game)
    return d / f"{_check_name(name)}.json", d / f"{name}.snapshots.json"


def list_fixtures(root: str | Path, game: str | None = None) -> list[tuple[str, str]]:
    """[(game name, fixture name)] under root, sorted."""
    out = []
    base = Path(root)
    if not base.is_dir():
        return out
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        if game is not None and d.name != game:
            continue
        for f in sorted(d.glob("*.json")):
            if not f.name.endswith(".snapshots.json"):
                out.append((d.name, f.name[:-len(".json")]))
    return out


# ---------------------------------------------------------------- stripping
def strip_gamelog(d: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in d.items() if k not in VOLATILE_LOG}
    out["plies"] = [_strip_ply(p) for p in d.get("plies", ())]
    return out


def _strip_ply(p: Mapping[str, Any]) -> dict[str, Any]:
    q = dict(p)
    info = q.get("agent_info")
    if isinstance(info, Mapping):
        q["agent_info"] = {k: v for k, v in info.items() if k not in VOLATILE_INFO}
    if q.get("variations"):
        q["variations"] = [[_strip_ply(x) for x in line] for line in q["variations"]]
    return q


def strip_snapshot(d: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if k not in VOLATILE_SNAPSHOT}


# ---------------------------------------------------------------- building
def _snapshot_session(gm: GameModule, glog: GameLog, game_cfg: Any = None) -> Session:
    n_slots = len(glog.slots) or gm.num_players(glog.spec)
    st = SessionSettings(spec=dict(glog.spec), seed=int(glog.seed),
                         slots=tuple("external:fixture" for _ in range(n_slots)),
                         playback=Playback(mode="manual"))
    # serial play: the snapshots are taken ply by ply (a simultaneous round
    # would commit several plies per submit)
    return Session(gm, st, session_id="fixture", game=glog.game, game_cfg=game_cfg,
                   capabilities=Capabilities(), simultaneous=False)


def _undigested(glog: GameLog) -> GameLog:
    """The stored moves without digests / result: replays under changed code
    as long as the moves stay legal."""
    d = glog.to_json()
    d["plies"] = [{k: v for k, v in p.items() if k != "digest"} for p in d["plies"]]
    d["result"] = None
    return GameLog.from_json(d)


def rebuild(gm: GameModule, glog: GameLog, game_cfg: Any = None
            ) -> tuple[dict[str, Any], dict[str, Any]]:
    """(stripped GameLog JSON, snapshots JSON) recomputed from the stored
    moves under the current code. The recording's slots / controller kinds /
    agent_info are kept from `glog`."""
    s = _snapshot_session(gm, glog, game_cfg)
    try:
        s.load(s.host, _undigested(glog), version=s.version)
        fresh = s.gamelog().to_json()
    finally:
        s.close()
    fresh["slots"] = list(glog.slots)
    if glog.result is not None and fresh.get("result") is None:
        fresh["result"] = glog.result               # resign / forfeit endings
    return strip_gamelog(fresh), live_snapshots(gm, glog, game_cfg)


def live_snapshots(gm: GameModule, glog: GameLog, game_cfg: Any = None) -> dict[str, Any]:
    """The snapshots JSON: the stored moves are submitted one by one by the
    host of an all-external session, and before each ply (and after the
    last) every principal observes the LIVE head -- so legal lists,
    prompts and undo depths are covered, not only past views. Explicit
    chance plies are resolved by the session itself (same seed)."""
    s = _snapshot_session(gm, glog, game_cfg)
    try:
        principals = ["host", "spectator"] + sorted(
            k for k in s.principals if k.startswith("slot"))
        plies: list[dict[str, Any]] = []
        prev: dict[str, dict[str, str]] = {name: {} for name in principals}
        logged = list(glog.plies)
        for k in range(len(logged) + 1):
            if s.history.head_ply != k:
                raise EngineError(f"fixture replay: head at ply {s.history.head_ply}, "
                                  f"expected {k}", context={"ply": k})
            row: dict[str, Any] = {"ply": k}
            for name in principals:
                delta = _observe_delta(s, s.principals[name], prev, name)
                if delta:
                    row[name] = delta
            plies.append(row)
            if k == len(logged):
                break
            p = logged[k]
            if int(p["seat"]) == CHANCE_PLAYER:
                continue                              # resolved by the session
            snap = s.observe(s.host, ("json",)).snapshot
            want = canonical_json(p["move"])
            ids = [v.id for v in snap.legal if canonical_json(v.move) == want]
            if not ids:
                raise EngineError(f"fixture replay: ply {k} move {p['move']!r} is not "
                                  f"legal", context={"ply": k})
            s.submit(s.host, ids[0], snap.version)
    finally:
        s.close()
    return {"format": SNAPSHOT_FORMAT, "game": glog.game, "principals": principals,
            "plies": plies}


def _observe_delta(s: Session, p: Any, prev: dict[str, dict[str, str]], name: str
                   ) -> dict[str, str]:
    snap = strip_snapshot(s.observe(p, ("json",)).snapshot.to_json())
    ent = {f: _h(v) for f, v in snap.items()}
    if s.hooks.has_render:
        out = s.render(p, layer="dynamic", overlays=("last_move",))
        ent["render"] = _h(str(out.data))
    delta = {f: v for f, v in ent.items() if prev[name].get(f) != v}
    delta.update({f: ABSENT for f in prev[name] if f not in ent})
    prev[name] = ent
    return delta


def _h(v: Any) -> str:
    """Short content hash of a JSON value (canonical form)."""
    return hashlib.sha256(canonical_json(to_jsonable(v)).encode()).hexdigest()[:HASH_LEN]


def expand_snapshots(snaps: Mapping[str, Any]) -> list[dict[str, dict[str, str]]]:
    """The stored deltas -> per ply {principal: {field: hash}} (full maps)."""
    cur: dict[str, dict[str, str]] = {name: {} for name in snaps.get("principals", ())}
    out = []
    for row in snaps.get("plies", ()):
        for name in cur:
            for f, v in (row.get(name) or {}).items():
                if v == ABSENT:
                    cur[name].pop(f, None)
                else:
                    cur[name][f] = v
        out.append({"ply": row["ply"], **{n: dict(m) for n, m in cur.items()}})
    return out


def record(gm: GameModule, *, controllers: Sequence[str], seed: int, name: str,
           root: str | Path = DEFAULT_ROOT, spec: Mapping[str, Any] | None = None,
           preset: str | None = None, game: str | None = None, game_cfg: Any = None
           ) -> tuple[Path, Path]:
    """Play one game with `controllers` (slot controller strings, e.g.
    'bot:random'), then write the fixture pair. Returns the two paths."""
    if not controllers:
        raise ConfigError("record needs --controllers")
    st = SessionSettings(spec=None if spec is None else dict(spec), preset=preset,
                         seed=int(seed), slots=tuple(controllers),
                         playback=Playback(mode="manual"))
    # the GameLog's game = the 'module:attr' path, so `verify --all` can load it
    s = Session(gm, st, session_id=f"fixture-{name}", game=game or game_path(gm),
                game_cfg=game_cfg,
                capabilities=Capabilities())
    try:
        while True:
            r = s.step_agent(s.host, s.version, until="external")
            if r.stopped in ("over", "crashed"):
                break
            if r.decisions == 0:
                raise ConfigError(f"record: the game waits for an external seat "
                                  f"{list(r.snapshot.awaiting.seats)}; use bot/agent "
                                  f"controllers only")
        glog = s.gamelog()
    finally:
        s.close()
    if glog.error:
        raise ConfigError(f"record: the game crashed: {glog.error}")
    stored, snaps = rebuild(gm, glog, game_cfg)
    return _write(root, gm.name, name, stored, snaps)


def _write(root: str | Path, game: str, name: str, stored: Mapping[str, Any],
           snaps: Mapping[str, Any]) -> tuple[Path, Path]:
    lp, sp = fixture_paths(root, game, name)
    lp.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(lp, _dump_by_ply(dict(stored)))
    atomic_write_text(sp, _dump_by_ply({**snaps, "name": name}))
    return lp, sp


def _dump_by_ply(obj: Mapping[str, Any]) -> str:
    """JSON with sorted keys, one top-level key per line and one 'plies'
    entry per line (diff-friendly; json.loads reads it back unchanged)."""
    def one(v: Any) -> str:
        return json.dumps(to_jsonable(v), sort_keys=True, separators=(",", ":"),
                          allow_nan=False)
    lines = []
    for k in sorted(obj):
        if k == "plies":
            rows = ",\n  ".join(one(p) for p in obj[k])
            lines.append(f' "plies": [\n  {rows}\n ]' if rows else ' "plies": []')
        else:
            lines.append(f" {json.dumps(k)}: {one(obj[k])}")
    return "{\n" + ",\n".join(lines) + "\n}\n"


# ---------------------------------------------------------------- verify
def _diff(exp: Any, got: Any, path: str, out: dict[str, tuple[Any, Any]]) -> None:
    if len(out) >= MAX_DIFFS:
        return
    if isinstance(exp, Mapping) and isinstance(got, Mapping):
        for k in sorted(set(exp) | set(got), key=str):
            _diff(exp.get(k, "<missing>"), got.get(k, "<missing>"),
                  f"{path}.{k}" if path else str(k), out)
    elif isinstance(exp, list) and isinstance(got, list) and len(exp) == len(got):
        for i, (a, b) in enumerate(zip(exp, got)):
            _diff(a, b, f"{path}[{i}]", out)
    elif canonical_json(exp) != canonical_json(got):
        out[path or "<root>"] = (_short(exp), _short(got))


def _short(v: Any) -> Any:
    s = canonical_json(v)
    return v if len(s) <= 200 else s[:197] + "..."


def _first_log_mismatch(want: Mapping[str, Any], got: Mapping[str, Any]
                        ) -> tuple[int | None, dict]:
    wp, gp = list(want.get("plies", ())), list(got.get("plies", ()))
    for i in range(max(len(wp), len(gp))):
        a = wp[i] if i < len(wp) else "<missing>"
        b = gp[i] if i < len(gp) else "<missing>"
        out: dict[str, tuple[Any, Any]] = {}
        _diff(a, b, "", out)
        if out:
            return i, out
    out = {}
    _diff({k: v for k, v in want.items() if k != "plies"},
          {k: v for k, v in got.items() if k != "plies"}, "", out)
    return None, out


def verify(gm: GameModule, name: str, *, root: str | Path = DEFAULT_ROOT,
           update: bool = False, game_cfg: Any = None) -> FixtureReport:
    """Check one fixture (module doc). update=True rewrites it when it
    fails (report.updated)."""
    lp, sp = fixture_paths(root, gm.name, name)
    rep = FixtureReport(name=name, game=gm.name, ok=False)
    if not lp.is_file() or not sp.is_file():
        rep.stage, rep.message = "missing", f"no fixture {lp} / {sp}"
        return rep
    stored = read_json(lp)
    want_snaps = read_json(sp)
    glog = GameLog.from_json(stored)
    lr = verify_replay(gm, glog, game_cfg=game_cfg)
    if not lr.ok:
        rep.stage, rep.ply, rep.fields = "replay", lr.ply, dict(lr.fields)
        rep.message = f"{lr.error}: {lr.message}"
    else:
        try:
            got_log, got_snaps = rebuild(gm, glog, game_cfg)
        except BgrlError as e:
            rep.stage, rep.message = "replay", f"{type(e).__name__}: {e}"
            return rep
        ply, diffs = _first_log_mismatch(strip_gamelog(stored), got_log)
        if diffs:
            rep.stage, rep.ply, rep.fields = "gamelog", ply, diffs
            rep.message = "the GameLog rebuilt from the stored moves differs"
        else:
            _compare_snapshots(want_snaps, got_snaps, rep)
    if rep.stage is None:
        rep.ok = True
        return rep
    if update:
        try:
            got_log, got_snaps = rebuild(gm, glog, game_cfg)
        except BgrlError as e:
            raise ConfigError(f"fixture {gm.name}/{name} cannot be updated (its moves no "
                              f"longer replay: {e}); re-record it") from e
        _write(root, gm.name, name, got_log, got_snaps)
        rep.updated = True
    return rep


def _compare_snapshots(want: Mapping[str, Any], got: Mapping[str, Any],
                       rep: FixtureReport) -> None:
    wp, gp = expand_snapshots(want), expand_snapshots(got)
    if len(wp) != len(gp):
        rep.stage, rep.fields = "snapshots", {"plies": (len(wp), len(gp))}
        rep.message = "snapshot count differs"
        return
    principals = list(got.get("principals", ()))
    if list(want.get("principals", ())) != principals:
        rep.stage = "snapshots"
        rep.fields = {"principals": (want.get("principals"), principals)}
        rep.message = "principal list differs"
        return
    for a, b in zip(wp, gp):
        for name in principals:
            out: dict[str, tuple[Any, Any]] = {}
            _diff(a.get(name), b.get(name), "", out)
            if out:
                rep.stage, rep.ply, rep.principal, rep.fields = "snapshots", b["ply"], name, out
                rep.message = f"snapshot of {name} at ply {b['ply']} differs"
                return


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bgrl-fixture", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="play a game and write a fixture")
    r.add_argument("--game", required=True, help="module:GAME")
    r.add_argument("--controllers", required=True,
                   help="slot controllers, comma separated (e.g. bot:random,bot:random)")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--name", required=True)
    g = r.add_mutually_exclusive_group()
    g.add_argument("--spec", help="spec JSON")
    g.add_argument("--preset", help="spec preset name")
    r.add_argument("--root", default=str(DEFAULT_ROOT))
    v = sub.add_parser("verify", help="check fixtures against the current code")
    w = v.add_mutually_exclusive_group(required=True)
    w.add_argument("--name")
    w.add_argument("--all", action="store_true")
    v.add_argument("--game", help="module:GAME (default: each fixture's GameLog game path)")
    v.add_argument("--update", action="store_true", help="rewrite the failing fixtures")
    v.add_argument("--root", default=str(DEFAULT_ROOT))
    return ap


def _game_of(root: Path, gname: str, name: str) -> GameModule:
    lp, _ = fixture_paths(root, gname, name)
    return load_game(str(read_json(lp)["game"]))


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "record":
            gm = load_game(args.game)
            spec = None if args.spec is None else json.loads(args.spec)
            lp, sp = record(gm, controllers=[c for c in args.controllers.split(",") if c],
                            seed=args.seed, name=args.name, root=args.root, spec=spec,
                            preset=args.preset, game=args.game)
            sys.stdout.write(f"recorded {lp} + {sp.name}\n")
            return 0
        root = Path(args.root)
        gm_given = load_game(args.game) if args.game else None
        if args.all:
            todo = list_fixtures(root, None if gm_given is None else gm_given.name)
        else:
            todo = [(g, n) for g, n in list_fixtures(root) if n == args.name
                    and (gm_given is None or g == gm_given.name)]
            if not todo:
                raise ConfigError(f"no fixture named {args.name!r} under {root}")
        if not todo:
            raise ConfigError(f"no fixtures under {root}")
        reports = []
        for gname, name in todo:
            gm = gm_given or _game_of(root, gname, name)
            reports.append(verify(gm, name, root=root, update=args.update))
    except (BgrlError, json.JSONDecodeError) as e:
        sys.stderr.write(f"bgrl-fixture: {type(e).__name__}: {e}\n")
        return 1
    bad = [r for r in reports if not r.ok and not r.updated]
    for r in reports:
        state = "ok" if r.ok else ("UPDATED" if r.updated else "FAILED")
        where = "" if r.ok else f" [{r.stage} ply {r.ply}" + \
            (f" {r.principal}" if r.principal else "") + f"] {r.message}"
        sys.stderr.write(f"{r.game}/{r.name}: {state}{where}\n")
    if bad:
        sys.stdout.write(json.dumps([r.to_json() for r in bad], indent=1) + "\n")
        return 2
    return 0


__all__ = ["FixtureReport", "record", "verify", "rebuild", "list_fixtures", "fixture_paths",
           "strip_gamelog", "strip_snapshot", "build_parser", "main", "DEFAULT_ROOT"]

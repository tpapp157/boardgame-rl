"""Replay links: crash dumps, abandoned and truncated self-play games -> the
bgrl-replay command to copy.

Sources (all read-only, inside the run dir):
  crash_logs/crash_<round>_<game_idx>_<when>.json    "bgrl.crash/1" dumps: each
                                     carries its own GameLog, so it always
                                     replays (other files there -- learner NaN
                                     dumps -- are not games and are skipped)
  experience/shard_<round>.summary.json   per round: games, abandoned,
                                     trunc_by_reason (shares of games)
  experience/shard_<round>.bgrl.gz   the games themselves; gone once pruned

A truncated game is replayed from its shard by record index. Finding the
indices means reading the whole shard (it can be hundreds of MB), so it is
never done in a request: `bgrl-dash replays RUN --round R` scans one shard
on the CPU and caches the indices in derived/runs/<run>/replays.json; the
panel then lists one command per game. A round whose shard was pruned is
listed greyed ("shard pruned"); so is an abandoned game without a dump.

bgrl-serve is not linked: it has no way to open a given log from a URL.
Torch-free.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any, Callable, Mapping

from bgrl.core.errors import BgrlError
from bgrl.core.io import atomic_write_json, ensure_dir, read_json
from bgrl.dash import helptext

CACHE_FILE = "replays.json"
MAX_CRASHES = 50                   # newest dumps listed
MAX_GAMES_PER_ROUND = 10           # truncated games listed per scanned round
MAX_ROUNDS = 30                    # rounds with truncated games listed (newest)
_CRASH = re.compile(r"^crash_(-?\d+)_(\d+)_[0-9_]+(?:_\d+)?\.json$")
_SUMMARY = re.compile(r"^shard_(\d{6})\.summary\.json$")


def _q(p: Any) -> str:
    """A path for a POSIX shell (Git Bash): forward slashes, quoted."""
    return shlex.quote(str(p).replace("\\", "/"))


def replay_command(game: str, *, crash: Path | None = None, shard: Path | None = None,
                   game_idx: int | None = None, out: str = "replay_out") -> str:
    src = f"--crash {_q(crash)}" if crash is not None else \
        f"--shard {_q(shard)} --game-idx {int(game_idx or 0)}"
    return f"bgrl-replay --game {shlex.quote(game)} {src} --out {_q(out)}"


def _crash_entry(p: Path, game: str) -> dict[str, Any]:
    m = _CRASH.match(p.name)
    rnd, idx = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    e: dict[str, Any] = {"kind": "crash", "file": p.name, "path": str(p), "round": rnd,
                         "game_idx": idx, "present": True, "error": "", "error_type": ""}
    try:
        d = read_json(p)
        err = d.get("error") or {}
        e.update({"error_type": str(err.get("type") or ""),
                  "error": str(err.get("message") or "")[:300],
                  "crash_kind": d.get("kind"), "phase": d.get("phase"),
                  "turn": d.get("turn"), "game_idx": d.get("game_idx", idx)})
    except (OSError, ValueError) as exc:
        e.update({"present": False, "why": f"unreadable dump: {exc}"})
    e["command"] = replay_command(game, crash=p, out=f"replay_{p.stem}") if e["present"] else None
    return e


def _summaries(exp: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    if not exp.is_dir():
        return out
    for p in exp.iterdir():
        m = _SUMMARY.match(p.name)
        if not m:
            continue
        try:
            out[int(m.group(1))] = read_json(p)
        except (OSError, ValueError):
            continue
    return out


def cache_path(store: Any, run: str) -> Path:
    return Path(store.run_derived(run)) / CACHE_FILE


def read_cache(path: Path) -> dict[str, Any]:
    try:
        d = read_json(path)
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def listing(run_path: str | Path, game: str, *, run: str, pkg: str,
            cache: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The run's replayable games: {crashes, abandoned_missing, truncated,
    help}. Every entry has 'present' (False -> greyed, with 'why') and,
    when present, the 'command' to copy."""
    rp = Path(run_path)
    crash_dir, exp = rp / "crash_logs", rp / "experience"
    dumps = sorted((p for p in crash_dir.glob("crash_*.json")), key=lambda p: p.name) \
        if crash_dir.is_dir() else []
    crashes = [_crash_entry(p, game) for p in dumps[-MAX_CRASHES:]][::-1]
    dumps_per_round: dict[int, int] = {}
    for p in dumps:
        m = _CRASH.match(p.name)
        if m:
            dumps_per_round[int(m.group(1))] = dumps_per_round.get(int(m.group(1)), 0) + 1
    sums = _summaries(exp)
    missing, trunc = [], []
    scanned = (cache or {}).get("rounds") or {}
    for rnd in sorted(sums, reverse=True):
        s = sums[rnd]
        games = int(s.get("games") or 0)
        ab = int(s.get("abandoned") or 0)
        if ab > dumps_per_round.get(rnd, 0):
            missing.append({"kind": "abandoned", "round": rnd, "n": ab - dumps_per_round.get(rnd, 0),
                            "present": False,
                            "why": "no crash dump (the run had no crash dir, or it was removed)"})
        tb = s.get("trunc_by_reason") or {}
        n = int(round(sum(float(v or 0.0) for v in tb.values()) * games)) if games else 0
        if n <= 0 or len(trunc) >= MAX_ROUNDS:
            continue
        shard = exp / str(s.get("shard") or f"shard_{rnd:06d}.bgrl.gz")
        e: dict[str, Any] = {"kind": "truncated", "round": rnd, "n": n, "games": games,
                             "reasons": {k: int(round(float(v or 0.0) * games))
                                         for k, v in sorted(tb.items())},
                             "shard": shard.name, "present": shard.is_file(), "items": []}
        if not e["present"]:
            e["why"] = "shard pruned: these games can no longer be replayed"
        else:
            sc = scanned.get(str(rnd))
            st = shard.stat()
            if sc and sc.get("size") == st.st_size and sc.get("mtime_ns") == st.st_mtime_ns:
                e["scanned"] = True
                e["items"] = [{"game_idx": int(g["game_idx"]), "reason": g.get("reason"),
                               "command": replay_command(game, shard=shard,
                                                         game_idx=int(g["game_idx"]),
                                                         out=f"replay_r{rnd}_g{g['game_idx']}")}
                              for g in sc.get("games", [])[:MAX_GAMES_PER_ROUND]]
                e["more"] = max(0, len(sc.get("games", [])) - MAX_GAMES_PER_ROUND)
            else:
                e["scanned"] = False
                e["scan_command"] = f"bgrl-dash replays {shlex.quote(run)} --game {pkg} " \
                                    f"--round {rnd}"
        trunc.append(e)
    return {"crashes": crashes, "abandoned_missing": missing, "truncated": trunc,
            "n_crashes": len(dumps), "help": HELP}


HELP = helptext.ui("run.replays")                # text: bgrl.dash.helptext


def scan_round(run_path: str | Path, rnd: int, cache_file: Path, *,
               progress: Callable[[int], None] | None = None) -> dict[str, Any]:
    """Read one shard and cache the record indices of its unfinished games
    (truncated, or not finished). Returns the cached round entry."""
    from bgrl.core.records import ShardReader, shard_path
    exp = Path(run_path) / "experience"
    p = shard_path(exp, int(rnd))
    if not p.is_file():
        raise BgrlError(f"no shard for round {rnd} ({p.name}): pruned or never written")
    st = p.stat()
    games = []
    for i, rec in enumerate(ShardReader(p)):
        m = rec["meta"]
        if m.get("truncated") or not m.get("finished"):
            games.append({"game_idx": i, "reason": m.get("truncation_reason") or "unfinished"})
        if progress is not None and i % 500 == 0:
            progress(i)
    cache = read_cache(cache_file)
    rounds = cache.setdefault("rounds", {})
    rounds[str(int(rnd))] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "games": games}
    ensure_dir(cache_file.parent)
    atomic_write_json(cache_file, cache)
    return rounds[str(int(rnd))]


__all__ = ["listing", "scan_round", "replay_command", "cache_path", "read_cache",
           "CACHE_FILE", "HELP"]

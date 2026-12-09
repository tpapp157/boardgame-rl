"""bgrl-agent-check <cmd...>: protocol v1 conformance of an agent program.

Checks, against Goofspiel (2 players, 4 cards by default):
  handshake   hello -> hello with protocol 1, name and forms
  games       3 games against a random mover, every reply a legal move
  timeout     one decide with deadline_ms=1; the agent must survive it and
              answer the next decide (its late reply is dropped as stale)
  stale       a decide the framework abandons before the reply, then a new
              one: the old reply is dropped, the new one is matched
  rewind      2 plies, rewind to ply 0, a decide at ply 0 is answered
Prints a PASS/FAIL table; exit 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TextIO

import numpy as np

from bgrl.core.errors import BgrlError
from bgrl.play.external import ExternalDispatcher, ExternalGame, resolve_reply

DEFAULT_GAME = "bgrl.games.goofspiel:GOOFSPIEL"
DEFAULT_SPEC = {"num_players": 2, "n_cards": 4}


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


class _Fail(Exception):
    pass


def _reply(game: ExternalGame, state: Any, seat: int, ply: int, deadline_s: float) -> Any:
    fut, views, _ = game.decide(state, seat, ply=ply, deadline_s=deadline_s)
    reply = fut.result(timeout=deadline_s + 5.0)
    return resolve_reply(game.dispatcher.hooks, state, views, reply, agent=game.proc.name)


def _play(d: ExternalDispatcher, gm: Any, spec: dict, seed: int, agent_seat: int,
          rng: np.random.Generator, deadline_s: float) -> str:
    st = gm.new_state(dict(spec), seed, gm.config_cls())
    g = d.new_game("agent", agent_seat, spec)
    ply = 0
    while not st.is_terminal():
        if int(st.current_player) == agent_seat:
            mv = _reply(g, st, agent_seat, ply, deadline_s)
        else:
            legal = list(st.legal_moves())
            mv = legal[int(rng.integers(len(legal)))]
        st.apply(mv)
        ply += 1
    rets = {k: [float(x) for x in v] for k, v in (st.returns() or {}).items()}
    g.end({"returns": rets, "raw_outcome": None, "reason": "terminal"})
    return f"{ply} plies, returns {rets.get(gm.primary_stream)}"


def run_checks(cmd: Sequence[str], *, game: str = DEFAULT_GAME,
               spec: dict | None = None, games: int = 3, deadline_s: float = 10.0,
               startup_s: float = 10.0, log_dir: str | None = None,
               seed: int = 0) -> list[Check]:
    """Run every check; never raises for agent misbehaviour."""
    from bgrl.core.game import load_game

    gm = load_game(game)
    spec = dict(DEFAULT_SPEC if spec is None else spec)
    rng = np.random.default_rng(seed)
    results: list[Check] = []
    tmp = None
    if log_dir is None:
        tmp = tempfile.TemporaryDirectory(prefix="bgrl-agent-check-")
        log_dir = tmp.name
    d = ExternalDispatcher(gm, {"agent": {"cmd": list(cmd)}}, spec=spec, log_dir=log_dir,
                           startup_s=startup_s, decide_s=deadline_s,
                           pool_kw={"max_restarts": 0})

    def check(name: str, fn: Callable[[], str]) -> bool:
        try:
            results.append(Check(name, True, fn()))
            return True
        except (BgrlError, _Fail, TimeoutError, OSError, ValueError, KeyError) as exc:
            results.append(Check(name, False, f"{type(exc).__name__}: {exc}"))
            return False

    def handshake() -> str:
        proc = d.pool("agent").acquire()
        info = proc.info
        if not info.get("name"):
            raise _Fail("hello has no name")
        return f"{info['name']} v{info['version']} forms={info['forms']} " \
               f"multi_game={info['multi_game']} wants_observe={info['wants_observe']}"

    def play_games() -> str:
        out = [_play(d, gm, spec, seed + i, i % 2, rng, deadline_s) for i in range(games)]
        return f"{games} games: " + "; ".join(out)

    def timeout_probe() -> str:
        st = gm.new_state(dict(spec), seed + 100, gm.config_cls())
        g = d.new_game("agent", 0, spec)
        fut, _, _ = g.decide(st, 0, ply=0, deadline_s=0.001)
        try:
            fut.result(timeout=deadline_s + 5.0)
            first = "answered within the 1 ms deadline (+ grace)"
        except BgrlError as exc:
            first = f"timed out as expected ({exc.context.get('failure')})"
        mv = _reply(g, st, 0, 0, deadline_s)
        g.end({"reason": "probe"})
        if not g.proc.alive:
            raise _Fail("agent died after the timeout probe")
        return f"{first}; next decide answered ({mv!r})"

    def stale_probe() -> str:
        st = gm.new_state(dict(spec), seed + 200, gm.config_cls())
        g = d.new_game("agent", 0, spec)
        proc = g.proc
        before = proc.counts["stale"]
        _, _, rid = g.decide(st, 0, ply=0, deadline_s=deadline_s)
        proc.cancel(g.game_id, rid)                 # the framework gives up on it
        mv = _reply(g, st, 0, 0, deadline_s)
        t_end = time.monotonic() + 2.0
        while proc.counts["stale"] == before and time.monotonic() < t_end:
            time.sleep(0.01)
        g.end({"reason": "probe"})
        if proc.counts["stale"] == before:
            raise _Fail("the abandoned request was never answered")
        return f"stale reply dropped; new request matched ({mv!r})"

    def rewind_probe() -> str:
        st = gm.new_state(dict(spec), seed + 300, gm.config_cls())
        g = d.new_game("agent", 0, spec)
        st0 = st.clone()
        for ply in range(2):
            seat = int(st.current_player)
            if seat == 0:
                mv = _reply(g, st, 0, ply, deadline_s)
            else:
                mv = list(st.legal_moves())[0]
            st.apply(mv)
        g.rewind(0)
        mv = _reply(g, st0, int(st0.current_player), 0, deadline_s)
        g.end({"reason": "probe"})
        return f"answered at ply 0 after rewind ({mv!r})"

    try:
        if check("handshake", handshake):
            check("games", play_games)
            check("timeout", timeout_probe)
            check("stale", stale_probe)
            check("rewind", rewind_probe)
    finally:
        d.close()
        if tmp is not None:
            tmp.cleanup()
    return results


def format_table(results: Sequence[Check]) -> str:
    w = max([len(r.name) for r in results] + [5])
    lines = [f"{'check'.ljust(w)}  result  detail", f"{'-' * w}  ------  ------"]
    for r in results:
        lines.append(f"{r.name.ljust(w)}  {'PASS' if r.ok else 'FAIL':6}  {r.detail}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, out: TextIO | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bgrl-agent-check",
                                 description="protocol v1 conformance of an agent program")
    ap.add_argument("--game", default=DEFAULT_GAME)
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--deadline-s", type=float, default=10.0)
    ap.add_argument("--log-dir", default=None, help="agent stderr logs (default: a temp dir)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="the agent command line")
    a = ap.parse_args(argv)
    cmd = list(a.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("missing the agent command")
    out = out or sys.stdout
    spec = DEFAULT_SPEC if a.game == DEFAULT_GAME else {}
    results = run_checks(cmd, game=a.game, spec=spec, games=a.games, deadline_s=a.deadline_s,
                         log_dir=a.log_dir)
    out.write(format_table(results) + "\n")
    ok = all(r.ok for r in results) and len(results) == 5
    out.write(("PASS" if ok else "FAIL") + "\n")
    out.flush()
    return 0 if ok else 1


__all__ = ["Check", "run_checks", "format_table", "main"]


if __name__ == "__main__":
    sys.exit(main())

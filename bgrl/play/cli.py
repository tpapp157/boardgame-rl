"""`bgrl-play`: play a game in the terminal.

  bgrl-play --game mod:GAME [--preset NAME | --spec JSON] [--seed N]
            [--seat 0 | --seats 0,2] [--vs AGENT ...] [--mode normal|diagnostic]
            [--local | --url URL] [--json] [--token T] [--session SID]
            [--runs-root PATH] [--no-autostep] [--exit-on-error] [COMMAND ...]

With no COMMAND the `play` loop reads commands from stdin (a terminal or a
script). A COMMAND on the command line runs once and exits with its code.
Commands mirror the session methods:

  state | view | legal | text            show the position (text / view JSON /
                                         numbered legal moves)
  move <id | notation | json | prefix>   play a move ('m3', 'bid 4', '4', ...)
  withdraw [seat]                        take back a simultaneous-round submission
  query [<name> <anchor> [ctx-json]]     list the game's queries / run one
  ai step [n] | ai turn                  step the agent seats (manual playback)
  macro <anchor> [k]                     list macros ending on an anchor / apply #k
  pick <group> <member> ...              a set selection (one ply per member + done)
  undo | resign | branch <ply> | variation <n>  (n from history variations)
  history [list | at <ply> | variations]
  save [name] | load <name> [--ply K] | saves
  diag                                   toggle diagnostic play mode (host)
  set playback manual|auto | set delay_ms N | set reveal | set curtain <seat>
  restart [same]                         new game (same seed: host only)
  help | quit
Any mutating command may end with `@<version>` to pin the snapshot version
(a script's guard; a mismatch is stale_version, exit 2).

Exit codes: 0 ok, 1 usage, 2 stale_version / not_awaited,
3 bad_request / illegal_move / ambiguous_move, 4 not_found,
5 unauthorized, 6 engine_error. In the loop errors are printed and play goes
on, unless --exit-on-error. --local (the default) runs the session
in-process and autosaves it to <runs_root>/sessions/<sid>/ (printed);
--session SID resumes an autosaved local session. --url URL (printed by
bgrl-serve) plays over HTTP: it creates a session as host, or joins
--session SID with --token T.

The local user is the session HOST: it holds the human seats, may load a
save and restart with the same seed, and may reveal (which marks the game
spoiled). Bots: 'bot:random', 'bot:<game bot>', 'bot:greedy1'.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence, TextIO

from bgrl.core.errors import BgrlError
from bgrl.core.game import load_game
from bgrl.play.client import LocalClient
from bgrl.play.manager import AUTOSAVE, SessionManager
from bgrl.play.types import CLI_USAGE_EXIT, Playback, PlayError, SessionSettings, Snapshot

LATER: dict[str, str] = {}
MUTATING = {"move", "ai", "undo", "resign", "branch", "variation", "restart", "set", "diag",
            "macro", "pick", "withdraw"}


class _Parser(argparse.ArgumentParser):
    """Usage errors exit 1, not argparse's 2 (2 = stale_version)."""

    def error(self, message: str) -> None:            # type: ignore[override]
        self.print_usage(sys.stderr)
        self.exit(CLI_USAGE_EXIT, f"{self.prog}: error: {message}\n")


def build_parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="bgrl-play", description="play a bgrl game in the terminal",
                 epilog="commands: see `help` in the loop or the module docstring")
    ap.add_argument("--game", required=True, help="'module:attr' of the GameModule")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--preset", help="a spec preset of the game (hooks.spec_options)")
    g.add_argument("--spec", help="explicit spec JSON")
    ap.add_argument("--seed", type=int, default=None)
    s = ap.add_mutually_exclusive_group()
    s.add_argument("--seat", type=int, default=None, help="the human seat (default 0)")
    s.add_argument("--seats", default=None, help="several human seats, e.g. 0,2 (hot seat)")
    ap.add_argument("--vs", nargs="+", default=["bot:random"],
                    help="controllers of the other seats in seat order (last repeats)")
    ap.add_argument("--mode", choices=("normal", "diagnostic"), default="normal")
    t = ap.add_mutually_exclusive_group()
    t.add_argument("--local", action="store_true", help="in-process session (default)")
    t.add_argument("--url", default=None, help="a bgrl-serve URL (with ?k=secret)")
    ap.add_argument("--token", default=None, help="slot / host token (with --url)")
    ap.add_argument("--json", action="store_true", help="one JSON object per output line")
    ap.add_argument("--session", default=None, help="resume this autosaved local session")
    ap.add_argument("--runs-root", default=None, help="runs root (default $BGRL_RUNS, else runs/ beside the bgrl checkout)")
    ap.add_argument("--no-autostep", action="store_true",
                    help="do not run agent seats automatically after each command")
    ap.add_argument("--exit-on-error", action="store_true",
                    help="stop the loop at the first error with its exit code")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="run one command and exit")
    return ap


# ----------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------
class _Out:
    def __init__(self, stream: TextIO, as_json: bool):
        self.s, self.json = stream, as_json

    def obj(self, d: dict[str, Any]) -> None:
        self.s.write(json.dumps(d, sort_keys=True, default=str) + "\n")
        self.s.flush()

    def text(self, t: str) -> None:
        if not self.json:
            self.s.write(t.rstrip("\n") + "\n")
            self.s.flush()

    def error(self, e: PlayError) -> None:
        if self.json:
            self.obj(e.to_json())
        else:
            self.text(f"error {e.code} (exit {e.cli_exit}): {e.message}")
            cands = e.details.get("candidates") if isinstance(e.details, dict) else None
            if cands:
                self.text(f"  candidates: {', '.join(map(str, cands))}")


def _legal_lines(snap: Snapshot) -> list[str]:
    out, group = [], None
    for v in snap.legal:
        if v.group and v.group != group:
            group = v.group
            out.append(f"  {group}:")
        note = f" ({v.notation})" if v.notation and v.notation != v.label else ""
        out.append(f"{'    ' if v.group else '  '}[{v.id}] {v.label}{note}")
    return out or ["  (no legal moves for you now)"]


# ----------------------------------------------------------------------------
# the command interpreter
# ----------------------------------------------------------------------------
class Shell:
    """Executes command lines against a client; prints through _Out."""

    def __init__(self, client: LocalClient, out: _Out, *, autostep: bool = True,
                 autosave_path: Path | None = None):
        self.c = client
        self.out = out
        self.autostep = autostep
        self.autosave_path = autosave_path
        self.done = False
        self._announced_over = False

    # ---- helpers ------------------------------------------------------------
    def show(self, snap: Snapshot | None = None) -> None:
        if self.out.json:
            snap = snap or self.c.state()
            self.out.obj({"snapshot": snap.to_json()})
        else:
            obs = self.c.observe(("json", "text"))
            self.out.text(obs.forms.get("text", ""))
            snap = obs.snapshot
        self._maybe_over(snap)

    def _maybe_over(self, snap: Snapshot) -> None:
        if snap.over is None:
            self._announced_over = False
            return
        if self._announced_over:
            return
        self._announced_over = True
        o = snap.over
        res = {k: list(v) for k, v in o.returns.items()}
        if self.out.json:
            self.out.obj({"over": o.to_json(), "gamelog": str(self.autosave_path)})
        else:
            self.out.text(f"GAME OVER ({o.reason}): returns {res}, ranking {list(o.ranking)}")
            if self.autosave_path is not None:
                self.out.text(f"GameLog saved: {self.autosave_path}")

    def _agents(self) -> None:
        if not self.autostep:
            return
        snap = self.c.state()
        if snap.awaiting.kind == "agent" and snap.playback.mode == "manual":
            self.c.ai(None)

    # ---- dispatch -------------------------------------------------------------
    def run_line(self, line: str) -> None:
        line = line.strip()
        if not line or line.startswith("#"):
            return
        head, _, rest = line.partition(" ")
        cmd, rest = head.lower(), rest.strip()
        version = None
        toks = rest.split()
        if cmd in MUTATING and toks and toks[-1].startswith("@"):
            try:
                version = int(toks[-1][1:])
            except ValueError:
                raise PlayError("bad_request", f"bad version pin {toks[-1]!r}",
                                {"field": "version"}) from None
            rest = rest[: rest.rfind(toks[-1])].strip()
        fn = getattr(self, f"cmd_{cmd}", None)
        if cmd in LATER:
            raise PlayError("bad_request", f"{cmd!r} is not available yet ({LATER[cmd]})",
                            {"field": "command"})
        if fn is None:
            raise PlayError("bad_request", f"unknown command {cmd!r} (try 'help')",
                            {"field": "command"})
        fn(rest, version)

    # ---- reads ------------------------------------------------------------------
    def cmd_state(self, rest: str, version: int | None) -> None:
        self.show()

    cmd_text = cmd_state

    def cmd_view(self, rest: str, version: int | None) -> None:
        snap = self.c.state()
        if self.out.json:
            self.out.obj({"view": snap.view})
        else:
            self.out.text(json.dumps(snap.view, indent=1, sort_keys=True, default=str))

    def cmd_legal(self, rest: str, version: int | None) -> None:
        snap = self.c.state()
        if self.out.json:
            self.out.obj({"legal": [v.to_json() for v in snap.legal],
                          "version": snap.version})
        else:
            self.out.text("\n".join(_legal_lines(snap)))

    def cmd_history(self, rest: str, version: int | None) -> None:
        sub = rest.split()
        h = self.c.history()
        if sub and sub[0] == "at":
            if len(sub) < 2 or not sub[1].isdigit():
                raise PlayError("bad_request", "usage: history at <ply>", {"field": "ply"})
            obs = self.c.observe(("json", "text"), at_ply=int(sub[1]))
            if self.out.json:
                self.out.obj({"snapshot": obs.snapshot.to_json()})
            else:
                self.out.text(obs.forms.get("text", ""))
            return
        if sub and sub[0] == "variations":
            data: Any = h["variations"]
            if self.out.json:
                self.out.obj({"variations": data})
            else:
                self.out.text("\n".join(f"  #{n} at ply {v['at_ply']}: {v['length']} plies"
                                        f"{'  (nested)' if len(v.get('path', ())) > 1 else ''}"
                                        for n, v in enumerate(data)) or "  (no variations)")
            return
        if self.out.json:
            self.out.obj({"history": h})
        else:
            lines = [f"  {r['ply']:>4}  P{r['seat'] if r['seat'] is not None else '-'}  "
                     f"{r['label']}{'  [blocks undo]' if r['blocks_undo'] else ''}"
                     for r in h["plies"]]
            self.out.text("\n".join(lines) or "  (no plies yet)")

    def cmd_saves(self, rest: str, version: int | None) -> None:
        names = self.c.saves()
        if self.out.json:
            self.out.obj({"saves": names})
        else:
            self.out.text("\n".join(f"  {n}" for n in names) or "  (no saves)")

    def cmd_help(self, rest: str, version: int | None) -> None:
        self.out.text(__doc__.split("Commands mirror the session methods:")[1]
                      .split("Exit codes")[0])

    def cmd_quit(self, rest: str, version: int | None) -> None:
        self.done = True

    cmd_exit = cmd_quit

    # ---- mutators ---------------------------------------------------------------
    def _after(self, snap: Snapshot | None = None) -> None:
        self._agents()
        self.show()

    def cmd_move(self, rest: str, version: int | None) -> None:
        if not rest:
            raise PlayError("bad_request", "usage: move <id | notation | json | label>",
                            {"field": "move_ref"})
        self.c.move(rest, version)
        self._after()

    def cmd_query(self, rest: str, version: int | None) -> None:
        """query: list the game's queries; query <name> <anchor> [ctx]: run
        one and print its text and overlay."""
        sub = rest.split(None, 2)
        if not sub:
            qs = self.c.queries()
            if self.out.json:
                self.out.obj({"queries": qs})
            else:
                self.out.text("\n".join(f"  {q['name']} ({q['on']} on {q['anchor_prefix']}*)"
                                        for q in qs) or "  (no queries)")
            return
        if len(sub) < 2:
            raise PlayError("bad_request", "usage: query [<name> <anchor> [ctx-json]]",
                            {"field": "query"})
        r = self.c.query(sub[0], sub[1], sub[2] if len(sub) > 2 else None)
        if self.out.json:
            self.out.obj({"query": r})
        else:
            ov = r["overlay"]
            marks = ", ".join(f"{a}={st}" for a, st in sorted(ov["highlight"].items()))
            badges = ", ".join(f"{a}:{t}" for a, t in sorted(ov["badges"].items()))
            self.out.text(f"{r['name']} {r['anchor']}: {r['text']}"
                          + (f"\n  highlight: {marks}" if marks else "")
                          + (f"\n  badges: {badges}" if badges else ""))

    def cmd_withdraw(self, rest: str, version: int | None) -> None:
        """withdraw [seat]: take back a buffered simultaneous submission."""
        sub = rest.split()
        if len(sub) > 1 or (sub and not sub[0].isdigit()):
            raise PlayError("bad_request", "usage: withdraw [seat]", {"field": "seat"})
        self.c.withdraw(int(sub[0]) if sub else None, version)
        self.show()

    def cmd_macro(self, rest: str, version: int | None) -> None:
        """macro <anchor> lists the macros ending on <anchor>; macro <anchor>
        <k> applies the k-th (1-based)."""
        sub = rest.split()
        if not sub or len(sub) > 2 or (len(sub) == 2 and not sub[1].isdigit()):
            raise PlayError("bad_request", "usage: macro <anchor> [k]", {"field": "macro"})
        ms = self.c.macros(sub[0])
        if len(sub) == 1:
            if self.out.json:
                self.out.obj({"macros": ms})
            else:
                self.out.text("\n".join(f"  [{i + 1}] {m['label']}  ({m['cost']} plies)"
                                        for i, m in enumerate(ms)) or "  (no macros)")
            return
        k = int(sub[1])
        if not 1 <= k <= len(ms):
            raise PlayError("bad_request", f"macro {k} out of range (1..{len(ms)})",
                            {"field": "macro"})
        r = self.c.macro(ms[k - 1]["id"], version)
        if not self.out.json:
            self.out.text(f"macro applied {r['applied']}/{r['total']} plies "
                          f"(stopped: {r['stopped']})")
        self._after()

    def cmd_pick(self, rest: str, version: int | None) -> None:
        """pick <group> <member> ...: a set selection (members as JSON
        values, e.g. 3 or "R")."""
        sub = rest.split()
        if not sub:
            raise PlayError("bad_request", "usage: pick <group> <member> ...", {"field": "pick"})
        members = []
        for t in sub[1:]:
            try:
                members.append(json.loads(t))
            except ValueError:
                members.append(t)
        self.c.select(sub[0], members, version)
        self._after()

    def cmd_ai(self, rest: str, version: int | None) -> None:
        sub = rest.split()
        if not sub or sub[0] not in ("step", "turn"):
            raise PlayError("bad_request", "usage: ai step [n] | ai turn", {"field": "ai"})
        if sub[0] == "turn":
            r = self.c.ai(None, version)
        else:
            n = int(sub[1]) if len(sub) > 1 and sub[1].isdigit() else 1
            r = self.c.ai(n, version)
        if not self.out.json:
            self.out.text(f"agents made {r.decisions} decision(s) (stopped: {r.stopped})")
        self.show(r.snapshot)

    def cmd_undo(self, rest: str, version: int | None) -> None:
        self.c.undo(version)
        self.show()

    def cmd_resign(self, rest: str, version: int | None) -> None:
        self.c.resign(version)
        self.show()

    def cmd_branch(self, rest: str, version: int | None) -> None:
        if not rest.isdigit():
            raise PlayError("bad_request", "usage: branch <ply>", {"field": "ply"})
        self.c.branch(int(rest), version)
        self._after()

    def cmd_variation(self, rest: str, version: int | None) -> None:
        """variation <n>: switch to the n-th entry of 'history variations'."""
        if not rest.strip().isdigit():
            raise PlayError("bad_request", "usage: variation <n> (see history variations)",
                            {"field": "path"})
        vs = self.c.history()["variations"]
        n = int(rest)
        if not 0 <= n < len(vs):
            raise PlayError("not_found", f"no variation #{n} ({len(vs)} listed)",
                            {"what": "variation"})
        self.c.switch_variation(vs[n]["path"], version)
        self._after()

    def cmd_restart(self, rest: str, version: int | None) -> None:
        self.c.restart(rest.strip() == "same", version)
        self._after()

    def cmd_diag(self, rest: str, version: int | None) -> None:
        cur = self.c.state().play_mode
        self.c.set(version, play_mode="normal" if cur == "diagnostic" else "diagnostic")
        self.show()

    def cmd_set(self, rest: str, version: int | None) -> None:
        sub = rest.split()
        if not sub:
            raise PlayError("bad_request", "usage: set playback|delay_ms|reveal|curtain ...",
                            {"field": "set"})
        key, vals = sub[0], sub[1:]
        if key == "playback" and vals:
            self.c.set(version, playback=vals[0])
        elif key == "delay_ms" and vals and vals[0].isdigit():
            self.c.set(version, playback={"delay_ms": int(vals[0])})
        elif key == "reveal":
            self.c.set(version, reveal=True)
        elif key == "curtain" and vals and vals[0].isdigit():
            self.c.set(version, curtain_confirm=int(vals[0]))
        else:
            raise PlayError("bad_request", f"cannot set {rest!r}", {"field": "set"})
        self._after()

    def cmd_save(self, rest: str, version: int | None) -> None:
        name = rest.split()[0] if rest else f"ply{self.c.state().head_ply:04d}"
        path = self.c.save(name)
        if self.out.json:
            self.out.obj({"saved": str(path), "name": name})
        else:
            self.out.text(f"saved {name}: {path}")

    def cmd_load(self, rest: str, version: int | None) -> None:
        sub = rest.split()
        if not sub:
            raise PlayError("bad_request", "usage: load <name> [--ply K]", {"field": "name"})
        ply = None
        if "--ply" in sub:
            i = sub.index("--ply")
            if i + 1 >= len(sub) or not sub[i + 1].isdigit():
                raise PlayError("bad_request", "usage: load <name> [--ply K]", {"field": "ply"})
            ply = int(sub[i + 1])
        self.c.load(sub[0], ply)
        self._after()


# ----------------------------------------------------------------------------
# session setup
# ----------------------------------------------------------------------------
def _slots(n: int, human: list[int], vs: Sequence[str]) -> tuple[str, ...]:
    others, k, out = list(vs) or ["bot:random"], 0, []
    for s in range(n):
        if s in human:
            out.append("external:human")
        else:
            out.append(others[min(k, len(others) - 1)])
            k += 1
    return tuple(out)


def open_local(a: argparse.Namespace) -> tuple[LocalClient, SessionManager, str]:
    gm = load_game(a.game)
    mgr = SessionManager(gm, game=a.game, runs_root=a.runs_root, reaper_interval_s=None,
                         resume=a.session is not None)
    if a.session is not None:
        sess = mgr.get(a.session)
        sid = a.session
    else:
        try:
            spec = None if a.spec is None else json.loads(a.spec)
        except json.JSONDecodeError as exc:
            raise PlayError("bad_request", f"--spec is not JSON: {exc}", {"field": "spec"})
        settings = SessionSettings(spec=spec if a.preset is None else None, preset=a.preset,
                                   seed=a.seed, play_mode=a.mode,
                                   playback=Playback("manual", 0))
        n = gm.num_players(mgr.resolve_spec(settings))
        human = ([int(x) for x in a.seats.split(",")] if a.seats
                 else [0 if a.seat is None else int(a.seat)])
        bad = [s for s in human if not 0 <= s < n]
        if bad:
            raise PlayError("bad_request", f"seat(s) {bad} out of [0, {n})", {"field": "seat"})
        settings = SessionSettings(spec=settings.spec, preset=a.preset, seed=a.seed,
                                   slots=_slots(n, human, a.vs), play_mode=a.mode,
                                   playback=Playback("manual", 0))
        created = mgr.create(settings)
        sess, sid = created.session, created.sid
    return LocalClient(sess, sess.host, mgr.session_dir(sid)), mgr, sid


def open_remote(a: argparse.Namespace) -> tuple[Any, str]:
    """--url URL: join --session SID with --token, or create a session on
    the server as its host (same seating rules as --local)."""
    from bgrl.play.client import HttpClient, parse_url
    base, secret = parse_url(a.url)
    if not secret:
        raise PlayError("unauthorized", "--url must carry the launch secret (?k=...)", {})
    if a.session is not None:
        c = HttpClient(base, secret, a.session, a.token)
        c.state()
        return c, a.session
    gm = load_game(a.game)
    meta = HttpClient.request(base, secret, "GET", "/api/v1/meta")
    try:
        spec = None if a.spec is None else json.loads(a.spec)
    except json.JSONDecodeError as exc:
        raise PlayError("bad_request", f"--spec is not JSON: {exc}", {"field": "spec"})
    if a.preset is not None:
        presets = (meta.get("spec_options") or {}).get("presets") or {}
        if a.preset not in presets:
            raise PlayError("not_found", f"unknown preset {a.preset!r}", {"what": "preset"})
        n = gm.num_players(dict(presets[a.preset]))
    else:
        n = gm.num_players(dict(spec or {}))
    human = ([int(x) for x in a.seats.split(",")] if a.seats
             else [0 if a.seat is None else int(a.seat)])
    settings = SessionSettings(spec=spec if a.preset is None else None, preset=a.preset,
                               seed=a.seed, slots=_slots(n, human, a.vs), play_mode=a.mode,
                               playback=Playback("manual", 0))
    d = HttpClient.create(base, secret, settings.to_json())
    c = HttpClient(base, secret, d["sid"], d["tokens"]["host"])
    c.state()
    return c, d["sid"]


def main(argv: Sequence[str] | None = None, *, stdin: TextIO | None = None,
         stdout: TextIO | None = None) -> int:
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    a = build_parser().parse_args(argv)
    out = _Out(stdout, a.json)
    mgr = None
    try:
        if a.url is not None:
            client, sid = open_remote(a)
            autosave = None
            if a.json:
                out.obj({"session": sid, "url": client.base, "game": a.game})
            else:
                out.text(f"session {sid} at {client.base}")
        else:
            client, mgr, sid = open_local(a)
            autosave = mgr.session_dir(sid) / AUTOSAVE
            if a.json:
                out.obj({"session": sid, "autosave": str(autosave), "game": a.game})
            else:
                out.text(f"session {sid} (autosave: {autosave})")
        sh = Shell(client, out, autostep=not a.no_autostep, autosave_path=autosave)
        if a.command:
            sh._agents()
            sh.run_line(" ".join(a.command))
            return 0
        sh._agents()
        sh.show()
        for line in stdin:
            try:
                sh.run_line(line)
            except PlayError as e:
                out.error(e)
                if a.exit_on_error:
                    return e.cli_exit
            if sh.done:
                break
        return 0
    except PlayError as e:
        out.error(e)
        return e.cli_exit
    except BgrlError as e:
        out.error(PlayError("bad_request", f"{type(e).__name__}: {e}", {}))
        return 3
    finally:
        if mgr is not None:
            mgr.shutdown()


if __name__ == "__main__":
    sys.exit(main())

__all__ = ["main", "build_parser", "Shell", "open_local", "open_remote"]

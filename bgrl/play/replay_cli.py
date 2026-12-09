"""bgrl-replay: GameLog -> PNG frames / GIF.

    bgrl-replay [--game mod:GAME] (--gamelog F | --shard F --game-idx N |
                --crash F) [--viewer omniscient|spectator|seat:N]
                [--models id,...] [--out DIR] [--gif] [--from K --to K]
                [--text] [--scale S]

Lives in play (render never imports play): it needs GameLog replay, the
event log, the Analyzer and per-principal move views.

* INPUT -> GameLog (core.gamelog.record_to_gamelog for shard records),
  checked with verify_replay FIRST: a divergence aborts with the report
  (ReplayDiverged) before any frame is drawn. A log with an error (crash
  dump, abandoned record) is verified with expect_error and replays up to
  the state BEFORE the crashing ply.
* FRAMES: one per replayed state, N replayed plies -> N + 1 frames
  (frame k = the state after k plies). Each frame: header, the board
  (the game's render + render_static, chrome='board', with the Analyzer's
  mass overlay on svg boards), and panels -- policy of the decision taken
  at that ply (chosen move marked), value series, extras (if the game has
  analyzer_extras), events of the ply that led here.
* GAMES WITHOUT render (or --text): text frames -- text_view, else the
  framework's view_json fallback -- on a fixed character grid sized by the
  largest frame, so every game replays.
* ONE GENERIC PATH: every game replays through its render hook. A raster
  renderer returns format 'png'; Frame.png() pastes that board (no mass
  overlay on png boards).
* VIEWERS: omniscient (host, reveal; analysis for every mover), spectator
  (public view; analysis only for perfect-information games), seat:N (that
  seat's view and analysis only). The Analyzer runs on the seat's
  information set, so a seat view never shows another seat's diagnostics.
* PALETTE: render.theme colours plus the colours the first board declares
  (scraped from its SVG) are reserved exactly by the PaletteWriter.

Models (--models) are checkpoint ids loaded on the CPU (AgentBackend,
threads capped); library callers pass any `forward` instead.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bgrl.core.errors import BgrlError, ConfigError, EngineError
from bgrl.core.game import CHANCE_PLAYER, GameModule, load_game
from bgrl.core.gamelog import GameLog, LoadReport, read as read_gamelog, record_to_gamelog, \
    verify_replay
from bgrl.core.io import atomic_write_json, ensure_dir
from bgrl.core.records import ShardReader, move_from_json
from bgrl.play.analyzer import Analyzer, mass_overlay
from bgrl.play.events import EventLog, hook_viewer, move_view
from bgrl.play.gamelog import load as load_gamelog, replay_events
from bgrl.play.hooks import Hooks
from bgrl.play.textview import render_board
from bgrl.play.types import Principal
from bgrl.render.frame import FrameComposer, board_from_layers, text_board, text_grid
from bgrl.render.output import RenderOutput, ViewSpec
from bgrl.render.overlay import draw_overlay
from bgrl.render.theme import HEAT_STYLES, set_heat_style
from bgrl.render.panels import (EventLine, EventsVM, ExtrasVM, HeaderVM, PanelVM, PolicyVM,
                                ValueSeries, ValueVM, policy_vm)
from bgrl.render.svg import Svg
from bgrl.render.writer import PaletteWriter

log = logging.getLogger(__name__)

Forward = Callable[[str, list], list]
VIEWERS = ("omniscient", "spectator", "seat:N")
FRAME_PATTERN = "frame_{:04d}.png"
MANIFEST = "replay.json"
GIF_NAME = "replay.gif"
MAX_BOARD_COLORS = 96
_HEX = re.compile(r"#[0-9a-fA-F]{6}\b")


class ReplayDiverged(EngineError):
    """verify_replay failed: the log does not replay on this engine. The
    LoadReport is .report (and its JSON is the error context)."""

    def __init__(self, report: LoadReport):
        super().__init__(f"replay diverged: {report.error} at ply {report.ply}: "
                         f"{report.message}", context=report.to_json())
        self.report = report


@dataclass
class ReplayResult:
    frames: list[Path]
    gif: Path | None
    report: LoadReport
    n_plies: int                       # plies replayed (frames cover states 0..n_plies)
    first: int                         # frame range [first, last]
    last: int
    size: tuple[int, int]
    manifest: Path | None = None
    warnings: list[str] = field(default_factory=list)
    pngs: list[bytes] = field(default_factory=list, repr=False)   # write=False only


# ---------------------------------------------------------------- input
def load_input(*, gamelog: str | os.PathLike | None = None, shard: str | os.PathLike | None = None,
               game_idx: int | None = None, crash: str | os.PathLike | None = None,
               gm: GameModule | None = None, game: str | None = None) -> GameLog:
    """Exactly one source -> GameLog. A shard record is converted with
    record_to_gamelog (digests + labels filled when gm is given)."""
    given = [x is not None for x in (gamelog, shard, crash)]
    if sum(given) != 1:
        raise ConfigError("give exactly one of gamelog / shard (+ game_idx) / crash")
    if gamelog is not None:
        return load_gamelog(gamelog)
    if crash is not None:
        return read_gamelog(crash)
    if game_idx is None:
        raise ConfigError("--shard needs --game-idx")
    reader = ShardReader(shard)
    # the shard header holds the 'module:attr' path; meta.game may be the bare name
    game = game or reader.header.get("game")
    for i, rec in enumerate(reader):
        if i == int(game_idx):
            return record_to_gamelog(rec, gm, game=game)
    raise ConfigError(f"shard {shard} has no game index {game_idx}")


def principal_for(viewer: str, n: int) -> tuple[Principal, bool, str]:
    """(principal, reveal, flag) for a --viewer value."""
    v = str(viewer)
    if v == "omniscient":
        return Principal("replay", "host", frozenset(range(n)), True), True, "OMNISCIENT"
    if v == "spectator":
        return Principal("replay", "spectator"), False, "SPECTATOR"
    if v.startswith("seat:"):
        try:
            s = int(v.split(":", 1)[1])
        except ValueError:
            raise ConfigError(f"bad viewer {viewer!r}; expected one of {VIEWERS}") from None
        if not 0 <= s < n:
            raise ConfigError(f"viewer seat {s} out of range for {n} players")
        return Principal("replay", "spectator_seat", frozenset({s})), False, f"P{s} VIEW"
    raise ConfigError(f"bad viewer {viewer!r}; expected one of {VIEWERS}")


def board_colors(*svgs: str | None, limit: int = MAX_BOARD_COLORS) -> list[str]:
    """The #rrggbb colours a board declares, most used first (the game's
    semantic palette for the PaletteWriter)."""
    c: Counter = Counter()
    for s in svgs:
        if s:
            c.update(h.lower() for h in _HEX.findall(s))
    return [h for h, _ in c.most_common(limit)]


# ---------------------------------------------------------------- replay
class _Replayer:
    def __init__(self, gm: GameModule, glog: GameLog, *, viewer: str, forward: Forward | None,
                 models: Sequence[str], text: bool, game_cfg: Any):
        self.gm = gm
        self.log = glog
        self.hooks = Hooks(gm)
        self.n = gm.num_players(glog.spec)
        self.principal, self.reveal, self.vflag = principal_for(viewer, self.n)
        self.vs = ViewSpec(viewer={"kind": self.principal.kind,
                                   "seats": sorted(self.principal.seats)},
                           reveal=self.reveal, chrome="board",
                           options=dict(self.hooks.default_view(
                               glog.spec, hook_viewer(self.principal)).get("options") or {}))
        self.models = list(dict.fromkeys(models))
        if self.models and forward is None:
            raise ConfigError("models given without a forward")
        self.analyzer = Analyzer(gm, forward, hooks=self.hooks) if self.models else None
        p = self.principal
        if not self.models:
            self.analysis_seats: frozenset[int] = frozenset()
        elif p.kind == "host" or not gm.hidden_info:
            self.analysis_seats = frozenset(range(self.n))
        else:
            self.analysis_seats = frozenset(p.seats)
        self.text = bool(text) or not self.hooks.has_render
        self.game_cfg = game_cfg
        self.static: RenderOutput | None = None
        self.warnings: list[str] = []

    # ---- states and events ---------------------------------------------
    def replay(self) -> tuple[LoadReport, list[Any], EventLog]:
        g = self.log
        rep = verify_replay(self.gm, g, expect_error=bool(g.error), game_cfg=self.game_cfg)
        if not rep.ok:
            raise ReplayDiverged(rep)
        self.warnings.extend(rep.warnings)
        ev, befores, n_ok = replay_events(self.hooks, g, game_cfg=self.game_cfg)
        if n_ok != rep.plies_checked:                       # pragma: no cover - engine bug
            raise EngineError(f"event replay stopped at ply {n_ok}, verify at "
                              f"{rep.plies_checked} (non-deterministic engine?)")
        return rep, befores + [rep.state], ev

    # ---- per frame pieces ------------------------------------------------
    def mover(self, state: Any) -> int | None:
        if state.is_terminal():
            return None
        cp = int(state.current_player)
        return None if cp == CHANCE_PLAYER else cp

    def analysis(self, k: int, state: Any, n_ok: int) -> dict[str, Any] | None:
        seat = self.mover(state)
        if self.analyzer is None or seat is None or seat not in self.analysis_seats:
            return None
        chosen = move_from_json(self.log.plies[k]["move"]) if k < n_ok else None
        return self.analyzer.position(state, seat, self.models, chosen_move=chosen, ply=k,
                                      n=self.n)

    def text_of(self, state: Any) -> str:
        viewer = hook_viewer(self.principal, self.mover(state))
        t = self.hooks.text_view(state, viewer, self.vs)
        if t is None:
            lines = render_board(self.hooks.view_json(state, viewer))
            t = "\n".join(lines) if lines else f"phase {state.phase}"
        return t

    def board(self, state: Any, ana: Mapping[str, Any] | None,
              grid: tuple[int, int] | None) -> RenderOutput:
        if self.text:
            return text_board(self.text_of(state), *grid)
        dyn = self.hooks.render(state, self.vs)
        if dyn.format != "svg":
            return dyn                    # raster board: pasted as is
        if self.static is None and self.hooks.render_static is not None:
            self.static = self.hooks.render_static(dict(self.log.spec), self.vs)
        ov = mass_overlay(ana)
        osvg = None
        if not ov.empty:
            s = Svg(dyn.width, dyn.height)
            anchors = {**(dict(self.static.anchors) if self.static else {}), **dict(dyn.anchors)}
            with s.layer("overlay"):
                draw_overlay(s, anchors, ov, skip=dyn.native_overlays)
            osvg = s.tostring()
        return board_from_layers(self.static, dyn, osvg)

    def events(self, ev: EventLog, k: int, crash: str | None) -> EventsVM:
        lines = []
        if k > 0:
            for e in ev.filter(self.principal, reveal=self.reveal, at_ply=k):
                if e.ply == k - 1:
                    chips = ((f"P{e.seat}", e.seat),) if e.seat is not None else ()
                    lines.append(EventLine(e.text, chips))
        if crash:
            lines.append(EventLine(crash, (("CRASH", None),)))
        return EventsVM(tuple(lines))

    def next_label(self, ev: EventLog, befores: list[Any], k: int) -> str:
        p = self.log.plies[k]
        seat = int(p["seat"])
        mv = move_view(self.hooks, befores[k], move_from_json(p["move"]), self.principal,
                       mover=seat, visibility=ev.move_vis.get(k),
                       revealed=ev.move_revealed(k, at_ply=k + 1), reveal=self.reveal)
        who = "chance" if seat == CHANCE_PLAYER else f"P{seat}"
        return f"next: {who} {mv['label']}"


def _value_panel(gm: GameModule, series: dict[int, list[Any]], cur: int, total: int,
                 n: int) -> ValueVM:
    st = next(s for s in gm.streams if s.name == gm.primary_stream)
    if st.kind == "prob":
        lo, hi, chance = 0.0, 1.0, 1.0 / n
    else:
        lo, hi, chance = -float(st.scale), float(st.scale), 0.0
    out = []
    for seat, pts in sorted(series.items())[:4]:
        vals = tuple(None if p is None else p.get(st.name, {}).get(seat) for p in pts)
        out.append(ValueSeries(f"P{seat} {st.name}", vals, seat=seat,
                               current=vals[cur] if cur < len(vals) else None))
    return ValueVM(tuple(out), current_ply=cur, total=total, lo=lo, hi=hi, chance=chance,
                   title=f"VALUE ({st.name})")


def replay(gm: GameModule, glog: GameLog, out_dir: str | os.PathLike | None = None, *,
           viewer: str = "omniscient", forward: Forward | None = None,
           models: Sequence[str] = (), gif: bool = False, ply_from: int | None = None,
           ply_to: int | None = None, text: bool = False, scale: float = 1.0,
           game_cfg: Any = None, palette: Sequence[str] | None = None,
           write: bool = True) -> ReplayResult:
    """Replay `glog` into frames under out_dir (see module doc). ply_from /
    ply_to: inclusive frame range in [0, n_plies]. write=False composes the
    frames but writes nothing (tests, dry runs). Raises ReplayDiverged."""
    r = _Replayer(gm, glog, viewer=viewer, forward=forward, models=models, text=text,
                  game_cfg=game_cfg)
    rep, states, ev = r.replay()
    n_ok = len(states) - 1
    a = 0 if ply_from is None else int(ply_from)
    b = n_ok if ply_to is None else int(ply_to)
    if not 0 <= a <= b <= n_ok:
        raise ConfigError(f"frame range [{ply_from}, {ply_to}] outside [0, {n_ok}]")
    crash_msg = None
    if glog.error:
        crash_msg = f"{glog.error.get('kind')} error at ply {glog.error.get('ply')}: " \
                    f"{glog.error.get('message', '')}"
    grid = None
    if r.text:
        cols, rows = 1, 1
        for k in range(a, b + 1):
            c, w = text_grid(r.text_of(states[k]))
            cols, rows = max(cols, c), max(rows, w)
        grid = (cols, rows)
    # analysis: per-ply decisions, one value_series per analysed seat
    anas = {k: r.analysis(k, states[k], n_ok) for k in range(a, b + 1)}
    series: dict[int, list[Any]] = {}
    if r.analyzer is not None:
        for seat in sorted(r.analysis_seats):
            series[seat] = r.analyzer.value_series(states[a:b + 1], seat, r.models[0], n=r.n)
    has_extras = r.analyzer is not None and gm.hooks.analyzer_extras is not None
    comp = FrameComposer()
    writer = PaletteWriter(semantic=list(palette or ()))
    pngs: list[bytes] = []
    total = b - a + 1
    for k in range(a, b + 1):
        st = states[k]
        ana = anas[k]
        board = r.board(st, ana, grid)
        if k == a and not palette and board.format == "svg":
            writer = PaletteWriter(semantic=board_colors(
                r.static.data if r.static is not None else None, board.data))
        last = k == n_ok
        flags = [r.vflag]
        if last and glog.error:
            flags.append("CRASH")
        elif last and st.is_terminal():
            flags.append("FINAL")
        elif last and glog.result and glog.result.get("truncated"):
            flags.append("TRUNCATED")
        title = r.next_label(ev, states, k) if k < n_ok else \
            (crash_msg or ("game over" if st.is_terminal() else "end of log"))
        turn = getattr(st, "turn", None)
        header = HeaderVM(game=gm.name, turn=int(turn) if isinstance(turn, int) else None,
                          phase=str(getattr(st, "phase", "")), ply=k, flags=tuple(flags),
                          title=title, total_plies=n_ok, to_move=r.mover(st))
        panels: list[PanelVM] = []
        if r.analyzer is not None:
            if ana is not None:
                labels = [(m["label"], m["prob"], m["id"] == ana["chosen"]) for m in ana["moves"]]
                panels.append(policy_vm(labels, seat=ana["for_seat"],
                                        title=f"POLICY ({r.models[0]})"))
            else:
                mv = r.mover(st)
                note = "final" if st.is_terminal() else \
                    (f"P{mv} to move (not analysed)" if mv is not None else "chance")
                panels.append(PolicyVM(moves=(), note=note, title=f"POLICY ({r.models[0]})"))
            panels.append(_value_panel(gm, series, k - a, total, r.n))
            if has_extras:
                items = tuple((e["label"], str(e.get("value", e.get("text", ""))))
                              for e in (ana or {}).get("extras", []))
                panels.append(ExtrasVM(items))
        panels.append(r.events(ev, k, crash_msg if last else None))
        frame = comp.compose(header, board, panels)
        pngs.append(frame.png(scale))
    size = (comp.layout.width, comp.layout.height) if comp.layout else (0, 0)
    res = ReplayResult(frames=[], gif=None, report=rep, n_plies=n_ok, first=a, last=b,
                       size=size, warnings=r.warnings)
    if not write:
        res.frames = [Path(FRAME_PATTERN.format(k)) for k in range(a, b + 1)]
        res.pngs = pngs
        return res
    if out_dir is None:
        raise ConfigError("replay needs out_dir (or write=False)")
    d = ensure_dir(out_dir)
    res.frames = writer.write_sequence(pngs, d, FRAME_PATTERN, start=a)
    if gif:
        res.gif = writer.write_gif(pngs, d / GIF_NAME)
    res.manifest = d / MANIFEST
    atomic_write_json(res.manifest, {
        "format": "bgrl.replay/1", "game": glog.game, "viewer": viewer, "models": r.models,
        "n_plies": n_ok, "frames": [p.name for p in res.frames], "first": a, "last": b,
        "size": list(size), "gif": res.gif.name if res.gif else None, "text": r.text,
        "error": glog.error, "result": glog.result, "verify": rep.to_json()})
    return res


# ---------------------------------------------------------------- CLI
def _model_forward(gm: GameModule, names: Sequence[str], threads: int = 4
                   ) -> tuple[Forward, list[str]]:
    """CPU forward for checkpoint ids (AgentBackend; loaded and pinned)."""
    from bgrl.play.inference import AgentBackend
    be = AgentBackend(gm, device="cpu", threads=threads)
    mids = [be(n).model_id for n in names]
    return be.forward, mids


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bgrl-replay", description=__doc__.split("\n\n")[0])
    ap.add_argument("--game", help="module:GAME (default: the log's game path)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gamelog", help="GameLog JSON file")
    src.add_argument("--shard", help="experience shard (.pkl.gz)")
    src.add_argument("--crash", help="crash dump (bgrl.crash/1)")
    ap.add_argument("--game-idx", type=int, help="record index within --shard")
    ap.add_argument("--viewer", default="omniscient", help="omniscient | spectator | seat:N")
    ap.add_argument("--models", default="", help="checkpoint ids, comma separated (CPU)")
    ap.add_argument("--heat-style", choices=HEAT_STYLES, default=HEAT_STYLES[0],
                    help="policy heat: 'fade' = opacity follows the mass, 'flat' = "
                         "constant opacity")
    ap.add_argument("--out", default="replay_out", help="output directory")
    ap.add_argument("--gif", action="store_true", help="also write replay.gif")
    ap.add_argument("--from", dest="ply_from", type=int, help="first frame (ply)")
    ap.add_argument("--to", dest="ply_to", type=int, help="last frame (ply)")
    ap.add_argument("--text", action="store_true", help="text frames even if the game renders")
    ap.add_argument("--scale", type=float, default=1.0, help="raster scale")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    set_heat_style(args.heat_style)
    try:
        gm = load_game(args.game) if args.game else None
        glog = load_input(gamelog=args.gamelog, shard=args.shard, game_idx=args.game_idx,
                          crash=args.crash, gm=gm, game=args.game)
        if gm is None:
            gm = load_game(glog.game)
            if args.shard:                       # labels / digests need the game module
                glog = load_input(shard=args.shard, game_idx=args.game_idx, gm=gm)
        names = [m for m in args.models.split(",") if m]
        forward, mids = _model_forward(gm, names) if names else (None, [])
        res = replay(gm, glog, args.out, viewer=args.viewer, forward=forward, models=mids,
                     gif=args.gif, ply_from=args.ply_from, ply_to=args.ply_to, text=args.text,
                     scale=args.scale)
    except ReplayDiverged as e:
        sys.stderr.write(f"bgrl-replay: {e}\n")
        sys.stdout.write(json.dumps(e.report.to_json(), indent=1) + "\n")
        return 2
    except BgrlError as e:
        sys.stderr.write(f"bgrl-replay: {type(e).__name__}: {e}\n")
        return 1
    sys.stdout.write(f"{len(res.frames)} frames ({res.size[0]}x{res.size[1]}) for plies "
                     f"{res.first}..{res.last} of {res.n_plies} -> {Path(args.out)}"
                     + (f"; gif {res.gif.name}" if res.gif else "") + "\n")
    for w in res.warnings:
        sys.stderr.write(f"bgrl-replay: warning: {w}\n")
    return 0


__all__ = ["ReplayDiverged", "ReplayResult", "load_input", "principal_for", "board_colors",
           "replay", "build_parser", "main", "FRAME_PATTERN", "MANIFEST", "GIF_NAME"]

"""`bgrl-config`: explain config knobs, show a run's config changes.

  bgrl-config explain [PATH] [--game mod:GAME]
      every RunConfig knob (or those under PATH, e.g. 'learner' or
      'learner.lr'): default, class (FREE / DATA / STRUCTURAL, the effective
      class incl. enclosing sections), unit / choices / compatible and the
      rationale, all from the field metadata (core.config knob). With --game
      the defaults include the game's `defaults` and the game's own config
      section is listed under 'game.'.
  bgrl-config diff RUN [--runs-root PATH]
      the run's config_history: what each change replaced, when (cycle,
      step) and the class of every changed field.

Exit codes: 0 ok, 2 unknown path / run. Torch-free.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Sequence, TextIO

from bgrl.core.config import _explain_rows, is_section
from bgrl.core.errors import BgrlError, ConfigError
from bgrl.runtime.config import RunConfig, fresh_config, game_cfg_cls, game_config
from bgrl.runtime.configchange import format_diff

def explain_rows(game: str | None = None) -> list[dict[str, Any]]:
    """[{path, default, class, extra, doc}] for every leaf knob of
    RunConfig (defaults; with `game`, + the game's defaults and its section)."""
    rows: list = []
    if game is None:
        _explain_rows(RunConfig, "", "free", rows)
    else:
        from bgrl.core.game import load_game
        gm = load_game(game)
        cfg = fresh_config(gm)
        _explain_rows(cfg, "", "free", rows)
        if game_cfg_cls(gm) is not None:
            rows = [r for r in rows if r[0] != "game"]
            gc = game_config(gm, cfg)
            if is_section(gc):
                _explain_rows(gc, "game.", "data", rows)
    return [{"path": p, "default": shown, "class": eff.upper(), "extra": extra, "doc": doc}
            for p, shown, eff, extra, doc in rows]


def _select(rows: list[dict], path: str | None) -> list[dict]:
    if not path:
        return rows
    sel = [r for r in rows if r["path"] == path or r["path"].startswith(path + ".")]
    if not sel:
        raise ConfigError(f"no config field {path!r} (try `bgrl-config explain` for the list)",
                          context={"path": path})
    return sel


def format_rows(rows: list[dict]) -> str:
    lines = []
    for r in rows:
        tag = r["class"] + (f" {r['extra']}" if r["extra"] else "")
        lines.append(f"{r['path']} = {r['default']}  [{tag}]")
        lines.append(f"    {r['doc'] or '(no rationale)'}")
    return "\n".join(lines)


def format_history(rd: Any) -> str:
    hist = rd.read_config_history()
    if not hist:
        return f"run {rd.run_id}: no config changes (config.json is the initial config)"
    lines = [f"run {rd.run_id}: {len(hist)} config change(s)"]
    for h in hist:
        at = h.get("replaced_at") or {}
        diff = h.get("diff") or []
        cls = sorted({d.get("class", "?") for d in diff})
        lines.append(f"#{h.get('n')} at cycle {at.get('cycle')}, step {at.get('step')} "
                     f"({', '.join(cls)}):")
        lines.extend(format_diff(diff))
    segs = rd.read_segments()
    if segs:
        lines.append("config segments:")
        for s in segs:
            f = s.get("fields")
            lines.append(f"  {s.get('config_segment')}: from round {s.get('started_round')} "
                         f"({s.get('reason')}{': ' + ', '.join(f) if f else ''})")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bgrl-config", description="explain / diff run configs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("explain", help="knob defaults, classes and rationale")
    e.add_argument("path", nargs="?", default=None, help="field or section, e.g. learner.lr")
    e.add_argument("--game", default=None, help="'module:attr' (adds its defaults + section)")
    d = sub.add_parser("diff", help="a run's config_history")
    d.add_argument("run", help="run id")
    d.add_argument("--runs-root", default=None)
    return ap


def main(argv: Sequence[str] | None = None, *, out: TextIO | None = None) -> int:
    out = sys.stdout if out is None else out
    a = build_parser().parse_args(argv)
    try:
        if a.cmd == "explain":
            text = format_rows(_select(explain_rows(a.game), a.path))
        else:
            from bgrl.runtime.rundir import RunDir
            rd = RunDir(a.run, a.runs_root)
            if not rd.config_json.exists():
                raise ConfigError(f"no run {a.run!r} at {rd.path}", context={"run": a.run})
            text = format_history(rd)
    except BgrlError as exc:
        out.write(f"bgrl-config: {exc}\n")
        return 2
    out.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["main", "build_parser", "explain_rows", "format_rows", "format_history"]

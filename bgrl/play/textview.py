"""The text fallback.

render_text(snapshot, events) renders ANY game as text with zero UI code:
  header   game, spec, ply / turn / phase, flags (PAST, DIAGNOSTIC, SPOILED,
           BRANCHED, CURTAIN, UNION), prompt, awaiting or the result
  board    the game's text_view hook output if given, else the view_json
           conventions: players table, public / private key-value
           sections, '_grid' (monospace grid with labels), '_table',
           '_cards', '_revealed', and any other key flattened
  legal    numbered [m<k>] moves grouped by group, notation and label
  events   the last N visible events (default 8)
Text is human / LLM prose with TEXT_FORMAT_VERSION and golden files
(tests/golden/text/); PROGRAMS PARSE 'json', NOT 'text'.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from bgrl.play.types import Event, Snapshot
from bgrl.play.views import TEXT_FORMAT_VERSION

DEFAULT_EVENTS = 8
_SKIP_KEYS = {"players", "columns", "public", "private", "prompt", "_grid", "_table",
              "_cards", "_layout", "_revealed"}


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    if isinstance(v, Mapping):
        return "{" + ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items()) + "}"
    return str(v)


def _flatten(d: Mapping[str, Any], prefix: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping) and v:
            out.extend(_flatten(v, key + "."))
        else:
            out.append((key, _fmt(v)))
    return out


def _kv_section(title: str, d: Mapping[str, Any]) -> list[str]:
    rows = _flatten(d)
    if not rows:
        return []
    w = max(len(k) for k, _ in rows)
    return [f"{title}:"] + [f"  {k.ljust(w)}  {v}" for k, v in rows]


def table(columns: Sequence[str], rows: Sequence[Sequence[Any]], indent: str = "  ") -> list[str]:
    """A monospace table: header, rule, rows (cells via _fmt)."""
    cells = [[_fmt(c) for c in r] for r in rows]
    heads = [str(c) for c in columns]
    w = [max([len(heads[i])] + [len(r[i]) for r in cells if i < len(r)])
         for i in range(len(heads))]
    line = lambda xs: indent + "  ".join(x.ljust(w[i]) for i, x in enumerate(xs)).rstrip()  # noqa: E731
    return [line(heads), indent + "  ".join("-" * x for x in w)] + \
        [line(list(r) + [""] * (len(heads) - len(r))) for r in cells]


def _players(view: Mapping[str, Any]) -> list[str]:
    players = view.get("players")
    if not players:
        return []
    cols: list[str] = [str(c) for c in view.get("columns") or ()]
    for p in players:
        for k in p:
            if k not in cols:
                cols.append(str(k))
    return ["players:"] + table(cols, [[p.get(c) for c in cols] for p in players])


def _grid(g: Mapping[str, Any]) -> list[str]:
    rows, cols = int(g.get("rows", 0)), int(g.get("cols", 0))
    cells = g.get("cells") or []
    rl = [str(x) for x in (g.get("row_labels") or range(rows))]
    cl = [str(x) for x in (g.get("col_labels") or range(cols))]
    grid = [[_fmt(cells[r][c]) if r < len(cells) and c < len(cells[r]) else ""
             for c in range(cols)] for r in range(rows)]
    w = max([len(x) for x in cl] + [len(x) for row in grid for x in row] + [1])
    lw = max([len(x) for x in rl] + [0])
    out = ["grid:", "  " + " " * lw + " " + " ".join(x.center(w) for x in cl)]
    for r in range(rows):
        out.append("  " + rl[r].rjust(lw) + " " + " ".join(x.center(w) for x in grid[r]))
    return out


def render_board(view: Mapping[str, Any]) -> list[str]:
    """The view_json conventions (module doc) as text lines."""
    out: list[str] = []
    out += _players(view)
    if isinstance(view.get("public"), Mapping):
        out += _kv_section("public", view["public"])
    if isinstance(view.get("private"), Mapping):
        out += _kv_section("private", view["private"])
    if isinstance(view.get("_grid"), Mapping):
        out += _grid(view["_grid"])
    t = view.get("_table")
    if isinstance(t, Mapping) and t.get("columns"):
        out += ["table:"] + table(t["columns"], t.get("rows") or [])
    if view.get("_cards"):
        out.append("cards: " + ", ".join(_fmt(c) for c in view["_cards"]))
    if isinstance(view.get("_revealed"), Mapping):
        out += _kv_section("revealed", {f"P{k}": v for k, v in view["_revealed"].items()})
    rest = {k: v for k, v in view.items() if k not in _SKIP_KEYS}
    out += _kv_section("other", rest)
    return out


def _awaiting_line(s: Snapshot) -> str:
    if s.over is not None:
        rets = "; ".join(f"{k} {_fmt(list(v))}" for k, v in s.over.returns.items())
        return f"game over ({s.over.reason or 'terminal'}): {rets}".rstrip(": ")
    a = s.awaiting
    seats = ", ".join(f"P{x}" for x in a.seats)
    who = {"external": "waiting for", "agent": "agent to move:", "crashed": "CRASHED",
           "over": "game over"}[a.kind]
    line = f"{who} {seats}{' (thinking)' if a.thinking else ''}".rstrip()
    if a.simultaneous:
        done = ", ".join(f"P{x}" for x in a.submitted) or "nobody"
        line += f"  [simultaneous round; submitted: {done}]"
    return line


def flags(s: Snapshot, *, branched: bool = False) -> list[str]:
    out = []
    if s.viewing_past:
        out.append("PAST")
    if s.play_mode == "diagnostic":
        out.append("DIAGNOSTIC")
    if s.spoiled:
        out.append("SPOILED")
    if branched:
        out.append("BRANCHED")
    if s.curtain:
        out.append("CURTAIN")
    if s.union_view:
        out.append("UNION")
    return out


def render_text(s: Snapshot, events: Sequence[Event] | None = None, *,
                board: str | None = None, max_events: int = DEFAULT_EVENTS,
                branched: bool = False) -> str:
    """The text view of a snapshot. events: the
    principal's filtered log (default: snapshot.since_my_turn). board: the
    game's text_view output, replacing the view_json tables."""
    lines = [f"== {s.game} [{s.spec_summary}] ply {s.ply}/{s.head_ply}  "
             f"{s.turn_unit} {s.turn}  phase {s.phase}"]
    fl = flags(s, branched=branched)
    if fl:
        lines.append("flags: " + " ".join(fl))
    lines.append(f"prompt: {s.prompt}")
    lines.append(_awaiting_line(s))
    for sub in s.submitted:
        lines.append(f"your submission for P{sub.seat}: {sub.label} (withdraw to change it)")
    if s.curtain:
        held = ", ".join(f"P{x}" for x in s.awaiting.seats)
        lines.append(f"CURTAIN: pass the device to {held or 'the next player'} and "
                     f"confirm to continue")
    for w in s.warnings:
        lines.append(f"warning: {w}")
    lines.append("")
    body = board.splitlines() if board is not None else render_board(s.view)
    lines += body
    if s.legal:
        lines += ["", "legal moves:"]
        groups: dict[str, list] = {}
        for v in s.legal:
            groups.setdefault(v.group, []).append(v)
        for g, vs in groups.items():
            if g:
                lines.append(f"  {g}:")
            for v in vs:
                text = v.label if not v.notation or v.notation == v.label \
                    else f"{v.notation}  {v.label}"
                warn = "  (cannot be undone)" if v.hints.get("blocks_undo") else ""
                lines.append(f"    [{v.id}] {text}{warn}")
    evs = list(s.since_my_turn if events is None else events)[-max_events:] \
        if max_events > 0 else []
    if evs:
        lines += ["", "events:"]
        for e in evs:
            lines.append(f"  {e.ply:>3}  {e.text}")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------- text_delta
def _ptr(path: str, key: Any) -> str:
    return f"{path}/{str(key).replace('~', '~0').replace('/', '~1')}"


def json_diff(old: Any, new: Any, path: str = "") -> list[dict[str, Any]]:
    """JSON-pointer diff (RFC 6902 subset: add / remove / replace) from
    `old` to `new`. Objects are diffed key by key (sorted); lists and
    scalars are replaced whole (token-cheap and unambiguous for LLMs)."""
    if isinstance(old, Mapping) and isinstance(new, Mapping):
        ops: list[dict[str, Any]] = []
        for k in sorted(set(old) | set(new), key=str):
            p = _ptr(path, k)
            if k not in new:
                ops.append({"op": "remove", "path": p})
            elif k not in old:
                ops.append({"op": "add", "path": p, "value": new[k]})
            else:
                ops.extend(json_diff(old[k], new[k], p))
        return ops
    if old == new and type(old) is type(new):
        return []
    return [{"op": "replace", "path": path, "value": new}]


def apply_json_diff(doc: Any, ops: Sequence[Mapping[str, Any]]) -> Any:
    """Apply json_diff output (clients / tests); returns the new document."""
    import copy
    doc = copy.deepcopy(doc)
    for op in ops:
        parts = [p.replace("~1", "/").replace("~0", "~") for p in op["path"].split("/")[1:]]
        if not parts:
            doc = copy.deepcopy(op.get("value"))
            continue
        tgt = doc
        for p in parts[:-1]:
            tgt = tgt[p]
        if op["op"] == "remove":
            del tgt[parts[-1]]
        else:
            tgt[parts[-1]] = copy.deepcopy(op["value"])
    return doc


def text_delta(events: Sequence[Event], prev_private: Any, cur_private: Any,
               compact_legal: str, *, ply: int, prompt: str) -> dict[str, Any]:
    """The 'text_delta' form: what changed for the
    principal since its last decision -- its filtered events, the
    JSON-pointer diff of view.private, and the legal moves in
    compact_legal form. Inputs are already filtered for the principal."""
    return {"ply": int(ply), "prompt": str(prompt),
            "events": [{"ply": int(e.ply), "seat": e.seat, "text": e.text} for e in events],
            "private_diff": json_diff(prev_private if prev_private is not None else {},
                                      cur_private if cur_private is not None else {}),
            "legal": compact_legal}


__all__ = ["TEXT_FORMAT_VERSION", "DEFAULT_EVENTS", "render_text", "render_board",
           "table", "flags", "json_diff", "apply_json_diff", "text_delta"]

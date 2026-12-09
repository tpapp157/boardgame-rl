"""`bgrl-dash panels --check --game PKG [--run RUN]`: check a game's
GameHooks.dash against what its runs log.

Per game module of the scope (or of one run):
  * the declaration itself: invalid -> the validation error, which names the
    field path (unknown fields, bad kinds, unclosed globs, bad refs);
  * every panel: matched series per glob over the union key catalogue of the
    module's runs; an unmatched glob gets close keys ("did you mean ...?");
    split_by without the dimension in any matched key is a warning;
  * labels globs that match no key (warning), passive globs that match no
    action_mix move (warning);
  * fanout containers whose dimensions no logged key carries, allow globs
    matching no key, split_by role without GameModule.role_of (warnings),
    and the display name;
  * metrics / figures / states refs: importable and callable (imports the
    game's code: this is a CLI, not the collector).
check() returns the report dict; render() the text. Exit 0 when nothing is
unmatched or invalid, 1 otherwise. Torch-free (unless a declared module is not).
"""

from __future__ import annotations

from typing import Any, Mapping

from bgrl.dash import decl as D
from bgrl.dash import series as S


def _catalogue(views: Mapping[str, Any]) -> tuple[set[str], dict[str, set[str]], set[str]]:
    """(keys, {key: dims}, action_mix moves) over some run views."""
    keys: set[str] = set()
    dims: dict[str, set[str]] = {}
    moves: set[str] = set()
    for v in views.values():
        cat = (v.tables or {}).get("keys") or {}
        for k, d in zip(cat.get("key") or [], cat.get("dims") or []):
            keys.add(k)
            dims.setdefault(k, set()).update(d or [])
        moves |= set(S.dim_pts(v, "action_mix", "move"))
    return keys, dims, moves


def check(core: Any, run: str | None = None) -> dict[str, Any]:
    metas = core.metas()
    runs = [run] if run else sorted(metas)
    by_game: dict[str, list[str]] = {}
    for r in runs:
        by_game.setdefault(metas[r].game, []).append(r)
    out: dict[str, Any] = {"modules": [], "problems": 0}
    for game, rs in sorted(by_game.items()):
        views = {r: core.refresh(r) for r in rs}
        d = D.cache_of(core).decl_for(game)
        mod: dict[str, Any] = {"game": game, "runs": rs, "declared": d.declared,
                               "error": d.error, "panels": [], "warnings": [], "refs": []}
        out["modules"].append(mod)
        if d.error:
            out["problems"] += 1
            continue
        keys, dims, moves = _catalogue(views)
        for p in d.dash.panels:
            matched = D.match(p.series, keys)
            globs = []
            for g, ks in matched.items():
                row = {"glob": g, "matched": len(ks), "examples": ks[:3]}
                if not ks:
                    row["suggest"] = D.suggest(g, keys)
                    out["problems"] += 1
                globs.append(row)
            hit = sorted({k for ks in matched.values() for k in ks})
            warn = []
            if p.split_by not in ("none",) and hit:
                need = {"num_players": {"num_players", "players", "family"}}.get(
                    p.split_by, {S.SPLIT_DIM.get(p.split_by, p.split_by)})
                if not any(dims.get(k, set()) & need for k in hit):
                    warn.append(f"split_by {p.split_by}: no matched key is logged with "
                                f"that split")
            mod["panels"].append({"id": p.id, "title": p.title or p.id, "kind": p.kind,
                                  "tab": p.tab, "series": len(hit), "globs": globs,
                                  "warnings": warn})
        for g in d.dash.labels:
            # '<dim>=<value>' globs name split values, not keys (D.split_label)
            if "=" not in g and not D.match([g], keys)[g]:
                mod["warnings"].append(f"labels[{g!r}] matches no logged key")
        for g in d.dash.passive:
            if moves and not any(D.passive_match(m, [g]) for m in moves):
                mod["warnings"].append(f"passive[{g!r}] matches no action_mix move "
                                       f"({', '.join(sorted(moves)[:6])}...)")
        # the declared fan-out / allow globs against the logged keys
        for g, names in d.dash.fanout.items():
            if not any(set(names) <= dims.get(k, set()) for k in keys):
                mod["warnings"].append(f"fanout[{g!r}] {list(names)}: no logged key carries "
                                       f"those dimensions (container not logged?)")
        for g in d.dash.allow:
            if not (D.match([g], keys)[g] or D.match([g + ".*"], keys)[g + ".*"]):
                mod["warnings"].append(f"allow[{g!r}] matches no logged key")
        # a declared fanout that adds a 'role' dim gives the split its levels
        # without GameModule.role_of
        if any(p.split_by == "role" for p in d.dash.panels) and not d.roles_declared \
                and "role" not in d.dash.fanout_dims:
            mod["warnings"].append("a panel splits by role but the game declares no "
                                   "GameModule.role_of")
        mod["display_name"] = d.display_name
        refs = [("states", "states", d.dash.states)] if d.dash.states is not None else []
        refs += [("metrics", n, r) for n, r in d.dash.metrics.items()]
        refs += [("figures", n, r) for n, r in d.dash.figures.items()]
        for kind, name, ref in refs:
            try:
                D.cache_of(core).resolve(ref)
                mod["refs"].append({"kind": kind, "name": name, "ok": True, "ref": str(ref)})
            except Exception as exc:
                out["problems"] += 1
                mod["refs"].append({"kind": kind, "name": name, "ok": False, "ref": str(ref),
                                    "error": f"{type(exc).__name__}: {exc}"})
    return out


def render(rep: Mapping[str, Any]) -> str:
    lines = []
    for m in rep["modules"]:
        lines.append(f"{m['game']}  ({len(m['runs'])} run{'s' if len(m['runs']) != 1 else ''})")
        if m["error"]:
            lines.append(f"  INVALID: {m['error']}")
            continue
        if not m["declared"]:
            lines.append("  no GameHooks.dash declaration (nothing to check)")
            continue
        if m.get("display_name"):
            lines.append(f"  display name: {m['display_name']}")
        for p in m["panels"]:
            lines.append(f"  panel {p['id']} [{p['kind']}, tab {p['tab']}]: {p['series']} "
                         f"series")
            for g in p["globs"]:
                if g["matched"]:
                    lines.append(f"    {g['glob']}: {g['matched']} "
                                 f"({', '.join(g['examples'])}{', ...' if g['matched'] > 3 else ''})")
                else:
                    sug = g.get("suggest") or []
                    lines.append(f"    {g['glob']}: UNMATCHED"
                                 + (f" -- did you mean {', '.join(sug)}?" if sug else ""))
            for w in p["warnings"]:
                lines.append(f"    warning: {w}")
        for w in m["warnings"]:
            lines.append(f"  warning: {w}")
        for r in m["refs"]:
            lines.append(f"  {r['kind']} {r['name']}: "
                         + ("ok" if r["ok"] else f"CANNOT IMPORT {r['ref']}: {r['error']}"))
    n = rep["problems"]
    lines.append("ok: every panel glob matches, every ref imports" if not n else
                 f"{n} problem(s): unmatched globs, invalid declarations or refs that do not "
                 f"import")
    return "\n".join(lines) + "\n"


__all__ = ["check", "render"]

"""The role axis: a game's ROLES in the dashboard.

A role is what GameModule.role_of(spec, seat) returns: the side or faction a
seat plays in an asymmetric game ('side_a' / 'side_b'). Games without
role_of have no roles, and nothing here draws anything for them. (The
learner / other split of training rows is the dimension 'row_role', not a
role.)

  spec_params(config)        the self-play specs' params from a run's
                             flattened config (selfplay.specs.<i>.params.*)
  seat_roles(specs, roles)   ({seat: role} when every spec maps each seat to
                             ONE role -- "seat = role", a faction fixed to a
                             seat -- else None, sorted role names)
  ledger_seat_roles(rows)    the same from ledger slots' logged 'role'
  role_share(v, x)           Health's per-role win share x N per run:
                             {level: (cycle, x, share x N, lo, hi, games)}
                             from the round's per_role block (Wilson 95%
                             band on the games; 1 = an equal share). A level
                             is the role, or 'role · family' when the role
                             keys carry a family dimension and the run has
                             more than one family. {} past MAX_FACETS levels
                             (panels, not role names: the heatmap takes over)
  role_matrix(v, x)          (roles, xs, cycles, values) for the heatmap
  health_extras(ctx, cell)   the Data cell's extra heatmap figure when a run
                             has more than MAX_FACETS roles
Scaling: share x N with the run's one table size N; over several N the
share is divided by the same cycle's mirror share (E[1/N], as the learner-
among-bots score; points without one are dropped). Torch-free.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Mapping, Sequence

from bgrl.dash import fmt
from bgrl.dash import series as S
from bgrl.dash.figures.roles import MAX_FACETS     # more roles: a heatmap
from bgrl.eval.stats import wilson

SHARE_KEY = "per_role.result_mean"
GAMES_KEY = "per_role.games"
_SPEC = re.compile(r"^selfplay\.specs\.(\d+)\.params\.(.+)$")
_FAM = re.compile(r"^selfplay\.specs\.(\d+)\.family$")


def spec_params(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """[params of self-play spec 0, 1, ...] from a flattened run config
    (each with '_family' when the spec names one)."""
    specs: dict[int, dict[str, Any]] = {}
    for k, val in (config or {}).items():
        m = _SPEC.match(k)
        if m:
            specs.setdefault(int(m.group(1)), {})[m.group(2)] = val
            continue
        m = _FAM.match(k)
        if m:
            specs.setdefault(int(m.group(1)), {})["_family"] = val
    return [specs[i] for i in sorted(specs)]


def _fixed(per_seat: Mapping[int, set[str]]) -> dict[int, str] | None:
    if not per_seat or any(len(rs) != 1 for rs in per_seat.values()):
        return None
    return {s: next(iter(rs)) for s, rs in sorted(per_seat.items())}


def seat_roles(specs: Iterable[Mapping[str, Any]],
               roles: Callable[..., list[str] | None] | None
               ) -> tuple[dict[int, str] | None, list[str]]:
    """({seat: role} if role_of is constant per seat across the specs, else
    None; every role name). roles = dash.decl.Decl.roles."""
    if roles is None:
        return None, []
    per_seat: dict[int, set[str]] = {}
    for sp in specs:
        p = {k: v for k, v in sp.items() if not k.startswith("_")}
        rr = roles(p, p.get("num_players"))
        for s, r in enumerate(rr or []):
            per_seat.setdefault(s, set()).add(r)
    names = sorted({r for rs in per_seat.values() for r in rs})
    return _fixed(per_seat), names


def ledger_seat_roles(rows: Iterable[Mapping[str, Any]]
                      ) -> tuple[dict[int, str] | None, list[str]]:
    """The same from ledger rows whose slots log a 'role' (the tournament
    writes it when the game declares role_of): rows without roles are
    ignored; ({}, []) -> (None, [])."""
    per_seat: dict[int, set[str]] = {}
    for r in rows:
        for s in r.get("slots") or []:
            if isinstance(s.get("role"), str) and s["role"]:
                per_seat.setdefault(int(s["seat"]), set()).add(s["role"])
    names = sorted({r for rs in per_seat.values() for r in rs})
    return _fixed(per_seat), names


# ---- Health: per-role win share -------------------------------------------------------
def _scale(v: Any, x: str) -> tuple[float | None, dict[int, float]]:
    """(N when the run plays one table size, {cycle: 1 / mirror share} for a
    mix of sizes)."""
    ns = sorted(set(S.family_n(v).values()))
    if len(ns) == 1:
        return float(ns[0]), {}
    mirror = S.dim_pts(v, "per_entry.result_mean", "entry", "cycle").get("mirror") or []
    return None, {c: 1.0 / val for c, _x, val in mirror if val > 0}


def _rows(pts: Sequence[tuple], games: Mapping[int, float], k: float | None,
          kc: Mapping[int, float]) -> list[tuple]:
    out = []
    for c, xv, val in pts:
        kk = k if k is not None else kc.get(c)
        if kk is None:
            continue
        g = games.get(c)
        lo = hi = None
        if g and g > 0 and 0.0 <= val <= 1.0:
            lo, hi = wilson(val, int(round(g)))
            lo, hi = lo * kk, hi * kk
        out.append((c, xv, val * kk, lo, hi, int(round(g)) if g else None))
    return out


def role_names(v: Any) -> list[str]:
    """The roles a run logged per_role results for."""
    names = set(S.dim_pts(v, SHARE_KEY, "role", "cycle"))
    names |= {lv[1] for lv in S.multi_pts(v, SHARE_KEY, ("family", "role"), "cycle")}
    return sorted(names)


def role_share(v: Any, x: str, *, cap: int | None = MAX_FACETS) -> dict[str, list[tuple]]:
    """The module doc's role_share; cap=None never gives up (heatmap). The
    cap counts the PANELS that would be drawn (levels: a role, or 'role ·
    family' with several families), not the role names."""
    names = role_names(v)
    if not names:
        return {}
    k, kc = _scale(v, x)
    fam = S.multi_pts(v, SHARE_KEY, ("family", "role"), x)
    fams = {lv[0] for lv in fam}
    out: dict[str, list[tuple]] = {}
    if len(fams) > 1:
        fam_n = S.family_n(v)
        g2 = S.multi_pts(v, GAMES_KEY, ("family", "role"), "cycle")
        for (f, r), pts in fam.items():
            kf = float(fam_n[f]) if f in fam_n else k
            games = {c: val for c, _x, val in g2.get((f, r), [])}
            out[f"{r} · {f}"] = _rows(pts, games, kf, kc)
    else:
        g1 = S.dim_pts(v, GAMES_KEY, "role", "cycle")
        for r, pts in S.dim_pts(v, SHARE_KEY, "role", x).items():
            games = {c: val for c, _x, val in g1.get(r, [])}
            out[r] = _rows(pts, games, k, kc)
    out = {lv: p for lv, p in out.items() if p}
    return {} if cap is not None and len(out) > cap else out


def role_matrix(v: Any, x: str) -> tuple[list[str], list[float], list[int], list[list]]:
    """(role levels, xs, cycles, values[role][cycle] share x N or None) of a
    run, for the role x cycle heatmap."""
    got = role_share(v, x, cap=None)
    cyc = sorted({p[0] for pts in got.values() for p in pts})
    xs_of = {p[0]: p[1] for pts in got.values() for p in pts}
    levels = sorted(got)
    vals = [[None] * len(cyc) for _ in levels]
    ix = {c: i for i, c in enumerate(cyc)}
    for j, lv in enumerate(levels):
        for p in got[lv]:
            vals[j][ix[p[0]]] = p[2]
    return levels, [xs_of[c] for c in cyc], cyc, vals


def n_roles(views: Iterable[Any]) -> int:
    """The most per-role PANELS any of the views would draw (role levels,
    'role · family' with several families)."""
    return max((len(role_share(v, "cycle", cap=None)) for v in views), default=0)


HEATMAP_TITLE = "Win share × N per role (role × cycle; 1 = an equal share)"


def health_extras(ctx: Any, cell: str) -> list[dict[str, str]]:
    """Extra figures under a Health cell: the per-role heatmap in Data when a
    shown run has more than MAX_FACETS roles (the per-role multiples are a
    Data sub-panel up to MAX_FACETS)."""
    if cell != "data" or ctx is None:
        return []
    if n_roles(ctx.views[r] for r in ctx.runs) > MAX_FACETS:
        return [{"id": "roles", "title": HEATMAP_TITLE}]
    return []


# ---- Strength / Runs: per-role anchor scores ----------------------------------------------
_ARROW = {"up": "↑", "down": "↓"}


def role_cell(a: Mapping[str, Any]) -> dict[str, Any]:
    """One per-role series' latest value (strength()['roles']['anchors']
    entry): score, CI, the role's fair share, recent trend (arrow only when
    significant) and the drawdown flag."""
    last = (a.get("points") or [{}])[-1]
    tr = (a.get("trend") or {}).get("verdict")
    dd = a.get("drawdown") or {}
    fair = last.get("fair") if last.get("fair") is not None else a.get("fair")
    return {"role": a.get("role"), "anchor": a.get("anchor"), "n": a.get("n"),
            "score": last.get("score"), "lo": last.get("lo"), "hi": last.get("hi"),
            "text": fmt.num(last.get("score")), "ci": fmt.ci(last.get("lo"), last.get("hi")),
            "fair": fair, "fair_text": fmt.num(fair if fair is not None else 1.0),
            "fair_from": last.get("fair_from") or a.get("fair_from"),
            "trend": tr, "arrow": _ARROW.get(tr, ""), "step": last.get("step"),
            "cycle": last.get("cycle"), "n_games": last.get("n_games"),
            "drawdown": bool(dd.get("flagged"))}


def role_table(views: Mapping[str, Any], runs: Sequence[str]) -> list[dict[str, Any]]:
    """Strength's per-role summary rows: per (anchor, N, role) series, per run
    role_cell. [] for games without role_of."""
    order: dict[str, tuple] = {}
    for run in runs:
        for sid, a in (((views[run].strength or {}).get("roles") or {}).get("anchors")
                       or {}).items():
            order.setdefault(sid, (int(a["n"]) if str(a["n"]).isdigit() else 99,
                                   str(a["anchor"]), str(a["role"])))
    rows = []
    for sid in sorted(order, key=order.get):
        n, anchor, role = order[sid]
        cells = {}
        for run in runs:
            a = (((views[run].strength or {}).get("roles") or {}).get("anchors") or {}).get(sid)
            if a:
                cells[run] = role_cell(a)
        rows.append({"sid": sid, "role": role, "anchor": anchor, "n": n,
                     "label": f"{role} · vs {anchor} · {n}p", "runs": cells})
    return rows


def runs_card_row(s: Mapping[str, Any] | None, head: str | None) -> dict[str, Any] | None:
    """The Runs card's per-role row: for the card's headline bot (else the
    bot with most role series) at the smallest table size with per-role scores, one cell per role. At N = 2 the newest
    checkpoint's one seat is the learner among bots; above, its seats of the
    role among the bot's. None without per-role scores."""
    anchors = ((s or {}).get("roles") or {}).get("anchors") or {}
    if not anchors:
        return None
    bots = sorted({a["anchor"] for a in anchors.values()})
    bot = head if head in bots else max(bots, key=lambda b: sum(
        1 for a in anchors.values() if a["anchor"] == b))
    ns = sorted({int(a["n"]) for a in anchors.values() if a["anchor"] == bot
                 and str(a["n"]).isdigit()})
    if not ns:
        return None
    n = ns[0]
    cells = [role_cell(a) for a in sorted(anchors.values(), key=lambda a: str(a["role"]))
             if a["anchor"] == bot and int(a["n"]) == n]
    who = "1 learner among bots" if n == 2 else "learners of the role vs 1 bot"
    return {"label": f"per role · {n}p · vs {bot}", "anchor": bot, "n": n, "what": who,
            "title": f"{who}: fair share x N per game role; each role's fair share is its "
                     f"self-play share x N (1.0 when not logged)",
            "cells": cells}


__all__ = ["spec_params", "seat_roles", "ledger_seat_roles", "role_share", "role_matrix",
           "role_names", "n_roles", "health_extras", "MAX_FACETS", "HEATMAP_TITLE",
           "role_cell", "role_table", "runs_card_row"]

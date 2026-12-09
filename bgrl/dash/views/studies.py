"""Studies view: the evaluation studies and pools, and their fits.

  studies/list            every discovered study (grouped by root; a run's
                          mini-evals folded) and every named pool, each with
                          its fit state. Stat only: no ledger is read.
  studies/study?id=<t>    one target (s:<study id> | p:<pool name>): state,
                          provenance header, and per player count N (never
                          pooled): health, ratings, vs-step and pairwise
                          figures, context panel, audit. The fit itself comes
                          from the background worker (dash.fitworker); this
                          only formats the cached answer.
  POST /api/action/studies/fit {id, audit?}
                          start the fit of the target's current key (the page
                          does this when the shown fit is missing or stale);
                          audit = the transitivity audit (n_sim > 0).
FIT CONTROL: at most dash.json fits.max_fits (default 1)
workers run; more fits queue (state 'fitting' with queued / ahead / text
"queued (1 ahead)"). The run-local refit (r:) reads
'debounced' while its shown fit is fewer than fits.refit_every (default 5)
cycles old ("fit from c<k>; refits every 5 cycles"): the page does not
start a fit by itself then, while a POST (the Refit button) still does.
Torch-free.
"""

from __future__ import annotations

from typing import Any, Mapping

from bgrl.dash import fitworker, fmt, helptext, studies, theme
from bgrl.dash.figures import layout as lay
from bgrl.dash.figures import base, series
# fit state and the pairwise / audit figures are shared with Pick, Compare
# and Cycling: they live in dash.studies and figures.pairwise
from bgrl.dash.figures.pairwise import audit_summary as _audit
from bgrl.dash.figures.pairwise import p_text as _p
from bgrl.dash.figures.pairwise import pairwise_fig as _pairwise_fig
from bgrl.dash.panels import PanelCtx, empty
from bgrl.dash.studies import digest as _digest
from bgrl.dash.studies import fit_option, run_cycle, targets
from bgrl.dash.studies import fit_state as _state
from bgrl.dash.views import action, payload
from bgrl.play.httpcore import HttpError

TYPED_NOTE = ("a typed study ({kind}): shown on its own, never pooled into a ladder "
              "(name it in a pool's include_typed to pool it)")
HELP = {k: helptext.ui(f"studies.{k}") for k in (    # text: bgrl.dash.helptext
    "health", "ratings", "vs_step", "pairwise", "context", "audit")}


# ---- targets --------------------------------------------------------------------------
def _target(app: Any, tid: str | None) -> studies.Target:
    if not tid:
        raise HttpError("bad_request", "studies/study needs ?id=", {"field": "id"})
    _found, ts, _err = targets(app)
    t = ts.get(tid)
    if t is None:
        raise HttpError("not_found", f"no study or pool {tid!r}", {"what": "study"})
    return t


# ---- list -----------------------------------------------------------------------------
@payload("studies", "list")
def studies_list(ctx: PanelCtx) -> dict:
    app = ctx.app
    found, ts, err = targets(app)
    roots: dict[str, dict] = {}
    for s in found:
        r = roots.setdefault(s.root, {"label": s.root, "kind": s.root_kind,
                                      "path": str(s.path.parent), "studies": []})
        st = _state(app, ts[f"s:{s.id}"])
        r["studies"].append({**s.to_json(), "target": f"s:{s.id}", "state": st["state"],
                             "shown": st.get("shown"), "size_text": _bytes(s.size)})
    pools = []
    for t in ts.values():
        if not t.id.startswith("p:"):        # run-local refits (r:) live on Pick checkpoint
            continue
        files = studies.ledger_files(t.spec)
        st = _state(app, t)
        pools.append({"id": t.id, "label": t.label, "state": st["state"],
                      "studies": len(files), "size_text": _bytes(sum(f[1] for f in files)),
                      "include": list(t.spec.include), "exclude": list(t.spec.exclude),
                      "anchor": t.options.get("anchor")})
    order = {"root": 0, "eval": 1, "run": 2}
    groups = sorted(roots.values(), key=lambda g: (order[g["kind"]], lay.natural_key(g["label"])))
    for g in groups:
        g["n_mini"] = sum(1 for s in g["studies"] if s["mini"])
        g["studies"].sort(key=lambda s: lay.natural_key(s["name"]))
    out = {"pools": pools, "roots": groups, "rows": study_rows(app, groups),
           "pools_error": err,
           "eval_roots": list(app.settings.get("eval_roots") or []),
           "settings_path": str(app.store.settings_path)}
    out["_etag"] = _digest([(p["id"], p["state"]) for p in pools] +
                           [(s["id"], s["state"], s["size"]) for g in groups
                            for s in g["studies"]])
    return out


_GAMES: dict[str, int | None] = {}        # fit key -> unique games (a key names one fit)


def _games(app: Any, key: str | None) -> int | None:
    """Unique games of a target's shown fit (its provenance); None when it
    has no fit. The list reads no ledger: games come from fits only."""
    if not key:
        return None
    if key not in _GAMES:
        fit = fitworker.load_fit(app.store, key) or {}
        _GAMES[key] = (fit.get("provenance") or {}).get("unique")
        if len(_GAMES) > 4096:
            _GAMES.pop(next(iter(_GAMES)))
    return _GAMES[key]


def study_rows(app: Any, groups: list[dict]) -> list[dict]:
    """One flat row per study for the single filterable table:
    study, root / run, games (from its fit, '–' before one), modified, fit
    state, kind; roots in kind order, everything in natural order (run_a2
    before run_a10)."""
    out = []
    for g in groups:
        where = {"run": "run", "eval": "shared _eval", "root": "eval root"}[g["kind"]]
        for s in g["studies"]:
            games = _games(app, s.get("shown"))
            out.append({"target": s["target"], "name": s["name"], "root": g["label"],
                        "root_kind": g["kind"], "root_text": f"{g['label']} ({where})",
                        "mini": s["mini"], "kind": s["kind"] or "",
                        "kind_text": f"typed: {s['kind']}" if s["kind"] else "",
                        "games": games, "games_text": fmt.count(games) if games else "–",
                        "mtime": s["mtime"], "size_text": s["size_text"],
                        "state": s["state"]})
    return out


def _bytes(n: int) -> str:
    for div, suf in ((1 << 30, "GB"), (1 << 20, "MB"), (1 << 10, "kB")):
        if n >= div:
            return f"{n / div:.1f} {suf}"
    return f"{n} B"


# ---- one study --------------------------------------------------------------------------
def _health_rows(h: Mapping[str, Any]) -> dict:
    # (label, value, help id): an icon only where the name does not explain
    # itself (Games and Ties have none)
    rows = [("Games", fmt.count(h["games"]), None),
            ("Truncated", f"{fmt.count(h['truncated'])} ({fmt.prob(h['truncated_share'])})",
             "@studies.row.truncated"),
            ("Median length", f"{fmt.num(h['turns_median'])} turns, "
                              f"{fmt.num(h['decisions_median'])} decisions",
             "@studies.row.median_length"),
            ("Ties", f"{fmt.count(h['ties'])} ({fmt.prob(h['tie_share'])} of finished games)",
             None)]
    seats = [{"seat": f"seat {s['seat'] + 1}", "score": fmt.num(s["score"]),
              "ci": fmt.ci(s["lo"], s["hi"]), "off": s["off"]} for s in h["seats"]]
    out = {"rows": [{"label": a, "value": b, "help": c} for a, b, c in rows], "seats": seats,
           "rotation_ok": h["rotation_ok"],
           "rotation": ("every seat is within its CI of 0.5" if h["rotation_ok"] else
                        "a seat's score is off 0.5 beyond its CI: check the seat rotation")}
    out.update(role_rows(h))
    return out


def role_rows(h: Mapping[str, Any]) -> dict:
    """The Health card's role part (games with GameModule.role_of):
    nothing without roles. With every seat FIXED to one role
    ('seat = role') the seat check is relabelled "Faction balance": a seat's
    score off 0.5 is the game's (or the policies') side advantage, not a
    rotation bug, so it is reported, never flagged. by_role: the mean primary
    return per role and entrant."""
    names = h.get("role_names") or []
    if not names:
        return {}
    fixed = h.get("seat_roles") or None
    out: dict[str, Any] = {"check_label": "Rotation check", "roles": names,
                           "by_role": [{"role": b["role"], "entrant": b["entrant"],
                                        "mean": fmt.num(b["mean"]),
                                        "ci": fmt.ci(b["lo"], b["hi"]), "n": b["n"]}
                                       for b in h.get("by_role") or []],
                           "by_role_stream": next((b["stream"] for b in h.get("by_role") or []),
                                                  None)}
    if fixed:
        out["check_label"] = "Faction balance"
        out["faction"] = True
        out["rotation_ok"] = True                     # an imbalance is not a rotation bug
        side = [f"{fixed.get(str(i), '?')} {fmt.num(s['score'])}"
                for i, s in enumerate(h.get("seats") or []) if s.get("score") is not None]
        off = any(s.get("off") for s in h.get("seats") or [])
        out["rotation"] = ("each seat plays one fixed role, so the seat scores measure faction "
                           "balance: " + ", ".join(side) +
                           (" (a side is ahead beyond its CI)" if off else
                            " (within their CIs of 0.5)"))
        out["seat_roles"] = {f"seat {int(k) + 1}": r for k, r in fixed.items()}
    return out


def _ratings_rows(r: Mapping[str, Any]) -> list[dict]:
    out = []
    for e in r["entrants"]:
        d = e.get("delta") or {}
        out.append({"rank": e["rank"], "id": e["id"], "run": e["run"],
                    "step": fmt.step(e["step"]) if e["step"] is not None else "",
                    "elo": fmt.elo(e["elo"], e["bound"]),
                    "ci": "anchor" if e["id"] == r["anchor"] else fmt.ci(e["lo"], e["hi"],
                                                                          fmt.elo),
                    "games": fmt.count(e["games"]), "component": e["component"],
                    "d": fmt.elo(d.get("d")) if d else "",
                    "d_se": fmt.num(d.get("z"), 2) if d and d.get("z") is not None else "",
                    "shift": bool(d and d.get("z") is not None and abs(d["z"]) >= 1.96)})
    return out


def _context_rows(c: Mapping[str, Any] | None) -> dict | None:
    if c is None:
        return None
    pairs = []
    for p in c["pairs"]:
        pairs.append({"a": p["a"], "b": p["b"], "score": fmt.num(p["score"]),
                      "games": fmt.count(p["games"]), "p": _p(p["p"]), "q": _p(p["q"]),
                      "differs": p["q"] < c["fdr"],
                      "groups": [{"others": ", ".join(g["others"]), "games": fmt.count(g["games"]),
                                  "score": fmt.num(g["score"])} for g in p["groups"]]})
    return {"summary": (f"{c['heterogeneous']} of {c['pairs_tested']} tested pairs differ by "
                        f"table (q < {c['fdr']}); a pair is tested when at least two table "
                        f"mixes hold {c['min_games']}+ of its games"),
            "pairs": pairs, "games_used": c["games_used"]}


def _vs_step(block: Mapping[str, Any], key: str, slots: Mapping[str, int] | None) -> dict:
    r = block["ratings"]
    n = block["n"]
    ents = r["entrants"]
    runs = sorted({e["run"] for e in ents if e["run"] is not None},
                  key=lambda run: -max(e["step"] for e in ents if e["run"] == run))
    if not runs:
        return empty("no checkpoint entrants in this study (bots only)", x="step")
    scale = f"elo_study:{key}:{n}p"
    fig = base.figure(y_title=f"Elo vs {r['anchor']} (study scale)", scale=scale)
    styles = base.run_styles(runs, runs[:base.HIGHLIGHT_MAX], slots=slots)
    for run in runs:
        pts = sorted((e for e in ents if e["run"] == run), key=lambda e: e["step"])
        series.dots_ci(fig, style=styles[run], x=[e["step"] for e in pts],
                       y=[e["elo"] for e in pts],
                       lo=[e["lo"] if e["lo"] is not None else float("nan") for e in pts],
                       hi=[e["hi"] if e["hi"] is not None else float("nan") for e in pts],
                       scale=scale, hover_rows=["Elo", "95% CI", "step", "games"],
                       customdata=[[fmt.elo(e["elo"], e["bound"]), fmt.ci(e["lo"], e["hi"], fmt.elo),
                                    fmt.step(e["step"]), fmt.count(e["games"])] for e in pts])
    t = theme.tokens()
    for e in ents:
        if e["run"] is None:
            fig["layout"]["shapes"].append({
                "type": "line", "xref": "paper", "x0": 0, "x1": 1, "yref": "y",
                "y0": e["elo"], "y1": e["elo"], "layer": "below",
                "line": {"color": t["text2"], "width": 1, "dash": "dot"}})
            lay.queue_label(fig, e["elo"], f"{e['id']} {fmt.elo(e['elo'], e['bound'])}")
    if any(e["run"] is None for e in ents):
        lay.add_key(fig, "dotted", "bot")
    fig["meta"]["runs"] = runs
    return base.finalize(fig, styles)


def _prov(p: Mapping[str, Any]) -> dict:
    dirs = p.get("dirs") or []
    used = [d for d in dirs if d["status"] == "used"]
    der = [d for d in dirs if d["status"] == "derived"]
    typ = [d for d in dirs if d["status"] == "typed"]
    line = (f"{len(used)} {'study' if len(used) == 1 else 'studies'} · "
            f"{fmt.count(p.get('unique'))} unique games of {fmt.count(p.get('rows'))} rows")
    if p.get("dropped"):
        line += f" · {fmt.count(p['dropped'])} duplicate rows dropped"
    notes = []
    if der:
        notes.append(f"{len(der)} derived dirs left out (every game also in another dir): "
                     + ", ".join(d["study"] for d in der))
    if typ:
        notes.append(f"{len(typ)} typed studies left out: "
                     + ", ".join(f"{d['study']} ({d.get('kind')})" for d in typ))
    return {"line": line, "notes": notes,
            "dirs": [{"study": d["study"], "status": d["status"], "rows": d.get("rows", 0),
                      "unique": d.get("unique", 0), "dropped": d.get("dropped", 0)}
                     for d in dirs]}


@payload("studies", "study")
def studies_study(ctx: PanelCtx) -> dict:
    app = ctx.app
    t = _target(app, ctx.p("id"))
    st = _state(app, t)
    au = _state(app, t, n_sim=studies.AUDIT_SIMS)
    out: dict[str, Any] = {"id": t.id, "label": t.label, "pool": t.pool, "kind": t.kind,
                           "typed_note": TYPED_NOTE.format(kind=t.kind) if t.kind else None,
                           "state": st, "audit_state": au, "help": HELP, "fit": None}
    fit = fitworker.load_fit(app.store, st["shown"]) if st.get("shown") else None
    audit_fit = fitworker.load_fit(app.store, au["key"]) if au["state"] == "fresh" else None
    if fit:
        slots = app.settings.get("run_colours")
        blocks = []
        for n in fit["ns"]:
            b = fit["by_n"][str(n)]
            blocks.append({"n": n, "label": f"{n} players",
                           "health": _health_rows(b["health"]),
                           "ratings": _ratings_rows(b["ratings"]),
                           "components": b["ratings"]["components"],
                           "anchor": b["ratings"]["anchor"],
                           "vs_step": _vs_step(b, st["shown"], slots),
                           "pairwise": _pairwise_fig(b),
                           "context": _context_rows(b["context"]),
                           "audit": _audit((audit_fit or {}).get("by_n", {}).get(str(n)))})
        out["fit"] = {"ns": fit["ns"], "blocks": blocks, "anchor": fit["anchor"],
                      "ci_method": fit["ci_method"], "provenance": _prov(fit["provenance"]),
                      "finished": fit.get("finished"), "seconds": fit.get("seconds"),
                      "key": fit.get("key")}
    out["_etag"] = _digest([st, au])
    return out


@action("studies", "fit")
def studies_fit(app: Any, body: Any) -> dict:
    if not isinstance(body, Mapping):
        raise HttpError("bad_request", "studies/fit needs a JSON object {id, audit?}", {})
    t = _target(app, body.get("id"))
    n_sim = studies.AUDIT_SIMS if body.get("audit") else 0
    key = studies.fit_key(t, n_sim=n_sim)
    # a POST is an explicit request ("Refit now"): the live debounce only
    # keeps the page from starting one by itself (state 'debounced')
    cyc = run_cycle(app, t)
    js = fitworker.start(app.store, t, key, n_sim=n_sim,
                         max_fits=fit_option(app, "max_fits", fitworker.MAX_FITS), cycle=cyc)
    return {"id": t.id, "key": key, **js}


__all__ = ["studies_list", "studies_study", "studies_fit", "targets"]

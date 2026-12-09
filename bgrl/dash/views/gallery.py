"""Gallery view: what each checkpoint's policy does in fixed positions.

Reads the gallery and value jobs' per-checkpoint results (dash.jobs_gallery,
dash.jobs_value); every relation between checkpoints (TV to the previous
one, fixed move colours, A-B differences) is computed here, at read time.

  gallery/sets?runs=a          the run's state sets with coverage (computed /
                               missing checkpoints, "~T s CPU"), the job's
                               progress, whether a one-click sample is
                               offered, the value job's coverage
  gallery/grid?runs=a&set=H[&step=S]
                               one thumbnail per state: phase, entropy, top-
                               move share, label flags at the shown checkpoint
                               (latest computed by default), the mini policy-
                               change strip (TV to the previous computed
                               checkpoint, <= OVERVIEW points), and the orders
                               "recent" (largest last change first),
                               "unstable" (largest mean change), "name"
  gallery/state?runs=a[,b]&set=H&name=N&step=S[&mode=single|side|diff&step_b=T]
                               one state: per run the computed steps (the
                               slider snaps to them) and the archived ones
                               without a result (hollow ticks), the payload
                               at the snapped step with each move's FIXED
                               colour, the strip, the board URL; side = two
                               runs (same set, module and schema, else 409);
                               diff = A (first run, step) minus B (second run
                               or the same run at step_b) per move and on the
                               board (diverging)
  figures  gallery/top_moves, gallery/values, gallery/entropy (one state),
           gallery/labelled (labelled-set rates), gallery/value_health
           (fixed-set error, on-policy and in-window points)
  GET /api/gallery/board?run=&set=&name=&step=[&b_run=&b_step=] (dash.api):
           the cached board SVG with the policy overlay (or the A-B diff)
  POST /api/action/gallery/sample {run}: freeze the declared states and draw
           the default stratified set (the UI's one-click sample)

FIXED COLOURS  the union of every computed checkpoint's top-k moves, ordered
               by peak mass (ties: key), the first 5 get the theme's move
               colours, the rest share 'other': the same move has the same
               colour whichever checkpoint is shown.
Torch-free.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Mapping, Sequence

from bgrl.dash import computed, fmt, helptext, jobs, jobs_gallery as G, jobs_value as V, theme
from bgrl.dash.figures import base, multiples
from bgrl.dash.figures import layout as lay
from bgrl.dash.panels import PanelCtx, empty, panel
from bgrl.dash.views import action, payload
from bgrl.play.httpcore import HttpError

OVERVIEW = 20                  # strip points
TOP_K = 5                      # moves with their own colour
DEFAULT_S_PER_STATE = 0.06     # compute estimate before any result exists
LOAD_S = 1.0                   # per checkpoint: loading the model
MODES = ("single", "side", "diff")
SORTS = ("recent", "unstable", "name")

HELP = {k: helptext.ui(f"gallery.{k}") for k in (    # text: bgrl.dash.helptext
    "sets", "viewer", "strip", "slot0", "labelled", "value")}

_CACHE: "OrderedDict[tuple, Any]" = OrderedDict()


def _cache(key: tuple, fn: Any, cap: int = 24) -> Any:
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    _CACHE[key] = fn()
    while len(_CACHE) > cap:
        _CACHE.popitem(last=False)
    return _CACHE[key]


# ---- pure rules -----------------------------------------------------------------------------
def tv(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None) -> float | None:
    """Total variation between two payloads' policies (moves by key)."""
    if not a or not b or "error" in a or "error" in b:
        return None
    pa = {m["key"]: float(m["prob"]) for m in a["moves"]}
    pb = {m["key"]: float(m["prob"]) for m in b["moves"]}
    return round(0.5 * sum(abs(pa.get(k, 0.0) - pb.get(k, 0.0)) for k in set(pa) | set(pb)), 6)


def fixed_colours(by_step: Mapping[int, Mapping[str, Any]], k: int = TOP_K
                  ) -> dict[str, Any]:
    """{order: [key...], colour: {key: hex}, label: {key: text}, other: hex}
    over every computed checkpoint of one state (module doc)."""
    t = theme.tokens()
    peak: dict[str, float] = {}
    label: dict[str, str] = {}
    for _s, p in sorted(by_step.items()):
        if not p or "error" in p:
            continue
        for i in p.get("top") or []:
            m = p["moves"][i]
            peak[m["key"]] = max(peak.get(m["key"], 0.0), float(m["prob"]))
        for m in p["moves"]:
            label.setdefault(m["key"], m["label"])
    order = sorted(peak, key=lambda key: (-peak[key], key))
    pal = t["moves"]
    colour = {key: (pal[i] if i < min(k, len(pal)) else t["move_other"])
              for i, key in enumerate(order)}
    return {"order": order, "colour": colour, "label": {x: label[x] for x in order},
            "other": t["move_other"], "n_coloured": min(k, len(pal), len(order))}


def snap(step: Any, steps: Sequence[int]) -> int | None:
    """The computed step nearest to `step` (ties: the later); the latest when
    step is missing."""
    if not steps:
        return None
    if step in (None, ""):
        return max(steps)
    try:
        s = int(step)
    except (TypeError, ValueError):
        raise HttpError("bad_request", f"bad step {step!r}", {"field": "step"}) from None
    return min(steps, key=lambda x: (abs(x - s), -x))


def strip(by_step: Mapping[int, Mapping[str, Any]], name: str, n: int = OVERVIEW
          ) -> list[dict]:
    """[{step, tv}] TV to the previous computed checkpoint, downsampled to
    at most n points (the largest change of each bucket kept)."""
    steps = sorted(by_step)
    pts = []
    for a, b in zip(steps, steps[1:]):
        pts.append({"step": b, "tv": tv(by_step[a].get(name), by_step[b].get(name))})
    if len(pts) <= n:
        return pts
    out = []
    for i in range(n):
        chunk = pts[i * len(pts) // n:(i + 1) * len(pts) // n]
        if chunk:
            out.append(max(chunk, key=lambda p: (p["tv"] is not None, p["tv"] or 0.0)))
    return out


def diff_block(pa: Mapping[str, Any], pb: Mapping[str, Any]) -> dict[str, Any]:
    """Per move prob A, prob B and A - B (largest |delta| first), the
    anchor heat on the diverging scale (boards.diff_heat) and the TV."""
    from bgrl.dash.boards import diff_heat
    if "error" in pa or "error" in pb:
        raise HttpError("conflict", "one side has no decision at this state", {})
    qa = {m["key"]: m for m in pa["moves"]}
    qb = {m["key"]: m for m in pb["moves"]}
    rows = []
    for key in dict.fromkeys(list(qa) + list(qb)):
        a = float(qa[key]["prob"]) if key in qa else 0.0
        b = float(qb[key]["prob"]) if key in qb else 0.0
        m = qa.get(key) or qb[key]
        rows.append({"key": key, "label": m["label"], "a": round(a, 6), "b": round(b, 6),
                     "delta": round(a - b, 6), "f_delta": f"{a - b:+.3f}"})
    rows.sort(key=lambda r: (-abs(r["delta"]), r["key"]))
    return {"moves": rows, "heat": diff_heat(pa.get("mass") or {}, pb.get("mass") or {}),
            "tv": tv(pa, pb)}


def check_pair(a: Any, b: Any) -> None:
    """Side by side / diff of two runs needs one module and one encoder
    schema (the same state set means the same positions and inputs)."""
    if a.module != b.module:
        raise HttpError("conflict", f"{a.run_id} and {b.run_id} are different game modules "
                        f"({a.module} vs {b.module}): their state sets differ", {})
    if (a.schema_hash or None) != (b.schema_hash or None):
        raise HttpError("conflict", f"{a.run_id} and {b.run_id} encode positions differently "
                        f"(encoder schemas differ): no common state set", {})


# ---- run state ------------------------------------------------------------------------------
def _index(app: Any, run: str) -> dict[int, dict]:
    try:
        idx = app.collector.state(run).ckpts
    except (KeyError, AttributeError):
        return {}
    return {int(k): v for k, v in (idx or {}).items() if v.get("weights_hash")}


def _sets(app: Any, v: Any) -> list[tuple[dict, Any]]:
    return G.current_inputs(v.meta, app.store)


def _find_set(app: Any, v: Any, set_hash: str | None) -> tuple[dict, Any]:
    sets = _sets(app, v)
    if not sets:
        raise HttpError("not_found", f"{v.meta.run_id} has no state set yet", {"what": "set"})
    if not set_hash:
        return sets[0]
    for s, spec in sets:
        if spec.set_hash == set_hash:
            return s, spec
    raise HttpError("not_found", f"no state set {set_hash!r} for {v.meta.run_id}",
                    {"what": "set"})


def set_state(app: Any, run: str, v: Any, spec: Any) -> dict[str, Any]:
    """{index, present, computed, missing, recs {step: record}, by_name
    {name: {step: payload}}} of one (run, set), cached by coverage."""
    index = _index(app, run)
    ih = spec.hash
    cov = computed.coverage(app.store, index, G.JOB_NAME, ih)
    done = tuple(sorted(s for s, ok in cov.items() if ok))
    key = ("set", run, ih, done, tuple(sorted((s, c["weights_hash"]) for s, c in index.items())))

    def build() -> dict:
        recs = G.load_results(app.store, {s: index[s] for s in done}, ih)
        by_name: dict[str, dict[int, dict]] = {}
        for s, r in recs.items():
            for name, p in (r.get("states") or {}).items():
                by_name.setdefault(name, {})[s] = p
        return {"recs": recs, "by_name": by_name}
    got = _cache(key, build)
    present = sorted(s for s, c in index.items() if c.get("present"))
    comp = sorted(got["recs"])
    return {"index": index, "present": present, "computed": comp,
            "missing": [s for s in present if s not in got["recs"]],
            "recs": got["recs"], "by_name": got["by_name"], "ih": ih}


def estimate_s(st: Mapping[str, Any], n_states: int) -> float:
    """CPU seconds to compute the missing checkpoints of a set."""
    secs = [float(r["seconds"]) for r in st["recs"].values() if r.get("seconds") is not None]
    per = sum(secs) / len(secs) if secs else LOAD_S + DEFAULT_S_PER_STATE * n_states
    return round(per * len(st["missing"]), 1)


def _job(app: Any, run: str) -> dict:
    status = jobs.read_status(app.store, run)
    return status if status.get("run") == run else {"state": "none"}


def _one_run(ctx: PanelCtx) -> tuple[str, Any]:
    if not ctx.runs:
        raise HttpError("bad_request", "pick a run", {"field": "runs"})
    run = ctx.runs[0]
    return run, ctx.views[run]


# ---- payloads -------------------------------------------------------------------------------
@payload("gallery", "sets")
def sets_payload(ctx: PanelCtx) -> dict[str, Any]:
    if len(ctx.runs) != 1:
        raise HttpError("bad_request", "gallery/sets takes one run", {"field": "runs"})
    app = ctx.app
    run, v = _one_run(ctx)
    pkg = app.scope.pkg
    rows = []
    for s, spec in _sets(app, v):
        st = set_state(app, run, v, spec)
        n = len(s.get("entries") or [])
        est = estimate_s(st, n)
        rows.append({"hash": spec.set_hash, "kind": s["set_kind"], "label": s.get("label"),
                     "title": set_title(s), "n": n, "computed": len(st["computed"]),
                     "present": len(st["present"]), "missing": len(st["missing"]),
                     "estimate_s": est,
                     "compute_text": (f"Compute {len(st['missing'])} missing "
                                      f"(~{fmt.dur(max(est, 1))} CPU)") if st["missing"] else "",
                     # "compute every 4th checkpoint" (the same job, --stride)
                     "stride": jobs.STRIDE_DEFAULT,
                     "stride_missing": jobs.stride_missing(dict.fromkeys(st["present"]),
                                                           st["computed"]),
                     "hash_mismatch": bool(s.get("hash_mismatch"))})
    kinds = {r["kind"] for r in rows}
    vspec = V.current_inputs(v.meta, app.store)
    value = None
    index = _index(app, run)
    if vspec is not None:
        cov = computed.coverage(app.store, index, V.JOB_NAME, vspec.hash)
        present = [s for s, c in index.items() if c.get("present")]
        value = {"computed": sum(1 for ok in cov.values() if ok),
                 "missing": sum(1 for s in present if not cov.get(s))}
    job = _job(app, run)
    out = {"run": run, "help": HELP, "sets": rows, "job": job, "lock": jobs.lock_state(app.store),
           "sample": {"offer": "stratified" not in kinds,
                      "text": "Sample 24 states from the run's games"},
           "viewer": "omniscient",
           "command": f"bgrl-dash compute {run} --game {pkg} --jobs gallery --missing",
           "stride_command": jobs.shell_command(pkg, run, ["gallery"],
                                                stride=jobs.STRIDE_DEFAULT),
           "sample_command": f"bgrl-dash states sample {run} --game {pkg}",
           "value": value,
           "value_command": f"bgrl-dash compute {run} --game {pkg} --jobs value --missing"}
    out["_etag"] = repr([job.get("state"), job.get("done"), job.get("updated"),
                         [(r["hash"], r["computed"]) for r in rows], value])
    return out


def set_title(s: Mapping[str, Any]) -> str:
    kind = s.get("set_kind")
    n = len(s.get("entries") or [])
    return {"labelled": f"Declared states ({n})", "stratified": f"Sampled states ({n})",
            "contested": f"Contested states ({n})", "user": f"{s.get('label')} ({n})"
            }.get(kind, f"{s.get('label')} ({n})")


def _thumb(name: str, by_step: Mapping[int, Mapping[str, Any]], step: int | None,
           entry: Mapping[str, Any], gm: Any = None) -> dict[str, Any]:
    p = by_step.get(step) if step is not None else None
    s = _strip1(by_step)
    tvs = [x["tv"] for x in s if x["tv"] is not None]
    out: dict[str, Any] = {"name": name, "phase": (entry.get("meta") or {}).get("phase"),
                           "strip": s, "recent": tvs[-1] if tvs else None,
                           "unstable": round(sum(tvs) / len(tvs), 6) if tvs else None,
                           "labelled": bool(entry.get("labels"))}
    if p is None:
        out["missing"] = True
        return out
    if "error" in p:
        out["error"] = p["error"]
        return out
    top = p["moves"][p["top"][0]] if p.get("top") else None
    out.update({"phase": p.get("phase") or out["phase"], "seat": p["seat"],
                "entropy": p["entropy"], "f_entropy": fmt.num(p["entropy"], 2),
                "top_share": p["top1_prob"], "f_top_share": fmt.prob(p["top1_prob"], 0),
                "top_label": top["label"] if top else "", "board": p.get("board"),
                "seat_label": (seat_labels(gm, entry["spec"]).get(p["seat"], f"P{p['seat']}")
                               if gm is not None else f"P{p['seat']}")})
    sc = p.get("labels_score")
    if sc:
        out["blunder"], out["suspect_top"] = sc.get("blunder"), sc.get("suspect_top1")
    return out


def _strip1(by_step: Mapping[int, Mapping[str, Any]]) -> list[dict]:
    """strip() for one state's {step: payload}."""
    wrapped = {s: {"x": p} for s, p in by_step.items()}
    return strip(wrapped, "x")


@payload("gallery", "grid")
def grid_payload(ctx: PanelCtx) -> dict[str, Any]:
    app = ctx.app
    run, v = _one_run(ctx)
    s, spec = _find_set(app, v, ctx.p("set"))
    st = set_state(app, run, v, spec)
    step = snap(ctx.p("step"), st["computed"])
    entries = {e["name"]: e for e in s.get("entries") or []}
    gm = _gm(v)
    thumbs = [_thumb(name, st["by_name"].get(name, {}), step, e, gm)
              for name, e in entries.items()]

    def order(key: str) -> list[str]:
        return [t["name"] for t in sorted(thumbs, key=lambda t: (
            t.get(key) is None, -(t.get(key) or 0.0), t["name"]))]
    rec = st["recs"].get(step) if step is not None else None
    out = {"run": run, "set": {"hash": spec.set_hash, "kind": s["set_kind"],
                               "title": set_title(s)},
           "step": step, "steps": st["computed"], "missing": st["missing"],
           "thumbs": thumbs,
           "order": {"recent": order("recent"), "unstable": order("unstable"),
                     "name": sorted(entries)},
           "labelled": (rec or {}).get("labelled") if s["set_kind"] == "labelled" or any(
               t["labelled"] for t in thumbs) else None,
           "help": HELP}
    out["_etag"] = repr([spec.hash, st["computed"]])
    return out


def _run_block(app: Any, run: str, v: Any, spec: Any, name: str, step: Any,
               entry: Mapping[str, Any]) -> dict[str, Any]:
    st = set_state(app, run, v, spec)
    by_step = st["by_name"].get(name, {})
    steps = sorted(by_step)
    at = snap(step, steps)
    p = by_step.get(at) if at is not None else None
    cols = fixed_colours(by_step)
    out: dict[str, Any] = {"run": run, "steps": steps, "missing": st["missing"],
                           "present": st["present"], "step": at, "colours": cols,
                           "strip": _strip1(by_step),
                           # CPU seconds for ALL the missing checkpoints of this set
                           "estimate_s": estimate_s(st, len(st["by_name"]) or 1)
                           if st["missing"] else 0.0,
                           "payload": None}
    out["estimate_text"] = fmt.dur(max(1.0, out["estimate_s"])) if st["missing"] else ""
    if p is None:
        return out
    if "error" in p:
        out["error"] = p["error"]
        return out
    moves = []
    for i in sorted(range(len(p["moves"])), key=lambda i: -p["moves"][i]["prob"]):
        m = p["moves"][i]
        moves.append({**m, "colour": cols["colour"].get(m["key"], cols["other"]),
                      "f_prob": fmt.prob(m["prob"])})
    from bgrl.render.theme import seat_color
    labels = seat_labels(_gm(v), entry["spec"])
    slot0 = sorted(k for k, x in (p.get("value_seats") or {}).items() if x == "slot0")
    values = [{"stream": k, "seats": [{"seat": int(s), "v": x, "f": fmt.num(x, 3),
                                       "colour": seat_color(int(s)),
                                       "label": labels.get(int(s), f"P{s}")}
                                      for s, x in sorted(d.items(), key=lambda kv: int(kv[0]))],
               "slot0": k in slot0} for k, d in (p.get("values") or {}).items()]
    out["payload"] = {**{k: p.get(k) for k in ("seat", "phase", "ply", "n_legal", "entropy",
                                               "top1_prob", "extras", "heads", "labels_score",
                                               "board")},
                      "seat_label": labels.get(int(p["seat"]), f"P{p['seat']}"),
                      "moves": moves, "values": values, "slot0": slot0,
                      "f_entropy": fmt.num(p["entropy"], 2)}
    wh = st["index"].get(at, {}).get("weights_hash")
    # every rendered viewer: the entry's (omniscient by default) and, in a
    # hidden-information game, the acting seat's own view
    vkeys = list(p.get("boards") or ([p["board"]] if p.get("board") else []))
    out["viewers"] = [{"key": k, "label": "omniscient" if k == "omni" else
                       ("as " + labels.get(int(k[1:]), k.upper()) if k[1:].isdigit()
                        else "seats " + k[1:])} for k in vkeys]
    out["board_urls"] = {k: "/api/gallery/board?" + _q(run=run, set=spec.set_hash, name=name,
                                                       step=at, viewer=k) for k in vkeys}
    out["board_url"] = out["board_urls"].get(vkeys[0]) if vkeys else None
    out["weights_hash"] = wh
    return out


def _vk(entry: Mapping[str, Any]) -> str:
    from bgrl.dash.boards import viewer_key
    return viewer_key(entry.get("viewer"))


def viewer_of(key: str | None, entry: Mapping[str, Any]) -> list[int] | None:
    """A board viewer from its key ('omni', 'p1', 'p0-2'); default: the
    entry's own viewer."""
    if not key:
        return entry.get("viewer")
    if key == "omni":
        return None
    if key.startswith("p"):
        try:
            return [int(x) for x in key[1:].split("-")]
        except ValueError:
            pass
    raise HttpError("bad_request", f"bad viewer {key!r} (omni or pN)", {"field": "viewer"})


def seat_labels(gm: Any, spec: Mapping[str, Any]) -> dict[int, str]:
    """{seat: 'P0' or 'P0 · <role>'} (GameHooks role_of: asymmetric games
    such as factions or sides)."""
    n = gm.num_players(dict(spec))
    try:
        roles = gm.roles(dict(spec)) or []
    except Exception:                              # noqa: BLE001 - a label only
        roles = []
    return {s: f"P{s} · {roles[s]}" if s < len(roles) else f"P{s}" for s in range(n)}


def _gm(v: Any) -> Any:
    from bgrl.core.game import load_game
    return load_game(v.meta.game)


def _q(**kw: Any) -> str:
    from urllib.parse import urlencode
    return urlencode({k: v for k, v in kw.items() if v is not None})


@payload("gallery", "state")
def state_payload(ctx: PanelCtx) -> dict[str, Any]:
    app = ctx.app
    run, v = _one_run(ctx)
    name = ctx.p("name")
    if not name:
        raise HttpError("bad_request", "gallery/state needs ?name=", {"field": "name"})
    mode = ctx.p("mode", "single")
    if mode not in MODES:
        raise HttpError("bad_request", f"mode must be one of {MODES}", {"field": "mode"})
    s, spec = _find_set(app, v, ctx.p("set"))
    entry = next((e for e in s.get("entries") or [] if e["name"] == name), None)
    if entry is None:
        raise HttpError("not_found", f"no state {name!r} in this set", {"what": "state"})
    a = _run_block(app, run, v, spec, name, ctx.p("step"), entry)
    out: dict[str, Any] = {"run": run, "name": name, "mode": mode, "a": a, "b": None,
                           "set": {"hash": spec.set_hash, "kind": s["set_kind"],
                                   "title": set_title(s)},
                           "labels": entry.get("labels"), "meta": entry.get("meta"),
                           "viewer": "omniscient" if entry.get("viewer") is None
                           else "seat " + ", ".join(map(str, entry["viewer"])),
                           "help": HELP, "diff": None}
    other = ctx.runs[1] if len(ctx.runs) > 1 else None
    if mode == "side" or (mode == "diff" and other):
        if other is None:
            raise HttpError("bad_request", "side by side needs a second run", {"field": "runs"})
        vb = ctx.views[other]
        check_pair(v.meta, vb.meta)
        out["b"] = _run_block(app, other, vb, spec, name, ctx.p("step_b") or a["step"], entry)
    elif mode == "diff":
        prev = [x for x in a["steps"] if a["step"] is not None and x < a["step"]]
        sb = ctx.p("step_b") or (prev[-1] if prev else None)
        out["b"] = _run_block(app, run, v, spec, name, sb, entry)
    if mode == "diff":
        pa, pb = _raw(app, run, v, spec, name, a["step"]), \
            _raw(app, out["b"]["run"], ctx.views[out["b"]["run"]], spec, name, out["b"]["step"])
        if pa is not None and pb is not None:
            out["diff"] = diff_block(pa, pb)
            out["diff"]["board_url"] = "/api/gallery/board?" + _q(
                run=run, set=spec.set_hash, name=name, step=a["step"], viewer=_vk(entry),
                b_run=out["b"]["run"], b_step=out["b"]["step"])
    out["_etag"] = repr([spec.hash, a["steps"], (out["b"] or {}).get("steps")])
    return out


def _raw(app: Any, run: str, v: Any, spec: Any, name: str, step: int | None
         ) -> dict | None:
    if step is None:
        return None
    return set_state(app, run, v, spec)["by_name"].get(name, {}).get(step)


# ---- board route (dash.api) --------------------------------------------------------------
def board_response(app: Any, q: Mapping[str, str]) -> tuple[bytes, str]:
    """(body, content type) of GET /api/gallery/board (module doc)."""
    from bgrl.dash import boards
    run = q.get("run") or ""
    (run,) = app.check_runs([run])
    v = app.view(run)
    s, spec = _find_set(app, v, q.get("set"))
    name = q.get("name") or ""
    entry = next((e for e in s.get("entries") or [] if e["name"] == name), None)
    if entry is None:
        raise HttpError("not_found", f"no state {name!r} in this set", {"what": "state"})
    viewer = viewer_of(q.get("viewer"), entry)
    got = boards.load_board(app.store, spec.set_hash, name, viewer)
    if got is None:
        raise HttpError("not_found", "this board is drawn by the gallery job; compute it first",
                        {"what": "board"})
    rec, data = got
    if rec.get("format") != "svg":
        return data, "image/png"
    step = q.get("step")
    if not step:
        return data, "image/svg+xml"
    st = set_state(app, run, v, spec)
    pa = st["by_name"].get(name, {}).get(int(step))
    if pa is None or "error" in pa:
        return data, "image/svg+xml"
    wa = st["index"][int(step)]["weights_hash"]
    if q.get("b_run") and q.get("b_step"):
        (rb,) = app.check_runs([q["b_run"]])
        vb = app.view(rb)
        if rb != run:
            check_pair(v.meta, vb.meta)
        sb = set_state(app, rb, vb, spec)
        pb = sb["by_name"].get(name, {}).get(int(q["b_step"]))
        if pb is None or "error" in pb:
            raise HttpError("not_found", "the second checkpoint has no result here", {})
        wb = sb["index"][int(q["b_step"])]["weights_hash"]
        out = boards.overlay_board(app.store, spec.set_hash, name, viewer,
                                   diff_block(pa, pb)["heat"], key=f"{wa}|{wb}",
                                   scale="diverging", legend="A - B")
    else:
        out = boards.overlay_board(app.store, spec.set_hash, name, viewer, pa.get("mass") or {},
                                   key=wa, scale="seq01", legend=f"policy P{pa['seat']}")
    return out["svg"].encode("utf-8"), "image/svg+xml"


# ---- the one-click sample -------------------------------------------------------------------
@action("gallery", "sample")
def sample_action(app: Any, body: Any) -> dict:
    """Freeze the game's declared states and draw the default stratified set
    (kept when it exists). Never automatic: the page's button calls it."""
    from bgrl.core.errors import ConfigError
    from bgrl.dash import states
    if not isinstance(body, Mapping) or not isinstance(body.get("run"), str):
        raise HttpError("bad_request", "sample needs {run}", {"field": "run"})
    (run,) = app.check_runs([body["run"]])
    v = app.view(run)
    try:
        dpath, dnew = states.freeze_declared(app.store, v.meta)
        path, created, s = states.sample(app.store, v.meta)
    except ConfigError as exc:
        raise HttpError("conflict", str(exc), {}) from None
    return {"path": str(path), "created": created, "n": len(s["entries"]),
            "declared": None if dpath is None else str(dpath), "hash": s["hash"]}


# ---- figures --------------------------------------------------------------------------------
def _state_series(ctx: PanelCtx) -> tuple[str, dict[int, dict], dict]:
    run, v = _one_run(ctx)
    name = ctx.p("name")
    if not name:
        raise HttpError("bad_request", "needs ?name=", {"field": "name"})
    _s, spec = _find_set(ctx.app, v, ctx.p("set"))
    st = set_state(ctx.app, run, v, spec)
    by_step = {s: p for s, p in st["by_name"].get(name, {}).items() if "error" not in p}
    return run, by_step, st


def _tag(fig: dict, st: Mapping[str, Any]) -> dict:
    fig.setdefault("meta", {})["_etag"] = repr([st["ih"], st["computed"]])
    return _one_step(fig)


def _one_step(fig: dict) -> dict:
    """A figure whose traces sit on ONE step: a single labelled tick instead
    of Plotly's auto range around it (ticks like 217.999k)."""
    xs = {x for tr in fig.get("data") or [] for x in (tr.get("x") or []) if x is not None}
    if len(xs) == 1:
        s = next(iter(xs))
        for k, ax in fig["layout"].items():
            if k.startswith("xaxis") and isinstance(ax, dict):
                ax.update(tickvals=[s], ticktext=[fmt.step(s)],
                          range=[s - max(1.0, abs(s) * 0.05), s + max(1.0, abs(s) * 0.05)])
    return fig


def _no_results(ctx: PanelCtx, run: str) -> dict:
    return empty("no gallery results for this state yet",
                 "compute the gallery job for the run's checkpoints (CPU, in the background)",
                 f"bgrl-dash compute {run} --game {ctx.app.scope.pkg} --jobs gallery --missing")


@panel("gallery", "top_moves")
def top_moves_panel(ctx: PanelCtx) -> dict:
    run, by_step, st = _state_series(ctx)
    if not by_step:
        return _tag(_no_results(ctx, run), st)
    cols = fixed_colours(by_step)
    steps = sorted(by_step)
    fig = base.figure(y_title="probability", scale="prob")
    for key in cols["order"][:cols["n_coloured"]]:
        ys = [next((m["prob"] for m in by_step[s]["moves"] if m["key"] == key), 0.0)
              for s in steps]
        base.add(fig, {"type": "scatter", "mode": "lines+markers", "name": cols["label"][key],
                       "x": steps, "y": ys, "showlegend": True,
                       "line": {"color": cols["colour"][key], "width": 2},
                       "marker": {"size": 5, "color": cols["colour"][key]},
                       "hovertemplate": "%{y:.3f} at step %{x}<extra>%{fullData.name}</extra>"},
                 scale="prob", role="move", no_smooth=True)
    coloured = set(cols["order"][:cols["n_coloured"]])
    other = [round(sum(m["prob"] for m in by_step[s]["moves"] if m["key"] not in coloured), 6)
             for s in steps]
    if any(o > 1e-6 for o in other):
        base.add(fig, {"type": "scatter", "mode": "lines", "name": "other moves", "x": steps,
                       "y": other, "showlegend": True,
                       "line": {"color": cols["other"], "width": 1.5, "dash": "dot"},
                       "hovertemplate": "%{y:.3f} at step %{x}<extra>other moves</extra>"},
                 scale="prob", role="move", no_smooth=True)
    fig["layout"]["yaxis"]["range"] = [0, 1.02]
    return _tag(base.finalize(fig, None), st)


@panel("gallery", "entropy")
def entropy_panel(ctx: PanelCtx) -> dict:
    run, by_step, st = _state_series(ctx)
    if not by_step:
        return _tag(_no_results(ctx, run), st)
    steps = sorted(by_step)
    fig = base.figure(y_title="entropy (0 one move, 1 uniform)", scale="entropy01")
    from bgrl.dash.figures import series
    series.line(fig, style=ctx.styles[run], x=steps, y=[by_step[s]["entropy"] for s in steps],
                scale="entropy01", hover_rows=["entropy"],
                customdata=[[fmt.num(by_step[s]["entropy"], 3)] for s in steps])
    fig["layout"]["yaxis"]["range"] = [0, 1.02]
    return _tag(base.finalize(fig, None), st)


@panel("gallery", "values")
def values_panel(ctx: PanelCtx) -> dict:
    """Per-seat value vs step, one panel per stream (each its own scale); a
    slot-0 stream says so in its title."""
    from bgrl.render.theme import seat_color
    run, by_step, st = _state_series(ctx)
    if not by_step:
        return _tag(_no_results(ctx, run), st)
    v = ctx.views[run]
    s_, _spec = _find_set(ctx.app, v, ctx.p("set"))
    entry = next((e for e in s_.get("entries") or [] if e["name"] == ctx.p("name")), {})
    names = seat_labels(_gm(v), entry.get("spec") or {}) if entry else {}
    steps = sorted(by_step)
    streams = list(dict.fromkeys(k for p in by_step.values() for k in p.get("values") or {}))
    figs, titles = [], []
    for k in streams:
        fig = base.figure(y_title=k, scale=f"value:{k}")
        seats = sorted({int(x) for p in by_step.values() for x in (p["values"].get(k) or {})})
        for seat in seats:
            ys = [(by_step[s]["values"].get(k) or {}).get(str(seat),
                  (by_step[s]["values"].get(k) or {}).get(seat)) for s in steps]
            who = names.get(seat, f"P{seat}")
            base.add(fig, {"type": "scatter", "mode": "lines+markers", "name": who,
                           "x": steps, "y": ys, "showlegend": True,
                           "line": {"color": seat_color(seat), "width": 2},
                           "marker": {"size": 5, "color": seat_color(seat)},
                           "hovertemplate": "%{y:.3f} at step %{x}<extra>" + who + "</extra>"},
                     scale=f"value:{k}", role="seat", no_smooth=True)
        slot0 = any((p.get("value_seats") or {}).get(k) == "slot0" for p in by_step.values())
        figs.append(base.finalize(fig, None))
        titles.append(f"{k} · slot 0 only" if slot0 else f"{k} · every seat")
    if len(figs) == 1:
        out = figs[0]
        out["layout"]["title"] = {"text": titles[0]}
        return _tag(out, st)
    out = multiples.combine(figs, titles=titles, panel_height=160, shared_y="none")
    out["layout"]["showlegend"] = False
    return _tag(out, st)


@panel("gallery", "labelled")
def labelled_panel(ctx: PanelCtx) -> dict:
    run, v = _one_run(ctx)
    s, spec = _find_set(ctx.app, v, ctx.p("set"))
    st = set_state(ctx.app, run, v, spec)
    pts = [(step, r.get("labelled") or {}) for step, r in sorted(st["recs"].items())
           if (r.get("labelled") or {}).get("n_scored")]
    if not pts:
        return _tag(empty("no labelled state in this set",
                          "a game declares labelled states in its dashboard declaration"), st)
    t = theme.tokens()
    fig = base.figure(y_title="share of states / policy mass", scale="share01")
    for key, name, colour, dash in (("blunder_rate", "blunder rate", t["bad"], "solid"),
                                    ("suspect_rate", "suspect top move", t["serious"], "dash"),
                                    ("expected_mass", "mass on expected moves", t["ok"], "solid"),
                                    ("suspect_mass", "mass on suspect moves", t["muted"], "dot")):
        ys = [p.get(key) for _s, p in pts]
        if all(y is None for y in ys):
            continue
        base.add(fig, {"type": "scatter", "mode": "lines+markers", "name": name,
                       "x": [s for s, _p in pts], "y": ys, "showlegend": True,
                       "line": {"color": colour, "width": 2, "dash": dash},
                       "marker": {"size": 5, "color": colour},
                       "hovertemplate": "%{y:.3f} at step %{x}<extra>" + name + "</extra>"},
                 scale="share01", role="metric", no_smooth=True)
    fig["layout"]["yaxis"]["range"] = [0, 1.02]
    return _tag(base.finalize(fig, None), st)


@panel("gallery", "value_health")
def value_health_panel(ctx: PanelCtx) -> dict:
    """Per stream: the fixed set's error vs step (line), on-policy (ring)
    and in-window (dot) points; one panel per stream."""
    run, v = _one_run(ctx)
    spec = V.current_inputs(v.meta, ctx.app.store)
    if spec is None:
        return empty("no value results for this run yet",
                     "the value job scores every checkpoint on one frozen set of positions",
                     f"bgrl-dash compute {run} --game {ctx.app.scope.pkg} --jobs value --missing")
    index = _index(ctx.app, run)
    recs = V.load_results(ctx.app.store, index, spec.hash)
    if not recs:
        return empty("no value results for this run yet", "",
                     f"bgrl-dash compute {run} --game {ctx.app.scope.pkg} --jobs value --missing")
    t = theme.tokens()
    st = ctx.styles[run]
    steps = sorted(recs)
    streams = list((recs[steps[-1]].get("fixed") or {}).get("streams") or {})
    figs, titles = [], []
    for k in streams:
        kind = recs[steps[-1]]["fixed"]["streams"][k]["kind"]
        err = "brier" if kind == "prob" else "mse"
        sid = f"value_{err}:{k}"
        fig = base.figure(y_title=err.upper() if err == "mse" else "Brier", scale=sid)
        ys = [((recs[s].get("fixed") or {}).get("streams", {}).get(k, {})
               .get("overall", {}).get(err)) for s in steps]
        base.add(fig, {"type": "scatter", "mode": "lines+markers", "name": "fixed set",
                       "x": steps, "y": ys, "line": {"color": st.colour, "width": 2},
                       "marker": {"size": 5, "color": st.colour},
                       "hovertemplate": "%{y:.4f} at step %{x}<extra>fixed set</extra>"},
                 scale=sid, run=run, role="series", no_smooth=True)
        lay.add_key(fig, "line", "fixed set (same positions for every checkpoint)")
        for which, mark, symbol in (("on_policy", "ring", "circle-open"),
                                    ("in_window", "dot", "circle")):
            xs, ys2, cd = [], [], []
            for s in steps:
                blk = recs[s].get(which)
                val = ((blk or {}).get("streams", {}).get(k, {}).get("overall", {}).get(err))
                if val is not None:
                    xs.append(s)
                    ys2.append(val)
                    cd.append([blk.get("shard", "")])
            if xs:
                base.add(fig, {"type": "scatter", "mode": "markers", "name": which, "x": xs,
                               "y": ys2, "customdata": cd,
                               "marker": {"symbol": symbol, "size": 10, "color": t["text2"],
                                          "line": {"width": 2, "color": t["text2"]}},
                               "hovertemplate": "%{y:.4f} at step %{x} (%{customdata[0]})"
                                                "<extra></extra>"},
                         scale=sid, run=run, role="marks", no_smooth=True)
                lay.add_key(fig, mark, "its own games (never trained on)" if which == "on_policy"
                            else "the games just before (trained on)")
        figs.append(base.finalize(fig, None))
        titles.append(f"{k} · {err if err == 'mse' else 'Brier'} (lower is better)")
    out = figs[0] if len(figs) == 1 else multiples.combine(figs, titles=titles,
                                                           panel_height=160, shared_y="none")
    if len(figs) == 1:
        out["layout"]["title"] = {"text": titles[0]}
    else:
        out["meta"]["encoding"] = lay.merge_keys(figs)
    out["meta"]["_etag"] = repr([spec.hash, steps])
    return _one_step(out)


__all__ = ["tv", "fixed_colours", "snap", "strip", "diff_block", "check_pair", "set_state",
           "estimate_s", "board_response", "sample_action", "OVERVIEW", "TOP_K", "MODES"]

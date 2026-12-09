"""The Gallery view on a real (tiny) Goofspiel run, CPU: sets with
coverage, the thumbnail grid, one state with fixed move colours, side by
side (same module + schema only), the A-B difference (moves and board), the
figures, the board route and the one-click sample."""

import json
from types import SimpleNamespace

import pytest

from bgrl.analysis.cpu import cpu_guard
from bgrl.core.dashdecl import DashDecl
from bgrl.core.game import load_game
from bgrl.core.records import _new_state, move_to_json
from bgrl.dash import decl as D
from bgrl.dash import jobs, panels, theme, views
from bgrl.dash import states as S
from bgrl.dash.figures import base
from bgrl.dash.meta import run_meta
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashCore
from bgrl.dash.store import Store
from bgrl.dash.views import gallery as GV
from bgrl.play.httpcore import Ctx, HttpError, Raw

from fixtures.analysis_toy import GOOF_REF, build_toy_run
from support.fixture_copy import copy_fixture

GOOF = load_game(GOOF_REF)
SPEC = {"num_players": 2, "n_cards": 6}


def _declared():
    out = []
    for k in (1, 3):
        st = _new_state(GOOF, dict(SPEC), k, None)
        moves = []
        for _ in range(k):
            m = st.legal_moves()[0]
            moves.append(move_to_json(m))
            st.apply(m)
        legal = st.legal_moves()
        out.append({"name": f"after_{k}", "spec": dict(SPEC), "seed": k, "moves": moves,
                    "labels": {"expected": [move_to_json(legal[0])],
                               "suspect": [move_to_json(legal[-1])]}})
    return out


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """runs/toy and runs/toy2 (a copy: same module, schema and weights), a
    stratified + a declared labelled set, gallery and value jobs on toy."""
    root = tmp_path_factory.mktemp("gal_runs")
    toy = build_toy_run(root)
    copy_fixture(toy.path, root / "toy2")
    sj = root / "toy2" / "state.json"
    sj.write_text(json.dumps({**json.loads(sj.read_text(encoding="utf-8")), "run_id": "toy2"}),
                  encoding="utf-8")
    store = Store(root, "bgrl", override=tmp_path_factory.mktemp("gal_store")).ensure()
    meta = run_meta(toy.path)
    mp = pytest.MonkeyPatch()
    fake = D.Decl(meta.game, dash=DashDecl.from_value({"states": _declared}), declared=True)
    mp.setattr(D, "decl_for", lambda game: fake)
    try:
        S.sample(store, meta, n=6, seed=1)
        st = jobs.run_compute(store, meta, jobs=["gallery", "value"],
                              guard=cpu_guard(threads=2), out=None)
    finally:
        mp.undo()
    assert st["failed"] == 0 and st["done"] == 9          # 3 ckpts x (2 sets + value)
    views.load_all()
    core = DashCore(root, resolve_scope("bgrl"), store=store, clock=lambda: 0.0)
    return SimpleNamespace(root=root, store=store, core=core, meta=meta)


def _ctx(env, runs, **params):
    vs = env.core.refresh_many(runs)
    return panels.PanelCtx(env.core, runs, vs, {k: str(v) for k, v in params.items()},
                           base.run_styles(runs, runs))


def _sets(env):
    return views.PAYLOADS[("gallery", "sets")](_ctx(env, ["toy"]))


def _set_hash(env, kind):
    return next(s["hash"] for s in _sets(env)["sets"] if s["kind"] == kind)


def _first_name(env, h):
    g = views.PAYLOADS[("gallery", "grid")](_ctx(env, ["toy"], set=h))
    return g["thumbs"][0]["name"], g


def test_sets_grid_and_panels(env):
    p = _sets(env)
    kinds = sorted(s["kind"] for s in p["sets"])
    assert kinds == ["labelled", "stratified"] and not p["sample"]["offer"]
    for s in p["sets"]:
        assert s["computed"] == s["present"] == 3 and s["missing"] == 0 and not s["compute_text"]
    assert p["value"] == {"computed": 3, "missing": 0} and p["viewer"] == "omniscient"
    h = _set_hash(env, "stratified")
    name, g = _first_name(env, h)
    assert g["step"] == 20 and g["steps"] == [0, 10, 20] and len(g["thumbs"]) == 6
    t = g["thumbs"][0]
    assert t["board"] == "omni" and 0 <= t["entropy"] <= 1 and t["top_label"]
    assert len(t["strip"]) == 2 and all(0 <= x["tv"] <= 1 for x in t["strip"])
    assert t["recent"] == t["strip"][-1]["tv"]
    rec = g["order"]["recent"]
    assert sorted(rec) == sorted(g["order"]["name"])
    by = {x["name"]: x for x in g["thumbs"]}
    assert [by[n]["recent"] for n in rec] == sorted((by[n]["recent"] for n in rec), reverse=True)
    # a step between checkpoints snaps to the nearest computed one
    g12 = views.PAYLOADS[("gallery", "grid")](_ctx(env, ["toy"], set=h, step=12))
    assert g12["step"] == 10
    assert GV.snap(15, [0, 10, 20]) == 20 and GV.snap(None, [0, 10]) == 10
    assert GV.snap(5, []) is None
    # figures of one state + the labelled set + value health: drawn, layout rules kept
    figs = {n: panels.build("gallery", n, _ctx(env, ["toy"], set=h, name=name))
            for n in ("top_moves", "entropy", "values")}
    lab = _set_hash(env, "labelled")
    figs["labelled"] = panels.build("gallery", "labelled", _ctx(env, ["toy"], set=lab))
    figs["value_health"] = panels.build("gallery", "value_health", _ctx(env, ["toy"]))
    for n, f in figs.items():
        assert not f["meta"].get("empty"), n
        assert f["meta"]["size"]["kind"] in ("single", "grid", "rows"), n
        assert not any(tr.get("showlegend") and (tr.get("meta") or {}).get("run")
                       for tr in f["data"]), n
    assert any("slot 0 only" in str(a.get("text", "")) for a in
               figs["values"]["layout"].get("annotations", [])) or \
        "slot 0 only" in str(figs["values"]["layout"].get("title"))
    names = [tr["name"] for tr in figs["labelled"]["data"]]
    assert "suspect top move" in names and "mass on expected moves" in names
    vh = figs["value_health"]
    assert any(tr["name"] == "on_policy" for tr in vh["data"])     # toy/0 and toy/10 own shards
    # the labelled grid carries the set's rates at the shown checkpoint
    gl = views.PAYLOADS[("gallery", "grid")](_ctx(env, ["toy"], set=lab))
    assert gl["labelled"]["n_scored"] == 2


def test_viewers_and_role_labels(env):
    """Hidden information: the omniscient board and the acting seat's own
    view, both served; seats carry their game role when role_of exists."""
    h = _set_hash(env, "stratified")
    name, _g = _first_name(env, h)
    a = views.PAYLOADS[("gallery", "state")](_ctx(env, ["toy"], set=h, name=name))["a"]
    seat = a["payload"]["seat"]
    assert [v["key"] for v in a["viewers"]] == ["omni", f"p{seat}"]
    assert a["viewers"][1]["label"] == f"as P{seat}" and a["payload"]["seat_label"] == f"P{seat}"
    fn, groups = env.core.router.match("GET", "/api/gallery/board")
    bodies = {}
    for k, url in a["board_urls"].items():
        q = dict(x.split("=", 1) for x in url.split("?", 1)[1].split("&"))
        out = fn(Ctx(env.core, groups, q, None, {}), None)
        bodies[k] = out.body
    assert bodies["omni"] != bodies[f"p{seat}"]          # the other hand is face down
    with pytest.raises(HttpError):
        GV.viewer_of("seat1", {})
    assert GV.viewer_of("p0-2", {}) == [0, 2] and GV.viewer_of(None, {"viewer": [1]}) == [1]
    # roles (asymmetric games: factions, sides)
    fake = SimpleNamespace(num_players=lambda spec: 3,
                           roles=lambda spec: ["Red", "Green", "Blue"])
    assert GV.seat_labels(fake, {}) == {0: "P0 · Red", 1: "P1 · Green", 2: "P2 · Blue"}
    plain = SimpleNamespace(num_players=lambda spec: 2, roles=lambda spec: None)
    assert GV.seat_labels(plain, {}) == {0: "P0", 1: "P1"}


def test_fixed_move_colours_stable_across_ckpts(env):
    h = _set_hash(env, "stratified")
    name, _g = _first_name(env, h)
    blocks = [views.PAYLOADS[("gallery", "state")](_ctx(env, ["toy"], set=h, name=name, step=s))
              ["a"] for s in (0, 10, 20)]
    assert [b["step"] for b in blocks] == [0, 10, 20]
    assert blocks[0]["colours"] == blocks[1]["colours"] == blocks[2]["colours"]
    for b in blocks:                 # each move's colour in the table is the fixed one
        for m in b["payload"]["moves"]:
            assert m["colour"] == b["colours"]["colour"].get(m["key"], b["colours"]["other"])
    pal = theme.tokens()["moves"]
    cols = blocks[0]["colours"]
    coloured = [cols["colour"][k] for k in cols["order"][:cols["n_coloured"]]]
    assert coloured == pal[:len(coloured)] and len(set(coloured)) == len(coloured)
    # pure rule: union of top-k ordered by PEAK mass; past 5 moves -> 'other'
    def pl(probs):
        mv = [{"key": k, "label": k.upper(), "prob": p} for k, p in probs.items()]
        top = sorted(range(len(mv)), key=lambda i: -mv[i]["prob"])[:5]
        return {"moves": mv, "top": top}
    by = {0: pl({"a": 0.5, "b": 0.3, "c": 0.2}), 10: pl({"a": 0.1, "d": 0.9}),
          20: pl({"e": 0.2, "f": 0.2, "g": 0.2, "h": 0.2, "a": 0.2})}
    fc = GV.fixed_colours(by)
    assert fc["order"][:3] == ["d", "a", "b"]           # peaks 0.9, 0.5, 0.3
    assert [fc["colour"][k] for k in fc["order"][:5]] == pal
    assert all(fc["colour"][k] == fc["other"] for k in fc["order"][5:])
    assert GV.fixed_colours({s: by[s] for s in (20, 0, 10)}) == fc      # order-free
    assert fc["label"]["d"] == "D"


def test_side_by_side_requires_schema_match(env):
    a = SimpleNamespace(run_id="a", module="m:G", schema_hash="s1")
    GV.check_pair(a, SimpleNamespace(run_id="b", module="m:G", schema_hash="s1"))
    with pytest.raises(HttpError) as e:
        GV.check_pair(a, SimpleNamespace(run_id="b", module="m:G", schema_hash="s2"))
    assert e.value.code == "conflict" and "encoder schemas differ" in e.value.message
    with pytest.raises(HttpError) as e:
        GV.check_pair(a, SimpleNamespace(run_id="b", module="other:G", schema_hash="s1"))
    assert e.value.code == "conflict" and "different game modules" in e.value.message
    # two runs of one module + schema: both blocks, the copy's results are the same weights
    h = _set_hash(env, "stratified")
    name, _g = _first_name(env, h)
    p = views.PAYLOADS[("gallery", "state")](_ctx(env, ["toy", "toy2"], set=h, name=name,
                                                  mode="side"))
    assert p["b"]["run"] == "toy2" and p["b"]["steps"] == p["a"]["steps"]
    assert p["b"]["payload"]["moves"] == p["a"]["payload"]["moves"]
    with pytest.raises(HttpError) as e:               # side by side needs a second run
        views.PAYLOADS[("gallery", "state")](_ctx(env, ["toy"], set=h, name=name, mode="side"))
    assert e.value.code == "bad_request"
    # the payload refuses a second run of another schema (check_pair on the real metas)
    ctx = _ctx(env, ["toy", "toy2"], set=h, name=name, mode="side")
    real = ctx.views["toy2"]
    ctx.views = {**ctx.views, "toy2": SimpleNamespace(
        meta=SimpleNamespace(run_id="toy2", module=real.meta.module, schema_hash="f" * 16))}
    with pytest.raises(HttpError) as e:
        views.PAYLOADS[("gallery", "state")](ctx)
    assert e.value.code == "conflict"


def test_diff_overlay_values(env):
    pa = {"moves": [{"key": "x", "label": "X", "prob": 0.7}, {"key": "y", "label": "Y",
                                                               "prob": 0.3}],
          "mass": {"h1": 0.7, "h2": 0.3}}
    pb = {"moves": [{"key": "x", "label": "X", "prob": 0.2}, {"key": "z", "label": "Z",
                                                               "prob": 0.8}],
          "mass": {"h1": 0.2, "h3": 0.8}}
    d = GV.diff_block(pa, pb)
    rows = {r["key"]: r for r in d["moves"]}
    assert rows["x"]["delta"] == pytest.approx(0.5) and rows["z"]["delta"] == pytest.approx(-0.8)
    assert rows["y"]["b"] == 0.0 and d["moves"][0]["key"] == "z"     # largest |delta| first
    assert d["heat"] == pytest.approx({"h1": 0.75, "h2": 0.65, "h3": 0.1})
    assert d["tv"] == pytest.approx(0.8)
    # on the real run: newest vs the previous checkpoint of the same run
    h = _set_hash(env, "stratified")
    name, _g = _first_name(env, h)
    p = views.PAYLOADS[("gallery", "state")](_ctx(env, ["toy"], set=h, name=name, mode="diff"))
    assert p["a"]["step"] == 20 and p["b"]["step"] == 10 and p["b"]["run"] == "toy"
    pa_ = {m["key"]: m["prob"] for m in p["a"]["payload"]["moves"]}
    pb_ = {m["key"]: m["prob"] for m in p["b"]["payload"]["moves"]}
    for r in p["diff"]["moves"]:
        assert r["delta"] == pytest.approx(pa_.get(r["key"], 0) - pb_.get(r["key"], 0), abs=1e-6)
    # the board route: plain board, policy overlay, A-B overlay (different SVGs)
    fn, groups = env.core.router.match("GET", "/api/gallery/board")

    def get(**q):
        out = fn(Ctx(env.core, groups, {k: str(v) for k, v in q.items()}, None, {}), None)
        assert isinstance(out, Raw) and out.ctype == "image/svg+xml"
        return out.body
    plain = get(run="toy", set=h, name=name)
    single = get(run="toy", set=h, name=name, step=20)
    diff = get(run="toy", set=h, name=name, step=20, b_run="toy", b_step=10)
    assert plain.startswith(b"<svg") and single.startswith(b"<svg") and diff.startswith(b"<svg")
    # Goofspiel anchors the mover's cards (hand:me:N) on the omniscient board too
    assert p["diff"]["heat"] and all(k.startswith("hand:me:") for k in p["diff"]["heat"])
    assert len({plain, single, diff}) == 3 and b"overlay" in single
    assert "board_url" in p["diff"] and "b_step=10" in p["diff"]["board_url"]
    with pytest.raises(HttpError):
        get(run="toy", set=h, name="nope", step=20)


def test_estimate_and_single_step_axis():
    # the estimate is the TOTAL for the missing checkpoints (mean seconds of the
    # computed ones x missing); before any result: load + per-state default
    st = {"recs": {0: {"seconds": 2.0}, 10: {"seconds": 4.0}}, "missing": [20, 30]}
    assert GV.estimate_s(st, 24) == 6.0
    assert GV.estimate_s({"recs": {}, "missing": [1]}, 10) == pytest.approx(
        GV.LOAD_S + 10 * GV.DEFAULT_S_PER_STATE)
    fig = base.figure()
    base.add(fig, {"type": "scatter", "x": [218000], "y": [0.1]})
    GV._one_step(fig)
    ax = fig["layout"]["xaxis"]
    assert ax["tickvals"] == [218000] and ax["range"][0] < 218000 < ax["range"][1]
    two = base.figure()
    base.add(two, {"type": "scatter", "x": [0, 10], "y": [0.1, 0.2]})
    assert "tickvals" not in GV._one_step(two)["layout"]["xaxis"]


def test_sample_action_and_empty_run(env, tmp_path):
    store = Store(env.root, "bgrl", override=tmp_path / "s2").ensure()
    core = DashCore(env.root, resolve_scope("bgrl"), store=store, clock=lambda: 0.0)
    ctx = panels.PanelCtx(core, ["toy"], core.refresh_many(["toy"]), {},
                          base.run_styles(["toy"], ["toy"]))
    p = views.PAYLOADS[("gallery", "sets")](ctx)
    assert p["sets"] == [] and p["sample"]["offer"] and "states sample" in p["sample_command"]
    with pytest.raises(HttpError):
        views.PAYLOADS[("gallery", "grid")](ctx)
    r = views.ACTIONS[("gallery", "sample")](core, {"run": "toy"})
    assert r["created"] and r["n"] == S.DEFAULT_N
    r2 = views.ACTIONS[("gallery", "sample")](core, {"run": "toy"})
    assert not r2["created"] and r2["path"] == r["path"]
    p = views.PAYLOADS[("gallery", "sets")](ctx)
    s = p["sets"][0]
    assert s["kind"] == "stratified" and s["missing"] == 3 and "Compute 3 missing" in \
        s["compute_text"] and "CPU" in s["compute_text"]
    assert not p["sample"]["offer"]

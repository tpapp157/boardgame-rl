"""The role axis for asymmetric games: per_role keys fan out by the game's
role, the learner / other row split is 'row_role', Strength scores per
(anchor, N, role) with the role's own fair share, Studies reads a fixed
seat -> role tournament as faction balance, Health draws per-role small
multiples (a heatmap past 4 panels), and a game without role_of shows none
of it. Fixtures: tests/fixtures/dash/asym_runs (synthetic game
fixtures/dash/asym_game.py, tools/make_dash_fixtures.py --asym) and the
runs of a symmetric game in tests/fixtures/dash/runs. CPU only."""

import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from bgrl.dash import decl as D
from bgrl.dash import fitworker, keys as K, panels, panels_check, roles as R, studies, views
from bgrl.dash import tables as T
from bgrl.dash.figures import base
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.dash.views import studies as SV

from fixtures.dash.asym_game import DISPLAY_NAME, GAME_REF, SCOPE, pin_asym
from support.fixture_copy import copy_fixture

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash"
ASYM = FIX / "asym_runs"
RUNS = FIX / "runs"
NOW = 1795400000.0
ASYM_RUNS = ["asym_a", "asym_b"]
TESTS = str(Path(__file__).resolve().parents[2])


def _app(root, scope, tmp_path):
    views.load_all()
    return DashApp(root, resolve_scope(scope),
                   store=Store(root, scope.split(".")[0], override=tmp_path / "store"),
                   clock=lambda: NOW)


def _ctx(app, runs, **params):
    vs = app.refresh_many(runs)
    return panels.PanelCtx(app, runs, vs, params, base.run_styles(runs, runs))


@pytest.fixture()
def asym(tmp_path, monkeypatch):
    monkeypatch.setitem(studies.DEFAULT_OPTIONS, "n_boot", 20)
    pin_asym()
    return _app(ASYM, SCOPE, tmp_path)


def _rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def _role_titles(fig):
    return sorted(a["text"].split(" · ")[0] for a in fig["layout"].get("annotations") or []
                  if "per role" in str(a.get("text")))


# ---- the key layer ---------------------------------------------------------------------
def test_per_role_keys_fan_out(asym):
    ev = next(e for e in _rows(ASYM / "asym_a" / "logs" / "metrics.jsonl")
              if e.get("kind") == "round")
    got = {(k, d): v for k, d, v in K.normalise(ev)}
    pr = ev["per_role"]
    for role in ("side_a", "side_b"):
        assert got[("per_role.result_mean", (("role", role),))] == pr[role]["result_mean"]
        assert got[("per_role.games", (("role", role),))] == pr[role]["games"]
    assert not any(k.startswith("per_role.side_") for k, _d in got)    # ids are dims
    ep = next(e for e in _rows(ASYM / "asym_a" / "logs" / "metrics.jsonl")
              if e.get("kind") == "epoch")
    assert ("derived.rows_by_role", (("row_role", "learner"),)) in \
        {(k, d) for k, d, _v in K.normalise(ep)}
    # through the run's tables: one key per field, split by the game's role
    ctx = _ctx(asym, ASYM_RUNS)
    ks = T.keyset(ctx.views["asym_a"].tables)
    assert ks["per_role.result_mean"] == ["role"] and ks["per_role.games"] == ["role"]
    assert "role" in ks.get("per_role.result_ci", ["role"])
    assert ks["derived.rows_by_role"] == ["row_role"]
    assert "role" in K.SPLIT_DIMS and "row_role" in K.SPLIT_DIMS and "seat" not in K.SPLIT_DIMS
    assert R.role_names(ctx.views["asym_a"]) == ["side_a", "side_b"]
    # the header name: the declaration's display_name
    from bgrl.dash.scope import display_name
    dc = D.cache_of(asym).decl_for
    assert display_name(asym.scope, [GAME_REF], dc) == DISPLAY_NAME
    pin_asym(dash={})                         # no display_name: the GameModule name
    assert display_name(asym.scope, [GAME_REF], D.cache_of(asym).decl_for) == "sidegame"


def test_row_role_golden():
    """keyset_hx.json: the learner / other row split is 'row_role'; no key of
    a symmetric game carries the game-role dimension."""
    ks = json.loads((FIX / "keyset_hx.json").read_text(encoding="utf-8"))
    assert ks["derived.rows_by_role"] == ["row_role"]
    assert ks["metrics.trained_rows.by_role"] == ["row_role"]
    assert not any("role" in d for d in ks.values()), "a symmetric game has no roles"
    assert not any("seat" in d for d in ks.values())
    assert K.FANOUT["derived.rows_by_role"] == ("row_role",)
    assert K.FANOUT["metrics.trained_rows.by_role"] == ("row_role",)
    assert K.FANOUT["per_role"] == ("role",)
    assert not any(d == "per_role" or d.startswith("per_role.") for d in K.DENY)


# ---- Strength per role -----------------------------------------------------------------
def _expected_share(rows, latest, bot, role):
    """The newest checkpoint's share of the wins over the games where it held
    `role` against `bot` (seat 0 = side_a)."""
    seat = {"side_a": 0, "side_b": 1}[role]
    wins = [r["returns"]["win"][seat] for r in rows
            if r["composition"].get(bot) == 1 and r["slots"][seat]["entrant"] == latest]
    return sum(wins) / len(wins), len(wins)


@pytest.mark.parametrize("run", ASYM_RUNS)    # asym_a logs slot roles; asym_b needs role_of
def test_anchor_scores_per_role(asym, run):
    ctx = _ctx(asym, ASYM_RUNS)
    s = ctx.views[run].strength
    ro = s["roles"]
    assert ro["names"] == ["side_a", "side_b"]
    assert ro["seat_roles"] == {0: "side_a", 1: "side_b"}
    rows = _rows(ASYM / run / "eval" / "mini_c0007" / "results.jsonl")
    latest = f"{run}/16000"
    rounds = [e for e in _rows(ASYM / run / "logs" / "metrics.jsonl") if e.get("kind") == "round"]
    seen = set()
    for sid, a in ro["anchors"].items():
        assert sid.endswith(f"@role={a['role']}") and a["n"] == 2
        assert a["design"] == "bot_vs_learners" and len(a["points"]) == 8
        p = a["points"][-1]
        share, n = _expected_share(rows, latest, a["anchor"], a["role"])
        assert p["score"] == pytest.approx(2 * share) and p["n_games"] == n
        assert p["step"] == 16000 and p["cycle"] == 7 and p["ceiling"] == 2
        assert p["lo"] - 1e-9 <= p["score"] <= p["hi"] + 1e-9 and p["hi"] <= 2 + 1e-9
        # the ROLE's fair share: its self-play share x N, same cycle
        want = rounds[7]["per_role"][a["role"]]["result_mean"] * 2
        assert p["fair"] == pytest.approx(want) and p["fair_from"] == "self-play"
        assert a["fair_from"] == "self-play"
        seen.add((a["anchor"], a["role"]))
    assert seen == {(b, r) for b in ("bot:random", "bot:greedy") for r in ("side_a", "side_b")}
    fa = next(a for a in ro["anchors"].values() if a["role"] == "side_a")["fair"]
    fb = next(a for a in ro["anchors"].values() if a["role"] == "side_b")["fair"]
    assert fa > 1.0 > fb                                   # side_a has the edge
    # the role cells never leak into the symmetric anchor series
    assert not any("@role=" in sid for sid in s["anchors"])
    # Runs card: one cell per role for the headline bot at N = 2
    card = next(c for c in views.PAYLOADS[("runs", "cards")](ctx)["cards"] if c["run"] == run)
    row = card["strength"]["roles"]
    assert [c["role"] for c in row["cells"]] == ["side_a", "side_b"]
    assert row["n"] == 2 and row["what"] == "1 learner among bots"
    # Strength view: the roles panel and table, multiples (2 roles)
    summ = views.PAYLOADS[("strength", "summary")](ctx)
    assert "roles" in summ["panels"] and "roles" in summ["help"]
    assert {r["role"] for r in summ["role_table"]} == {"side_a", "side_b"}
    fig = panels.PANELS[("strength", "roles")](ctx)
    assert fig["meta"]["roles_layout"] == "multiples" and fig["meta"]["roles"] == [
        "side_a", "side_b"]
    assert len(fig["meta"]["titles"]) == 4


def test_anchor_scores_without_role_of(tmp_path):
    """The same runs without role_of: asym_a's ledger slots still log roles
    (scores per role), asym_b's do not (no per-role scores, no role row)."""
    pin_asym(role_of=None)
    app = _app(ASYM, SCOPE, tmp_path)
    ctx = _ctx(app, ASYM_RUNS)
    assert ctx.views["asym_a"].strength["roles"]["anchors"]
    assert ctx.views["asym_a"].strength["roles"]["seat_roles"] is None    # no role_of
    assert "roles" not in ctx.views["asym_b"].strength
    card = next(c for c in views.PAYLOADS[("runs", "cards")](ctx)["cards"]
                if c["run"] == "asym_b")
    assert "roles" not in card["strength"]


def _without_roles(s):
    return json.dumps({k: v for k, v in s.items() if k != "roles"}, sort_keys=True,
                      default=str)


def test_symmetric_game_unchanged(tmp_path):
    """A game without role_of: no 'roles' anywhere. With a role_of added, the
    payload gains only the optional 'roles' block; everything else is
    identical."""
    runs = ["hx_v1_3p", "hx_ts_mixaug"]
    app0 = _app(RUNS, "hexrailway", tmp_path / "a")
    ctx0 = _ctx(app0, runs)
    for run in runs:
        assert "roles" not in ctx0.views[run].strength
    summ = views.PAYLOADS[("strength", "summary")](ctx0)
    assert "roles" not in summ["panels"] and "role_table" not in summ
    assert "roles" not in summ["help"]
    for card in views.PAYLOADS[("runs", "cards")](ctx0)["cards"]:
        assert "roles" not in (card.get("strength") or {})
    grid = views.PAYLOADS[("health", "grid")](ctx0)
    assert not [x for c in grid["cells"] for x in c["extras"] if x["id"] == "roles"]
    assert not _role_titles(panels.PANELS[("health", "data")](ctx0))
    cache = json.loads((app0.store.root / "derived" / "runs" / "hx_v1_3p" /
                        "strength.json").read_text(encoding="utf-8")) \
        if (app0.store.root / "derived" / "runs" / "hx_v1_3p" / "strength.json").is_file() \
        else {}
    assert "roles" not in cache
    # the same runs with a role_of: additive only
    for g in ("hexrailway.game3:GAME_V3", "hexrailway.game:GAME"):
        old = D.decl_for(g)
        D.set_decl(g, D.Decl(g, dash=old.dash, hooks=old.hooks, declared=old.declared,
                             outcome=old.outcome, primary_stream=old.primary_stream,
                             role_of=lambda spec, seat: "solo", name=old.name))
    app1 = _app(RUNS, "hexrailway", tmp_path / "b")
    ctx1 = _ctx(app1, runs)
    for run in runs:
        s0, s1 = ctx0.views[run].strength, ctx1.views[run].strength
        assert "roles" in s1 and s1["roles"]["names"] == ["solo"]
        assert _without_roles(s1) == _without_roles(s0)


# ---- Studies ----------------------------------------------------------------------------
def test_studies_faction_balance_label(asym):
    _sts, tg, _ = SV.targets(asym)
    t = tg["s:_eval/sides_rr"]
    k = studies.fit_key(t)
    fitworker.start(asym.store, t, k, spawn=False)
    assert fitworker.run_job(fitworker.fit_dir(asym.store, k) / "job.json") == 0
    pc = panels.PanelCtx(asym, [], {}, {"id": t.id}, base.run_styles([], []))
    h = views.PAYLOADS[("studies", "study")](pc)["fit"]["blocks"][0]["health"]
    assert h["check_label"] == "Faction balance" and h["faction"] is True
    assert h["seat_roles"] == {"seat 1": "side_a", "seat 2": "side_b"}
    assert h["roles"] == ["side_a", "side_b"]
    # side_a's edge is a side advantage, never a rotation problem
    assert h["rotation_ok"] is True and "faction balance" in h["rotation"]
    assert any(s["off"] for s in h["seats"])
    assert "side_a" in h["rotation"] and "rotation" not in h["rotation"].split(":")[0][:8]
    rows = _rows(ASYM / "_eval" / "sides_rr" / "results.jsonl")
    ents = {s["entrant"] for r in rows for s in r["slots"]}
    assert {(b["role"], b["entrant"]) for b in h["by_role"]} == {
        (r, e) for r in ("side_a", "side_b") for e in ents}
    assert h["by_role_stream"] == "win"
    # roles that move between seats: still the rotation check, roles listed
    moved = [{**r, "slots": [{**s, "role": ("side_a", "side_b")[(s["seat"] + i) % 2]}
                             for s in r["slots"]]} for i, r in enumerate(rows)]
    rh = studies._role_health(moved)
    assert rh["seat_roles"] is None and rh["role_names"] == ["side_a", "side_b"]
    out = SV.role_rows({**rh, "seats": []})
    assert out["check_label"] == "Rotation check" and "faction" not in out
    # no roles logged: nothing role-related at all
    bare = [{**r, "slots": [{k: v for k, v in s.items() if k != "role"} for s in r["slots"]]}
            for r in rows]
    assert studies._role_health(bare) == {} and SV.role_rows({}) == {}


# ---- Health ------------------------------------------------------------------------------
def _five_roles(tmp_path):
    """asym_runs copied with five roles in every round's per_role block."""
    root = tmp_path / "asym5"
    copy_fixture(ASYM, root)
    for run in ASYM_RUNS:
        p = root / run / "logs" / "metrics.jsonl"
        evs = _rows(p)
        for e in evs:
            if e.get("kind") == "round":
                e["per_role"] = {f"role_{i}": {"games": 100, "result_mean": 0.12 + 0.04 * i,
                                               "result_ci": [0.1, 0.3]} for i in range(5)}
        p.write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    return root


def _fake_view(levels):
    """A stand-in run view whose per_role share is split by (family, role)."""
    pts = [(c, 1000.0 * c, 0.3) for c in range(3)]
    games = [(c, 1000.0 * c, 50.0) for c in range(3)]
    return SimpleNamespace(levels=levels, pts=pts, games=games)


def test_health_role_panel_facets(asym, tmp_path, monkeypatch):
    # 2 roles: two small multiples in the Data cell, no heatmap
    ctx = _ctx(asym, ASYM_RUNS)
    fig = panels.PANELS[("health", "data")](ctx)
    assert _role_titles(fig) == ["side_a", "side_b"]
    grid = views.PAYLOADS[("health", "grid")](ctx)
    data = next(c for c in grid["cells"] if c["id"] == "data")
    assert not [x for x in data["extras"] if x["id"] == "roles"]
    rs = R.role_share(ctx.views["asym_a"], "step")
    assert sorted(rs) == ["side_a", "side_b"]
    c, _x, v, lo, hi, g = rs["side_a"][-1]
    assert lo <= v <= hi and g > 0 and v > 1.0 > rs["side_b"][-1][2]
    # 5 roles: no multiples; the role x cycle heatmap under the Data cell
    pin_asym()
    app5 = _app(_five_roles(tmp_path), SCOPE, tmp_path / "s5")
    ctx5 = _ctx(app5, ASYM_RUNS)
    assert R.role_names(ctx5.views["asym_a"]) == [f"role_{i}" for i in range(5)]
    assert R.role_share(ctx5.views["asym_a"], "step") == {}
    assert not _role_titles(panels.PANELS[("health", "data")](ctx5))
    grid5 = views.PAYLOADS[("health", "grid")](ctx5)
    data5 = next(c for c in grid5["cells"] if c["id"] == "data")
    assert [x["id"] for x in data5["extras"] if x["id"] == "roles"] == ["roles"]
    hm = panels.PANELS[("health", "roles")](ctx5)
    assert hm["meta"]["roles_layout"] == "heatmap"
    tr = [t for t in hm["data"] if t.get("type") == "heatmap"]
    assert len(tr) == 2 and list(tr[0]["y"]) == [f"role_{i}" for i in range(5)]
    assert tr[0]["zmid"] == 1.0
    # the threshold counts PANELS: 3 roles x 3 families = 9 levels -> heatmap
    fams = [f"f{i}" for i in range(3)]

    def multi(v, key, dims, x="step"):
        if tuple(dims) != ("family", "role") or not getattr(v, "levels", None):
            return {}
        return {lv: list(v.games if key == R.GAMES_KEY else v.pts) for lv in v.levels}

    monkeypatch.setattr(R.S, "multi_pts", multi)
    monkeypatch.setattr(R.S, "dim_pts", lambda v, key, dim, x="step": {})
    monkeypatch.setattr(R.S, "family_n", lambda v: {f: 2 for f in fams})
    nine = _fake_view([(f, r) for f in fams for r in ("a", "b", "c")])
    assert len(R.role_names(nine)) == 3
    assert R.role_share(nine, "step") == {}                       # 9 panels > 4
    assert len(R.role_share(nine, "step", cap=None)) == 9
    assert R.n_roles([nine]) == 9
    fctx = SimpleNamespace(views={"r": nine}, runs=["r"])
    assert R.health_extras(fctx, "data") == [{"id": "roles", "title": R.HEATMAP_TITLE}]
    four = _fake_view([(f, r) for f in fams[:2] for r in ("a", "b")])
    assert sorted(R.role_share(four, "step")) == ["a · f0", "a · f1", "b · f0", "b · f1"]
    assert R.health_extras(SimpleNamespace(views={"r": four}, runs=["r"]), "data") == []


# ---- panels_check: split_by role ---------------------------------------------------------
def test_panels_check_role_split_with_declared_fanout(tmp_path):
    """A panel split by role warns when the game has no role_of, unless the
    declaration's own fanout provides a 'role' dimension."""
    warn = "a panel splits by role but the game declares no GameModule.role_of"
    panel = {"id": "by_role", "series": ["per_role.result_mean"], "split_by": "role"}

    def warnings(dash, role_of):
        pin_asym(dash=dash, role_of=role_of)
        app = _app(ASYM, SCOPE, tmp_path / str(len(os.listdir(tmp_path))))
        out = panels_check.check(app)
        return [w for m in out["modules"] for w in m["warnings"]]

    assert warn in warnings({"panels": [panel]}, None)
    assert warn not in warnings({"panels": [panel]}, lambda spec, seat: "x")
    assert warn not in warnings({"panels": [panel], "fanout": {"game_diag.by_side": ["role"]}},
                                None)


# ---- conformance: Goofspiel (no role_of) -> no role UI -------------------------------------
GOOF = "bgrl.games.goofspiel:GOOFSPIEL"


@pytest.fixture
def toy_runs(tmp_path, monkeypatch):
    from bgrl.core import metrics
    from bgrl.runtime import run
    from bgrl.runtime.gpumon import GpuMonitor
    pp = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", TESTS + (os.pathsep + pp if pp else ""))
    root = tmp_path / "runs"
    try:
        rc = run.main(["--game", GOOF, "--run", "goof_toy", "--runs-root", str(root),
                       "--cycles", "3", "--no-mini-eval"],
                      stage_modules={"selfplay": "fixtures.stub_selfplay",
                                     "train": "fixtures.stub_train"},
                      out=io.StringIO(), gpumon=GpuMonitor(enabled=False))
    finally:
        metrics.configure(None)
    assert rc == 0
    return root


def test_conformance_goofspiel_no_role_ui(toy_runs, tmp_path):
    app = _app(toy_runs, GOOF.split(":")[0], tmp_path)
    assert D.cache_of(app).decl_for(GOOF).role_of is None
    ctx = _ctx(app, ["goof_toy"])
    v = ctx.views["goof_toy"]
    assert "roles" not in (v.strength or {}) and R.role_names(v) == []
    assert not any("role" in d for d in T.keyset(v.tables).values())
    summ = views.PAYLOADS[("strength", "summary")](ctx)
    assert "roles" not in summ["panels"] and "role_table" not in summ
    card = views.PAYLOADS[("runs", "cards")](ctx)["cards"][0]
    assert "roles" not in (card.get("strength") or {})
    grid = views.PAYLOADS[("health", "grid")](ctx)
    assert not [x for c in grid["cells"] for x in c["extras"] if x["id"] == "roles"]
    assert not _role_titles(panels.PANELS[("health", "data")](ctx))
    assert panels.PANELS[("strength", "roles")](ctx)["meta"].get("empty")

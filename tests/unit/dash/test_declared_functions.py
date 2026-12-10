"""Declared game functions run off the request thread, with a DeclCtx.

DeclCtx hands plain data built on dash.series (the values Health draws);
a declared call runs on the core's DeclRunner with the declaration's
time-out (a hang -> computing, then a card-level "timed out" error, other
declared functions unaffected; the late result is discarded and logged
once); results are keyed by cycle count, not run version; ctx.tables fails
with a message that names ctx.series."""

import dataclasses
import logging
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from bgrl.core import dashdecl
from bgrl.core.errors import ConfigError
from bgrl.dash import decl as D
from bgrl.dash import panels, views
from bgrl.dash import series as S
from bgrl.dash.figures import base
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashCore
from bgrl.dash.store import Store
from bgrl.dash.views import game as G

from fixtures.dash import decl_game as F

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
GAMES = ("hexrailway.game3:GAME_V3", "hexrailway.game:GAME")
RUN = "hx_ts_mixaug"


def _hooks(dash):
    return SimpleNamespace(dash=dash, render=None, render_static=None, summarize_round=object(),
                           cycle_report_columns=None, summary_splits=None)


@pytest.fixture()
def core(tmp_path):
    views.load_all()
    D.clear()
    for g in GAMES:
        D.set_decl(g, D.from_hooks(g, _hooks(F.DASH_SLOW)))
    for k in F.CALLS:
        F.CALLS[k] = 0
    F.RELEASE.clear()
    c = DashCore(RUNS, resolve_scope("hexrailway"),
                 store=Store(RUNS, "hexrailway", override=tmp_path / "store"), clock=lambda: 0.0)
    yield c
    F.RELEASE.set()                                  # let an abandoned call end
    D.clear()


def _wait_until(pred, timeout=10.0):
    t0 = time.monotonic()
    while not pred():
        assert time.monotonic() - t0 < timeout, "condition not reached"
        time.sleep(0.02)


# ---------------------------------------------------------------------------
def test_declctx_v2_series(core, tmp_path):
    v = core.refresh(RUN)
    ctx = D.DeclCtx.of(RUN, v)
    assert ctx.api_version == 2 == dashdecl.CTX_API_VERSION
    assert ctx.run == RUN and ctx.game == v.meta.game and ctx.run_dir == Path(v.meta.path)
    # a dimensionless key: the points Health draws (series.key_pts)
    for key in ("games", "minutes", "game_diag.turns"):
        rows = ctx.series(key)
        pts = S.key_pts(v, key, "step")
        assert rows and [(r["cycle"], r["step"], r["value"]) for r in rows] == pts
        assert set(rows[0]) == {"step", "cycle", "value"}
    # split by a logged dimension (and a declared split_by alias)
    rows = ctx.series("entropy_norm", split="phase")
    lv = S.dim_pts(v, "entropy_norm", "phase", "step")
    assert rows and {r["phase"] for r in rows} == set(lv)
    for p, pts in lv.items():
        assert [(r["cycle"], r["step"], r["value"]) for r in rows if r["phase"] == p] == pts
    assert [r["cycle"] for r in rows] == sorted(r["cycle"] for r in rows)
    assert ctx.series("no.such.key") == [] and ctx.series("entropy_norm", "nope") == []
    # plain data, private copies
    rows[0]["value"] = "changed"
    assert ctx.series("entropy_norm", split="phase")[0]["value"] != "changed"
    assert all(type(r["value"]) is float for r in ctx.series("game_diag.turns"))
    # keys, config, spec families
    ks = ctx.keys("game_diag.*")
    assert "game_diag.turns" in ks and ks == sorted(ks) and all(k.startswith("game_diag.") for k in ks)
    assert len(ctx.keys()) >= len(ks)
    ctx.config["selfplay.specs.0.family"] = "edited"
    assert D.DeclCtx.of(RUN, v).config != ctx.config                  # a copy
    fams = D.DeclCtx.of(RUN, v).spec_families
    assert fams and all(isinstance(p, dict) for p in fams.values())
    assert any("num_players" in p for p in fams.values())
    # shards: finished ones only, oldest first; one cycle's
    exp = tmp_path / "run" / "experience"
    exp.mkdir(parents=True)
    for name in ("shard_000002.bgrl.gz", "shard_000001.bgrl.gz", "shard_000003.bgrl.gz.partial"):
        (exp / name).write_bytes(b"")
    c2 = D.DeclCtx(RUN, "g", tmp_path / "run", {})
    assert [p.name for p in c2.shards()] == ["shard_000001.bgrl.gz", "shard_000002.bgrl.gz"]
    assert [p.name for p in c2.shards(2)] == ["shard_000002.bgrl.gz"] and c2.shards(3) == []
    assert ctx.shards() == [] or all(p.suffix == ".gz" for p in ctx.shards())
    # the snapshot is captured: a later RunView does not change this ctx
    v2 = dataclasses.replace(v, tables={**v.tables, "cycles": {}}, series=None)
    assert D.DeclCtx.of(RUN, v2).series("game_diag.turns") == []
    assert ctx.series("game_diag.turns")


def test_declared_timeout(core, monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger="bgrl.dash.decl")
    v = core.refresh(RUN)
    d = G.decl_of(v)
    assert d.dash.timeout_s == F.TIMEOUT_S
    ref = d.dash.figures["hangs"]
    t0 = time.monotonic()
    first = G.run_declared("figures", RUN, v, "hangs", ref, core, wait=0)
    assert first["state"] == "computing" and time.monotonic() - t0 < 0.5
    # other declared functions are unaffected (the second worker runs them)
    turns = G.run_declared("metrics", RUN, v, "turns_table", d.dash.metrics["turns_table"],
                           core, wait=0.8)
    assert turns["state"] == "done" and turns["error"] is None and len(turns["rows"]) > 3
    # the panels are untouched too
    fig = panels.build("health", "learner",
                       panels.PanelCtx(core, [RUN], {RUN: v}, {}, base.run_styles([RUN], [RUN])))
    assert fig["data"]
    # past the time-out: a card-level error
    _wait_until(lambda: G.run_declared("figures", RUN, v, "hangs", ref, core,
                                       wait=0)["state"] == "timed_out")
    out = G.run_declared("figures", RUN, v, "hangs", ref, core, wait=0)
    assert f"timed out after {F.TIMEOUT_S:g} s" in out["error"] and "figure" not in out
    assert F.CALLS["hangs"] == 1                                    # cached by key
    # a new cycle while the abandoned call still runs: not started again
    v_new = dataclasses.replace(v, tables={**v.tables, "cycles": {
        k: list(c)[:-1] for k, c in v.tables["cycles"].items()}}, series=None)
    again = G.run_declared("figures", RUN, v_new, "hangs", ref, core, wait=0)
    assert again["state"] == "timed_out" and "still running" in again["error"]
    assert F.CALLS["hangs"] == 1
    # the late finish is discarded and logged once
    F.RELEASE.set()
    _wait_until(lambda: not core.decl_runner.abandoned)
    late = [r for r in caplog.records if "result discarded" in r.getMessage()]
    assert len(late) == 1
    assert G.run_declared("figures", RUN, v, "hangs", ref, core, wait=0)["state"] == "timed_out"


def test_declared_computing_over_the_route(core, monkeypatch):
    """A served core answers 'computing' while the function still runs, then
    the result; the state is in the ETag."""
    monkeypatch.setattr(G, "served", lambda app: True)
    url = f"/api/view/game/declared?runs={RUN}&kind=metrics&name=slow_table"
    a = core.get(url)
    assert a["state"] == "computing" and a["timeout_s"] == F.TIMEOUT_S
    _wait_until(lambda: core.get(url)["state"] == "done")
    b = core.get(url)
    assert b["error"] is None and b["rows"][0]["run"] == RUN and b["rows"][0]["keys"] > 3
    assert F.CALLS["slow_table"] == 1
    page = core.get(f"/api/view/game/page?runs={RUN}")
    (m,) = page["modules"]
    assert [x["name"] for x in m["metrics"]] == ["slow_table", "turns_table", "uses_tables"]
    assert all("rows" not in x for x in m["metrics"])               # names only
    from bgrl.play.httpcore import HttpError
    with pytest.raises(HttpError):
        core.get(f"/api/view/game/declared?runs={RUN}&kind=metrics&name=nope")
    with pytest.raises(HttpError):
        core.get(f"/api/view/game/declared?runs={RUN}&kind=panels&name=slow_table")


def test_declared_cache_by_cycle(core):
    v = core.refresh(RUN)
    ref = G.decl_of(v).dash.metrics["turns_table"]
    a = G.run_declared("metrics", RUN, v, "turns_table", ref, core)
    assert a["state"] == "done" and F.CALLS["turns_table"] == 1
    # an activity bump: a new run version, the same cycles
    bumped = dataclasses.replace(v, version=v.version + 7, activity={"age_s": 1.0, "cadence_s": None})
    b = G.run_declared("metrics", RUN, bumped, "turns_table", ref, core)
    assert F.CALLS["turns_table"] == 1 and b["rows"] == a["rows"]
    assert G.declared_key("metrics", RUN, bumped, "turns_table", ref) == \
        G.declared_key("metrics", RUN, v, "turns_table", ref)
    # a different cycle count re-runs
    fewer = dataclasses.replace(v, version=v.version + 8, tables={**v.tables, "cycles": {
        k: list(c)[:-1] for k, c in v.tables["cycles"].items()}}, series=None)
    c = G.run_declared("metrics", RUN, fewer, "turns_table", ref, core)
    assert F.CALLS["turns_table"] == 2 and len(c["rows"]) == len(a["rows"]) - 1


def test_ctx_tables_removed_message(core):
    v = core.refresh(RUN)
    with pytest.raises(ConfigError, match=r"ctx\.tables was removed in DeclCtx v2") as ei:
        D.DeclCtx.of(RUN, v).tables
    assert "ctx.series(key" in str(ei.value) and "reference/dashboard.md" in str(ei.value)
    out = G.run_declared("metrics", RUN, v, "uses_tables",
                         G.decl_of(v).dash.metrics["uses_tables"], core)
    assert out["state"] == "done" and "ctx.tables was removed in DeclCtx v2" in out["error"]
    assert "uses_tables" in out["error"]


def test_timeout_field_validated():
    assert dashdecl.validate({}).timeout_s == dashdecl.DEFAULT_TIMEOUT_S == 20.0
    assert dashdecl.validate({"timeout_s": 45}).timeout_s == 45.0
    for bad in (0, -1, "20", True, 10_000):
        with pytest.raises(ConfigError, match=r"dash\.timeout_s"):
            dashdecl.validate({"timeout_s": bad})

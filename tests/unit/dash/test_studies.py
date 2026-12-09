"""Studies: discovery without parsing, the fit worker's cache key,
per-N analysis (never pooled), the context heterogeneity test, the view
payloads and a real background fit."""

import builtins
import dataclasses
import json
import os
import pathlib
import random
import time
from pathlib import Path

import pytest

from bgrl.dash import fitworker, panels, studies, views
from bgrl.dash.figures import base
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.eval import ledger
from bgrl.eval.ledger import PoolSpec, make_row, read_pool
from support.fixture_copy import copy_fixture

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash"
RUNS = FIX / "runs"
MINI = FIX / "ledgers" / "hx_tk_mini"
NOW = 1795400000.0


@pytest.fixture()
def app(tmp_path):
    views.load_all()
    a = DashApp(RUNS, resolve_scope("hexrailway"),
                store=Store(RUNS, "hexrailway", override=tmp_path / "store"), clock=lambda: NOW)
    roots = tmp_path / "trees"
    copy_fixture(MINI, roots / "hx_tk_mini")
    a.settings["eval_roots"] = [str(roots / "hx_tk_mini")]
    a.settings["pools"] = {"mini 3p": {"roots": [str(roots / "hx_tk_mini")],
                                       "include": ["hx_ts16_*"], "n_boot": 20}}
    return a


def _payload(app, name, **params):
    ctx = panels.PanelCtx(app, [], {}, params, base.run_styles([], []))
    return views.PAYLOADS[("studies", name)](ctx)


def _row(i, seats, ranks, *, study="syn", n=None, finished=True, cell=0):
    """seats: entrant per seat; ranks: 0 = first (equal = tie)."""
    n = len(seats)
    win = [1.0 if r == min(ranks) else 0.0 for r in ranks]
    return make_row(study=study, game="toy.g:GAME", game_idx=i, cell=cell,
                    slots=[{"seat": s, "entrant": e} for s, e in enumerate(seats)],
                    returns={"win": win}, finished=finished,
                    rank_key=[[float(-r)] for r in ranks], seed_key=[i], moves_hash=f"m{i}",
                    turns=30, decisions=90)


# ---------------------------------------------------------------------------
def test_study_discovery_no_parse(app, monkeypatch):
    """Discovery and the list payload stat ledgers; they never open one."""
    def boom(*a, **k):
        raise AssertionError("a ledger was opened during discovery")
    monkeypatch.setattr(ledger, "_parse", boom)
    real_open, real_rb = builtins.open, pathlib.Path.read_bytes

    def guarded_open(f, *a, **k):
        if str(f).endswith(ledger.LEDGER_NAME):
            boom()
        return real_open(f, *a, **k)

    def guarded_rb(self):
        if self.name == ledger.LEDGER_NAME:
            boom()
        return real_rb(self)
    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(pathlib.Path, "read_bytes", guarded_rb)

    found = studies.discover(app.runs_root, {r: m.path for r, m in app.metas().items()},
                             app.settings["eval_roots"])
    by_root = {}
    for s in found:
        by_root.setdefault(s.root, []).append(s)
    assert {s.name for s in by_root["hx_tk_mini"]} == {p.name for p in MINI.iterdir()}
    kinds = {s.name: s.kind for s in by_root["hx_tk_mini"]}
    assert kinds["crossplay_ts15"] == "crossplay" and kinds["hx_ts16_t1"] is None
    runs = [s for s in found if s.root_kind == "run"]
    assert runs and all(s.mini for s in runs if s.name.startswith("mini_c"))
    assert all(s.size > 0 and s.mtime_ns > 0 for s in found)

    p = _payload(app, "list")
    assert [g["kind"] for g in p["roots"]][0] == "root"          # eval roots first
    assert p["pools"][0]["label"] == "mini 3p" and p["pools"][0]["studies"] == 7
    assert {s["state"] for g in p["roots"] for s in g["studies"]} == {"none"}
    assert all(g["n_mini"] == sum(s["mini"] for s in g["studies"]) for g in p["roots"])


def test_fit_worker_cache_key_invalidation(app, tmp_path):
    t = next(x for x in studies.pool_targets(app.runs_root, app.settings["pools"]))
    k1 = studies.fit_key(t)
    assert fitworker.state(app.store, t.id, k1)["state"] == "none"
    fitworker.start(app.store, t, k1, spawn=False)
    assert fitworker.run_job(fitworker.fit_dir(app.store, k1) / "job.json") == 0
    st = fitworker.state(app.store, t.id, k1)
    assert st["state"] == "fresh" and st["shown"] == k1
    assert studies.fit_key(t) == k1                        # nothing changed: same key
    # the spelling of a root (relative / absolute) is not part of the key
    rel = os.path.relpath(t.spec.roots[0])
    t_rel = studies.Target(t.id, t.label, dataclasses.replace(t.spec, roots=(rel,)),
                           t.options, pool=True)
    assert studies.fit_key(t_rel) == k1

    # a ledger grows -> a new key; the old fit is shown as stale, never as current
    led = Path(app.settings["eval_roots"][0]) / "hx_ts16_t2" / ledger.LEDGER_NAME
    lines = led.read_text(encoding="utf-8").splitlines(keepends=True)
    row = json.loads(lines[0])
    row["game_idx"], row["moves_hash"] = 9999, "fresh-game"
    with open(led, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    k2 = studies.fit_key(t)
    assert k2 != k1
    st = fitworker.state(app.store, t.id, k2)
    assert st["state"] == "stale" and st["shown"] == k1
    fitworker.start(app.store, t, k2, spawn=False)
    fitworker.state(app.store, t.id, k2)
    # a 'running' status without a live process reads as failed, not as fitting
    assert fitworker.state(app.store, t.id, k2)["state"] == "failed"
    assert fitworker.run_job(fitworker.fit_dir(app.store, k2) / "job.json") == 0
    st = fitworker.state(app.store, t.id, k2)
    assert st["state"] == "fresh" and st["shown"] == k2
    assert fitworker.load_fit(app.store, k2)["provenance"]["unique"] == \
        fitworker.load_fit(app.store, k1)["provenance"]["unique"] + 1

    # options and the audit are part of the key; the audit never replaces the fit
    t2 = studies.Target(t.id, t.label, t.spec, {**t.options, "anchor": "bot:clock"}, pool=True)
    assert studies.fit_key(t2) != k2
    ka = studies.fit_key(t, n_sim=studies.AUDIT_SIMS)
    assert ka != k2
    fitworker.start(app.store, t, ka, n_sim=studies.AUDIT_SIMS, spawn=False)
    assert fitworker.run_job(fitworker.fit_dir(app.store, ka) / "job.json") == 0
    assert fitworker.last_fit(app.store, t.id)[0] == k2


def test_never_pooled_across_n():
    rng = random.Random(1)
    rows = []
    ents = ["bot:a", "r/100", "r/200", "r/300"]
    for i in range(120):
        seats = rng.sample(ents, 3)
        rows.append(_row(i, seats, rng.sample(range(3), 3)))
    for i in range(120, 200):
        seats = rng.sample(ents, 4)
        rows.append(_row(i, seats, rng.sample(range(4), 4)))
    res = studies.analyse(rows, {"rows": len(rows), "unique": len(rows), "dirs": []},
                          options={"n_boot": 10})
    assert res["ns"] == [3, 4] and set(res["by_n"]) == {"3", "4"}
    b3, b4 = res["by_n"]["3"], res["by_n"]["4"]
    assert b3["health"]["games"] == 120 and b4["health"]["games"] == 80
    assert b3["ratings"]["games"] == 120 and b4["ratings"]["games"] == 80
    assert sum(e["games"] for e in b3["ratings"]["entrants"]) == 3 * 120
    assert sum(e["games"] for e in b4["ratings"]["entrants"]) == 4 * 80
    assert len(b3["health"]["seats"]) == 3 and len(b4["health"]["seats"]) == 4
    assert res["anchor"] == "bot:a"
    assert all(e["elo"] == 0 for b in (b3, b4) for e in b["ratings"]["entrants"]
               if e["id"] == "bot:a")
    assert "all" not in res["by_n"] and not any("|" in k for k in res["by_n"])


def test_context_heterogeneity_detects_planted_effect():
    rng = random.Random(7)
    rows = []
    i = 0
    # A beats B when C sits with them and loses to B when D does
    for third, a_first in (("C", True), ("D", False)):
        for _ in range(40):
            order = ["A", "B"] if a_first else ["B", "A"]
            pos = rng.randrange(3)
            ranking = order[:pos] + [third] + order[pos:]
            seats = rng.sample(ranking, 3)
            rows.append(_row(i, seats, [ranking.index(e) for e in seats]))
            i += 1
    # E vs F is a coin flip whoever the third party is
    for third in ("G", "H"):
        for _ in range(40):
            ranking = rng.sample(["E", "F", third], 3)
            seats = rng.sample(ranking, 3)
            rows.append(_row(i, seats, [ranking.index(e) for e in seats]))
            i += 1
    c = studies._context(rows, 3)
    pairs = {(p["a"], p["b"]): p for p in c["pairs"]}
    ab = pairs[("A", "B")]
    assert ab["q"] < 0.001 and ab["df"] == 1 and ab["games"] == 80
    scores = {tuple(g["others"]): g["score"] for g in ab["groups"]}
    assert scores[("C",)] == 1.0 and scores[("D",)] == 0.0
    assert pairs[("E", "F")]["p"] > 0.01
    assert c["heterogeneous"] >= 1
    assert studies._context(rows[:5], 2) is None          # no third party at N = 2


def test_chi2_sf_reference_values():
    for x, k in ((3.841459, 1), (5.991465, 2), (18.307038, 10), (124.342113, 100)):
        assert studies.chi2_sf(x, k) == pytest.approx(0.05, abs=1e-5)
    assert studies.chi2_sf(0.0, 3) == 1.0
    assert studies.bh_qvalues([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.04, 0.04])


def test_study_payload_from_fit(app):
    t = next(x for x in studies.pool_targets(app.runs_root, app.settings["pools"]))
    k = studies.fit_key(t)
    p = _payload(app, "study", id=t.id)
    assert p["state"]["state"] == "none" and p["fit"] is None and "_etag" in p
    fitworker.start(app.store, t, k, spawn=False)
    fitworker.run_job(fitworker.fit_dir(app.store, k) / "job.json")
    p = _payload(app, "study", id=t.id)
    assert p["state"]["state"] == "fresh"
    f = p["fit"]
    assert f["ns"] == [3] and "unique games" in f["provenance"]["line"]
    assert "resamples of deals" in f["ci_method"]           # deal clusters by default
    b = f["blocks"][0]
    assert b["ratings"][0]["rank"] == 1 and any(r["ci"] == "anchor" for r in b["ratings"])
    assert b["vs_step"]["data"] and b["vs_step"]["meta"]["scale"]["y"].startswith("elo_study:")
    hm = b["pairwise"]["data"][0]
    assert hm["type"] == "heatmap" and len(hm["z"]) == len(hm["x"])
    assert b["health"]["rows"][0]["label"] == "Games" and len(b["health"]["seats"]) == 3
    assert b["context"]["summary"] and b["audit"] is None
    # a single typed study is viewable on its own and says it is never pooled
    s = _payload(app, "study", id="s:hx_tk_mini/crossplay_ts15")
    assert s["kind"] == "crossplay" and "never pooled" in s["typed_note"]
    with pytest.raises(Exception):
        _payload(app, "study", id="s:nope/nothing")


def test_fit_action_spawns_background_worker(app):
    """The real path: POST studies/fit starts a detached CPU process that
    writes fit.json; the page's state moves fitting -> fresh."""
    fn = views.ACTIONS[("studies", "fit")]
    out = fn(app, {"id": "s:hx_tk_mini/hx_ts16_t1"})
    assert out["state"] == "running" and out["pid"]
    again = fn(app, {"id": "s:hx_tk_mini/hx_ts16_t1"})          # no second worker
    assert again["state"] in ("running", "done") and again.get("pid") in (None, out["pid"])
    deadline = time.time() + 90
    while time.time() < deadline:
        st = _payload(app, "study", id="s:hx_tk_mini/hx_ts16_t1")["state"]
        if st["state"] != "fitting":
            break
        time.sleep(0.5)
    log = fitworker.fit_dir(app.store, out["key"]) / "worker.log"
    assert st["state"] == "fresh", log.read_text(errors="replace") if log.exists() else st
    fit = fitworker.load_fit(app.store, out["key"])
    assert fit["provenance"]["unique"] == 25 and fit["ns"] == [3]


def test_cluster_bootstrap_keeps_point_estimates():
    rows, _ = read_pool(PoolSpec(roots=(str(MINI),), include=("hx_ts16_t*",),
                                 exclude=("hx_ts16_tall",)))
    from bgrl.eval import ratings
    a = ratings.fit(rows, split_by=("num_players",), n_boot=30, n_sim=0)
    b = ratings.fit(rows, split_by=("num_players",), n_boot=30, n_sim=0,
                    cluster_by=("study", "cell"))
    ea, eb = a["num_players=3"]["entrants"], b["num_players=3"]["entrants"]
    assert ea.keys() == eb.keys()
    for e in ea:
        assert ea[e]["elo"] == pytest.approx(eb[e]["elo"])
        if ea[e]["lo"] is not None and ea[e]["hi"] > ea[e]["lo"]:
            assert eb[e]["hi"] >= eb[e]["lo"]

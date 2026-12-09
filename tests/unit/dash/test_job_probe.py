"""The probe job on a real (tiny) Goofspiel run, CPU: the frozen
probe set is built in the dashboard store (never in the run dir), each
checkpoint's policy record is stored by weights hash, a second compute
skips, and the Cycling payload / figures read the records (the figure ETag
follows the record set)."""

import gzip
import json
import pickle

import numpy as np
import pytest

from bgrl.analysis.cpu import cpu_guard
from bgrl.analysis.probe import (PROBE_VERSION, PolicyRecord, build_probe,
                                 load_probe_file, policy_distance)
from bgrl.core.errors import OutdatedSetError
from bgrl.core.records import restricted_loads
from bgrl.dash import computed, jobs, jobs_probe, panels, recurrence, views
from bgrl.dash.figures import base
from bgrl.dash.meta import run_meta
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashCore
from bgrl.dash.store import Store
from bgrl.play.httpcore import Ctx

from fixtures.analysis_toy import build_toy_run
from support.fixture_copy import copy_fixture


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    root = tmp_path_factory.mktemp("probe_runs")
    rd = build_toy_run(root)
    return rd


@pytest.fixture(scope="module")
def computed_toy(toy, tmp_path_factory):
    """The probe job run once over the toy run (CPU), store in a tmp dir."""
    store = Store(toy.runs_root, "bgrl", override=tmp_path_factory.mktemp("store")).ensure()
    meta = run_meta(toy.path)
    st = jobs.run_compute(store, meta, jobs=["probe"], guard=cpu_guard(threads=2), out=None)
    return store, meta, st


def test_job_probe_cpu_goofspiel(toy, computed_toy):
    store, meta, st = computed_toy
    assert st["done"] == 3 and st["failed"] == 0                 # steps 0, 10, 20
    # the set: built once in the store, stratified, never in the run dir
    p = jobs_probe.find_probe(meta, store)
    assert p == jobs_probe.set_path(store, meta) and p.is_file()
    assert not (toy.path / "probe").exists()
    ps = jobs_probe.load_set(p)
    assert ps.header["stratify"] == "phase" and 0 < len(ps) <= jobs_probe.PROBE_N
    spec = jobs_probe.current_inputs(meta, store)
    index = computed.ckpt_index(toy.path)
    recs = recurrence.records(store, index, spec.hash)
    assert sorted(recs) == [0, 10, 20]
    r = recs[10]
    assert isinstance(r, PolicyRecord) and len(r) == len(ps) and r.ckpt == "toy/10"
    # a probability per legal cell; differently seeded models differ
    for h in r.heads:
        assert np.all(np.isfinite(r.probs[h])) and np.all(r.probs[h] >= 0)
    assert policy_distance(recs[0], recs[10], metric="tv", by=None) > 0
    rec, _ = computed.load_result(store, index[10]["weights_hash"], "probe", spec.hash)
    assert rec["device"] == "cpu" and rec["n"] == len(ps) and "entropy_by_phase" in rec
    # idempotent: nothing recomputed
    st2 = jobs.run_compute(store, meta, jobs=["probe"], guard=cpu_guard(threads=2), out=None)
    assert st2["skipped"] == 3 and st2["done"] == 0
    # relations on real records
    m = recurrence.matrix(recs, [0, 10, 20])
    assert m[0][0] == 0 and m[0][1] > 0 and m[0][1] == m[1][0]
    rr = recurrence.return_ratio(recs, [0, 10, 20])
    assert len(rr) == 1 and rr[0]["step"] == 20 and rr[0]["ratio"] > 0


def test_cycling_views_read_probe_records(toy, computed_toy, tmp_path):
    store, meta, _ = computed_toy
    views.load_all()
    core = DashCore(toy.runs_root, resolve_scope("bgrl"), store=store, clock=lambda: 0.0)
    assert "toy" in core.metas()
    vs = core.refresh_many(["toy"])
    ctx = panels.PanelCtx(core, ["toy"], vs, {}, base.run_styles(["toy"], ["toy"]))
    p = views.PAYLOADS[("cycling", "probe")](ctx)
    assert (p["n_present"], p["n_computed"], p["n_missing"]) == (3, 3, 0)
    assert p["set"]["n"] > 0 and not p["set"]["own"] and p["set"]["stratify"] == "phase"
    assert p["return_ratio"]["n"] == 1 and p["return_ratio"]["word"]
    assert p["contested"]["items"] and p["contested"]["items"][0]["source"].startswith("round")
    assert "--jobs probe --missing" in p["command"]
    fig = panels.build("cycling", "recurrence", ctx)
    hm = [t for t in fig["data"] if t.get("type") == "heatmap"]
    assert len(hm) == 1 and len(hm[0]["z"]) == 3 and fig["meta"]["missing"] == 0
    fig = panels.build("cycling", "return_ratio", ctx)
    assert fig["data"] and not fig["meta"].get("empty")
    kl = panels.build("cycling", "recurrence",
                      panels.PanelCtx(core, ["toy"], vs, {"metric": "kl"}, ctx.styles))
    assert kl["data"][0]["z"][0][1] > 0
    # the runs card carries the return ratio
    from bgrl.dash.views.runs import summary
    s = summary(core, "toy", vs["toy"], now=0.0, settings={})
    assert s["probe"]["return_ratio"]["text"] and s["probe"]["computed"] == 3
    # freeze the contested items for the Gallery (kept on a second call)
    fn = views.ACTIONS[("cycling", "freeze_contested")]
    r1 = fn(core, {"run": "toy"})
    r2 = fn(core, {"run": "toy"})
    assert r1["created"] and not r2["created"] and r1["path"] == r2["path"]
    saved = json.loads(open(r1["path"], encoding="utf-8").read())
    assert saved["set_kind"] == "contested" and saved["source"]["items"][0]["round"] is not None
    # a state set: every item rebuilt from its shard, and each replays
    from bgrl.core.game import load_game
    from bgrl.dash import states
    s = states.read_set(r1["path"])
    assert r1["entries"] == len(s["entries"]) == r1["n"] and not s["source"]["unresolved"]
    assert all(r["status"] == "ok" for r in states.verify(load_game(meta.game), s))


def test_figure_etag_follows_records(toy, tmp_path):
    """Records computed in the background change the figure's ETag although
    the run's version does not move."""
    root = tmp_path / "runs"
    copy_fixture(toy.path, root / "toy")
    store = Store(root, "bgrl", override=tmp_path / "store").ensure()
    core = DashCore(root, resolve_scope("bgrl"), store=store, clock=lambda: 0.0)
    fn, groups = core.router.match("GET", "/api/figure/cycling/recurrence")

    def tag():
        out = fn(Ctx(core, groups, {"runs": "toy"}, None, {}), None)
        return out.etag, out.obj
    t0, f0 = tag()
    assert f0["meta"]["empty"] and "_etag" not in f0["meta"]
    meta = run_meta(root / "toy")
    jobs.run_compute(store, meta, jobs=["probe"], steps=[0, 10],
                     guard=cpu_guard(threads=2), out=None)
    t1, f1 = tag()
    assert t1 != t0 and not f1["meta"].get("empty") and f1["meta"]["missing"] == 1
    # the payload shows the gap and the command to fill it
    vs = core.refresh_many(["toy"])
    p = views.PAYLOADS[("cycling", "probe")](
        panels.PanelCtx(core, ["toy"], vs, {}, base.run_styles(["toy"], ["toy"])))
    assert p["n_missing"] == 1 and p["missing"] == [20]


def _age(path):
    """Rewrite a probe file as an outdated version 1: no player_count."""
    obj = restricted_loads(gzip.decompress(path.read_bytes()))
    assert {it["player_count"] for it in obj["items"]} == {2}
    for it in obj["items"]:
        del it["player_count"]
    obj["version"] = 1
    path.write_bytes(gzip.compress(pickle.dumps(obj)))


def test_outdated_probe_sets_are_rebuilt(toy, tmp_path):
    """An outdated set in the run dir or the store reads as "not built"; the
    job draws a new one in the store and leaves the run dir alone."""
    root = tmp_path / "runs"
    copy_fixture(toy.path, root / "toy")
    store = Store(root, "bgrl", override=tmp_path / "store").ensure()
    meta = run_meta(root / "toy")
    own = build_probe("toy", n=8, runs_root_=root).path
    assert jobs_probe.find_probe(meta, store) == own
    _age(own)
    aged = own.read_bytes()
    with pytest.raises(OutdatedSetError, match="rebuild"):
        load_probe_file(own)
    for _ in range(2):                                   # the second call is cached
        assert jobs_probe.find_probe(meta, store) is None
        assert jobs_probe.current_inputs(meta, store) is None
    st = jobs.run_compute(store, meta, jobs=["probe"], guard=cpu_guard(threads=2), out=None)
    assert st["done"] == 3 and st["failed"] == 0 and own.read_bytes() == aged
    mine = jobs_probe.set_path(store, meta)
    assert jobs_probe.find_probe(meta, store) == mine
    _age(mine)                                           # an old set in the store
    assert jobs_probe.find_probe(meta, store) is None
    st = jobs.run_compute(store, meta, jobs=["probe"], guard=cpu_guard(threads=2), out=None)
    assert st["failed"] == 0 and jobs_probe.find_probe(meta, store) == mine
    # build_probe() itself replaces an old file without overwrite=True
    assert len(build_probe("toy", n=5, runs_root_=root)) == 5
    assert restricted_loads(gzip.decompress(own.read_bytes()))["version"] == PROBE_VERSION

"""The value job on a real (tiny) Goofspiel run, CPU: one frozen
"fixed set" scored by every checkpoint, plus the on-policy shard and the
shard before it when the checkpoint's own shard exists -> memorisation gap.
toy/0 generated round 0, toy/10 round 1, toy/20 nothing."""

import gzip
import math
import pickle

import pytest

from bgrl.analysis.cpu import cpu_guard
from bgrl.core.errors import OutdatedSetError
from bgrl.core.records import restricted_loads
from bgrl.dash import computed, jobs, jobs_value as V
from bgrl.dash.meta import run_meta
from bgrl.dash.store import Store

from fixtures.analysis_toy import build_toy_run


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    return build_toy_run(tmp_path_factory.mktemp("value_runs"))


@pytest.fixture(scope="module")
def computed_toy(toy, tmp_path_factory):
    store = Store(toy.runs_root, "bgrl", override=tmp_path_factory.mktemp("vstore")).ensure()
    meta = run_meta(toy.path)
    st = jobs.run_compute(store, meta, jobs=["value"], guard=cpu_guard(threads=2), out=None)
    return store, meta, st


def _rec(store, meta, step):
    spec = V.current_inputs(meta, store)
    wh = computed.ckpt_index(meta.path)[step]["weights_hash"]
    return computed.load_result(store, wh, "value", spec.hash)[0]


def test_value_fixed_set_and_gap(toy, computed_toy):
    store, meta, st = computed_toy
    assert st["done"] == 3 and st["failed"] == 0
    # the fixed set: built once in the store (never the run dir), from both shards
    p = V.find_set(meta, store)
    assert p == V.set_path(store, meta) and p.is_file() and not str(p).startswith(str(toy.path))
    vs = V.load_value_set(p)
    h = vs["header"]
    assert h["label"] == V.SET_LABEL and len(h["shards"]) == 2 and 0 < h["rows"] <= V.VALUE_ROWS
    assert all(math.isfinite(v) for it in vs["items"] for v in it["ret"].values())
    recs = {s: _rec(store, meta, s) for s in (0, 10, 20)}
    for s, r in recs.items():
        f = r["fixed"]
        assert f["label"] == "fixed set" and f["rows"] == h["rows"] == f["rows_resolved"]
        w = f["streams"]["win"]
        assert w["kind"] == "prob" and w["n"] > 0 and w["overall"]["brier"] is not None
        assert len(w["deciles"]) == 10 and f["streams"]["margin"]["overall"]["mse"] is not None
    # same rows, different checkpoints -> different numbers
    assert recs[0]["fixed"]["streams"]["win"]["overall"]["brier"] != \
        recs[10]["fixed"]["streams"]["win"]["overall"]["brier"]
    # toy/10: its own shard (round 1) + the one before (round 0) -> a gap
    r = recs[10]
    assert r["on_policy"]["round"] == 1 and r["on_policy"]["generator"] == "toy/10"
    assert r["in_window"]["round"] == 0 and r["gap_missing"] is None
    g = r["gap"]["win"]
    on, inw = r["on_policy"]["streams"]["win"]["overall"], r["in_window"]["streams"]["win"][
        "overall"]
    assert g["metric"] == "brier" and g["error"] == pytest.approx(on["brier"] - inw["brier"],
                                                                  abs=1e-6)
    assert r["gap"]["margin"]["metric"] == "mse"
    # toy/0: its shard exists but nothing earlier; toy/20: no shard of its own
    assert recs[0]["on_policy"]["round"] == 0 and recs[0]["in_window"] is None
    assert recs[0]["gap"] is None and "no earlier shard" in recs[0]["gap_missing"]
    assert recs[20]["on_policy"] is None and recs[20]["gap"] is None
    assert "pruned" in recs[20]["gap_missing"]
    # idempotent; the set is not re-sampled
    mt = p.stat().st_mtime_ns
    st2 = jobs.run_compute(store, meta, jobs=["value"], guard=cpu_guard(threads=2), out=None)
    assert st2["skipped"] == 3 and p.stat().st_mtime_ns == mt
    assert sorted(V.load_results(store, computed.ckpt_index(meta.path),
                                 V.current_inputs(meta, store).hash)) == [0, 10, 20]


def test_gap_rule():
    a = {"streams": {"win": {"kind": "prob", "overall": {"brier": 0.30, "auc": 0.6}},
                     "m": {"kind": "real", "overall": {"mse": 2.0, "auc": None}}}}
    b = {"streams": {"win": {"kind": "prob", "overall": {"brier": 0.20, "auc": 0.7}},
                     "m": {"kind": "real", "overall": {"mse": 1.5, "auc": 0.5}}}}
    g = V.gap(a, b)
    assert g["win"] == {"metric": "brier", "error": pytest.approx(0.1), "auc": pytest.approx(0.1)}
    assert g["m"] == {"metric": "mse", "error": 0.5, "auc": None}
    assert V.gap(a, None) is None and V.gap(None, b) is None
    assert V._clean({"x": float("nan"), "y": [float("inf"), 1]}) == {"x": None, "y": [None, 1]}


def test_outdated_value_set_is_rebuilt(toy, tmp_path):
    """An outdated set (its items have no player_count) reads as "not built":
    the view side does not fail, and the next compute replaces it."""
    store = Store(toy.runs_root, "bgrl", override=tmp_path).ensure()
    meta = run_meta(toy.path)
    p = V.build_value_set(meta, store)
    obj = restricted_loads(gzip.decompress(p.read_bytes()))
    assert {it["player_count"] for it in obj["items"]} == {2}
    for it in obj["items"]:
        del it["player_count"]
    obj["version"] = 1
    obj["header"]["created"] = "2026-01-01T00:00:00+00:00"
    p.write_bytes(gzip.compress(pickle.dumps(obj)))
    with pytest.raises(OutdatedSetError, match="rebuild"):
        V.load_value_set(p)
    for _ in range(2):                                   # the second call is cached
        assert V.find_set(meta, store) is None and V.current_inputs(meta, store) is None
    st = jobs.run_compute(store, meta, jobs=["value"], guard=cpu_guard(threads=2), out=None)
    assert st["done"] == 3 and st["failed"] == 0
    assert V.load_value_set(p)["version"] == V.VALUE_VERSION
    assert V.current_inputs(meta, store) is not None

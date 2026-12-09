"""Throughput harness -- parsing, aggregation, the gate, and a CPU smoke."""

import json

import pytest

from bgrl.core import metrics
from bgrl.core.game import load_game
from bgrl.core.errors import ConfigError
from bgrl.runtime import throughput as T
from bgrl.runtime.config import RunConfig, fresh_config, init_run_dir
from bgrl.runtime.rundir import RunDir

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
FIELDS = ("decisions_per_s", "games_per_min", "steady_s", "mean_batch", "server_fill",
          "server_busy_share", "actor_wait_share", "ipc_bytes_per_s", "games")


def test_parse_vary_and_variants():
    vary = T.parse_vary(["selfplay.actors=4,6", 'selfplay.specs=[{"a":1,"b":2}],[]'])
    assert vary == [("selfplay.actors", ["4", "6"]),
                    ("selfplay.specs", ['[{"a":1,"b":2}]', "[]"])]
    vs = T.variants(vary)
    assert len(vs) == 4 and vs[0] == {"selfplay.actors": "4", "selfplay.specs": '[{"a":1,"b":2}]'}
    assert T.variants([]) == [{}] and T.variant_name({}) == "base"
    assert T.variant_name({"selfplay.actors": "4", "selfplay.k": "64"}) == "actors=4_k=64"
    with pytest.raises(ConfigError):
        T.parse_vary(["selfplay.actors"])


def _summary(items=12000, forwards=100, steady=60.0, games=300, rt_calls=1000, rt_ms=30.0):
    return {"games": games, "actors": 2, "k": 8, "steady_s": steady, "minutes": 1.2,
            "abandoned": 0,
            "perf": {"server": {"items": items, "forwards": forwards,
                                "timers": {"collate": {"total_ns": 6_000_000_000},
                                           "forward:m/0": {"total_ns": 12_000_000_000}}},
                     "actor_timers": {"round_trip": {"calls": rt_calls, "mean_ms": rt_ms}}}}


def test_metrics_from_summary():
    m = T.metrics_from_summary(_summary(), RunConfig())
    assert m["decisions_per_s"] == pytest.approx(200.0)
    assert m["games_per_min"] == pytest.approx(300.0)
    assert m["mean_batch"] == pytest.approx(120.0)
    assert m["server_fill"] == pytest.approx(120.0 / 512)
    assert m["server_busy_share"] == pytest.approx(18.0 / 60.0)
    assert m["actor_wait_share"] == pytest.approx(30.0 / 120.0)
    assert set(FIELDS) <= set(m)


def _result(dps_by_variant):
    rows = [{"variant": v, "exit_code": 0, "decisions_per_s": d}
            for v, ds in dps_by_variant.items() for d in ds]
    return {"rows": rows, "summary": T.aggregate(rows)}


def test_aggregate_and_compare(tmp_path):
    res = _result({"a": [100.0, 110.0, 105.0], "b": [150.0, 160.0]})
    assert [a["variant"] for a in res["summary"]] == ["b", "a"]
    a = res["summary"][1]
    assert a["decisions_per_s"] == pytest.approx(105.0) and a["dps_lo"] < 105 < a["dps_hi"]
    base = _result({"old": [120.0, 130.0]})
    # fixture JSON files, as the CLI reads them
    (tmp_path / "res.json").write_text(json.dumps(res))
    (tmp_path / "base.json").write_text(json.dumps(base))
    r = json.loads((tmp_path / "res.json").read_text())
    b = json.loads((tmp_path / "base.json").read_text())
    c = T.compare(r, b)                                   # best variant 'b'
    assert c["verdict"] == "PASS" and c["variant"] == "b"
    assert c["ratio"] == pytest.approx(155.0 / 125.0)
    c = T.compare(r, b, variant="a")
    assert c["verdict"] == "FAIL" and c["ratio"] < 1
    assert T.main(["compare", str(tmp_path / "res.json"), str(tmp_path / "base.json")]) == 0
    assert T.main(["compare", str(tmp_path / "res.json"), str(tmp_path / "base.json"),
                   "--variant", "a"]) == 1
    with pytest.raises(ConfigError):
        T.compare(r, b, variant="nope")


def test_failed_variant_excluded_from_mean():
    rows = [{"variant": "a", "exit_code": 0, "decisions_per_s": 100.0},
            {"variant": "a", "exit_code": 3, "error": "x"}]
    a = T.aggregate(rows)[0]
    assert a["repeats"] == 2 and a["ok"] == 1 and a["decisions_per_s"] == 100.0


@pytest.mark.slow
def test_cpu_smoke_goofspiel(tmp_path):
    """Real Supervisor + CPU server + actors on a scratch copy (P=2, K=8, 5 s)."""
    cfg = fresh_config(load_game(GOOF), [
        "selfplay.server.device=cpu", "train.device=cpu", "model.dim=32", "model.blocks=1",
        "model.heads=4", 'selfplay.specs=[{"family": "small", "gen": "small"}]'])
    src = RunDir("src", tmp_path)
    init_run_dir(src, GOOF, cfg)
    before = sorted(p.name for p in src.path.rglob("*"))
    try:
        res = T.sweep("src", vary=T.parse_vary(["selfplay.actors=2", "selfplay.k=8"]),
                      seconds=5.0, runs_root=tmp_path, gpumon=False)
    finally:
        metrics.configure(None)
    assert sorted(p.name for p in src.path.rglob("*")) == before      # source untouched
    (row,) = res["rows"]
    assert row["exit_code"] == 0, row
    for f in FIELDS:
        assert f in row
    assert row["decisions_per_s"] > 0 and row["games"] > 0 and row["actors"] == 2
    assert row["steady_s"] >= 4.0
    assert json.loads(open(res["path"]).read())["summary"][0]["variant"] == "actors=2_k=8"

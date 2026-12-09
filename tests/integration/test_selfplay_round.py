"""A self-play round on the CPU stub server (spawned processes; slow)."""

import json
import multiprocessing as mp

import pytest

from bgrl.core import metrics
from bgrl.core.config import apply_overrides
from bgrl.core.errors import ConfigError
from bgrl.core.game import load_game
from bgrl.core.records import ShardReader
from bgrl.runtime import selfplay
from bgrl.runtime.config import fresh_config, init_run_dir
from bgrl.runtime.rundir import RunDir
from bgrl.runtime.train import select_shards

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
STUB = [
    "selfplay.server_entry=support.stub_server:serve", "selfplay.cold_start=false",
    "selfplay.actors=2", "selfplay.k=4", "selfplay.target_rows=60", "selfplay.min_games=20",
    "selfplay.perf_interval_s=0.5",
    "selfplay.specs=" + json.dumps([{"family": "two", "gen": "small", "weight": 1},
                                    {"family": "many", "gen": "default", "weight": 1}]),
]


@pytest.fixture(autouse=True)
def _metrics_reset():
    yield
    metrics.configure(None)          # run_round made this process the writer


def make_run(tmp_path, extra=()):
    cfg = fresh_config(load_game(GOOF), STUB + list(extra))
    rd = RunDir("sp", tmp_path)
    init_run_dir(rd, GOOF, cfg)
    return rd


@pytest.mark.slow
def test_selfplay_round(tmp_path):
    rd = make_run(tmp_path)
    res = selfplay.run_round(rd, 0)
    assert res.exit_code == 0, res.reason
    assert rd.shard_path(0).exists() and not rd.partial_path(0).exists()
    r = ShardReader(rd.shard_path(0))
    recs = r.read_all()
    s = json.loads(rd.summary_path(0).read_text())
    assert r.trailer["n_games"] == len(recs) == s["games"]
    assert s["rows_usable"] >= 60 and s["games"] >= 20 and s["stop_reason"] == "quota"
    assert set(s["per_family"]) <= {"two", "many"} and s["per_family"]
    assert {rec["meta"]["spec_family"] for rec in recs} == set(s["per_family"])
    assert r.header["config_segment"] == 0 and r.header["generator"] == "sp/0"
    assert r.header["mixture"] == {"two": 0.5, "many": 0.5}
    events = [json.loads(x) for x in rd.metrics_path.read_text().splitlines()]
    assert [e["kind"] for e in events] == ["round"]
    assert not mp.active_children()


@pytest.mark.slow
def test_failed_round_leaves_partial(tmp_path):
    rd = make_run(tmp_path, ['selfplay.server_extra={"die_after": 3}'])
    res = selfplay.run_round(rd, 0)
    assert res.exit_code == 3 and "server died" in res.reason
    assert rd.partial_path(0).exists() and not rd.shard_path(0).exists()
    assert not rd.summary_path(0).exists()
    # the train stage would ignore it
    cfg = apply_overrides(fresh_config(load_game(GOOF)), [])
    assert select_shards(rd, cfg, 0) == [] and rd.next_round() == 0
    assert not mp.active_children()


def test_unknown_generator(tmp_path):
    rd = make_run(tmp_path, ['selfplay.specs=[{"family": "x", "gen": "nope"}]'])
    with pytest.raises(ConfigError, match="unknown generator 'nope'"):
        selfplay.run_round(rd, 0)
    assert not mp.active_children()
    assert selfplay.main(["--run-dir", str(rd.path), "--round", "0"]) == 2
    assert not rd.partial_path(0).exists()

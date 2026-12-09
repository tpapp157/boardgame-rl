"""F7: the train stage refuses shards whose schema /
data hash differs from the run's; '.partial' shards are never selected;
the window keeps to the run's config segment."""

import json

import pytest

from bgrl.core import metrics
from bgrl.core.agents import SeatAssignment, make_agent
from bgrl.core.config import PlayConfig, apply_overrides, to_dict
from bgrl.core.errors import SchemaError
from bgrl.core.game import load_game
from bgrl.core.play import play_game, run_sync, uniform_forward_for
from bgrl.core.records import ShardWriter, make_header
from bgrl.core.rng import GameSeeds
from bgrl.runtime import train
from bgrl.runtime.config import fresh_config, hashes, init_run_dir
from bgrl.runtime.rundir import RunDir

GOOF_REF = "bgrl.games.goofspiel:GOOFSPIEL"
GOOF = load_game(GOOF_REF)
TINY = ["model.dim=32", "model.blocks=1", "model.heads=4", "train.device=cpu",
        "learner.batch_size=8", "learner.steps_per_epoch=3", "learner.probe_rows=8"]


@pytest.fixture(autouse=True)
def _metrics_reset():
    yield
    metrics.configure(None)


def records(n, run_id="r", round_=0, generator="r/0", forward=None):
    a = make_agent(GOOF, generator)
    seats = SeatAssignment(agents=(a, a), learner_seats=frozenset({0, 1}),
                           log_seats=frozenset({0, 1}), entry="mirror")
    gens = [play_game(GOOF, {"num_players": 2, "n_cards": 4}, "small",
                      GameSeeds.for_game(run_id, round_, i), seats, PlayConfig(),
                      bootstrap_model=generator, generator=generator, game_idx=i)
            for i in range(n)]
    return run_sync(gens, forward or uniform_forward_for(GOOF))


def write_shard(rd, round_, *, segment=0, data_hash=None, schema_hash=None, n=6,
                partial=False, forward=None):
    st = rd.read_state()
    cfg = train.load_run_config(rd.config_json)
    dh, fh = hashes(cfg, GOOF)
    h = make_header(game=st.game, encoder_version=GOOF.encoder.encoder_version,
                    schema_hash=schema_hash or st.schema_hash, data_hash=data_hash or dh,
                    full_hash=fh, config_segment=segment, generator=f"{rd.run_id}/0",
                    run_id=rd.run_id, round=round_, streams=GOOF.streams, phases=GOOF.phases)
    w = ShardWriter(rd.shard_path(round_), h)
    for r in records(n, rd.run_id, round_, f"{rd.run_id}/0", forward):
        w.append(r)
    if partial:
        w.abort()
    else:
        w.close()


def make_run(tmp_path, extra=()):
    rd = RunDir("r", tmp_path)
    init_run_dir(rd, GOOF_REF, fresh_config(GOOF, TINY + list(extra)))
    return rd


def test_data_hash_refused_names_hash_and_fields(tmp_path):
    rd = make_run(tmp_path)
    cfg = train.load_run_config(rd.config_json)
    old = apply_overrides(cfg, ["selfplay.play.random_opening_plies=2"])
    old_hash = hashes(old, GOOF)[0]
    rd.append_config_history(to_dict(old), [], {"cycle": 0, "step": 0})
    write_shard(rd, 0, data_hash=old_hash)
    with pytest.raises(SchemaError) as ei:
        train.check_shards(rd, cfg, GOOF, train.select_shards(rd, cfg, 0))
    msg = str(ei.value)
    assert "data_hash" in msg and old_hash in msg and hashes(cfg, GOOF)[0] in msg
    assert ei.value.context["fields"] == ["selfplay.play.random_opening_plies"]
    assert train.main(["--run-dir", str(rd.path), "--round", "0"]) == 2
    ev = [json.loads(x) for x in rd.metrics_path.read_text().splitlines()]
    assert ev[-1]["name"] == "stage_fail" and old_hash in ev[-1]["message"]
    assert rd.latest_step() is None                    # nothing trained / written


def test_schema_hash_refused(tmp_path):
    rd = make_run(tmp_path)
    write_shard(rd, 0, schema_hash="f" * 64)
    assert train.main(["--run-dir", str(rd.path), "--round", "0"]) == 2


def test_partial_never_selected(tmp_path):
    rd = make_run(tmp_path)
    write_shard(rd, 0, partial=True)
    cfg = train.load_run_config(rd.config_json)
    assert rd.partial_path(0).exists() and train.select_shards(rd, cfg, 0) == []
    assert train.main(["--run-dir", str(rd.path), "--round", "0"]) == 3    # no data
    write_shard(rd, 1)
    assert train.select_shards(rd, cfg, 0) == [rd.shard_path(1)]


def test_segment_filter(tmp_path):
    rd = make_run(tmp_path, ["learner.window_shards=2", "learner.max_window_shards=2"])
    write_shard(rd, 0, segment=0)
    write_shard(rd, 1, segment=1)
    cfg = train.load_run_config(rd.config_json)
    assert train.select_shards(rd, cfg, 1) == [rd.shard_path(1)]
    assert train.select_shards(rd, cfg, 0) == [rd.shard_path(0)]
    cross = apply_overrides(cfg, ["learner.cross_segment=true"])
    # cross_segment spans only a boundary recorded compatible
    assert train.select_shards(rd, cross, 1) == [rd.shard_path(1)]
    rd.append_segment("h1", 1, "config_change", fields=["x"], compatible=True)
    assert train.select_shards(rd, cross, 1) == [rd.shard_path(0), rd.shard_path(1)]


def test_window_shards(tmp_path):
    rd = make_run(tmp_path, ["learner.window_shards=2", "learner.max_window_shards=2"])
    for r in range(3):
        write_shard(rd, r, n=2)
    cfg = train.load_run_config(rd.config_json)
    assert train.select_shards(rd, cfg, 0) == [rd.shard_path(1), rd.shard_path(2)]
    assert train.select_shards(rd, cfg, 0, n=1) == [rd.shard_path(2)]


def test_train_round_cpu(tmp_path):
    """Cold start -> archive/0; one train stage on a shard generated by it
    -> archive/3 + latest.json + an 'epoch' event (tiny model, CPU)."""
    rd = make_run(tmp_path)
    train.cold_start(rd)
    assert rd.latest_step() == 0
    from bgrl.nn.local import LocalInference
    li = LocalInference("cpu", gm=GOOF)
    li.add_model("r/0", rd.checkpoint_dir(0))
    write_shard(rd, 0, n=8, forward=li.forward)       # generated by archive/0
    assert train.main(["--run-dir", str(rd.path), "--round", "0"]) == 0
    assert rd.latest_step() == 3 and rd.checkpoint_dir(3).is_dir()
    meta = json.loads((rd.checkpoint_dir(3) / "meta.json").read_text())
    assert meta["run_id"] == "r" and meta["game"] == GOOF_REF and meta["config_segment"] == 0
    assert meta["metrics"]["steps"] == 3 and meta["config"]["model"]["dim"] == 32
    ev = [json.loads(x) for x in rd.metrics_path.read_text().splitlines()]
    epoch = [e for e in ev if e["kind"] == "epoch"]
    assert len(epoch) == 1 and epoch[0]["steps"] == 3 and epoch[0]["round"] == 0
    # records came from the snapshot: logged values, no forwards
    assert epoch[0]["counters"]["logged_games"] == epoch[0]["counters"]["games_drawn"] > 0


def test_train_round_trains_aux_heads(tmp_path):
    """model.aux heads get their targets in the train
    stage (generic names and 'returns:<stream>'), and the loss reports them."""
    aux = ('model.aux=[{"name": "steps_to_end"}, '
           '{"name": "returns:win", "out_dim": 4}]')
    rd = make_run(tmp_path, [aux])
    train.cold_start(rd)
    from bgrl.nn.local import LocalInference
    li = LocalInference("cpu", gm=GOOF)
    li.add_model("r/0", rd.checkpoint_dir(0))
    write_shard(rd, 0, n=8, forward=li.forward)
    assert train.main(["--run-dir", str(rd.path), "--round", "0"]) == 0
    ev = [json.loads(x) for x in rd.metrics_path.read_text().splitlines()]
    parts = [e for e in ev if e["kind"] == "epoch"][0]["parts_median"]
    assert "L_aux:steps_to_end" in parts and "L_aux:returns:win" in parts


def test_run_start_refuses_unknown_aux_name(tmp_path):
    from bgrl.core.errors import ConfigError
    from bgrl.runtime.run import check_run_aux
    cfg = fresh_config(GOOF, TINY + ['model.aux=[{"name": "no_such"}]'])
    with pytest.raises(ConfigError, match="no_such"):
        check_run_aux(GOOF_REF, cfg)
    check_run_aux(GOOF_REF, fresh_config(GOOF, TINY + ['model.aux=[{"name": "returns:win"}]']))

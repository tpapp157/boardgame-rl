"""Records, wire format, shards, replay."""

import gzip
import io
import pickle

import numpy as np
import pytest

from bgrl.core import records as R
from bgrl.core.errors import EngineError, InfraError, SchemaError
from fixtures import minigoof as MG

HEADER = dict(game=MG.GAME_PATH, encoder_version=MG.Encoder.encoder_version,
              schema_hash="a" * 64, data_hash="b" * 64, full_hash="c" * 64,
              config_segment=0, generator="ckpt_000001", run_id="run_x", round=7,
              streams=MG.STREAMS, phases=MG.GM.phases)


def header(**kw):
    return R.make_header(**{**HEADER, **kw})


def write_shard(tmp_path, recs, **kw):
    path = R.shard_path(tmp_path, kw.pop("round", 7))
    with R.ShardWriter(path, header(**kw)) as w:
        for r in recs:
            w.append(r)
    return path


# ---------------------------------------------------------------- move codec
def test_move_codec_roundtrip():
    moves = [[0, ("bid", 3)], [1, ("pass",)], [0, ("x", (1, [2, 3]), {"k": (4,)})],
             [1, np.int64(5)], [0, "draw"], [1, None]]
    back = R.decode_moves(R.encode_moves(moves))
    assert back[0] == (0, ("bid", 3))
    assert back[2][1] == ("x", (1, (2, 3)), {"k": (4,)})
    assert back[3] == (1, 5) and back[5] == (1, None)
    assert R.moves_equal(("bid", 3), ["bid", 3])
    assert not R.moves_equal(("bid", 3), ("bid", 4))
    with pytest.raises(SchemaError):
        R.encode_moves([[0, object()]])


# ------------------------------------------------------------- wire roundtrip
def test_wire_roundtrip(tmp_path):
    rec, obs = MG.play({"n_cards": 8}, seed=11, rng_seed=3)
    steps = rec["steps"]
    T = len(obs)
    assert T == 16 and steps["player"].shape == (T,)
    assert "enc:rules" not in steps and set(rec["static"]) == {"rules"}
    assert "enc:hand_x:data" in steps and "enc:global" in steps
    assert steps["enc:board:ref"].shape == (T,)
    # dedup: board changes rarely, so fewer entries than steps
    assert steps["enc:board"].shape[0] < T
    assert steps["enc:hand_x:data"].dtype == np.float16
    path = write_shard(tmp_path, [rec, rec])
    assert path.exists() and not path.with_name(path.name + ".partial").exists()
    reader = R.ShardReader(path, expect={"schema_hash": "a" * 64, "game": MG.GAME_PATH,
                                         "config_segment": 0})
    got = reader.read_all()
    assert len(got) == 2 and reader.trailer["n_games"] == 2
    assert reader.trailer["n_steps"] == 2 * T
    assert reader.trailer["n_steps_by_role"] == {"learner": T, "other": T}
    back = got[0]
    assert "diag" not in back
    assert R.decode_moves(back["moves"]) == R.decode_moves(rec["moves"])
    views = list(R.iter_steps(back, schema=MG.SCHEMA, actions=MG.ACTIONS))
    for t, (v, o) in enumerate(zip(views, obs)):
        assert set(v["enc"]) == set(o.enc)
        for name, a in o.enc.items():
            spec = MG.SCHEMA.tensor(name)
            want = np.asarray(a).astype(spec.disk_dtype).astype(spec.dtype)
            assert v["enc"][name].dtype == np.dtype(spec.dtype)
            np.testing.assert_array_equal(v["enc"][name], want)
        for h, m in o.legal.items():
            assert v["legal"][h].shape == m.shape
            np.testing.assert_array_equal(v["legal"][h], m)
        assert v["sizes"] == o.sizes
        assert v["legal"][MG.ACTIONS.heads[v["cell"][0]].name].reshape(-1)[v["cell"][1]]
        assert v["ply"] == t and v["player"] == t % 2 and v["role"] == t % 2
        assert v["values"] == {"win": 0.5, "margin": 0.0}
        if v["ply"] % 3 == 0:
            hd, fl, pr = v["target_policy"]
            assert len(hd) == len(o.moves) and abs(pr.sum() - 1) < 1e-5
        else:
            assert v["target_policy"] is None
    # random access equals sequential
    v5 = R.step_view(back, 5, schema=MG.SCHEMA, actions=MG.ACTIONS)
    np.testing.assert_array_equal(v5["enc"]["hand_x"], views[5]["enc"]["hand_x"])
    assert back["returns"]["win"].dtype == np.float32


def test_roles_and_log_seats():
    rec, obs = MG.play({"n_cards": 5}, seed=1, log_seats=(1,), learner_seats=())
    s = rec["steps"]
    assert (s["player"] == 1).all() and (s["role"] == 1).all()
    assert list(s["ply"]) == [2 * t + 1 for t in range(5)]


def test_empty_buffer_finalizes():
    buf = R.StepBuffer(MG.SCHEMA, MG.ACTIONS, MG.STREAMS, MG.GM.phases)
    steps = buf.finalize()
    assert steps["player"].shape == (0,)
    rec, _ = MG.play({"n_cards": 3}, seed=2)
    rec = R.make_record(meta=rec["meta"], moves=rec["moves"], returns=rec["returns"],
                        buffer=buf)
    R.validate_record(R.to_wire(rec))


# ------------------------------------------------------------------- shards
def test_shard_atomic(tmp_path):
    rec, _ = MG.play({"n_cards": 4}, seed=5)
    path = R.shard_path(tmp_path, 3)
    with pytest.raises(RuntimeError):
        with R.ShardWriter(path, header(round=3)) as w:
            w.append(rec)
            raise RuntimeError("boom")
    partial = path.with_name(path.name + ".partial")
    assert partial.exists() and not path.exists()
    assert R.list_shards(tmp_path) == []
    with pytest.raises(InfraError):
        R.ShardReader(partial)
    # truncated mid-stream -> trailer missing
    good = write_shard(tmp_path, [rec, rec, rec], round=4)
    data = gzip.decompress(good.read_bytes())
    cut = tmp_path / R.shard_name(5)
    cut.write_bytes(gzip.compress(data[: len(data) * 2 // 3]))
    with pytest.raises(InfraError, match="trailer missing|corrupt"):
        R.ShardReader(cut).read_all()
    raw_cut = tmp_path / R.shard_name(6)
    raw = good.read_bytes()
    raw_cut.write_bytes(raw[: len(raw) // 2])
    with pytest.raises(InfraError):
        R.ShardReader(raw_cut).read_all()
    assert R.list_shards(tmp_path) == [good, cut, raw_cut]
    with pytest.raises(InfraError):          # no silent overwrite
        R.ShardWriter(good, header(round=4))


def test_shard_expect(tmp_path):
    rec, _ = MG.play({"n_cards": 3}, seed=5)
    path = write_shard(tmp_path, [rec], config_segment=2)
    for field, bad in (("schema_hash", "f" * 64), ("data_hash", "e" * 64),
                       ("config_segment", 1), ("game", "other:GM")):
        with pytest.raises(SchemaError, match=field) as ei:
            R.ShardReader(path, expect={field: bad})
        assert ei.value.context["field"] == field
    R.ShardReader(path, expect={"schema_hash": "a" * 16, "config_segment": 2})


def test_restricted_unpickler(tmp_path):
    payload = pickle.dumps({"x": np.arange(3), "evil": SchemaError("x")}, protocol=5)
    with pytest.raises(SchemaError, match="forbidden"):
        R.restricted_loads(payload)
    ok = R.restricted_loads(pickle.dumps({"a": np.arange(4, dtype=np.int8)[::2],
                                          "b": np.zeros((2, 3), np.float16),
                                          "c": np.bool_(True), "d": (1, {2})}, protocol=5))
    assert ok["a"].tolist() == [0, 2] and ok["b"].dtype == np.float16
    # a shard frame with an arbitrary class
    path = tmp_path / R.shard_name(1)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        pickle.dump(header(), gz, protocol=5)
        pickle.dump({"rec": io.BytesIO(b"")}, gz, protocol=5)
    path.write_bytes(buf.getvalue())
    with pytest.raises(SchemaError):
        R.ShardReader(path).read_all()


def test_static_change_detected():
    from bgrl.core.policy import observe
    s = MG.new_state({"n_cards": 4}, 1, None)
    buf = R.StepBuffer(MG.SCHEMA, MG.ACTIONS, MG.STREAMS, MG.GM.phases, check_static=True)
    obs = observe(MG.GM, s, 0)
    kw = dict(player=0, role=0, phase="bid", turn_id=0, ply=0, cell=obs.cell(0),
              behavior_prob=0.2, temperature=1.0, sampled=True, values={},
              legal=obs.legal, sizes=obs.sizes)
    buf.append(enc=obs.enc, **kw)
    buf.append(enc=obs.enc, **kw)           # unchanged: fine
    changed = dict(obs.enc, rules=obs.enc["rules"] + 1)
    with pytest.raises(SchemaError, match="static tensor 'rules' changed"):
        buf.append(enc=changed, **kw)
    # production mode keeps the first value without comparing
    prod = R.StepBuffer(MG.SCHEMA, MG.ACTIONS, MG.STREAMS, MG.GM.phases)
    prod.append(enc=obs.enc, **kw)
    prod.append(enc=changed, **kw)
    np.testing.assert_array_equal(prod.static["rules"], obs.enc["rules"])


def test_append_validation():
    from bgrl.core.policy import observe
    s = MG.new_state({"n_cards": 4}, 1, None)
    obs = observe(MG.GM, s, 0)
    buf = R.StepBuffer(MG.SCHEMA, MG.ACTIONS, MG.STREAMS, MG.GM.phases)
    kw = dict(player=0, role=0, phase="bid", turn_id=0, ply=0, cell=obs.cell(0),
              behavior_prob=0.2, temperature=1.0, sampled=True, values={},
              enc=obs.enc, legal=obs.legal, sizes=obs.sizes)
    with pytest.raises(SchemaError, match="not legal"):
        buf.append(**{**kw, "cell": (0, 7)})
    with pytest.raises(SchemaError, match="role"):
        buf.append(**{**kw, "role": 2})
    with pytest.raises(SchemaError, match="undeclared streams"):
        buf.append(**{**kw, "values": {"nope": 1.0}})
    with pytest.raises(SchemaError, match="undeclared tensors"):
        buf.append(**{**kw, "enc": dict(obs.enc, extra=np.zeros(1))})


def test_ref_policy_and_target_value():
    from bgrl.core.policy import observe
    s = MG.new_state({"n_cards": 3}, 1, None)
    obs = observe(MG.GM, s, 0)
    buf = R.StepBuffer(MG.SCHEMA, MG.ACTIONS, MG.STREAMS, MG.GM.phases)
    kw = dict(player=0, role=0, phase=0, turn_id=0, ply=0, cell=obs.cell(1),
              behavior_prob=float("nan"), temperature=1.0, sampled=False,
              values={"win": 0.3}, enc=obs.enc, legal=obs.legal, sizes=obs.sizes)
    buf.append(**kw)
    buf.append(**kw, ref_policy={"teacher": ([obs.cell(0)], [1.0])},
               target_value={"win": 1.0})
    buf.append(**kw)
    steps = buf.finalize()
    assert steps["ref_policy:teacher:offsets"].tolist() == [0, 0, 1, 1]
    rec, _ = MG.play({"n_cards": 3}, seed=1)
    rec = R.make_record(meta=rec["meta"], moves=rec["moves"], returns=rec["returns"],
                        steps=steps, static=buf.static)
    rec = R.from_wire(R.to_wire(rec), schema=MG.SCHEMA)
    v0, v1 = (R.step_view(rec, t, schema=MG.SCHEMA, actions=MG.ACTIONS) for t in (0, 1))
    assert v0["ref_policy"] == {"teacher": None} and np.isnan(v0["behavior_prob"])
    assert v1["ref_policy"]["teacher"][2].tolist() == [1.0]
    assert v1["target_value"]["win"] == 1.0 and np.isnan(v0["target_value"]["win"])
    assert v0["values"]["win"] == pytest.approx(0.3) and np.isnan(v0["values"]["margin"])
    assert v0["sampled"] is False


def test_from_wire_rejects_bad_records():
    rec, _ = MG.play({"n_cards": 3}, seed=1)
    d = R.to_wire(rec)
    with pytest.raises(SchemaError, match="format"):
        R.from_wire({**d, "format": 99})
    bad = dict(d, steps=dict(d["steps"], **{"legal:bid:bits": d["steps"]["legal:bid:bits"][:-1]}))
    with pytest.raises(SchemaError, match="legal bit count"):
        R.from_wire(bad)
    bad = dict(d, steps=dict(d["steps"], player=d["steps"]["player"].astype(np.int32)))
    with pytest.raises(SchemaError, match="player"):
        R.from_wire(bad)
    bad = dict(d, steps=dict(d["steps"], **{"enc:hand_x:data": d["steps"]["enc:hand_x:data"][1:]}))
    with pytest.raises(SchemaError, match="hand_x"):
        R.from_wire(bad)
    with pytest.raises(SchemaError, match="hand_x"):
        R.from_wire(dict(d, steps=dict(d["steps"], **{
            "enc:hand_x:data": d["steps"]["enc:hand_x:data"].astype(np.float32)})),
            schema=MG.SCHEMA)
    meta = dict(d["meta"])
    del meta["seed"]
    with pytest.raises(SchemaError, match="seed"):
        R.from_wire(dict(d, meta=meta))
    with pytest.raises(SchemaError, match="abandoned"):
        R.to_wire(dict(rec, meta=dict(rec["meta"], abandoned=True)))
    with pytest.raises(SchemaError, match="plain JSON"):
        R.to_wire(dict(rec, meta=dict(rec["meta"], seed=np.int64(3))))


# ------------------------------------------------------------------- replay
def test_replay_reproduces_game():
    spec = {"n_cards": 6}
    rec, _ = MG.play(spec, seed=9, rng_seed=4)
    end = R.replay_to(MG.GM, spec, 9, rec["moves"])
    assert end.is_terminal() and end.points == rec["raw_outcome"]["points"].tolist()
    seen = [(seat, move) for _, seat, move in R.replay(MG.GM, spec, 9, rec["moves"])]
    assert seen == R.decode_moves(rec["moves"])
    mid = R.replay_to(MG.GM, spec, 9, rec["moves"], upto=5)
    assert mid.decisions == 5
    moves = R.decode_moves(rec["moves"])
    moves[3] = (moves[3][0], ("bid", 99))
    with pytest.raises(EngineError, match="illegal") as ei:
        R.replay_to(MG.GM, spec, 9, moves)
    assert ei.value.context["ply"] == 3
    moves = R.decode_moves(rec["moves"])
    moves[2] = (1 - moves[2][0], moves[2][1])
    with pytest.raises(EngineError, match="seat"):
        R.replay_to(MG.GM, spec, 9, moves)


def test_sizes():
    rec, _ = MG.play({"n_cards": 30}, seed=3)
    assert rec["steps"]["player"].shape == (60,)
    blob = gzip.compress(pickle.dumps(R.to_wire(rec), protocol=5), compresslevel=3)
    print(f"60-step record: {len(blob)} bytes compressed")
    assert len(blob) < 20_000

"""bgrl.learn.aux_targets: generic and game targets, masks, names."""

from __future__ import annotations

import numpy as np
import pytest

from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.game import StreamSpec
from bgrl.core.records import StepBuffer, make_record
from bgrl.core.schema import ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec
from bgrl.learn import aux_targets as AX
from bgrl.learn import sampling as S
from bgrl.learn.rows import collate_rows, rows_from_draws

SCHEMA = TensorSchema(
    axes=(AxisSpec("hand"),),
    tensors=(TensorSpec("hand_x", ("hand", 2), "float32", role="entities:hand"),
             TensorSpec("g", (2,), "float32", role="global"),
             TensorSpec("priv", (3,), "float32", role="privileged")))
ACTIONS = ActionSchema(heads=(HeadSpec("card", "pointer", ("hand",), source="hand"),
                              HeadSpec("bid", "fixed", (3,), source="g")))
# 3 seats, mid-turn seat change (seat 0 twice); ply skips 2 (an unlogged seat-2 move)
PLAYER = [0, 1, 0, 0, 1, 0]
PLY = [0, 1, 3, 4, 5, 6]
CELLS = [(1, 2), (1, 0), (0, 1), (1, 1), (0, 0), (1, 2)]
STREAMS = (StreamSpec("win", "prob"), StreamSpec("score", "real", scale=10.0))


def record(*, truncated=False, priv=True):
    buf = StepBuffer(SCHEMA, ACTIONS, ("win", "score"))
    for t, (p, cell) in enumerate(zip(PLAYER, CELLS)):
        enc = {"hand_x": np.zeros((2, 2), np.float32), "g": np.zeros(2, np.float32)}
        if priv:
            enc["priv"] = np.array([t, t + 1, t + 2], np.float32)
        buf.append(player=p, role=0, phase=0, turn_id=t, ply=PLY[t], cell=cell,
                   behavior_prob=0.5, temperature=1.0, sampled=True, values={}, enc=enc,
                   legal={"card": np.ones(2, bool), "bid": np.ones(3, bool)},
                   sizes={"hand": 2})
    moves = [[0, "m"]] * 8                       # 8 plies; last two unlogged
    meta = {"num_players": 3, "truncated": truncated, "finished": not truncated,
            "spec_family": "f"}
    return make_record(meta=meta, moves=moves, buffer=buf,
                       returns={"win": [1.0, 0.0, 0.5], "score": [10.0, -5.0, 0.0]})


def test_action_classes_fixed_heads_only():
    assert AX.action_classes(ACTIONS) == ({1: 0}, 3)
    with pytest.raises(ConfigError):
        AX.action_classes(ActionSchema(heads=(HeadSpec("c", "pointer", ("hand",)),)))


def test_own_next_action_and_last_step_mask():
    tg, m = AX.own_next_action(ACTIONS).build(record())
    # seat 0 steps 0,2,3,5: next own cells (0,1)->ragged, (1,1)->1, (1,2)->2, none
    # seat 1 steps 1,4: next own (0,0)->ragged, none
    assert m.tolist() == [0, 0, 1, 1, 0, 0]
    assert tg[2] == 1 and tg[3] == 2


def test_opponent_next_action_and_no_next_mask():
    tg, m = AX.opponent_next_action(ACTIONS).build(record())
    # t0 -> step1 (1,0)=0; t1 -> step2 (0,1) ragged; t2,t3 -> step4 ragged;
    # t4 -> step5 (1,2)=2; t5 -> none
    assert m.tolist() == [1, 0, 0, 0, 1, 0]
    assert tg[0] == 0 and tg[4] == 2


def test_steps_to_end():
    tg, m = AX.steps_to_end().build(record())
    assert np.allclose(tg, (8 - np.array(PLY)) / 8) and (m == 1).all()
    tg, m = AX.steps_to_end(scale=4.0).build(record())
    assert np.isclose(tg[0], 2.0)
    tg, m = AX.steps_to_end().build(record(truncated=True))
    assert (m == 0).all()


def test_final_returns_relative_order():
    win, score = AX.final_returns(STREAMS, max_seats=4)
    assert win.kind == "outcome" and score.name == "returns:score"
    tg, m = win.build(record())
    assert tg.shape == (6, 4) and (m == 1).all()
    assert tg[0].tolist() == [1.0, 0.0, 0.5, 0.0]          # seat 0 first
    assert tg[1].tolist() == [0.0, 0.5, 1.0, 0.0]          # seat 1, 2, 0
    tg, _ = score.build(record())
    assert np.allclose(tg[1, :3], [-0.5, 0.0, 1.0])        # / scale 10
    _, m = win.build(record(truncated=True))
    assert (m == 0).all()
    with pytest.raises(SchemaError):
        AX.final_returns(STREAMS, max_seats=2)[0].build(record())


def test_game_hook():
    def last(rec, t):
        T = len(rec["steps"]["player"])
        return float(t), 0.0 if t == T - 1 else 1.0
    tg_ = AX.game_aux({"tt": last, "o": lambda r, t: (np.ones(2), 1.0)}, outcome=["o"])
    assert [a.kind for a in tg_] == ["per_step", "outcome"]
    tg, m = tg_[0].build(record())
    assert tg.tolist() == list(range(6)) and m.tolist() == [1, 1, 1, 1, 1, 0]
    with pytest.raises(ConfigError):
        AX.game_aux({"tt": last}, outcome=["nope"])
    bad = AX.game_aux({"b": lambda r, t: (np.zeros(t % 2 + 1), 1.0)})[0]
    with pytest.raises(SchemaError):
        bad.build(record())


def test_belief_from_logged_privileged_tensor():
    b = AX.belief(SCHEMA, "priv")
    assert b.name == "belief:priv"
    tg, m = b.build(record())
    assert tg[3].tolist() == [3, 4, 5] and (m == 1).all()
    tg, m = b.build(record(priv=False))
    assert tg.shape == (6, 3) and (m == 0).all()
    with pytest.raises(ConfigError):
        AX.belief(SCHEMA, "g")


def test_outcome_aux_masked_off_value_rows_and_collated():
    recs = {(0, 0): record()}
    targets = AX.generic_targets(ACTIONS, STREAMS, 3) + [AX.belief(SCHEMA, "priv")]
    assert AX.outcome_names(targets) == {"returns:win", "returns:score"}
    extra = {r: AX.build_aux(rec, targets) for r, rec in recs.items()}
    cfg = S.SamplingConfig(cap=6, value_rows_per_seat_game=1)
    plan = S.plan_draws(recs, cfg, np.random.default_rng(0), 1)
    rows = rows_from_draws(plan, recs, {(0, 0): np.zeros(6)}, {(0, 0): {"win": np.zeros(6)}},
                           extra=extra, outcome_aux=AX.outcome_names(targets))[(0, 0)]
    b = collate_rows(rows, recs, SCHEMA, ACTIONS, ("win", "score"))
    vw = b["value_w"]
    assert (b["aux_mask:returns:win"] == (vw > 0)).all() and vw.sum() == 2
    assert b["aux:returns:win"].shape == (len(rows), 3)
    assert b["aux:own_next_action"].dtype == np.int64
    assert (b["aux_mask:belief:priv"] == 1).all()          # per-step: not masked by k
    steps = [r.step for r in rows]
    assert np.allclose(b["aux:steps_to_end"], (8 - np.array(PLY)[steps]) / 8)


def test_build_aux_checks():
    t = AX.AuxTarget("x", "per_step", lambda r: (np.zeros(2), np.zeros(2)))
    with pytest.raises(SchemaError):
        AX.build_aux(record(), [t])
    with pytest.raises(ConfigError):
        AX.AuxTarget("x", "bogus", t.build)
    ok = AX.steps_to_end()
    with pytest.raises(ConfigError):
        AX.build_aux(record(), [ok, ok])


def test_record_form_hook_called_once_with_final_state(monkeypatch):
    """AuxHook(form='record') sees (record, final_state)
    once per record and returns all T rows; kind='outcome' marks it."""
    calls = []
    monkeypatch.setattr(AX, "_final_state", lambda gm, rec, cfg: "FINAL")

    def fn(rec, final):
        calls.append(final)
        T = len(rec["steps"]["player"])
        return np.arange(T * 3).reshape(T, 3), np.ones((T, 3), np.float32)
    from bgrl.core import AuxHook
    hook = {"owner": AuxHook(fn, kind="outcome", form="record"),
            "plain": lambda rec, t: (float(t), 1.0)}
    tg = {a.name: a for a in AX.game_aux(hook, gm=object())}
    assert tg["owner"].kind == "outcome" and tg["plain"].kind == "per_step"
    t, m = tg["owner"].build(record())
    assert calls == ["FINAL"] and t.shape == (6, 3) and m.shape == (6, 3)
    with pytest.raises(ConfigError, match="needs gm"):
        AX.game_aux(hook)
    with pytest.raises(ConfigError, match="callable or an AuxHook"):
        AX.game_aux({"x": 3})
    assert [a.name for a in AX.game_aux(hook, gm=object(), names=["plain"])] == ["plain"]


def test_check_aux_names_and_targets_for():
    import dataclasses
    from bgrl.core.game import GameHooks
    from bgrl.games.goofspiel import GOOFSPIEL
    gm = dataclasses.replace(GOOFSPIEL, hooks=GameHooks(
        aux_targets={"mine": lambda rec, t: (0.0, 1.0)}))
    AX.check_aux_names(gm, ["mine", "steps_to_end", "own_next_action", "returns:margin"])
    for bad in ("nope", "returns:nostream", "belief:nothing"):
        with pytest.raises(ConfigError, match="without a target"):
            AX.check_aux_names(gm, [bad])
    with pytest.raises(ConfigError, match="not implemented"):
        AX.targets_for(gm, ["belief:anything"])
    got = AX.targets_for(gm, ["mine", "steps_to_end"], seat_vector_streams=["win"])
    assert [a.name for a in got] == ["mine", "steps_to_end", "returns:win"]


def test_auxhook_importable_by_a_game_under_t8(tmp_path):
    """AuxHook lives in bgrl.core, so a game module can import it at module
    scope and still pass T8; importing anything from bgrl.learn fails it."""
    from bgrl.testing.layering import GAME_FORBIDDEN, check_module
    (tmp_path / "auxgame.py").write_text(
        "from bgrl.core import AuxHook, GameHooks\n"
        "HOOKS = GameHooks(aux_targets={'x': AuxHook(lambda r, s: (0, 0), form='record')})\n")
    assert check_module("auxgame", GAME_FORBIDDEN, [str(tmp_path)]) == []
    (tmp_path / "badgame.py").write_text("from bgrl.learn.aux_targets import targets_for\n")
    assert check_module("badgame", GAME_FORBIDDEN, [str(tmp_path)])

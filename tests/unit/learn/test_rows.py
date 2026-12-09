"""bgrl.learn.rows: Row -> padded numpy batch."""

from __future__ import annotations

import numpy as np
import pytest

from bgrl.core.batching import slice_back, unbatch
from bgrl.core.errors import SchemaError
from bgrl.core.records import StepBuffer, make_record
from bgrl.core.schema import ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec
from bgrl.learn import sampling as S
from bgrl.learn.rows import Row, collate_rows, rows_from_draws

SCHEMA = TensorSchema(
    axes=(AxisSpec("H"), AxisSpec("W"), AxisSpec("hand")),
    tensors=(
        TensorSpec("board", ("H", "W", 3), "float32", role="grid:board"),
        TensorSpec("hand_x", ("hand", 2), "float32", store_dtype="float16",
                   role="entities:hand"),
        TensorSpec("global", (4,), "float32", role="global"),
        TensorSpec("rules", (2,), "float32", static=True, role="global"),
    ))
ACTIONS = ActionSchema(heads=(
    HeadSpec("move", "grid", ("H", "W"), source="board"),
    HeadSpec("card", "pointer", ("hand",), source="hand"),
    HeadSpec("pass", "fixed", (2,), source="global"),
))
STREAMS = ("win",)


def game(H, W, n_hand, cells, *, seed=0, mu=None, tp=None, tv=None):
    """One 2-seat game; step t plays cells[t] (head, flat). All cells legal."""
    rng = np.random.default_rng(seed)
    buf = StepBuffer(SCHEMA, ACTIONS, STREAMS)
    for t, cell in enumerate(cells):
        m = 0.5 if mu is None else mu[t]
        buf.append(player=t % 2, role=0, phase=0, turn_id=t // 2, ply=t, cell=cell,
                   behavior_prob=m, temperature=1.0, sampled=not np.isnan(m),
                   values={"win": 0.25 + 0.01 * t},
                   enc={"board": rng.random((H, W, 3), dtype=np.float32),
                        "hand_x": rng.random((n_hand, 2), dtype=np.float32).astype(np.float16)
                        .astype(np.float32),
                        "global": rng.random(4, dtype=np.float32),
                        "rules": np.array([H, W], np.float32)},
                   legal={"move": np.ones((H, W), bool), "card": np.ones(n_hand, bool),
                          "pass": np.ones(2, bool)},
                   sizes={"H": H, "W": W, "hand": n_hand},
                   target_policy=None if tp is None else tp[t],
                   target_value=None if tv is None else {"win": tv[t]})
    meta = {"num_players": 2, "spec_family": "f", "truncated": False}
    return make_record(meta=meta, moves=[], returns={"win": [1.0, 0.0]}, buffer=buf)


CELLS0 = [(0, 5), (1, 3), (2, 1), (0, 0)]     # 2x3 grid, hand 4
CELLS1 = [(0, 3), (1, 0), (2, 0), (0, 5)]     # 3x2 grid, hand 1


@pytest.fixture
def recs():
    return {(0, 0): game(2, 3, 4, CELLS0, seed=1),
            (0, 1): game(3, 2, 1, CELLS1, seed=2, mu=[0.5, 0.5, np.nan, 0.5])}


def batch_of(recs, pairs, **kw):
    rows = [Row(game=g, step=t, adv=0.1 * t, v_hat={"win": 0.5}, value_w=1.0, **kw)
            for g, t in pairs]
    return rows, collate_rows(rows, recs, SCHEMA, ACTIONS, STREAMS)


def test_ragged_shapes_and_masks(recs):
    _, b = batch_of(recs, [((0, 0), 0), ((0, 1), 0)])
    assert b["board"].shape == (2, 3, 3, 3) and b["hand_x"].shape == (2, 4, 2)
    assert b["global"].shape == (2, 4) and b["rules"].shape == (2, 2)
    assert b["H_mask"].tolist() == [[1, 1, 0], [1, 1, 1]]
    assert b["W_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert b["hand_mask"].tolist() == [[1, 1, 1, 1], [1, 0, 0, 0]]
    assert b["size:H"].tolist() == [2, 3] and b["size:hand"].tolist() == [4, 1]
    lg = b["legal:move"]
    assert lg.shape == (2, 3, 3) and lg[0, :2, :3].all() and not lg[0, 2].any()
    assert lg[1, :3, :2].all() and not lg[1, :, 2].any()
    assert b["legal:card"].tolist() == [[1, 1, 1, 1], [1, 0, 0, 0]]
    assert b["rules"].tolist() == [[2, 3], [3, 2]]
    for k in ("mu", "temperature", "adv", "v_hat:win", "policy_w", "value_w", "row_w"):
        assert b[k].dtype == np.float32 and b[k].shape == (2,)
    for k in ("phase", "role", "player", "player_count"):
        assert b[k].dtype == np.int8
    assert b["player_count"].tolist() == [2, 2]


def test_act_at_padded_index_grid_pointer_fixed(recs):
    _, b = batch_of(recs, [((0, 0), 0), ((0, 1), 0), ((0, 0), 1), ((0, 1), 1),
                           ((0, 0), 2), ((0, 1), 2)])
    mv, cd, ps = b["act:move"], b["act:card"], b["act:pass"]
    assert mv.shape == (6, 3, 3) and cd.shape == (6, 4) and ps.shape == (6, 2)
    # grid: item flat 5 in 2x3 is (1, 2); item flat 3 in 3x2 is (1, 1)
    assert mv[0, 1, 2] and mv[1, 1, 1]
    assert mv.reshape(6, -1)[0].nonzero()[0].tolist() == [5]
    assert mv.reshape(6, -1)[1].nonzero()[0].tolist() == [4]     # padded, not 3
    assert cd[2, 3] and cd[3, 0] and ps[4, 1] and ps[5, 0]
    total = mv.reshape(6, -1).sum(1) + cd.sum(1) + ps.sum(1)
    assert total.tolist() == [1] * 6                              # exactly one chosen cell
    assert not mv[2:].any() and not cd[[0, 1, 4, 5]].any()
    assert (b["legal:move"] | ~mv).all()                          # chosen cells are legal


def test_padding_invariance(recs):
    pairs = [((0, 0), 0), ((0, 1), 3), ((0, 0), 1)]
    _, big = batch_of(recs, pairs)
    for i, p in enumerate(pairs):
        _, one = batch_of(recs, [p])
        sz_big = {a: big[f"size:{a}"].tolist() for a in ("H", "W", "hand")}
        sz_one = {a: one[f"size:{a}"].tolist() for a in ("H", "W", "hand")}
        ib = unbatch(SCHEMA, big, sz_big)[i]
        io = unbatch(SCHEMA, one, sz_one)[0]
        assert ib.keys() == io.keys()
        for k in ib:
            np.testing.assert_array_equal(ib[k], io[k])
        for pre in ("legal", "act"):
            hb = slice_back(ACTIONS, {h.name: big[f"{pre}:{h.name}"] for h in ACTIONS.heads},
                            sz_big, i)
            ho = slice_back(ACTIONS, {h.name: one[f"{pre}:{h.name}"] for h in ACTIONS.heads},
                            sz_one, 0)
            for h in hb:
                np.testing.assert_array_equal(hb[h], ho[h])
        for k in ("mu", "adv", "v_hat:win", "player"):
            assert big[k][i] == one[k][0]


def test_nan_mu_passes_through_for_value_only_rows(recs):
    rows = [Row(game=(0, 1), step=2, policy_w=0.0, value_w=1.0, v_hat={"win": 1.0}),
            Row(game=(0, 1), step=0, v_hat={})]
    b = collate_rows(rows, recs, SCHEMA, ACTIONS, STREAMS)
    assert np.isnan(b["mu"][0]) and b["mu"][1] == 0.5
    assert b["policy_w"].tolist() == [0.0, 1.0] and b["value_w"].tolist() == [1.0, 0.0]
    assert b["v_hat:win"][0] == 1.0 and np.isnan(b["v_hat:win"][1])
    assert b["act:pass"][0, 0]                                    # cell still one-hot


def test_target_policy_and_target_value_dense():
    tp = [([(0, 3), (2, 1)], [0.75, 0.25]), None, None, None]
    tv = [0.9, 0.1, 0.2, 0.3]
    recs = {(0, 0): game(3, 2, 2, CELLS1, tp=tp, tv=tv), (0, 1): game(2, 3, 4, CELLS0)}
    rows = [Row(game=(0, 0), step=0), Row(game=(0, 0), step=1), Row(game=(0, 1), step=0)]
    b = collate_rows(rows, recs, SCHEMA, ACTIONS, STREAMS)
    tm = b["target_policy:move"]
    assert tm.shape == (3, 3, 3) and tm[0, 1, 1] == 0.75 and tm.sum() == 0.75
    assert b["target_policy:pass"][0, 1] == 0.25 and b["target_policy:card"].sum() == 0
    assert b["target_policy_mask"].tolist() == [True, False, False]
    assert np.allclose(b["target_value:win"][:2], [0.9, 0.1]) and np.isnan(b["target_value:win"][2])


def test_no_optional_keys_when_absent(recs):
    _, b = batch_of(recs, [((0, 0), 0)])
    assert not [k for k in b if k.startswith(("target_", "aux"))]


def test_aux_targets(recs):
    rows = [Row(game=(0, 0), step=0, extra={"steps_left": np.float32(0.5),
                                           "next": (np.int64(3), np.float32(0.0))}),
            Row(game=(0, 1), step=0)]
    b = collate_rows(rows, recs, SCHEMA, ACTIONS, STREAMS)
    assert b["aux:steps_left"].tolist() == [0.5, 0.0]
    assert b["aux_mask:steps_left"].tolist() == [1.0, 0.0]
    assert b["aux:next"].tolist() == [3, 0] and b["aux_mask:next"].tolist() == [0.0, 0.0]
    bad = [Row(game=(0, 0), step=0, extra={"a": np.zeros(2)}),
           Row(game=(0, 0), step=1, extra={"a": np.zeros(3)})]
    with pytest.raises(SchemaError):
        collate_rows(bad, recs, SCHEMA, ACTIONS, STREAMS)


def test_rows_from_draws_and_pool(recs):
    cfg = S.SamplingConfig(cap=4, value_rows_per_seat_game=1)
    plan = S.plan_draws(recs, cfg, np.random.default_rng(0), 4)
    adv = {r: np.arange(4, dtype=np.float32) for r in recs}
    vh = {r: {"win": np.full(4, 0.5, np.float32)} for r in recs}
    mask = {(0, 0): np.array([True, False, True, True]), (0, 1): np.ones(4, bool)}
    by_game = rows_from_draws(plan, recs, adv, vh, mask=mask)
    d0 = next(d for d in plan.draws if d.game == (0, 0))
    r0 = {r.step: r for r in by_game[(0, 0)]}
    for j, t in enumerate(d0.steps.tolist()):
        if t == 1 and d0.value_w[j] == 0:
            assert t not in r0                                   # masked, no value row
        elif t in r0:
            assert r0[t].adv == float(t) and r0[t].v_hat == {"win": 0.5}
            assert r0[t].policy_w == (0.0 if t == 1 else float(d0.policy_w[j]))
    # unsampled step 2 of game (0, 1) (NaN mu) is never drawn: unsampled_value_rows off
    assert all(r.step != 2 for r in by_game[(0, 1)])
    pool = S.TrajectoryPool(by_game, np.random.default_rng(0))
    idx: dict = {}
    batch = collate_rows(pool.sample(2), recs, SCHEMA, ACTIONS, STREAMS, indices=idx)
    assert batch["adv"].shape == (2,) and set(idx) == {(0, 0), (0, 1)}


def test_goofspiel_records_collate():
    from bgrl.core.agents import NNAgent, SeatAssignment
    from bgrl.core.config import PlayConfig
    from bgrl.core.play import play_game, run_sync, uniform_forward_for
    from bgrl.core.rng import GameSeeds
    from bgrl.games.goofspiel import GOOFSPIEL

    seats = SeatAssignment.mirror(NNAgent(GOOFSPIEL, "m"), 2)
    gens = [play_game(GOOFSPIEL, {"num_players": 2, "n_cards": 5}, "default",
                      GameSeeds.for_game("rows", 0, i), seats, PlayConfig(),
                      context=0, game_idx=i, bootstrap_model="m") for i in range(2)]
    recs = dict(enumerate(run_sync(gens, uniform_forward_for(GOOFSPIEL))))
    recs = {(0, i): r for i, r in recs.items()}
    enc = GOOFSPIEL.encoder
    rows = [Row(game=g, step=t) for g in recs for t in range(len(recs[g]["steps"]["player"]))]
    b = collate_rows(rows, recs, enc.schema, enc.actions, GOOFSPIEL.streams)
    n = len(rows)
    acts = sum(b[f"act:{h.name}"].reshape(n, -1).sum(1) for h in enc.actions.heads)
    assert acts.tolist() == [1] * n
    legal_hit = sum((b[f"act:{h.name}"] & b[f"legal:{h.name}"]).reshape(n, -1).sum(1)
                    for h in enc.actions.heads)
    assert legal_hit.tolist() == [1] * n
    assert np.isfinite(b["mu"]).all() and b["player_count"].tolist() == [2] * n

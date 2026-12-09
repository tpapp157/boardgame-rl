"""Play loop, drivers, truncation and bootstrap."""

import dataclasses
import math

import numpy as np
import pytest

from bgrl.core.agents import BotAgent, InferReply, NNAgent, SeatAssignment, make_agent
from bgrl.core.config import PlayConfig, RunClocks, Schedule
from bgrl.core.errors import Killed
from bgrl.core.gamelog import read_crash_dump
from bgrl.core.play import (Multiplexer, game_path, play_game, run_sync, uniform_forward,
                            uniform_forward_for)
from bgrl.core.records import decode_moves, replay_to, to_wire
from bgrl.core.rng import GameSeeds
from bgrl.games import goofspiel as G
from bgrl.games.goofspiel import GOOFSPIEL, GOOFSPIEL_PTR

GM = GOOFSPIEL
FWD = uniform_forward_for(GM)


def spec(n=3, k=6):
    return {"num_players": n, "n_cards": k}


def mirror(gm=GM, n=3, model="m"):
    return SeatAssignment.mirror(NNAgent(gm, model), n)


def game(i=0, *, gm=GM, n=3, seats=None, cfg=None, **kw):
    seats = seats if seats is not None else mirror(gm, n)
    kw.setdefault("bootstrap_model", "m")
    return play_game(gm, spec(n), "default", GameSeeds.for_game("t", 0, i), seats,
                     cfg or PlayConfig(), context=0, game_idx=i, **kw)


def drive(gen, forward=FWD):
    """Step one generator by hand; returns (record, list of yielded lists)."""
    yields = []
    try:
        reqs = next(gen)
        while True:
            yields.append(reqs)
            reqs = gen.send(forward(reqs[0].model_id, reqs))
    except StopIteration as stop:
        return stop.value, yields


def same_record(a, b):
    assert a["meta"] == b["meta"]
    assert a["moves"] == b["moves"]
    for blk in ("returns", "raw_outcome", "static", "steps"):
        assert sorted(a[blk]) == sorted(b[blk]), blk
        for k in a[blk]:
            np.testing.assert_array_equal(a[blk][k], b[blk][k], err_msg=f"{blk}[{k}]")


# ---------------------------------------------------------------------------
@pytest.mark.parametrize("gm", [GOOFSPIEL, GOOFSPIEL_PTR])
def test_skeleton_game(gm):
    rec, = run_sync([game(gm=gm)], uniform_forward_for(gm))
    m = rec["meta"]
    assert m["finished"] and not m["truncated"] and not m["abandoned"]
    assert m["game"] == game_path(gm) and m["game"].startswith("bgrl.games.goofspiel:")
    moves = decode_moves(rec["moves"])
    assert m["n_decisions"] == len(moves) == len(rec["steps"]["player"])  # all seats logged
    assert np.isfinite(rec["steps"]["behavior_prob"]).all()
    assert rec["steps"]["sampled"].all()
    st = replay_to(gm, spec(), m["seed"], rec["moves"])
    assert st.is_terminal()
    for k, v in st.returns().items():
        np.testing.assert_allclose(rec["returns"][k], v, rtol=1e-6)
    assert "bootstrap" not in rec and "points" in rec["raw_outcome"]
    to_wire(rec)                                      # passes record validation


def test_sync_vs_multiplexer():
    def mk(i):
        return game(i, n=2 + i % 3, cfg=PlayConfig(turn_cap=4 if i % 5 == 0 else None))

    one = [run_sync([mk(i)], FWD)[0] for i in range(50)]
    allr = run_sync([mk(i) for i in range(50)], FWD)
    it = iter(range(50))
    mux = Multiplexer(lambda: (lambda i: None if i is None else mk(i))(next(it, None)), 7)
    mx = sorted(mux.run(FWD), key=lambda r: r["meta"]["game_idx"])
    assert len(one) == len(allr) == len(mx) == 50
    assert any(r["meta"]["truncated"] for r in one)
    for a, b, c in zip(one, allr, mx):
        same_record(a, b)
        same_record(a, c)
        if "bootstrap" in a:
            for k in a["bootstrap"]:
                np.testing.assert_array_equal(a["bootstrap"][k], c["bootstrap"][k])


def test_multiplexer_manual_api():
    gens = [game(i) for i in range(3)]
    mux = Multiplexer(lambda: gens.pop(0) if gens else None, 2)
    out = []
    while not mux.done:
        pend = mux.pending()
        assert {s for s, _ in pend} <= {0, 1}
        by = {}
        for slot, r in pend:
            by.setdefault(slot, []).append(FWD(r.model_id, [r])[0])
        mux.deliver(by)
        out += mux.finished()
    assert len(out) == 3 and all(r["meta"]["finished"] for r in out)


def bootstrap_forward(model_id, reqs):
    if all(r.want == "value" for r in reqs):
        return [InferReply(None, {"win": 0.1 * (r.tag + 1), "margin": 0.25}) for r in reqs]
    return FWD(model_id, reqs)


def test_truncation_value():
    rec, ys = drive(game(cfg=PlayConfig(turn_cap=2)), bootstrap_forward)
    m = rec["meta"]
    assert m["truncated"] and not m["finished"] and m["truncation_reason"] == "turn_cap"
    assert m["n_turns"] == 2
    for v in rec["returns"].values():
        np.testing.assert_array_equal(v, 0.0)
    vy = [y for y in ys if any(r.want == "value" for r in y)]
    assert len(vy) == 1 and all(r.want == "value" for r in vy[0])
    assert [r.tag for r in vy[0]] == [0, 1, 2] and {r.model_id for r in vy[0]} == {"m"}
    assert not any(m.any() for r in vy[0] for m in r.legal.values())   # value only
    np.testing.assert_allclose(rec["bootstrap"]["win"], [0.1, 0.2, 0.3], rtol=1e-6)
    np.testing.assert_allclose(rec["bootstrap"]["margin"], 0.25 * G.MARGIN_SCALE)
    to_wire(rec)


def test_decision_cap():
    rec, _ = drive(game(cfg=PlayConfig(max_decisions=5)))
    assert rec["meta"]["truncation_reason"] == "decision_cap"
    assert rec["meta"]["n_decisions"] == 5


def test_bootstrap_none():
    rec, ys = drive(game(cfg=PlayConfig(turn_cap=2, bootstrap="none")), bootstrap_forward)
    assert rec["meta"]["truncated"] and "bootstrap" not in rec
    assert not any(r.want == "value" for y in ys for r in y)


@pytest.mark.parametrize("step,w", [(0, 1.0), (50, 0.5), (100, 0.0)])
def test_bootstrap_heuristic_blend(step, w):
    cfg = PlayConfig(turn_cap=2, bootstrap="heuristic_blend",
                     bootstrap_blend=Schedule(clock="step", at=(0, 100), value=(1.0, 0.0)))
    rec, ys = drive(game(cfg=cfg, clocks=RunClocks(step=step)), bootstrap_forward)
    n_value = sum(1 for y in ys if all(r.want == "value" for r in y))
    assert n_value == (0 if w == 1.0 else 1)
    st = replay_to(GM, spec(), rec["meta"]["seed"], rec["moves"])
    for q in range(3):
        h = st.heuristic_value(q)
        val = {"win": 0.1 * (q + 1), "margin": 0.25 * G.MARGIN_SCALE}
        for s in ("win", "margin"):
            want = (1 - w) * val[s] + w * h[s][q]
            assert math.isclose(rec["bootstrap"][s][q], want, rel_tol=1e-5, abs_tol=1e-6)


def test_opening_plies():
    k = 4
    rec, = run_sync([game(cfg=PlayConfig(random_opening_plies=k))], FWD)
    st = rec["steps"]
    assert rec["meta"]["opening_plies"] == k
    assert not st["sampled"][:k].any() and st["sampled"][k:].all()
    st0 = G.new_state(spec(), rec["meta"]["seed"], None)
    for t, (seat, move) in enumerate(decode_moves(rec["moves"])[:k]):
        L = len(st0.legal_moves())
        assert st["ply"][t] == t and math.isclose(st["behavior_prob"][t], 1.0 / L, rel_tol=1e-6)
        assert np.isnan(st["value:win"][t])
        st0.apply(move)
    # deterministic in the seeds
    again, = run_sync([game(cfg=PlayConfig(random_opening_plies=k))], FWD)
    assert again["moves"] == rec["moves"]


def test_roles():
    bot = make_agent(GM, "bot:match")
    seats = SeatAssignment(agents=(NNAgent(GM, "m"), bot, bot),
                           learner_seats=frozenset({0}))
    rec, = run_sync([game(seats=seats, cfg=PlayConfig(log_others="value"))], FWD)
    st = rec["steps"]
    m = rec["meta"]
    assert m["log_seats"] == [0, 1, 2] and m["learner_seats"] == [0]
    assert m["seat_agents"] == ["m", "bot:match", "bot:match"]
    assert len(st["player"]) == m["n_decisions"]
    lrn = st["player"] == 0
    assert (st["role"][lrn] == 0).all() and (st["role"][~lrn] == 1).all()
    assert np.isnan(st["behavior_prob"][~lrn]).all() and not st["sampled"][~lrn].any()
    assert np.isfinite(st["behavior_prob"][lrn]).all()
    # without log_others only the learner seat is logged
    rec2, = run_sync([game(seats=seats)], FWD)
    assert set(rec2["steps"]["player"].tolist()) == {0}
    assert rec2["moves"] == rec["moves"]


class _BadState(G.GoofspielState):
    def apply(self, move):
        if self.round >= 1:
            raise RuntimeError("boom")
        super().apply(move)


def _bad_new_state(spec, seed, cfg):
    s = G.new_state(spec, seed, cfg)
    s.__class__ = _BadState
    return s


BAD_GM = dataclasses.replace(GOOFSPIEL, new_state=_bad_new_state)


def test_abandon(tmp_path):
    seats = mirror(BAD_GM)
    rec, = run_sync([game(gm=BAD_GM, seats=seats, crash_dir=tmp_path)],
                    uniform_forward_for(BAD_GM))
    m = rec["meta"]
    assert m["abandoned"] and not m["finished"] and m["error"]["kind"] == "engine"
    dumps = list(tmp_path.glob("*.json"))
    assert len(dumps) == 1 and m["crash_dump"] == str(dumps[0])
    d = read_crash_dump(dumps[0])
    assert d["kind"] == "engine" and "boom" in d["error"]["message"]
    plies = decode_moves(rec["moves"])
    assert d["decision_idx"] == len(plies) - 1          # failing move is the last one
    assert len(d["gamelog"]["plies"]) == len(plies)
    with pytest.raises(Exception):
        to_wire(rec)                                    # never sharded


def test_killed():
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 3

    with pytest.raises(Killed):
        run_sync([game(should_stop=stop)], FWD)


def test_bot_illegal_move(tmp_path):
    bad = BotAgent(lambda s, r: 99, name="bad")
    seats = SeatAssignment(agents=(NNAgent(GM, "m"), bad, bad), learner_seats=frozenset({0}))
    rec, = run_sync([game(seats=seats, crash_dir=tmp_path)], FWD)
    m = rec["meta"]
    assert m["abandoned"] and m["error"]["kind"] == "agent"
    d = read_crash_dump(m["crash_dump"])
    assert d["kind"] == "agent"
    plies = decode_moves(rec["moves"])
    assert d["decision_idx"] == len(plies)              # the illegal move was never applied
    assert len(d["gamelog"]["plies"]) == len(plies) + 1


def test_bot_exception_is_agent_error():
    def crash(s, r):
        raise ValueError("bot bug")

    seats = SeatAssignment(agents=(NNAgent(GM, "m"), BotAgent(crash, name="c"),
                                   BotAgent(crash, name="c")), learner_seats=frozenset({0}))
    rec, = run_sync([game(seats=seats)], FWD)
    assert rec["meta"]["abandoned"] and rec["meta"]["error"]["kind"] == "agent"
    assert rec["meta"]["crash_dump"] is None


def test_uniform_forward():
    obs_gen = game()
    reqs = next(obs_gen)
    rep, = uniform_forward("m", reqs, streams=GM.streams)
    tot = sum(float(v.sum()) for v in rep.priors.values())
    assert math.isclose(tot, 1.0, rel_tol=1e-6)
    assert rep.values == {"win": 0.5, "margin": 0.0}
    obs_gen.close()

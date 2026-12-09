"""Base GameLog and crash dumps."""

import json

import numpy as np
import pytest

from bgrl.core import gamelog as GL
from bgrl.core import records as R
from bgrl.core.errors import AgentError, EngineError, SchemaError
from bgrl.core.game import GameHooks, GameModule
from bgrl.core.policy import observe, sample
from fixtures import minigoof as MG

GAMELOG_FIELDS = {"format_version", "framework_version", "game", "game_module_version",
                  "encoder_version", "seed_scheme", "spec", "seed", "slots", "play_mode",
                  "spoiled_by", "created", "digest_kind", "digest_version", "result",
                  "plies"}


def crash_game(gm, spec, seed, rng_seed=0):
    """Play random moves until apply() raises; returns (moves incl. the
    failing one, decision_idx, state at the crash, error)."""
    rng = np.random.default_rng(rng_seed)
    s = gm.new_state(spec, seed, None)
    moves = []
    while True:
        obs = observe(gm, s, s.current_player)
        m = obs.moves[sample(np.full(len(obs.moves), 1 / len(obs.moves)), rng)]
        moves.append([s.current_player, m])
        try:
            s.apply(m)
        except Exception as exc:  # noqa: BLE001
            err = EngineError(f"apply failed: {exc}", context={"ply": len(moves) - 1})
            err.__cause__ = exc
            return moves, len(moves) - 1, s, err


def test_gamelog_roundtrip(tmp_path):
    rec, _ = MG.play({"n_cards": 4}, seed=2)
    log = GL.GameLog.from_moves(game=MG.GAME_PATH, spec=rec["meta"]["spec"], seed=2,
                                moves=rec["moves"], seat_agents=["nn:a", "bot:random"],
                                result={"returns": {"win": [1, 0]}, "raw_outcome": {},
                                        "truncated": False, "reason": None})
    d = log.to_json()
    assert GAMELOG_FIELDS <= set(d) and "error" not in d and "chance_log" not in d
    assert d["slots"][1] == {"slot": 1, "controller": "bot", "agent_id": "bot:random",
                             "settings": {}}
    assert d["plies"][0]["controller_kind"] == "agent"
    json.dumps(d, allow_nan=False)
    path = log.write(tmp_path / "g.json")
    back = GL.read(path)
    assert back.to_json() == d
    assert back.moves() == R.decode_moves(rec["moves"])
    end = R.replay_to(MG.GM, back.spec, back.seed, back.moves())
    assert end.points == rec["raw_outcome"]["points"].tolist()
    # unknown keys from a newer superset survive a round trip
    d2 = dict(d, chance_log=[1], future_field={"x": 1})
    assert GL.GameLog.from_json(d2).to_json()["future_field"] == {"x": 1}
    with pytest.raises(SchemaError):
        GL.GameLog.from_json(dict(d, format_version=2))
    with pytest.raises(SchemaError):
        GL.GameLog.from_json({k: v for k, v in d.items() if k != "seed"})


def test_crash_dump_replays(tmp_path):
    spec = {"n_cards": 6, "crash_at": 7}
    moves, k, state, err = crash_game(MG.GM, spec, seed=13)
    assert k == 7
    path = GL.write_crash_dump(tmp_path / "crash_logs", game=MG.GAME_PATH, spec=spec,
                               seed=13, moves=moves, error=err, gm=MG.GM, state=state,
                               seat_agents=["nn:a", "nn:a"], context=4, game_idx=9)
    assert path.name.startswith("crash_4_9_") and path.suffix == ".json"
    dump = GL.read_crash_dump(path)
    assert dump["format"] == "bgrl.crash/1" and dump["kind"] == "engine"
    assert dump["error"]["type"] == "EngineError" and "engine bug" in dump["error"]["traceback"]
    assert dump["error"]["context"] == {"ply": 7}
    assert dump["phase"] == "bid" and dump["current_player"] == state.current_player
    assert dump["turn"] == state.turn and dump["decision_idx"] == 7
    assert dump["state_digest"] == state.state_digest()
    assert GAMELOG_FIELDS <= set(dump["gamelog"])
    assert dump["gamelog"]["error"] == {"kind": "engine", "message": str(err), "ply": 7}
    log = GL.read(path)                       # opens like a GameLog (--load crash.json)
    assert log.seed == 13 and log.spec == spec
    # (spec, seed, moves) replays to the recorded decision_idx ...
    at = R.replay_to(MG.GM, log.spec, log.seed, log.moves(), upto=log.error["ply"])
    assert at.state_digest() == dump["state_digest"]
    assert at.current_player == log.moves()[k][0]
    # ... and the failing move fails again there
    with pytest.raises(EngineError) as ei:
        R.replay_to(MG.GM, log.spec, log.seed, log.moves())
    assert ei.value.context["ply"] == k


def test_crash_dump_hooks_and_kinds(tmp_path):
    calls = []

    def ctx(state):
        calls.append(1)
        return {"hands": [tuple(sorted(h)) for h in state.hands], "x": np.float32(1.5),
                "bad": float("nan")}

    gm = GameModule(name="minigoof", max_seats=2, outcome="ffa", streams=MG.GM.streams,
                    phases=("bid",), hidden_info=True, encoder=MG.Encoder(),
                    new_state=MG.new_state, hooks=GameHooks(crash_context=ctx))
    s = MG.new_state({"n_cards": 3}, 1, None)
    p = GL.write_crash_dump(tmp_path, game=MG.GAME_PATH, spec={"n_cards": 3}, seed=1,
                            moves=[[0, ("bid", 1)]], error=AgentError("no move"), gm=gm,
                            state=s)
    d = GL.read_crash_dump(p)
    assert d["kind"] == "agent" and calls == [1]
    assert d["crash_context"] == {"hands": [[1, 2, 3], [1, 2, 3]], "x": 1.5, "bad": None}

    def broken(state):
        raise ValueError("hook bug")

    gm2 = GameModule(name="minigoof", max_seats=2, outcome="ffa", streams=MG.GM.streams,
                     phases=("bid",), hidden_info=True, encoder=MG.Encoder(),
                     new_state=MG.new_state, hooks=GameHooks(crash_context=broken))
    p2 = GL.write_crash_dump(tmp_path, game=MG.GAME_PATH, spec={}, seed=1, moves=[],
                             error=RuntimeError("x"), gm=gm2, state=s)
    d2 = GL.read_crash_dump(p2)
    assert "hook bug" in d2["crash_context"]["hook_error"] and d2["kind"] == "engine"
    assert p2 != p
    with pytest.raises(SchemaError):
        GL.read_crash_dump(GL.GameLog(game="g", spec={}, seed=0).write(tmp_path / "x.json"))


# ---------------------------------------------------------------------------
# record_to_gamelog, verify_replay, atomic write retry
# ---------------------------------------------------------------------------
def goof_record(seed_idx=0, n=3):
    from bgrl.core.agents import NNAgent, SeatAssignment
    from bgrl.core.config import PlayConfig
    from bgrl.core.play import play_game, run_sync, uniform_forward_for
    from bgrl.core.rng import GameSeeds
    from bgrl.games.goofspiel import GOOFSPIEL
    seats = SeatAssignment.mirror(NNAgent(GOOFSPIEL, "m"), n)
    gen = play_game(GOOFSPIEL, {"num_players": n, "n_cards": 5}, "default",
                    GameSeeds.for_game("t", 0, seed_idx), seats, PlayConfig(),
                    context=0, game_idx=seed_idx, bootstrap_model="m")
    rec, = run_sync([gen], uniform_forward_for(GOOFSPIEL))
    return GOOFSPIEL, rec


def test_record_to_gamelog(tmp_path):
    gm, rec = goof_record()
    log = GL.record_to_gamelog(rec, gm)
    n = len(R.decode_moves(rec["moves"]))
    assert log.game == rec["meta"]["game"] and log.seed == rec["meta"]["seed"]
    assert len(log.plies) == n and log.digest_kind == "state_digest"
    assert all(p["digest"] is not None for p in log.plies)
    assert log.result["truncated"] is False and log.result["reason"] == "terminal"
    np.testing.assert_allclose(log.result["returns"]["win"], rec["returns"]["win"])
    assert [s["agent_id"] for s in log.slots] == rec["meta"]["seat_agents"]
    back = GL.read(log.write(tmp_path / "g.json"))
    rep = GL.verify_replay(gm, back)
    assert rep.ok and rep.plies_checked == n and rep.state.is_terminal(), rep
    json.dumps(rep.to_json())


def test_verify_diverged_reports_ply_and_fields():
    gm, rec = goof_record(1)
    log = GL.record_to_gamelog(rec, gm)
    j = 4
    d = log.to_json()
    d["plies"][j]["digest"] = dict(d["plies"][j]["digest"], points=[99, 99, 99])
    rep = GL.verify_replay(gm, GL.GameLog.from_json(d))
    assert not rep.ok and rep.error == "diverged" and rep.ply == j
    assert set(rep.fields) == {"points"} and rep.fields["points"][0] == [99, 99, 99]
    assert rep.plies_checked == j
    # a mutated MOVE at ply j: a different legal card diverges or is illegal there
    d = log.to_json()
    st = R.replay_to(gm, log.spec, log.seed, log.moves(), upto=j)
    other = [m for m in st.legal_moves() if m != d["plies"][j]["move"]][0]
    d["plies"][j]["move"] = other
    rep = GL.verify_replay(gm, GL.GameLog.from_json(d))
    assert not rep.ok and rep.ply == j and rep.error == "diverged" and rep.fields
    # a card no longer in the hand is an illegal move
    d["plies"][j]["move"] = 77
    rep = GL.verify_replay(gm, GL.GameLog.from_json(d))
    assert rep.error == "illegal_move" and rep.ply == j
    # wrong final returns
    d = log.to_json()
    for p in d["plies"]:
        p.pop("digest")
    d["result"]["returns"]["win"] = [5.0, 5.0, 5.0]
    rep = GL.verify_replay(gm, GL.GameLog.from_json(d))
    assert not rep.ok and rep.error == "returns_mismatch" and set(rep.fields) == {"returns.win"}
    # upto: only a prefix is checked; result is not
    rep = GL.verify_replay(gm, GL.GameLog.from_json(d), upto=3)
    assert rep.ok and rep.plies_checked == 3


def test_expect_error(tmp_path):
    spec = {"n_cards": 6, "crash_at": 5}
    moves, k, state, err = crash_game(MG.GM, spec, seed=3)
    assert k == 5
    path = GL.write_crash_dump(tmp_path, game=MG.GAME_PATH, spec=spec, seed=3, moves=moves,
                               error=err, gm=MG.GM, state=state)
    log = GL.read(path)
    rep = GL.verify_replay(MG.GM, log, expect_error=True)
    assert rep.ok and rep.error_reproduced and rep.plies_checked == 5
    assert rep.state.state_digest() == state.state_digest()    # the state before the crash
    plain = GL.verify_replay(MG.GM, log)
    assert not plain.ok and plain.error == "engine_error" and plain.ply == 5
    # no crash at that ply (spec without crash_at) -> not reproduced
    log2 = GL.GameLog.from_json(dict(log.to_json(), spec={"n_cards": 6}))
    rep2 = GL.verify_replay(MG.GM, log2, expect_error=True)
    assert not rep2.ok and rep2.error == "error_not_reproduced" and rep2.ply == 5
    rep3 = GL.verify_replay(MG.GM, GL.GameLog(game="g", spec={}, seed=0), expect_error=True)
    assert rep3.error == "no_error_recorded"


def test_atomic_write_retry(tmp_path, monkeypatch):
    import os as _os

    from bgrl.core import io as IO
    monkeypatch.setattr(IO.time, "sleep", lambda s: None)
    real = _os.replace
    calls = []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) <= 2:
            raise PermissionError(32, "sharing violation")
        return real(src, dst)

    monkeypatch.setattr(IO.os, "replace", flaky)
    log = GL.GameLog(game="g", spec={"a": 1}, seed=5, plies=[{"ply": 0, "seat": 0,
                                                              "move": [1, 2]}])
    p = log.write(tmp_path / "r.json")
    assert len(calls) == 3
    assert GL.read(p).to_json() == log.to_json()
    assert not list(tmp_path.glob("*.tmp"))


def test_digests_and_fingerprint():
    from bgrl.games.goofspiel import GOOFSPIEL
    s = GOOFSPIEL.new_state({"num_players": 2, "n_cards": 4}, 1, None)
    d = GL.default_digest(s)
    assert set(d) == {"legal_hash", "current_player", "phase", "turn", "terminal", "returns"}
    assert GL.digest(s, "default") == d and GL.digest(s) == s.state_digest()
    assert GL.diff_digests({"a": 1, "b": 2}, {"a": 1, "b": 3}) == {"b": (2, 3)}
    fp = GL.seed_fingerprint(123)
    assert len(fp) == 12 and fp != GL.seed_fingerprint(124) and "123" not in fp

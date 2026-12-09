"""GameLog load / schema, viewer logs, chance logs."""

import json

import numpy as np
import pytest

from bgrl.core import gamelog as GL
from bgrl.play import gamelog as PG
from bgrl.play.events import EventRecord
from bgrl.play.types import PlayError, Principal
from fixtures import goofplay as GP

SEED = 987654321


def random_log(n_plies=None, seed=SEED, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    s = GP.GM.new_state(dict(GP.SPEC), seed, None)
    moves = []
    while not s.is_terminal() and (n_plies is None or len(moves) < n_plies):
        legal = s.legal_moves()
        m = legal[int(rng.integers(len(legal)))]
        moves.append([s.current_player, m])
        s.apply(m)
    result = None
    if s.is_terminal():
        result = {"returns": {k: v.tolist() for k, v in s.returns().items()},
                  "raw_outcome": {}, "truncated": False, "reason": "terminal"}
    return GL.GameLog.from_moves(game=GP.GAME_PATH, spec=GP.SPEC, seed=seed, moves=moves,
                                 seat_agents=["external:a", "bot:random"], result=result), s


P0 = Principal("p0", "seat", frozenset({0}))
P1 = Principal("p1", "seat", frozenset({1}))
HOST = Principal("host", "host", frozenset(), may_reveal=True)


def test_roundtrip_json_and_load(tmp_path):
    log, _ = random_log()
    d = log.to_json()
    assert PG.validate_gamelog(d) == []
    path = log.write(tmp_path / "a.json")
    back = PG.load(path)
    assert back.to_json() == d
    assert PG.load(d).to_json() == d and PG.load(back) is back
    assert PG.verify_replay(GP.GM, back).ok


@pytest.mark.parametrize("mutate, field", [
    (lambda d: d.pop("seed"), "seed"),
    (lambda d: d.update(seed="x"), "seed"),
    (lambda d: d["plies"][0].pop("move"), "move"),
    (lambda d: d.update(play_mode="weird"), "play_mode"),
])
def test_load_rejects_invalid(mutate, field):
    d = random_log(4)[0].to_json()
    mutate(d)
    with pytest.raises(PlayError) as ei:
        PG.load(d)
    assert ei.value.code == "bad_request" and field in ei.value.message


def test_load_missing_file(tmp_path):
    with pytest.raises(PlayError) as ei:
        PG.load(tmp_path / "nope.json")
    assert ei.value.code == "not_found"


def test_viewer_log_redacts():
    log, _ = random_log(3)              # P0 bid, P1 bid (round resolves), P0 bid
    hidden = log.plies[2]
    v1 = PG.viewer_log(GP.GM, log, P1)
    text = json.dumps(v1)
    assert v1["format"] == "viewer" and v1["loadable"] is False
    assert "seed" not in v1 and str(SEED) not in text
    assert v1["seed_fingerprint"] == GL.seed_fingerprint(SEED)
    assert len(v1["plies"]) == 3 and [p["ply"] for p in v1["plies"]] == [0, 1, 2]
    # plies 0, 1 were revealed when the round resolved; ply 2 is P0's pending bid
    assert v1["plies"][0]["label"] == f"Bid {log.plies[0]['move']}"
    stub = v1["plies"][2]
    assert stub["redacted"] is True and "move" not in stub
    assert f"Bid {hidden['move']}" not in json.dumps(stub)
    assert all(not p.get("digest") for p in v1["plies"])
    # events: same count for every principal, P1 sees the pending bid redacted
    ev1 = [e for p in v1["plies"] for e in p["events"]]
    v0 = PG.viewer_log(GP.GM, log, P0)
    ev0 = [e for p in v0["plies"] for e in p["events"]]
    assert [e["seq"] for e in ev0] == [e["seq"] for e in ev1]
    assert v0["plies"][2]["move"] == hidden["move"]          # the mover sees its own bid
    assert any(e["redacted"] for e in ev1) and not any(e["redacted"] for e in ev0)
    # not loadable
    with pytest.raises(PlayError) as ei:
        PG.load(v1)
    assert ei.value.code == "bad_request"
    # a revealing host sees everything; a seat may not reveal
    vh = PG.viewer_log(GP.GM, log, HOST, reveal=True)
    assert vh["plies"][2]["move"] == hidden["move"]
    with pytest.raises(PlayError):
        PG.viewer_log(GP.GM, log, P1, reveal=True)


def test_viewer_log_game_over_reveals():
    log, s = random_log()
    v1 = PG.viewer_log(GP.GM, log, P1)
    assert v1["result"] == log.result
    assert all("move" in p for p in v1["plies"])               # all revealed at the end
    spectator = Principal("s", "spectator")
    vs = PG.viewer_log(GP.GM, log, spectator)
    assert len(vs["plies"]) == len(log.plies)


def test_viewer_log_agent_info_own_seat_only():
    log, _ = random_log(4)
    for p in log.plies:
        p["agent_info"] = {"value": 0.5, "seat": p["seat"]}
    v1 = PG.viewer_log(GP.GM, log, P1)
    assert [("agent_info" in p) for p in v1["plies"]] == [p["seat"] == 1 for p in log.plies]


def test_chance_log_of():
    recs = [EventRecord(seq=0, ply=0, seat=0, kind="move", visibility="public",
                        text_public="x"),
            EventRecord(seq=1, ply=0, seat=None, kind="dice", visibility="public",
                        text_public="rolled", chance=True, data={"chips": [3, 4]})]
    assert PG.chance_log_of(recs) == [{"ply": 0, "seq": 1, "kind": "dice",
                                       "data": {"chips": [3, 4]}}]
    log, _ = random_log(4)
    log.chance_log = PG.chance_log_of(recs)
    d = log.to_json()
    assert PG.validate_gamelog(d) == [] and PG.load(d).chance_log == log.chance_log
    d["plies"][1]["digest"] = {"bogus": 1}
    rep = PG.verify_replay(GP.GM, PG.load(d))
    assert not rep.ok and rep.chance_log_available


def test_crash_dump_loads(tmp_path):
    log, s = random_log(3)
    path = GL.write_crash_dump(tmp_path, game=GP.GAME_PATH, spec=GP.SPEC, seed=SEED,
                               moves=[[p["seat"], p["move"]] for p in log.plies],
                               error=RuntimeError("boom"), gm=GP.GM, state=s)
    back = PG.load(path)
    assert back.error["ply"] == 2 and len(back.plies) == 3

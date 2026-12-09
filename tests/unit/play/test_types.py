"""Interactive types and the error model."""

import dataclasses
import json

import pytest

from bgrl.core.errors import BgrlError
from bgrl.play import types as T


def _event(seq=0, **kw):
    base = dict(seq=seq, ply=1, seat=0, kind="bid", visibility="public",
                text="P0 bids 3")
    base.update(kw)
    return T.Event(**base)


def _snapshot(**kw):
    base = dict(
        version=7, history_epoch=1, ply=3, head_ply=3, play_mode="normal",
        spoiled=False, curtain=False, game="goofspiel",
        spec_summary="n=5", seed_fingerprint="abcdef012345", turn=2,
        turn_unit="round", phase="bid", prompt="Choose a card",
        acting_seat=1,
        awaiting=T.Awaiting("external", (1,), False),
        slots=(T.SlotView(0, (0,), "bot", "random", thinking=True),
               T.SlotView(1, (1,), "external", "you")),
        playback=T.Playback("auto", 250), device="cpu",
        view={"public": {"prize": 4}, "private": {"hand": [1, 2]}},
        legal=(T.LegalMoveView("m0", 1, "b1", "Bid 1", "bid",
                               (("hand:me:0",),), {"blocks_undo": False}),
               T.LegalMoveView("m1", {"bid": 2}, "b2", "Bid 2")),
        since_my_turn=(_event(0), _event(1, visibility={"seats": [0]},
                                         redacted=True, text="P0 acts",
                                         data={"chips": ["x"]},
                                         pause_ms=400, chance=True)),
        undo_depth=1, over=None, text_format_version=1)
    base.update(kw)
    return T.Snapshot(**base)


def _instances():
    over = T.Over({"primary": (1.0, 0.0)}, raw_outcome=[3, 1],
                  ranking=(0, 1), reason="terminal")
    snap = _snapshot()
    return [
        T.Principal("alice", "seat", frozenset({0}), False),
        T.Principal("host", "host", frozenset({0, 2}), True),
        T.Principal("watcher", "spectator"),
        T.Playback(),
        T.Timeouts(1.5, 2.0, 3.0),
        T.SessionSettings(),
        T.SessionSettings(spec={"n": 5}, preset=None, seed=42,
                          slots=("external:me", "bot:random"),
                          temperatures=(0.0, None),
                          play_mode="diagnostic",
                          playback=T.Playback("auto", 100),
                          handoff="curtain", history="off",
                          keyframe_every=32,
                          on_failure=("forfeit", "random_move"),
                          timeouts=T.Timeouts(5, 6, 7)),
        T.Awaiting("over"),
        T.Awaiting("external", (1,), simultaneous=(0, 1), submitted=(0,)),
        T.Submission(1, "m2", "Bid 3", 3),
        T.LegalMoveView("m3", [1, 2], "x", "Label"),
        _event(),
        T.SlotView(2, (2, 3), "agent", "nn"),
        over,
        T.Capabilities(False, False, True, ("C-rng: digests differ",)),
        snap,
        _snapshot(over=over, viewing_past=True, union_view=True,
                  capabilities=T.Capabilities(normal_undo=False,
                                              reasons=("hidden_info",)),
                  warnings=("w",), seed_fingerprint=None, phase=None,
                  acting_seat=None, legal_seat=1,
                  submitted=(T.Submission(1, "m0", "Bid 1", 1),)),
        T.Observation(snap, {"text": "board...", "text_delta": ""}),
    ]


def test_every_type_covered():
    covered = {type(x) for x in _instances()}
    declared = {getattr(T, n) for n in T.__all__
                if dataclasses.is_dataclass(getattr(T, n))}
    assert declared == covered


@pytest.mark.parametrize("obj", _instances(), ids=lambda o: type(o).__name__)
def test_roundtrip(obj):
    d = obj.to_json()
    text = json.dumps(d, allow_nan=False)          # JSON primitives only
    back = type(obj).from_json(json.loads(text))
    assert back == obj
    assert back.to_json() == d


def test_floats_restored_from_int_json():
    t = T.Timeouts.from_json({"startup_s": 1, "decide_s": 2, "game_s": 3})
    assert isinstance(t.startup_s, float) and t == T.Timeouts(1.0, 2.0, 3.0)
    s = T.SessionSettings.from_json({"temperatures": [0, None]})
    assert s.temperatures == (0.0, None)
    assert isinstance(s.temperatures[0], float)


def test_defaults_optional_inbound():
    s = T.SessionSettings.from_json({"slots": ["external:a", "bot:random"]})
    assert s.play_mode == "normal"
    assert s.playback == T.Playback("manual", 600)
    assert s.timeouts == T.Timeouts(10, 30, 3600)


def test_principal_flags():
    assert T.Principal("h", "host", frozenset({0, 1}), True).union_view
    assert not T.Principal("a", "seat", frozenset({0})).union_view
    assert T.Principal("w", "spectator_seat", frozenset({1})).read_only
    assert T.Principal("a", "seat", frozenset({2, 0})).to_json()["seats"] == [0, 2]


def test_from_json_rejects_with_bad_request():
    with pytest.raises(T.PlayError) as ei:
        T.Principal.from_json({"id": "a", "kind": "king"})
    assert ei.value.code == "bad_request"
    with pytest.raises(T.PlayError) as ei:
        T.Awaiting.from_json({"kind": "over", "bogus": 1})
    assert ei.value.code == "bad_request"


# ----------------------------------------------------------- error model

SPEC_TABLE = {   # code: (HTTP status, CLI exit code)
    "bad_request": (400, 3), "unauthorized": (403, 5),
    "not_found": (404, 4), "stale_version": (409, 2),
    "not_awaited": (409, 2), "illegal_move": (422, 3),
    "ambiguous_move": (422, 3), "engine_error": (500, 6),
}


def test_codes():
    assert T.CODES == SPEC_TABLE
    assert T.CLI_USAGE_EXIT == 1
    assert T.CLI_USAGE_EXIT not in {cli for _, cli in T.CODES.values()}


def test_play_error_envelope_roundtrip():
    e = T.PlayError("ambiguous_move", "2 moves match 'b'",
                    {"candidates": ["m0", "m1"]})
    assert isinstance(e, BgrlError)
    assert (e.http_status, e.cli_exit) == (422, 3)
    env = e.to_json()
    assert env == {"error": {"code": "ambiguous_move",
                             "message": "2 moves match 'b'",
                             "details": {"candidates": ["m0", "m1"]}}}
    back = T.PlayError.from_json(json.loads(json.dumps(env)))
    assert (back.code, back.message, back.details) == \
        (e.code, e.message, e.details)


def test_play_error_stale_carries_snapshot():
    snap = _snapshot().to_json()
    e = T.PlayError("stale_version", "version 6 != 7", {"snapshot": snap})
    env = json.loads(json.dumps(e.to_json()))
    got = T.PlayError.from_json(env)
    assert T.Snapshot.from_json(got.details["snapshot"]) == _snapshot()


def test_play_error_unknown_code():
    with pytest.raises(ValueError):
        T.PlayError("teapot")
    with pytest.raises(T.PlayError) as ei:
        T.PlayError.from_json({"error": {"code": "teapot", "message": "",
                                         "details": {}}})
    assert ei.value.code == "bad_request"

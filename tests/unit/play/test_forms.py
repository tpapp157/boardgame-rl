"""text_delta and tensor observation forms, rules_text in the protocol
hello, compact_legal default."""

import numpy as np
import pytest

from bgrl.core.policy import observe
from bgrl.games.goofspiel import GOOFSPIEL
from bgrl.play.external import ExternalDispatcher
from bgrl.play.hooks import Hooks
from bgrl.play.session import Session
from bgrl.play.textview import apply_json_diff, json_diff
from bgrl.play.types import Capabilities, Playback, SessionSettings

SPEC = {"num_players": 2, "n_cards": 4}


def _session():
    st = SessionSettings(spec=SPEC, seed=11, slots=("external:a", "external:b"),
                         playback=Playback("manual", 0))
    # serial play: these tests look at one opponent ply at a time
    # (simultaneous rounds commit both bids together; test_simultaneous.py)
    return Session(GOOFSPIEL, st, capabilities=Capabilities(), simultaneous=False)


def _submit(s, slot, k=0):
    p = s.principal_for_slot(slot)
    snap = s.observe(p).snapshot
    s.submit(p, snap.legal[k].id, snap.version)


def test_text_delta_after_opponent_ply_lists_exactly_the_filtered_new_events():
    s = _session()
    p0 = s.principal_for_slot(0)
    first = s.observe(p0, forms=("text_delta",)).forms["text_delta"]
    assert first["private_diff"] == [{"op": "add", "path": "/hand",
                                      "value": s.observe(p0).snapshot.view["private"]["hand"]}]
    _submit(s, 0, 1)
    my_ply = s.history.head_ply - 1
    _submit(s, 1, 0)                                   # the opponent's ply
    td = s.observe(p0, forms=("text_delta",)).forms["text_delta"]
    log = [e for e in s.log(p0)["events"] if e.ply > my_ply]
    assert log, "the opponent ply produced no visible events"
    assert [(e["ply"], e["text"]) for e in td["events"]] == [(e.ply, e.text) for e in log]
    # my hand lost the card I bid: the diff replays onto the old private view
    old = s.hooks.view_json(s.history.state_at(my_ply + 1), 0)["private"]
    new = s.observe(p0).snapshot.view["private"]
    assert apply_json_diff(old, td["private_diff"]) == new
    snap = s.observe(p0).snapshot
    assert td["legal"] == s.hooks.compact_legal(s.history.state, 0, snap.legal)
    assert td["legal"].startswith(snap.legal[0].group + ": ")
    # the opponent's hidden bid text never appears for P0
    s1 = s.observe(s.principal_for_slot(1), forms=("text_delta",)).forms["text_delta"]
    assert s1["legal"] == ""                            # not awaited
    spec_td = s.observe(s.spectator, forms=("text_delta",)).forms["text_delta"]
    assert spec_td["private_diff"] == [] and spec_td["legal"] == ""


def test_json_diff_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        def rnd(depth=0):
            d = {}
            for k in rng.choice(list("abc/~"), size=int(rng.integers(0, 4)), replace=False):
                d[str(k)] = rnd(depth + 1) if depth < 2 and rng.random() < 0.4 else \
                    [int(x) for x in rng.integers(0, 3, size=int(rng.integers(0, 3)))]
            return d
        a, b = rnd(), rnd()
        assert apply_json_diff(a, json_diff(a, b)) == b
    assert json_diff({"x": 1}, {"x": 1}) == []
    assert json_diff({"x": 1}, {"x": 1.5}) == [{"op": "replace", "path": "/x", "value": 1.5}]


def test_tensor_cells_align_with_legal_ids_and_masks():
    s = _session()
    p0 = s.principal_for_slot(0)
    obs = s.observe(p0, forms=("tensor",))
    t = obs.forms["tensor"]
    ref = observe(GOOFSPIEL, s.history.state, 0)            # the reference encoding
    legal = obs.snapshot.legal
    assert len(t["cells"]) == len(legal) == len(ref.moves)
    for k, v in enumerate(legal):
        assert v.id == f"m{k}"
        assert tuple(t["cells"][k]) == ref.cell(k)
        h, f = t["cells"][k]
        mask = np.asarray(t["legal_masks"][t["heads"][h]], dtype=bool).reshape(-1)
        assert mask[f]
    total = sum(np.asarray(m, dtype=bool).sum() for m in t["legal_masks"].values())
    assert total == len(legal)
    for k, arr in ref.enc.items():
        assert np.array_equal(np.asarray(t["enc"][k]), arr)
    # only the holder of the awaited seat gets it
    assert s.observe(s.principal_for_slot(1), forms=("tensor",)).forms["tensor"] is None
    assert s.observe(s.spectator, forms=("tensor",)).forms["tensor"] is None


def test_rules_text_in_hello_and_compact_legal_default(tmp_path):
    d = ExternalDispatcher(GOOFSPIEL, {}, spec=SPEC, log_dir=tmp_path)
    assert d.hello["rules_text"] == Hooks(GOOFSPIEL).rules_text(SPEC)
    assert d.hello["forms"] == ["json", "text", "text_delta"]
    d.close()


def test_unknown_form_still_refused():
    s = _session()
    from bgrl.play.types import PlayError
    with pytest.raises(PlayError):
        s.observe(s.host, forms=("xml",))

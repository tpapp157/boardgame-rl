"""The gallery job and boards on a real (tiny) Goofspiel run, CPU: boards
rendered once per (state, viewer), the per-(checkpoint, set) payload, the
"slot 0 only" flag for scalar value heads vs replies with a value per seat,
and labelled-set scores (correct-move mass, blunder rate)."""

import json

import numpy as np
import pytest

from bgrl.analysis.cpu import cpu_guard
from bgrl.core.dashdecl import DashDecl
from bgrl.core.game import load_game
from bgrl.core.records import _new_state, move_key, move_to_json
from bgrl.dash import boards, computed, jobs, jobs_gallery as G
from bgrl.dash import decl as D
from bgrl.dash import states as S
from bgrl.dash.meta import run_meta
from bgrl.dash.store import Store

from fixtures.analysis_toy import GOOF_REF, build_toy_run

GOOF = load_game(GOOF_REF)
SPEC = {"num_players": 2, "n_cards": 6}


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    return build_toy_run(tmp_path_factory.mktemp("gallery_runs"))


@pytest.fixture()
def store(toy, tmp_path):
    return Store(toy.runs_root, "bgrl", override=tmp_path / "store").ensure()


def _compute(store, meta, **kw):
    return jobs.run_compute(store, meta, jobs=["gallery"], guard=cpu_guard(threads=2), out=None,
                            **kw)


def _result(store, meta, s, step):
    spec = G.inputs_for(meta, s)
    wh = computed.ckpt_index(meta.path)[step]["weights_hash"]
    got = computed.load_result(store, wh, "gallery", spec.hash)
    assert got is not None, f"no gallery result for step {step}"
    return got[0]


def _first_moves(k, seed=3):
    st = _new_state(GOOF, dict(SPEC), seed, None)
    out = []
    for _ in range(k):
        m = st.legal_moves()[0]
        out.append(m)
        st.apply(m)
    return out, st


def test_board_rendered_once(toy, store, monkeypatch):
    meta = run_meta(toy.path)
    _p, _c, s = S.sample(store, meta, n=4, seed=1)
    calls = []
    real = boards.render_board

    def counting(*a, **kw):
        calls.append(1)
        return real(*a, **kw)
    monkeypatch.setattr(boards, "render_board", counting)
    st = _compute(store, meta)
    assert st["done"] == 3 and st["failed"] == 0             # 3 checkpoints x 1 set
    # once per (state, viewer), not per checkpoint: Goofspiel hides hands, so the
    # acting seat's own view is rendered beside the omniscient one
    assert GOOF.hidden_info and len(calls) == 8
    _compute(store, meta, force=True)
    assert len(calls) == 8                                   # cached on disk
    # the board files: one per (state, viewer), in the computed store, never the run dir
    d = boards.board_dir(store, s["hash"])
    assert len(list(d.glob("*__omni.json"))) == 4 and len(list(d.glob("*__omni.svg"))) == 4
    assert len(list(d.glob("*__p[0-9].svg"))) == 4
    assert not str(d).startswith(str(toy.path))
    res = _result(store, meta, s, 10)
    for e in s["entries"]:
        p = res["states"][e["name"]]
        assert p["boards"] == ["omni", f"p{p['seat']}"]
    # an overlay over the cached board: drawn on a real anchor, then served from the cache
    name = s["entries"][0]["name"]
    rec, data = boards.load_board(store, s["hash"], name, None)
    assert rec["format"] == "svg" and data.startswith(b"<svg")
    anchor = sorted(rec["anchors"])[0]
    o1 = boards.overlay_board(store, s["hash"], name, None, {anchor: 0.8, "nope": 0.1},
                              key="w1")
    o2 = boards.overlay_board(store, s["hash"], name, None, {anchor: 0.8, "nope": 0.1},
                              key="w1")
    assert o1["overlay"] and not o1["cached"] and o1["drawn"] == 1 and o1["missed"] == 1
    assert o2["cached"] and o2["svg"] == o1["svg"] and len(o1["svg"]) > len(data)
    assert boards.overlay_board(store, s["hash"], "never_rendered", None, {}, key="w") is None
    # an infoset viewer is its own board (the seat NOT to move: not rendered yet)
    e0 = s["entries"][0]
    other = 1 - res["states"][e0["name"]]["seat"]
    e = dict(e0, viewer=[other])
    b = boards.ensure_board(store, GOOF, s["hash"], e)
    assert b["rendered"] and b["viewer_key"] == f"p{other}"
    assert not boards.ensure_board(store, GOOF, s["hash"], e)["rendered"]
    # A-B diff on the diverging scale
    assert boards.diff_heat({"a": 1.0}, {"a": 0.2, "b": 0.4}) == {"a": 0.9, "b": 0.3}


def test_gallery_payload_goofspiel(toy, store):
    meta = run_meta(toy.path)
    _p, _c, s = S.sample(store, meta, n=6, seed=2)
    st = _compute(store, meta)
    assert st["failed"] == 0 and st["done"] == 3
    r10, r20 = _result(store, meta, s, 10), _result(store, meta, s, 20)
    assert r10["set_hash"] == s["hash"] and r10["set_kind"] == "stratified"
    assert r10["n"] == r10["n_ok"] == 6 and set(r10["states"]) == {e["name"] for e in s["entries"]}
    for e in s["entries"]:
        p = r10["states"][e["name"]]
        state = S.state_of(GOOF, e)
        assert p["seat"] == int(state.current_player) and p["ply"] == len(e["moves"])
        assert p["n_legal"] == len(state.legal_moves()) == len(p["moves"])
        probs = np.array([m["prob"] for m in p["moves"]])
        assert abs(probs.sum() - 1) < 1e-4 and np.all(probs >= 0)
        assert 0 <= p["entropy"] <= 1 and p["top1_prob"] == pytest.approx(probs.max(), abs=1e-6)
        # top-k by prob; keys are canonical move text, stable across checkpoints
        assert len(p["top"]) == min(G.TOP_K, len(probs))
        assert [probs[i] for i in p["top"]] == sorted(probs, reverse=True)[:len(p["top"])]
        assert [m["key"] for m in p["moves"]] == [move_key(m) for m in state.legal_moves()]
        assert [m["key"] for m in p["moves"]] == \
            [m["key"] for m in r20["states"][e["name"]]["moves"]]
        assert all(m["label"] for m in p["moves"])
        # values in game units, every seat of a 2p game
        assert set(p["values"]) == {"win", "margin"}
        assert set(p["values"]["win"]) == {"0", "1"} or set(p["values"]["win"]) == {0, 1}
        assert p["board"] == "omni"
    # different checkpoints, different policies on the same states
    a = [m["prob"] for p in r10["states"].values() for m in p["moves"]]
    b = [m["prob"] for p in r20["states"].values() for m in p["moves"]]
    assert a != b
    assert r10["summary"]["entropy"] is not None
    # idempotent: one result per (weights, set)
    st2 = _compute(store, meta)
    assert st2["skipped"] == 3 and st2["done"] == 0
    # no set at all: nothing to compute, said so
    empty = Store(toy.runs_root, "bgrl", override=store.root.parent / "empty").ensure()
    lines = []
    st3 = jobs.run_compute(empty, meta, jobs=["gallery"], guard=cpu_guard(threads=2),
                           out=lines.append)
    assert st3["total"] == 0 and any("states sample" in ln for ln in lines)


def test_slot0_flag_without_seat_block(toy, store, monkeypatch):
    """The toy model has scalar value heads: every payload says 'slot0' (the
    other seat's number is derived). A reply with a 'seat' block flips it to
    'vector', with each seat's value taken from the block."""
    meta = run_meta(toy.path)
    _p, _c, s = S.sample(store, meta, n=3, seed=3)
    _compute(store, meta, steps=[10])
    r = _result(store, meta, s, 10)
    assert r["value_seats"] == {"margin": "slot0", "win": "slot0"}
    assert all(p["value_seats"] == {"win": "slot0", "margin": "slot0"}
               for p in r["states"].values())
    # slot 0 only: margin (real) has the acting seat alone; win (2p prob) derives 1 - v
    for p in r["states"].values():
        assert list(p["values"]["margin"]) == [str(p["seat"])]

    from bgrl.analysis import infer
    real = infer.make_local

    class SeatVector:
        def __init__(self, inner):
            self.inner = inner

        def forward(self, mid, reqs):
            reps = self.inner.forward(mid, reqs)
            return [{**rep, "seat": {"win": np.array([0.7, 0.2, 0.0], np.float32)}}
                    for rep in reps]

        def remove_model(self, mid):
            self.inner.remove_model(mid)
    monkeypatch.setattr(infer, "make_local", lambda *a, **kw: SeatVector(real(*a, **kw)))
    jobs.JOBS["gallery"] = G.GalleryJob()                 # a fresh job: no cached local
    try:
        _compute(store, meta, steps=[10], force=True)
    finally:
        jobs.JOBS["gallery"] = G.GalleryJob()
    r = _result(store, meta, s, 10)
    # per stream: the block carries 'win' only
    assert r["value_seats"] == {"margin": "slot0", "win": "vector"}
    for p in r["states"].values():
        seat = p["seat"]
        win = {int(k): v for k, v in p["values"]["win"].items()}
        # relative order, slot 0 = the acting seat
        assert win[seat] == pytest.approx(0.7, abs=1e-6)
        assert win[1 - seat] == pytest.approx(0.2, abs=1e-6)


def test_team_outcome_is_skipped_with_a_reason(toy, store, monkeypatch):
    """A 'teams' game has no per-seat value reading in the analyzer: the job
    computes nothing and says why, instead of failing every checkpoint."""
    import bgrl.core.game as cg
    from types import SimpleNamespace
    meta = run_meta(toy.path)
    S.sample(store, meta, n=2, seed=9)
    monkeypatch.setattr(cg, "load_game", lambda ref: SimpleNamespace(outcome="teams"))
    job = G.GalleryJob()
    assert job.inputs_list(meta, store) == [] and "'teams'" in job.empty_reason


def test_labelled_blunder_rate(toy, store, monkeypatch):
    # pure scoring
    mv = [{"key": move_key(x), "prob": p} for x, p in (("a", 0.6), ("b", 0.3), ("c", 0.1))]
    sc = G.score_labels({"expected": ["b"], "dominated": ["a"], "note": "x"}, mv)
    assert sc["expected_mass"] == 0.3 and sc["dominated_mass"] == 0.6 and sc["blunder"]
    assert sc["suspect_mass"] is None and sc["suspect_top1"] is None
    assert not G.score_labels({"expected": ["a", "b"]}, mv)["blunder"]
    su = G.score_labels({"suspect": ["a"]}, mv)
    assert su["blunder"] is None and su["suspect_top1"] and su["suspect_mass"] == 0.6
    assert G.score_labels({"note": "only text"}, mv) is None
    summ = G.summarise_labels([sc, su, G.score_labels({"expected": ["a"]}, mv)])
    assert summ["n_scored"] == 3 and summ["blunder_rate"] == 0.5 and summ["suspect_rate"] == 1.0
    assert summ["expected_mass"] == pytest.approx(0.45)

    # end to end: a declared labelled set; the record's rates follow the policy
    meta = run_meta(toy.path)
    declared = []
    for k in (1, 3, 5):
        moves, st = _first_moves(k, seed=k)
        legal = st.legal_moves()
        declared.append({"name": f"after_{k}", "spec": dict(SPEC), "seed": k,
                         "moves": [move_to_json(m) for m in moves],
                         "labels": {"expected": [move_to_json(legal[0])],
                                    "dominated": [move_to_json(legal[-1])],
                                    "suspect": [move_to_json(legal[1])]}})
    fake = D.Decl(meta.game, dash=DashDecl.from_value({"states": lambda: declared}),
                  declared=True)
    monkeypatch.setattr(D, "decl_for", lambda game: fake)
    st = _compute(store, meta, steps=[0, 20])
    assert st["failed"] == 0 and st["done"] == 2              # the declared set, frozen
    path, created = S.freeze_declared(store, meta, GOOF)
    assert not created
    s = S.read_set(path)
    for step in (0, 20):
        r = _result(store, meta, s, step)
        assert r["set_kind"] == "labelled" and r["labelled"]["n_scored"] == 3
        flags, masses = [], []
        for e in s["entries"]:
            p = r["states"][e["name"]]
            top = max(p["moves"], key=lambda m: m["prob"])["key"]
            exp, dom = move_key(e["labels"]["expected"][0]), move_key(e["labels"]["dominated"][0])
            assert p["labels_score"]["blunder"] == (top == dom or top != exp)
            flags.append(p["labels_score"]["blunder"])
            masses.append(next(m["prob"] for m in p["moves"] if m["key"] == exp))
        assert r["labelled"]["blunder_rate"] == pytest.approx(np.mean(flags), abs=1e-6)
        assert r["labelled"]["expected_mass"] == pytest.approx(np.mean(masses), abs=1e-5)
    json.dumps(r)                                            # JSON-safe as stored

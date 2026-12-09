"""Analyzer, mass overlay, diagnostics."""

import math

import numpy as np
import pytest

from bgrl.games import goofspiel as G
from bgrl.games import kuhn as K
from bgrl.play.analyzer import (Analyzer, mass_by_anchor, mass_overlay, norm_entropy,
                                normalize_extras, primary_anchor)
from bgrl.play.hooks import Hooks
from bgrl.play.session import Session
from bgrl.play.types import Capabilities, Playback, PlayError, SessionSettings
from bgrl.testing.interactive import T15_MODEL, infoset_forward

GSPEC = {"num_players": 2, "n_cards": 4}


class Counting:
    def __init__(self, gm):
        self.fwd = infoset_forward(gm)
        self.calls = 0

    def __call__(self, mid, reqs):
        self.calls += 1
        return self.fwd(mid, reqs)


def _session(gm, spec, slots, seed=5, forward=None, **kw):
    st = SessionSettings(spec=spec, seed=seed, slots=slots, playback=Playback("manual", 0))
    return Session(gm, st, capabilities=Capabilities(),
                   forward=forward or infoset_forward(gm), analysis_models=(T15_MODEL,), **kw)


def _kuhn_game():
    return K.KUHN2


# ---------------------------------------------------------------- pure parts
def test_entropy_and_mass_rule():
    assert norm_entropy([0.25] * 4) == pytest.approx(1.0)
    assert norm_entropy([1.0, 0.0, 0.0]) == 0.0 and norm_entropy([1.0]) == 0.0
    assert 0.0 < norm_entropy([0.7, 0.2, 0.1]) < 1.0
    assert primary_anchor((("card:3", "exp:0"), ("card:3", "pile:0"))) == "card:3"
    assert primary_anchor(()) is None
    moves = [{"prob": 0.5, "primary_anchor": "card:3"}, {"prob": 0.2, "primary_anchor": "card:3"},
             {"prob": 0.3, "primary_anchor": "deck"}, {"prob": 0.0, "primary_anchor": None}]
    assert mass_by_anchor(moves) == pytest.approx({"card:3": 0.7, "deck": 0.3})
    ov = mass_overlay({"for_seat": 1, "moves": moves})
    assert ov.heat == pytest.approx({"card:3": 0.7, "deck": 0.3}) and ov.scale == "seq01"
    assert "P1" in ov.legend and mass_overlay(None).empty
    assert normalize_extras({"gap": 0.25, "note": "x", "flag": True}) == [
        {"label": "gap", "value": 0.25}, {"label": "note", "text": "x"},
        {"label": "flag", "text": "True"}]


def test_position_probs_sum_to_one_and_entropy_normalised():
    gm = G.GOOFSPIEL
    st = gm.new_state(GSPEC, 3, None)
    a = Analyzer(gm, infoset_forward(gm), hooks=Hooks(gm))
    seat = int(st.current_player)
    out = a.position(st, seat, ["m"], n=2)
    ps = [m["prob"] for m in out["moves"]]
    assert len(ps) == len(st.legal_moves()) == out["n_legal"]
    assert sum(ps) == pytest.approx(1.0, abs=1e-5)
    assert 0.0 <= out["entropy"] <= 1.0
    assert out["uniform_prob"] == pytest.approx(1 / len(ps), abs=1e-6)
    assert out["top1_prob"] == pytest.approx(max(ps), abs=1e-6)
    assert all(m["primary_anchor"] for m in out["moves"])          # goofspiel has move_ui
    assert out["mass"] == pytest.approx(mass_by_anchor(out["moves"]))
    # values in viewer terms: 2-player prob stream -> other = 1 - v
    win = out["values"]["win"]
    assert set(win) == {0, 1} and win[0] + win[1] == pytest.approx(1.0, abs=1e-5)
    # a seat not to move: values only, no policy
    other = a.position(st, 1 - seat, ["m"], n=2)
    assert other["moves"] == [] and other["entropy"] is None and "win" in other["values"]
    # two models: per-model probs, the first is primary
    two = a.position(st, seat, ["m", "m2"], n=2)
    assert two["models"] == ["m", "m2"] and "probs" in two["moves"][0]
    assert set(two["values_by_model"]) == {"m", "m2"}


def test_terminal_values_are_the_returns_and_extras_hook():
    gm = G.GOOFSPIEL
    st = gm.new_state(GSPEC, 3, None)
    rng = np.random.default_rng(0)
    while not st.is_terminal():
        lg = st.legal_moves()
        st.apply(lg[int(rng.integers(len(lg)))])
    calls = []

    def fwd(mid, reqs):
        calls.append(mid)
        return []
    out = Analyzer(gm, fwd).position(st, 0, ["m"], n=2)
    assert calls == [] and out["moves"] == []
    r = st.returns()
    assert out["values"]["win"] == {0: pytest.approx(r["win"][0]), 1: pytest.approx(r["win"][1])}


# ---------------------------------------------------------------- sessions
def test_session_diagnostics_hint_cache_and_history():
    fwd = Counting(G.GOOFSPIEL)
    s = _session(G.GOOFSPIEL, GSPEC, ("external:human", "external:human"), forward=fwd)
    try:
        p0 = s.principal_for_slot(0)
        d = s.diagnostics(p0)
        assert d["for_seat"] == 0 and d["is_hint"] is True and d["models"] == [T15_MODEL]
        assert sum(m["prob"] for m in d["moves"]) == pytest.approx(1.0, abs=1e-5)
        n0 = fwd.calls
        assert s.diagnostics(p0) == d and fwd.calls == n0          # cached
        # commit two plies; value_history grows to ply + 1 entries
        for _ in range(2):
            snap = s.observe(s.host).snapshot
            s.submit(s.host, snap.legal[0].id, snap.version)
        d2 = s.diagnostics(p0)
        assert [h["ply"] for h in d2["value_history"]] == [0, 1, 2]
        assert all(set(h["values"]["win"]) == {0, 1} for h in d2["value_history"])
        # the past: chosen is the committed move of that ply
        past = s.diagnostics(p0, at_ply=0)
        assert past["ply"] == 0 and past["chosen"] == "m0"
        assert len(past["value_history"]) == 1
    finally:
        s.close()


def test_another_seat_needs_reveal_and_spoils_only_that_principal():
    gm = _kuhn_game()
    s = _session(gm, {}, ("external:human", "bot:random"))
    try:
        p0, sp = s.principal_for_slot(0), s.spectator
        with pytest.raises(PlayError) as e:
            s.diagnostics(p0, seat=1)
        assert e.value.code == "unauthorized"
        with pytest.raises(PlayError) as e:
            s.diagnostics(sp)                                       # no seats, no reveal
        assert e.value.code == "unauthorized"
        assert not s.spoiled_by
        v = s.version
        d = s.diagnostics(s.host, seat=1)                           # host holds seat 0 only
        assert d["for_seat"] == 1 and d["is_hint"] is False
        assert s.spoiled_by == {"host"} and s.version == v + 1
        assert s.observe(s.host).snapshot.spoiled is True
        assert s.observe(p0).snapshot.spoiled is False
        s.diagnostics(s.host, seat=1)                               # no second bump
        assert s.version == v + 1
        with pytest.raises(PlayError):
            s.diagnostics(p0, seat=7)
    finally:
        s.close()


def test_diagnostics_payload_depends_only_on_the_information_set():
    """T15 for diagnostics: two Kuhn deals that give seat 0 the same card
    (seat 1's differs) yield identical payloads for slot0; the cache is
    keyed by the information-set owner, so a revealing host's analysis of
    seat 1 never reaches slot0."""
    gm = _kuhn_game()
    payloads, cards = {}, {}
    for seed in range(40):
        s = _session(gm, {}, ("external:human", "external:human"), seed=seed)
        try:
            enc = gm.encoder.encode(s.history.state, 0)
            key = tuple(np.asarray(v).tobytes() for _, v in sorted(enc.items()))
            p0 = s.principal_for_slot(0)
            pay = s.diagnostics(p0)
            if key in payloads:
                assert pay == payloads[key]
                cards.setdefault(key, set()).add(seed)
            payloads.setdefault(key, pay)
        finally:
            s.close()
    assert any(len(v) >= 1 for v in cards.values())


def _leaky_extras(state, seat, outputs):
    return {"cards": str(state.cards)}               # every dealt card: a leak


def test_t15_catches_a_leaky_diagnostics_payload():
    import dataclasses

    from bgrl.testing import conformance as C
    kit = C.KitConfig(games=4, seed=0, max_seconds=60)
    assert C.run_check(K.KUHN2, "T15", kit).passed
    leaky = dataclasses.replace(K.KUHN2, hooks=dataclasses.replace(
        K.KUHN2.hooks, analyzer_extras=_leaky_extras))
    r = C.run_check(leaky, "T15", kit)
    assert not r.passed and "diagnostics" in r.details, r.details


def test_cache_separates_owners():
    gm = _kuhn_game()
    s = _session(gm, {}, ("external:human", "bot:random"))
    try:
        a = s.diagnostics(s.host, seat=1)
        b = s.diagnostics(s.principal_for_slot(0))
        assert a["for_seat"] == 1 and b["for_seat"] == 0 and a != b
    finally:
        s.close()


def test_no_forward_or_model_is_a_clear_error():
    st = SessionSettings(spec=GSPEC, seed=1, slots=("external:human", "bot:random"),
                         playback=Playback("manual", 0))
    s = Session(G.GOOFSPIEL, st, capabilities=Capabilities())
    try:
        with pytest.raises(PlayError, match="forward"):
            s.diagnostics(s.host)
    finally:
        s.close()
    s = Session(G.GOOFSPIEL, st, capabilities=Capabilities(),
                forward=infoset_forward(G.GOOFSPIEL))
    try:
        with pytest.raises(PlayError, match="no model"):
            s.diagnostics(s.host)
        assert s.diagnostics(s.host, models=["x"])["models"] == ["x"]
    finally:
        s.close()


def test_mass_overlay_in_render():
    s = _session(G.GOOFSPIEL, GSPEC, ("external:human", "external:human"))
    try:
        p0 = s.principal_for_slot(0)
        plain = s.render(p0, layer="dynamic", overlays=())
        heat = s.render(p0, layer="dynamic", overlays=("mass",))
        assert "fill-opacity" in heat.data and heat.data != plain.data
        # a spectator would need a reveal: no heat, no spoil, no error
        sp = s.render(s.spectator, layer="dynamic", overlays=("mass",))
        assert not s.spoiled_by and sp.data == s.render(s.spectator, layer="dynamic",
                                                        overlays=()).data
    finally:
        s.close()


def test_real_model_through_agent_backend_and_http(tmp_path):
    """CPU LocalInference via AgentBackend + GET /diagnostics."""
    torch = pytest.importorskip("torch")
    assert not torch.cuda.is_available()
    from bgrl.nn import checkpoint as ck
    from bgrl.nn.learner import Learner
    from bgrl.nn.model import build_for_game
    from bgrl.nn.model_config import ModelConfig
    from bgrl.play.client import HttpClient
    from bgrl.play.http import PlayServer
    from bgrl.play.inference import AgentBackend
    from bgrl.play.manager import SessionManager
    for step in (1, 2, 3):
        torch.manual_seed(step)
        lrn = Learner(lambda: build_for_game(G.GOOFSPIEL, ModelConfig(dim=16, blocks=1, heads=2)),
                      G.SCHEMA, G.GOOFSPIEL.encoder.actions, G.GOOFSPIEL.streams)
        ck.save(lrn, tmp_path / "r", step=step,
                meta_extra={"game": "bgrl.games.goofspiel:GOOFSPIEL"})
    b = AgentBackend(G.GOOFSPIEL, tmp_path)
    # analysis-only models: an LRU of 2, never evicting a pinned slot model
    b("r/1")
    for name in ("r/2", "r/3", "r/2"):
        b.analysis_model(name)
    assert set(b.local.loaded) == {"r/1", "r/2", "r/3"}
    b.analysis_model("r/1")
    assert set(b.local.loaded) == {"r/1", "r/2"}                  # r/3 dropped, r/1 pinned
    mgr = SessionManager(G.GOOFSPIEL, runs_root=tmp_path, reaper_interval_s=None, resume=False,
                         agent_factory=b, forward=b.forward)
    with PlayServer(mgr, agents=b.listing) as srv:
        c = HttpClient.create(srv.base_url, srv.secret,
                              {"spec": GSPEC, "seed": 2, "slots": ["agent:r/2", "external:human"],
                               "playback": {"mode": "manual", "delay_ms": 0}})
        q = f"/api/v1/sessions/{c['sid']}/diagnostics"
        tok = c["tokens"]["host"]
        d = HttpClient.request(srv.base_url, srv.secret, "GET", q, {"seat": 0}, token=tok)
        assert d["for_seat"] == 0 and d["models"] == ["r/2"] and not d["is_hint"]
        assert math.isclose(sum(m["prob"] for m in d["moves"]), 1.0, abs_tol=1e-5)
        w = d["values"]["win"]
        assert 0.0 <= w["0"] <= 1.0 and math.isclose(w["0"] + w["1"], 1.0, abs_tol=1e-5)
        d2 = HttpClient.request(srv.base_url, srv.secret, "GET", q,
                                {"seat": 0, "models": "agent:r/1"}, token=tok)
        assert d2["models"] == ["r/1"]
        with pytest.raises(PlayError) as e:
            HttpClient.request(srv.base_url, srv.secret, "GET", q,
                               {"models": "../../etc"}, token=tok)
        assert e.value.code == "bad_request"

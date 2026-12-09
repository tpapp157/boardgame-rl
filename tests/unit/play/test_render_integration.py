"""Session.render, ViewSpec, derived overlays, describe_anchor, T16."""

import dataclasses
import xml.etree.ElementTree as ET

import pytest

from bgrl.core.errors import EngineError
from bgrl.games import goofspiel as G
from bgrl.play.session import Session
from bgrl.play.types import Capabilities, Playback, PlayError, SessionSettings
from bgrl.render.output import RenderOutput
from bgrl.render.svg import Svg
from bgrl.testing import interactive as I
from bgrl.testing.conformance import KitConfig

SPEC = {"num_players": 2, "n_cards": 4}


def _sess(gm=G.GOOFSPIEL, seed=3, slots=("external:human", "external:human"),
          simultaneous=True, **kw):
    st = SessionSettings(spec=dict(SPEC), seed=seed, slots=slots,
                         playback=Playback("manual", 0), **kw)
    return Session(gm, st, capabilities=Capabilities(), simultaneous=simultaneous)


def _with_hooks(**hooks):
    return dataclasses.replace(G.GOOFSPIEL, hooks=dataclasses.replace(G.HOOKS, **hooks))


def test_layers_compose_and_anchor_union():
    s = _sess()
    p0 = s.principal_for_slot(0)
    st = s.render(p0, layer="static")
    dyn = s.render(p0, layer="dynamic")
    full = s.render(p0, layer="full")
    assert (st.width, st.height) == (dyn.width, dyn.height) == G.ui.render_size(SPEC)
    ids = [g.get("id") for g in ET.fromstring(full.data) if g.tag.endswith("g")]
    assert ids == ["bgrl-static", "bgrl-dynamic", "bgrl-overlay"]
    assert "hand:me:1" in full.anchors and "prize" in full.anchors
    snap = s.observe(p0).snapshot
    assert snap.legal[0].anchor_paths == (("hand:me:1",),)
    png = s.render(p0, layer="full", format="png")
    assert png.format == "png" and png.data[:4] == b"\x89PNG"
    with pytest.raises(PlayError):
        s.render(p0, layer="dynamic", format="png")
    with pytest.raises(PlayError):
        s.render(p0, overlays=("bogus",))
    s.close()


def test_viewspec_from_principal_not_request():
    s = _sess()
    p1 = s.principal_for_slot(1)
    vs = s.view_spec(p1, {"viewer": {"kind": "host", "seats": [0, 1]}, "reveal": True,
                          "orientation": "flip", "box": [300, 200]})
    assert vs.seats == (1,) and vs.reveal is False and vs.orientation == "flip"
    assert vs.box == (300, 200)
    assert s.view_spec(s.spectator).seats == ()
    s.close()


def test_private_zones_differ_only_for_owner():
    s = _sess()
    p0, p1, spec = s.principal_for_slot(0), s.principal_for_slot(1), s.spectator
    a0 = s.render(p0).anchors
    a1 = s.render(p1).anchors
    asp = s.render(spec).anchors
    assert "hand:me:1" in a0 and "hand:me:1" in a1
    assert "hand:p1:0" in a0 and "hand:p0:0" in a1
    assert not any(k.startswith("hand:me") for k in asp)
    # simultaneous round: a buffered bid is not in the engine, so
    # no render shows it
    snap = s.observe(p0).snapshot
    s.submit(p0, "b3", snap.version)
    assert s.history.head_ply == 0
    assert "bid placed" not in s.render(p1, overlays=()).data
    s.close()
    # serial play: seat 0's committed bid; seat 1's render must not show which card
    s = _sess(simultaneous=False)
    p0, p1 = s.principal_for_slot(0), s.principal_for_slot(1)
    snap = s.observe(p0).snapshot
    s.submit(p0, "b3", snap.version)
    r1 = s.render(p1, overlays=())
    assert "bid placed" in r1.data and "bid 3" not in r1.data
    assert "bid 3" in s.render(p0, overlays=()).data
    s.close()


def test_derived_overlays_respect_visibility():
    s = _sess()
    p0, p1 = s.principal_for_slot(0), s.principal_for_slot(1)
    v = s.observe(p0).snapshot.version
    s.submit(p0, "b2", v)
    # seat 0's own last move is highlighted for seat 0, hidden (reveal_later) for seat 1
    assert 'data-anchor' not in s.render(p0, layer="dynamic", overlays=("last_move",)
                                         ).data.split('id="bgrl-overlay"')[1]
    over1 = s.render(p1, layer="dynamic", overlays=("last_move", "recent")).data
    assert "<rect" not in over1.split('id="bgrl-overlay"')[1]
    legal = s.render(p1, layer="dynamic", overlays=("legal",)).data
    assert legal.split('id="bgrl-overlay"')[1].count("<rect") == 4
    s.close()


def test_describe_anchor_and_cache():
    s = _sess()
    p0 = s.principal_for_slot(0)
    assert "prize" in s.describe_anchor(p0, "prize").lower()
    assert s.describe_anchor(p0, "nothing:here") == ""
    with pytest.raises(PlayError):
        s.describe_anchor(p0, "")
    s.render(p0)
    s.render(p0)
    assert s._render_cache.stats()["hits"] >= 1
    s.close()


def test_size_change_is_an_engine_error():
    def grow(state, view):
        out = G.ui.render(state, view)
        w = out.width + state.round
        sv = Svg(w, out.height)
        sv.rect(0, 0, w, out.height, fill="#ffffff")
        return RenderOutput("svg", sv.tostring(), w, out.height, {})
    s = _sess(gm=_with_hooks(render=grow, render_static=None, render_size=None))
    h = s.host
    s.render(h)
    for _ in range(2):
        snap = s.observe(h).snapshot
        s.submit(h, snap.legal[0].id, snap.version)
    with pytest.raises(EngineError, match="size"):
        s.render(h)
    s.close()


KIT = KitConfig(games=8, max_seconds=60.0)


def test_t16_passes_on_goofspiel():
    r = I.check_t16(G.GOOFSPIEL, KIT)
    assert r.passed, r.details
    assert r.stats["moves_with_path"] > 0


def test_t16_fails_on_dangling_anchor_path():
    def bad_ui(state, viewer, legal):
        return [{"anchor_paths": [["hand:me:%d" % m, "nowhere"]]} for m in legal]
    r = I.check_t16(_with_hooks(move_ui=bad_ui), KIT)
    assert not r.passed and "nowhere" in r.details


def test_t16_not_applicable_without_render():
    r = I.check_t16(_with_hooks(render=None, render_static=None, render_size=None), KIT)
    assert r.passed and r.stats["applicable"] is False

"""Whose analysis the board heat shows. render(seat=) follows
the reveal / spoil rules of diagnostics(seat=); tested on Kuhn poker (the
dealt card is hidden and the fake model's policy depends on it) with a small
board. Also the golden SVGs of both heat styles."""

import dataclasses

import pytest

from bgrl.games import goofspiel as G
from bgrl.games import kuhn as K
from bgrl.play.client import HttpClient
from bgrl.play.http import PlayServer
from bgrl.play.manager import SessionManager
from bgrl.play.session import Session
from bgrl.play.types import Capabilities, Playback, PlayError, SessionSettings
from bgrl.render import theme as T
from bgrl.render.output import RenderOutput
from bgrl.render.svg import Svg
from bgrl.testing.interactive import T15_MODEL, infoset_forward
from fixtures import golden_svg


# ---------------------------------------------------------------- a Kuhn board
def _render(state, view):
    """Two public action zones; the viewer's card as 'me:card', any other
    visible card as 'card:p<s>'."""
    s = Svg(200, 120)
    with s.layer("dynamic"):
        for i, a in enumerate(("p", "b")):
            s.anchor(f"act:{a}")
            s.rect(10 + 60 * i, 10, 50, 30, fill="#ffffff")
        me = view.seats[0] if len(view.seats) == 1 else None
        for seat in range(state.num_players):
            if seat in view.seats or view.reveal:
                s.anchor("me:card" if seat == me else f"card:p{seat}")
                s.rect(10 + 60 * seat, 60, 40, 40, fill="#ffffff")
                s.text(f"card{state.cards[seat]}", 12 + 60 * seat, 70, px=10)
    return RenderOutput("svg", s.tostring(), 200, 120, s.get_anchors())


def _board_ui(state, viewer, legal):
    return [{"anchor_paths": [[f"act:{m}"]]} for m in legal]


def _hand_ui(state, viewer, legal):
    return [{"anchor_paths": [["me:card", f"act:{m}"]]} for m in legal]


def _kuhn(move_ui=_board_ui, **hooks):
    return dataclasses.replace(K.KUHN2, hooks=dataclasses.replace(
        K.KUHN2.hooks, render=_render, move_ui=move_ui, **hooks))


BOARD_KUHN = _kuhn()
HAND_KUHN = _kuhn(_hand_ui)
PRINCIPALS = ("host", "slot0", "slot1", "spectator")


def _session(gm=BOARD_KUHN, slots=("external:human", "bot:random"), seed=5, plies=1, **kw):
    """Seat 0 external, seat 1 a bot that waits (manual playback); after one
    ply seat 1 is to act."""
    st = SessionSettings(spec={}, seed=seed, slots=slots, playback=Playback("manual", 0), **kw)
    s = Session(gm, st, capabilities=Capabilities(), forward=infoset_forward(gm),
                analysis_models=(T15_MODEL,))
    for _ in range(plies):
        snap = s.observe(s.host).snapshot
        s.submit(s.host, snap.legal[0].id, snap.version)
    return s


def _heat(out):
    """The overlay layer of a dynamic render."""
    return out.data.split('id="bgrl-overlay"')[1]


def _dyn(s, p, overlays=("mass",), **kw):
    return s.render(p, layer="dynamic", overlays=overlays, **kw)


def _outcome(fn):
    try:
        fn()
    except PlayError as e:
        return e.code
    return "ok"


# ---------------------------------------------------------------- who may see what
ALLOWED = {("host", 0): "ok", ("host", 1): "ok",              # seat 1: a reveal, spoils
           ("slot0", 0): "ok", ("slot0", 1): "unauthorized",
           ("slot1", 0): "unauthorized", ("slot1", 1): "ok",  # read-only, its own seat
           ("spectator", 0): "unauthorized", ("spectator", 1): "unauthorized"}


@pytest.mark.parametrize("overlays", [("mass",), ("saliency",), ("mass", "saliency")])
@pytest.mark.parametrize("pid,seat", sorted(ALLOWED))
def test_seat_heat_follows_the_diagnostics_rules(pid, seat, overlays):
    a, b = _session(), _session()
    try:
        v = a.version
        got = _outcome(lambda: _dyn(a, a.principals[pid], overlays, seat=seat))
        ref = _outcome(lambda: b.diagnostics(b.principals[pid], seat=seat))
        assert got == ref == ALLOWED[pid, seat]
        spoils = (pid, seat) == ("host", 1)
        assert a.spoiled_by == b.spoiled_by == ({"host"} if spoils else set())
        assert a.version == b.version == v + spoils                # a refusal changes nothing
    finally:
        a.close()
        b.close()


@pytest.mark.parametrize("seat", [-1, 2, "x"])
@pytest.mark.parametrize("pid", PRINCIPALS)
def test_bad_seat_is_refused_without_spoiling(pid, seat):
    s = _session()
    try:
        with pytest.raises(PlayError) as e:
            _dyn(s, s.principals[pid], seat=seat)
        assert e.value.code == "bad_request" and not s.spoiled_by
    finally:
        s.close()


def test_without_seat_nothing_spoils_and_the_refused_get_no_heat():
    s = _session()
    try:
        for pid in PRINCIPALS:
            p = s.principals[pid]
            plain, heat = _dyn(s, p, ()), _dyn(s, p)
            # only the principal holding the acting seat 1 has a policy to see
            assert (heat.data != plain.data) == (pid == "slot1"), pid
        assert not s.spoiled_by
    finally:
        s.close()


def test_a_revealing_host_does_not_open_the_seat_to_others():
    """Analyses and renders are cached; the check runs on every call."""
    s = _session()
    try:
        out = _dyn(s, s.host, seat=1)
        assert "fill-opacity" in _heat(out) and s.spoiled_by == {"host"}
        assert "fill-opacity" in _heat(_dyn(s, s.host, seat=1))        # cached
        for pid in ("slot0", "spectator"):
            p = s.principals[pid]
            with pytest.raises(PlayError) as e:
                _dyn(s, p, seat=1)
            assert e.value.code == "unauthorized"
            assert _dyn(s, p).data == _dyn(s, p, ()).data
            assert "card:p1" not in _dyn(s, p).anchors
        assert s.spoiled_by == {"host"}
    finally:
        s.close()


def test_seats_do_not_share_a_cached_render():
    s = _session()
    try:
        one = _dyn(s, s.host, seat=1)                                  # seat 1 is to act
        zero = _dyn(s, s.host, seat=0)                                 # no decision: no heat
        assert "fill-opacity" in _heat(one) and "fill-opacity" not in _heat(zero)
        assert _dyn(s, s.host).data == zero.data                       # default: the held seat
    finally:
        s.close()


def test_the_heat_is_the_diagnostics_mass():
    s = _session()
    try:
        d = s.diagnostics(s.host, seat=1)
        a = _dyn(s, s.host, seat=1)
        want = {T.heat_fill(v)[1] for v in d["mass"].values()}
        assert d["for_seat"] == 1 and all(f'"{x:g}"' in _heat(a) for x in want)
        past = _dyn(s, s.host, seat=0, at_ply=0)                       # seat 0's own decision
        assert "fill-opacity" in _heat(past)
    finally:
        s.close()


def test_own_seat_heat_depends_only_on_the_own_card():
    """Deals with the same card for seat 0 give slot0 one picture."""
    seen = {}
    others = {}
    for seed in range(24):
        s = _session(seed=seed, plies=0)
        try:
            mine, other = (int(c) for c in s.history.state.cards)
            out = _dyn(s, s.principals["slot0"], seat=0)
            assert seen.setdefault(mine, out.data) == out.data
            others.setdefault(mine, set()).add(other)
        finally:
            s.close()
    assert any(len(x) > 1 for x in others.values())


def test_curtain_hides_the_unconfirmed_seats_heat():
    """Hot seat: the host holds both seats but may only use the confirmed
    one without a reveal."""
    s = _session(slots=("external:human", "external:human"), plies=0, handoff="curtain")
    try:
        assert _dyn(s, s.host).data == _dyn(s, s.host, ()).data         # curtain up: no heat
        snap = s.observe(s.host).snapshot
        assert snap.curtain and not s.spoiled_by
        s.set(s.host, snap.version, curtain_confirm=0)
        assert "fill-opacity" in _heat(_dyn(s, s.host, seat=0)) and not s.spoiled_by
        _dyn(s, s.host, seat=1)                                        # the other hand: a reveal
        assert s.spoiled_by == {"host"}
    finally:
        s.close()


def test_another_seats_heat_never_lands_on_my_own_zone():
    """'me:card' in seat 1's analysis is seat 1's card, not the host's."""
    s = _session(HAND_KUHN)
    try:
        assert s.diagnostics(s.host, seat=1)["mass"] == {"me:card": pytest.approx(1.0)}
        out = _dyn(s, s.host, seat=1)
        assert "me:card" in out.anchors and "fill-opacity" not in _heat(out)
        assert "fill-opacity" in _heat(_dyn(s, s.principals["slot1"], seat=1))
    finally:
        s.close()


def test_seat_without_a_model_is_an_error_and_static_ignores_it():
    st = SessionSettings(spec={}, seed=1, slots=("external:human", "bot:random"),
                         playback=Playback("manual", 0))
    s = Session(BOARD_KUHN, st, capabilities=Capabilities())
    try:
        assert "fill-opacity" not in _heat(_dyn(s, s.host))
        with pytest.raises(PlayError, match="forward"):
            _dyn(s, s.host, seat=0)
        s.render(s.spectator, layer="static", overlays=("mass",), seat=1)   # carries no heat
        assert _dyn(s, s.spectator, (), seat=1).data == _dyn(s, s.spectator, ()).data
    finally:
        s.close()


def test_seat_over_http(tmp_path):
    fwd = infoset_forward(BOARD_KUHN)
    mgr = SessionManager(BOARD_KUHN, runs_root=tmp_path, reaper_interval_s=None, resume=False,
                         forward=fwd)
    with PlayServer(mgr) as srv:
        c = HttpClient.create(srv.base_url, srv.secret,
                              {"spec": {}, "seed": 5, "slots": ["bot:random", "external:human"],
                               "playback": {"mode": "manual", "delay_ms": 0}})
        mgr.get(c["sid"]).analysis_models = (T15_MODEL,)

        tokens = {"host": c["tokens"]["host"], "slot1": c["tokens"]["slots"]["1"],
                  "spectator": None}                          # no token = a spectator

        def get(who, what="render", **q):
            if what == "render":
                q = {"layer": "dynamic", "overlays": "mass", **q}
            return HttpClient.request(srv.base_url, srv.secret, "GET",
                                      f"/api/v1/sessions/{c['sid']}/{what}", q,
                                      token=tokens[who])
        for who in ("slot1", "spectator"):        # neither holds seat 0 nor may reveal
            for what in ("render", "diagnostics"):
                with pytest.raises(PlayError) as e:
                    get(who, what, seat=0)
                assert e.value.code == "unauthorized"
        with pytest.raises(PlayError) as e:
            get("host", seat="zero")
        assert e.value.code == "bad_request"
        assert "fill-opacity" not in get("host")["data"].split('id="bgrl-overlay"')[1]
        assert "fill-opacity" in get("host", seat=0)["data"].split('id="bgrl-overlay"')[1]


# ---------------------------------------------------------------- heat styles
def test_golden_svgs_of_both_heat_styles():
    """Regenerate with tools/update_golden.py --update after looking at them."""
    for case, text in golden_svg.cases().items():
        want = golden_svg.path(case).read_text(encoding="utf-8")
        assert text == want, f"{case}: differs from {golden_svg.path(case)}"


def test_heat_style_switch_reaches_session_renders():
    st = SessionSettings(spec={"num_players": 2, "n_cards": 4}, seed=3,
                         slots=("external:human", "external:human"),
                         playback=Playback("manual", 0))
    s = Session(G.GOOFSPIEL, st, capabilities=Capabilities(),
                forward=infoset_forward(G.GOOFSPIEL), analysis_models=(T15_MODEL,))
    p0 = s.principal_for_slot(0)
    prev = T.heat_style()
    try:
        fade = _heat(_dyn(s, p0))
        T.set_heat_style("flat")
        flat = _heat(_dyn(s, p0))                  # not the cached 'fade' picture
        assert flat != fade and flat.count('fill-opacity="0.550"') == 4
    finally:
        T.set_heat_style(prev)
        s.close()

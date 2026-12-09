"""Occlusion saliency in the Analyzer. A toy value that depends on ONE entity
(the Goofspiel card 3 in the seat's hand_x rows) must put the largest
saliency on that card's anchor."""

import numpy as np
import pytest

from bgrl.games import goofspiel as G
from bgrl.play.analyzer import Analyzer, saliency_overlay
from bgrl.play.hooks import Hooks
from bgrl.play.session import Session
from bgrl.play.types import Capabilities, Playback, PlayError, SessionSettings

SPEC = {"num_players": 2, "n_cards": 4}
KEY_CARD = 3


def toy_forward(model_id, requests):
    """value('win') = 0.8 if the encoded hand holds KEY_CARD, else 0.3;
    the other rows do not matter at all."""
    out = []
    for r in requests:
        hx = np.asarray(r.enc["hand_x"], dtype=np.float64)
        has = bool(np.any(np.isclose(hx[:, 0], KEY_CARD / G.K_MAX) & (hx[:, 1] > 0.5)))
        out.append({"priors": None if r.want == "value" else
                    {k: np.asarray(m, dtype=np.float32) / max(1, int(np.asarray(m).sum()))
                     for k, m in r.legal.items()},
                    "values": {"win": 0.8 if has else 0.3, "margin": 0.0}})
    return out


def _state(seed=5):
    return G.new_state(dict(SPEC), seed)


def test_max_saliency_on_the_entity_the_value_depends_on():
    an = Analyzer(G.GOOFSPIEL, toy_forward, hooks=Hooks(G.GOOFSPIEL))
    sal = an.saliency(_state(), 0, "toy")
    assert sal["n_rows"] == SPEC["n_cards"] and sal["n_forwards"] == SPEC["n_cards"] + 1
    assert sal["truncated"] == 0 and sal["units"] == "logit" and sal["stream"] == "win"
    top = sal["items"][0]
    assert top["anchor"] == f"hand:me:{KEY_CARD}" and top["tensor"] == "hand_x"
    assert top["delta"] > 0                                   # the card supports the value
    want = np.log(0.8 / 0.2) - np.log(0.3 / 0.7)
    assert top["delta"] == pytest.approx(want, abs=1e-5)
    assert all(abs(it["delta"]) < 1e-9 for it in sal["items"][1:])
    assert max(sal["heat"], key=lambda a: sal["heat"][a]) == f"hand:me:{KEY_CARD}"
    assert sal["peak"] == pytest.approx(want, abs=1e-5) and sal["base"] == pytest.approx(0.8)
    ov = saliency_overlay(sal)
    assert ov.scale == "diverging" and ov.heat[f"hand:me:{KEY_CARD}"] == 1.0
    assert all(v == 0.5 for a, v in ov.heat.items() if a != f"hand:me:{KEY_CARD}")


def test_budget_and_degenerate_positions():
    an = Analyzer(G.GOOFSPIEL, toy_forward)
    sal = an.saliency(_state(), 1, "toy", max_rows=2)
    assert sal["n_forwards"] == 3 and sal["truncated"] == SPEC["n_cards"] - 2
    assert len(sal["items"]) == 2
    st = _state()
    while not st.is_terminal():
        st.apply(st.legal_moves()[0])
    assert an.saliency(st, 0, "toy")["reason"] == "terminal"
    with pytest.raises(Exception):
        an.saliency(_state(), 0, "toy", stream="nope")


def test_no_anchor_hook_lists_rows_without_heat():
    import dataclasses
    gm = dataclasses.replace(G.GOOFSPIEL,
                             hooks=dataclasses.replace(G.HOOKS, anchor_of_entity=None))
    sal = Analyzer(gm, toy_forward).saliency(_state(), 0, "toy")
    assert sal["heat"] == {} and sal["items"][0]["anchor"] is None
    assert sal["items"][0]["row"] == KEY_CARD - 1                # hand_x is ascending


def _sess():
    st = SessionSettings(spec=dict(SPEC), seed=5, slots=("external:a", "external:b"),
                         playback=Playback("manual", 0))
    return Session(G.GOOFSPIEL, st, capabilities=Capabilities(), forward=toy_forward,
                   analysis_models=("toy",))


def test_session_diagnostics_and_overlay():
    s = _sess()
    p0, p1 = s.principal_for_slot(0), s.principal_for_slot(1)
    d = s.diagnostics(p0, saliency=True)
    assert d["saliency"]["items"][0]["anchor"] == f"hand:me:{KEY_CARD}"
    assert "saliency" not in s.diagnostics(p0)                  # on demand only
    with pytest.raises(PlayError) as e:                          # another seat's information
        s.diagnostics(p1, seat=0, saliency=True)
    assert e.value.code == "unauthorized"
    plain = s.render(p0, layer="dynamic", overlays=())
    heat = s.render(p0, layer="dynamic", overlays=("saliency",))
    assert heat.data != plain.data and "fill-opacity" in heat.data.split('id="bgrl-overlay"')[1]
    spec_r = s.render(s.spectator, layer="dynamic", overlays=("saliency",))
    assert spec_r.data.split('id="bgrl-overlay"')[1].count("<") <= 2   # spectator: no heat
    s.close()

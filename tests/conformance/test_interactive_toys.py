"""The interactive conformance group (T14-T20, T22) on the toys,
and two deliberately broken stubs the kit must catch."""

import dataclasses

import pytest

from bgrl.core.game import GameHooks
from bgrl.games import goofspiel as G
from bgrl.games import kuhn as K
from bgrl.games import kuhn_ui
from bgrl.testing import conformance as C
from bgrl.testing import interactive as I

KIT = C.KitConfig(games=6, seed=0, max_seconds=120)
TOYS = ["bgrl.games.goofspiel:GOOFSPIEL", "bgrl.games.goofspiel:GOOFSPIEL_PTR",
        "bgrl.games.kuhn:KUHN2", "bgrl.games.kuhn:KUHN3"]
CASES = [(g, n) for g in TOYS for n in I.GROUP]


def test_group_registered_in_the_kit():
    assert I.GROUP == ("T14", "T15", "T16", "T17", "T18", "T19", "T20", "T22")
    assert set(I.GROUP) <= set(C.check_names())


@pytest.mark.parametrize("game,check", CASES,
                         ids=[f"{g.split(':')[1]}-{n}" for g, n in CASES])
def test_interactive_toys(game, check):
    r = C.run_check(game, check, KIT)
    assert r.passed, r.details
    if not (check == "T16" and "no render hook" in r.details):     # Kuhn: text only
        assert r.stats.get("applicable", True), r.details
    if check == "T15" and game.endswith((":KUHN2", ":GOOFSPIEL")):
        # real coverage: the seed search finds Kuhn's hidden deal, move
        # substitution finds Goofspiel's pending bids
        assert r.stats["comparisons"] > 20, r.stats


# ---- the kit catches what it must ---------------------------------------------------
def _leaky_describe(state, move, viewer=None, form="long"):
    """Puts every dealt card into the label (a classic interactive leak)."""
    base = kuhn_ui.describe_move(state, move, viewer, form)
    return f"{base} [cards {state.cards}]"


LEAKY_KUHN = dataclasses.replace(
    K.KUHN2, hooks=dataclasses.replace(K.KUHN2.hooks, describe_move=_leaky_describe))


def test_leaky_label_fails_t15():
    r = C.run_check(LEAKY_KUHN, "T15", KIT)
    assert not r.passed and "T15 leak" in r.details, r.details
    assert "[interactive contract T15" in r.details


class _TraceGoof(G.GoofspielState):
    """Draws from an rng stream only while the engine trace is on."""

    def apply(self, move):
        if self.trace is not None:
            self.rng_for("noise").random()
        super().apply(move)


def _trace_new_state(spec, seed, cfg=None):
    s = _TraceGoof.__new__(_TraceGoof)
    G.GoofspielState.__init__(s, spec, seed)
    return s


TRACE_GOOF = dataclasses.replace(G.GOOFSPIEL, new_state=_trace_new_state)


def test_trace_dependent_engine_fails_t14():
    r = C.run_check(TRACE_GOOF, "T14", KIT)
    assert not r.passed and "trace on/off diverged" in r.details, r.details


def test_game_without_hooks_is_not_applicable():
    bare = dataclasses.replace(K.KUHN2, hooks=GameHooks())
    for n in I.GROUP:
        r = C.run_check(bare, n, KIT)
        assert r.passed and "not applicable" in r.details


def test_t15_skips_public_moves_and_reports_unexercised():
    """Moves visible to the principal are not substituted (a public move can
    never look the same); with nothing to compare T15 says so instead of a
    plain PASS."""
    assert I._visible_to("public", [0, 1])
    assert I._visible_to({"seats": [0, 1]}, [1]) and not I._visible_to({"seats": [0]}, [1])
    assert not I._visible_to("reveal_later", [0])
    public = dataclasses.replace(G.GOOFSPIEL, hooks=dataclasses.replace(
        G.GOOFSPIEL.hooks, move_visibility=lambda s, m: "public"))
    r = C.run_check(public, "T15", KIT)
    assert r.stats["public_skips"] > 0, r.stats
    if r.stats["points"] == 0:
        assert r.stats["alternatives"] == "not exercised" and "NOT EXERCISED" in r.details

"""Conformance checks T6, T7, T9-T13, the model hooks and the interactive stub.

The toys (Goofspiel x2, Kuhn 2p/3p, Leduc) run every check, these
included, through test_toys.py, which parametrises over check_names();
this file covers the broken fakes and the hook / registration plumbing."""

import numpy as np
import pytest

from bgrl.games.goofspiel import GOOFSPIEL
from bgrl.testing import conformance as C
from bgrl.testing.interactive import GROUP
from fixtures import conformance_fakes2 as F2

KIT = C.KitConfig(games=10, seed=0)
CORE_CHECKS = [n for n in C.check_names() if n not in GROUP]     # see test_toys.py


def test_checks_ordered():
    names = C.check_names()
    assert names[:14] == ["T1", "T1b", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9",
                          "T10", "T11", "T12", "T13"]
    assert all(n in C.TITLES for n in names)


# validate_item rejects an undeclared tensor wherever an infoset item is
# validated, so PRIV_IN_INFO also fails T4 (observe), T5, T7 and the model
# check T23 (which samples items through observe).
ALSO = {"PRIV_IN_INFO": {"T4", "T5", "T7", "T23"}}
EXPECT = {"LEAK_INFO": "hidden information leaks", "PLANNER_PEEK": "bot:peek",
          "PENDING_SHOWN": "pending choice shows", "COMMIT_HIDDEN": "committed",
          "TIE_ARGMAX": "tied", "SWAP_BAD": "inverse",
          "SYM_BAD_INV": "inv_cell_fn", "SYM_NOT_EQUIV": "not equivariant",
          "PRIV_IN_INFO": "INFOSET view", "PRIV_ALTERS": "only ADD"}
FAKE_CASES = sorted(F2.FAKES2.items())


@pytest.mark.parametrize("name,intended", FAKE_CASES, ids=[n for n, _ in FAKE_CASES])
def test_kit_catches_2(name, intended):
    res = C.run_conformance(getattr(F2, name), KIT, CORE_CHECKS)
    failed = {r.name: r for r in res if not r.passed}
    allowed = {intended} | ALSO.get(name, set())
    assert intended in failed and set(failed) <= allowed, \
        {k: v.details for k, v in failed.items()}
    msg = failed[intended].details
    assert "game contract" in msg and EXPECT[name] in msg, msg


@pytest.mark.parametrize("name", F2.PASSING)
def test_fake_controls_pass(name):
    res = C.run_conformance(getattr(F2, name), KIT, CORE_CHECKS)
    assert all(r.passed for r in res), {r.name: r.details for r in res if not r.passed}
    st = {r.name: r.stats for r in res}
    if name == "SYM_OK":
        assert st["T12"]["transforms_checked"] > 0
    if name == "SWAP_OK":
        assert st["T11"]["permuted_games"] > 0


def test_not_applicable_and_deferral():
    from bgrl.games.kuhn import KUHN2
    r = C.run_check(KUHN2, "T10", KIT)
    assert r.passed and r.stats["applicable"] is False
    r = C.run_check(GOOFSPIEL, "T6", KIT)       # all of Goofspiel is simultaneous
    assert r.passed and r.stats["encodings_compared"] == 0 and "T10" in r.details
    r = C.run_check(GOOFSPIEL, "T10", KIT)
    assert r.passed and r.stats["commit_pairs"] > 0 and r.stats["comparisons"] > 0
    r = C.run_check(GOOFSPIEL, "T9", KIT)
    assert r.passed and r.stats["planners"] == ["bot:greedy1"] and r.stats["comparisons"]


def test_t7_covers_empty_items():
    r = C.run_check(GOOFSPIEL, "T7", KIT)
    assert r.passed and r.stats["ragged"] and r.stats["batches"] > r.stats["items"] / 8


def test_t7_detects_broken_unbatch(monkeypatch):
    real = C.unbatch

    def bad(schema, batch, sizes):
        out = real(schema, batch, sizes)
        for item in out:
            if item["hand_x"].shape[0]:
                item["hand_x"] = item["hand_x"][:-1]
        return out
    monkeypatch.setattr(C, "unbatch", bad)
    r = C.run_check(GOOFSPIEL, "T7", KIT)
    assert not r.passed and "collate -> unbatch" in r.details


def test_nn_hooks_contract(monkeypatch):
    gm = GOOFSPIEL
    calls = []

    def hook_ok(g):
        calls.append(g)

    monkeypatch.setattr(C, "_nn_hook", lambda name: (hook_ok, "fake.mod"))
    for check in ("T7", "T13"):
        r = C.run_check(gm, check, KIT)
        assert r.passed and r.stats["model_part"] == "passed", r.details
    assert calls == [gm, gm]
    for bad in (False, "logits moved", AssertionError("x")):
        def hook_bad(g, bad=bad):
            if isinstance(bad, Exception):
                raise bad
            return bad
        monkeypatch.setattr(C, "_nn_hook", lambda name, h=hook_bad: (h, "fake.mod"))
        r = C.run_check(gm, "T13", KIT)
        assert not r.passed and "model part" in r.details and r.stats["model_part"] == "failed"


def test_nn_hook_absent_is_skipped(monkeypatch):
    monkeypatch.setattr(C, "_NN_HOOK_MODULES", ("bgrl.nn.no_such_testing_module",))
    r = C.run_check(GOOFSPIEL, "T7", KIT)
    assert r.passed and r.stats["model_part"] == "skipped" and "not provided" in r.details
    r = C.run_check(GOOFSPIEL, "T13", KIT)            # no provider at all -> skipped
    assert r.passed and r.stats["model_part"] == "skipped"


def test_nn_hook_runs_on_the_trained_model_and_lists_fail(monkeypatch):
    """Without build_model the model part still runs (on
    the reference trunk, the model the game trains), and a returned list of
    failure messages is a failure."""
    r = C.run_check(GOOFSPIEL, "T7", KIT)
    assert r.passed and r.stats["model_part"] == "passed", r.details
    monkeypatch.setattr(C, "_nn_hook", lambda name: (lambda g: ["item 0 differs"], "fake.mod"))
    r = C.run_check(GOOFSPIEL, "T7", KIT)
    assert not r.passed and "item 0 differs" in r.details


def test_conformance_module_stays_torch_free():
    from bgrl.testing.layering import GAME_FORBIDDEN, check_module
    for mod in ("bgrl.testing.conformance", "bgrl.testing.interactive"):
        assert check_module(mod, GAME_FORBIDDEN) == []


def test_register_check_and_interactive_stub(monkeypatch):
    from bgrl.testing import interactive
    # the kit already holds the group; start from a kit without it
    monkeypatch.setattr(C, "CHECKS", [c for c in C.CHECKS if c[0] not in interactive.GROUP])
    monkeypatch.setattr(C, "TITLES", dict(C.TITLES))
    base = C.check_names()
    assert interactive.register() == list(interactive.GROUP)
    assert C.check_names() == base + list(interactive.GROUP)
    assert interactive.register() == list(interactive.GROUP)      # idempotent
    assert C.check_names() == base + list(interactive.GROUP)
    monkeypatch.setattr(C, "CHECKS", [c for c in C.CHECKS if c[0] not in interactive.GROUP])

    def t14(gm, kit):
        return C.CheckResult("T14", True)
    monkeypatch.setattr(interactive, "INTERACTIVE_CHECKS", [("T14", t14, "trace neutrality")])
    assert interactive.register() == ["T14"] and interactive.register() == ["T14"]
    assert C.check_names() == base + ["T14"] and C.TITLES["T14"] == "trace neutrality"
    assert C.run_check(GOOFSPIEL, "T14", KIT).passed


def test_symmetry_tuple_and_object_forms():
    enc_fn, cell_fn, inv_fn, state_fn = C._sym_parts(F2.SymEncoder("ok").symmetries({})[0])
    assert state_fn is F2.mirror_state and inv_fn((0, cell_fn((0, 2))[1])) == (0, 2)
    parts = C._sym_parts(F2.SymEncoder("bad_inverse").symmetries({})[0])
    assert parts[3] is None
    x = np.arange(27, dtype=np.float32).reshape(9, 3)
    assert np.array_equal(enc_fn(enc_fn({"board": x}))["board"], x)


def test_unreached_phase_warns_or_fails():
    import dataclasses
    gm = dataclasses.replace(GOOFSPIEL, phases=tuple(GOOFSPIEL.phases) + ("never",))
    r = C.run_check(gm, "T1", KIT)
    assert r.passed and r.stats["unreached_phases"] == ["never"] and "never" in r.details
    r = C.run_check(gm, "T1", dataclasses.replace(KIT, require_all_phases=True))
    assert not r.passed and "never" in r.details


def test_fixture_states_feed_t4_and_decision_checks():
    import dataclasses
    from bgrl.core.game import GameHooks
    from bgrl.core.records import replay_to
    spec = {"num_players": 2, "n_cards": 4}
    st = replay_to(GOOFSPIEL, spec, 7, [])
    m0 = st.legal_moves()[0]
    gm = dataclasses.replace(GOOFSPIEL, hooks=dataclasses.replace(
        GOOFSPIEL.hooks, fixture_states=lambda: [(spec, 7, [m0])]))
    games = C._fixture_games(gm)
    assert len(games) == 1 and games[0][1]["meta"]["fixture"] == 0
    base = C.run_check(GOOFSPIEL, "T4", KIT).stats["decisions"]
    r = C.run_check(gm, "T4", KIT)
    assert r.passed and r.stats["decisions"] == base + 2       # ply 0 and the final position
    assert C.run_check(gm, "T6", KIT).passed
    bad = dataclasses.replace(GOOFSPIEL, hooks=dataclasses.replace(
        GOOFSPIEL.hooks, fixture_states=lambda: [(spec, 7, [m0, m0, m0, m0])]))
    r = C.run_check(bad, "T1", KIT)
    assert not r.passed and "fixture" in r.details

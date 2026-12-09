"""The conformance kit on the toys, on broken fakes, and the CLI."""

import json
import subprocess
import sys

import pytest

from bgrl.core.rng import check_no_global_random
from bgrl.games.goofspiel import GOOFSPIEL, GOOFSPIEL_PTR
from bgrl.testing import conformance as C
from bgrl.testing.cli import main as cli_main
from bgrl.testing.interactive import GROUP
from fixtures import conformance_fakes as F
from fixtures import conformance_globalrand as GR

KIT = C.KitConfig(games=10, seed=0)
# the interactive group of the first four runs in test_interactive_toys.py
CASES = [c for g in ("goofspiel:GOOFSPIEL", "goofspiel:GOOFSPIEL_PTR", "kuhn:KUHN2", "kuhn:KUHN3")
         for c in C.pytest_cases(f"bgrl.games.{g}") if c[1] not in GROUP]
CASES += C.pytest_cases("bgrl.games.leduc:LEDUC")
# the fakes break engine, encoder and model contracts: "nothing else fails" is
# checked over those checks (the interactive group has its own broken stubs)
CORE_CHECKS = [n for n in C.check_names() if n not in GROUP]


@pytest.mark.parametrize("game,check", CASES, ids=[f"{g.split(':')[1]}-{c}" for g, c in CASES])
def test_toys(game, check):
    r = C.run_check(game, check, KIT)
    assert r.passed, r.details


def test_run_conformance_all_and_only():
    res = C.run_conformance(GOOFSPIEL, KIT, only=["T1", "T4"])
    assert [r.name for r in res] == ["T1", "T4"] and all(r.passed for r in res)
    assert res[0].stats["games"] > 0 and res[0].stats["dpt_max"] <= 4
    with pytest.raises(KeyError):
        C.run_conformance(GOOFSPIEL, KIT, only=["T99"])


FAKE_CASES = sorted(F.FAKES.items()) + [("GLOBALRAND", "T2")]


@pytest.mark.parametrize("name,intended", FAKE_CASES, ids=[n for n, _ in FAKE_CASES])
def test_kit_catches(name, intended):
    gm = GR.GLOBALRAND if name == "GLOBALRAND" else getattr(F, name)
    res = C.run_conformance(gm, KIT, CORE_CHECKS)
    failed = {r.name: r for r in res if not r.passed}
    # a clone() that shares state also breaks the planning bots T1 fuzzes, and
    # resample_hidden (which resamples a clone): T6 (C-info) and T9 (C-plan)
    allowed = {intended, "T1", "T6", "T9"} if name == "CLONE_SHARED" else {intended}
    if name == "NONINJ":
        # the model checks sample items through observe(), which refuses a
        # non-injective encoder: the same root cause, reported per check
        allowed |= {"T7", "T13", "T23"}
    assert intended in failed and set(failed) <= allowed,         {k: v.details for k, v in failed.items()}
    if "T1" in failed and intended != "T1":
        assert "planning bot failed" in failed["T1"].details
    msg = failed[intended].details
    assert "game contract" in msg
    if intended == "T4":
        assert "guideline:" in msg and "not injective" in msg
    expect = {"FORCED": "C-settle", "BAD_RETURNS": "C-returns", "CLONE_SHARED": "C-clone",
              "STATIC_MOVES": "static", "CFG_FREE": "cfg.prize_bonus",
              "GLOBALRAND": "C-rng"}.get(name)
    if expect:
        assert expect in msg, msg


def test_data_marked_field_passes_t1b():
    r = C.run_check(F.CFG_DATA, "T1b", KIT)
    assert r.passed and r.stats["fields_checked"] == 0
    r = C.run_check(F.CFG_FREE, "T1b", KIT)
    assert not r.passed and r.stats["fields_checked"] == 1


def test_kit_only_sets_global_state():
    # the kit seeds / saves / restores the global state (T2) but never draws
    hits = check_no_global_random(C.__file__)
    assert hits and all(any(f" np.random.{fn}(" in h for fn in ("seed", "get_state",
                                                                "set_state")) for h in hits)


def test_crashing_check_is_a_failure(monkeypatch):
    def boom(gm, kit):
        raise RuntimeError("nope")
    monkeypatch.setattr(C, "CHECKS", C.CHECKS + [("TX", boom)])
    r = C.run_check(GOOFSPIEL, "TX", KIT)
    assert not r.passed and "crashed" in r.details


def test_cli(tmp_path, capsys):
    out = tmp_path / "res.json"
    rc = cli_main(["--game", "bgrl.games.goofspiel:GOOFSPIEL", "--games", "3",
                   "--json", str(out)])
    text = capsys.readouterr().out
    assert rc == 0, text
    lines = [ln for ln in text.splitlines() if ln.startswith(("PASS", "FAIL"))]
    assert [ln.split()[1] for ln in lines] == C.check_names()
    d = json.loads(out.read_text())
    assert d["passed"] and [r["name"] for r in d["results"]] == C.check_names()


def test_cli_failure_and_usage(capsys):
    rc = cli_main(["--game", "fixtures.conformance_fakes:FORCED", "--only", "T1",
                   "--games", "5"])
    assert rc == 1 and "C-settle" in capsys.readouterr().out
    assert cli_main(["--game", "bgrl.games.goofspiel:NOPE"]) == 2
    assert cli_main(["--game", "bgrl.games.goofspiel:GOOFSPIEL", "--only", "T99"]) == 2


def test_console_script_entry():
    proc = subprocess.run([sys.executable, "-c", "import sys; from bgrl._cli import test; "
                           "sys.argv = ['bgrl-test', '--game', "
                           "'bgrl.games.goofspiel:GOOFSPIEL', '--only', 'T1', '--games', "
                           "'3']; sys.exit(test())"],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "PASS T1" in proc.stdout


def test_t1_fuzzes_free_planners():
    from fixtures.tictactoe import TICTACTOE
    r = C.run_check(GOOFSPIEL, "T1", C.KitConfig(games=5))
    assert r.passed and "bot:greedy1" in r.stats["bots"]
    assert not any(b.startswith("bot:minimax") for b in r.stats["bots"])   # hidden info
    res = C.run_conformance(TICTACTOE, C.KitConfig(games=5))
    assert all(x.passed for x in res), [x.details for x in res if not x.passed]
    assert res[0].stats["bots"] == ["bot:greedy1", f"bot:minimax_{C.FUZZ_MINIMAX_DEPTH}"]

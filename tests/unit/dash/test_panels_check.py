"""`bgrl-dash panels --check`: per panel matched series, unmatched
globs with suggestions, label / passive warnings, refs that do not import,
invalid declarations; the CLI exit code."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from bgrl.dash import cli, panels_check
from bgrl.dash import decl as D
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashCore
from bgrl.dash.store import STORE_ENV, Store

from fixtures.dash.decl_game import DASH

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
GAMES = ("hexrailway.game3:GAME_V3", "hexrailway.game:GAME")


def _set(dash):
    D.clear()
    for g in GAMES:
        D.set_decl(g, D.from_hooks(g, SimpleNamespace(dash=dash)))


@pytest.fixture()
def core(tmp_path, monkeypatch):
    monkeypatch.setenv(STORE_ENV, str(tmp_path / "store"))
    _set(DASH)
    yield DashCore(RUNS, resolve_scope("hexrailway"),
                   store=Store(RUNS, "hexrailway", override=tmp_path / "store"),
                   clock=lambda: 0.0)
    D.clear()


def test_panels_check_output(core, capsys):
    rep = panels_check.check(core, "hx_ts_mixaug")
    (m,) = rep["modules"]
    assert m["game"] == GAMES[0] and m["runs"] == ["hx_ts_mixaug"]
    by = {p["id"]: p for p in m["panels"]}
    assert by["premiums"]["series"] == 2 and by["premiums"]["globs"][0]["matched"] == 2
    typo = by["typo"]["globs"][0]
    assert typo["matched"] == 0 and "game_diag.premium_initial" in typo["suggest"]
    assert any("labels['game_diag.nothing_*'] matches no logged key" in w for w in m["warnings"])
    assert not any("passive" in w for w in m["warnings"])           # pass / build/stop match
    refs = {r["name"]: r for r in m["refs"]}
    assert refs["turns_table"]["ok"] and refs["svg_box"]["ok"]
    assert rep["problems"] == 1                                    # the typo glob
    text = panels_check.render(rep)
    assert "panel premiums [line, tab game]: 2 series" in text
    assert ("game_diag.premium_initail: UNMATCHED -- did you mean game_diag.premium_initial" in text)
    assert "1 problem(s)" in text
    # the CLI: exit 1 with the problem, 0 when clean, 2 without --check
    assert cli.main(["panels", "--check", "--game", "hexrailway", "--runs-root", str(RUNS),
                     "--run", "hx_ts_mixaug"]) == 1
    assert "UNMATCHED" in capsys.readouterr().out
    clean = dict(DASH, panels=[p for p in DASH["panels"] if p["id"] != "typo"],
                 labels={k: v for k, v in DASH["labels"].items() if "nothing" not in k})
    _set(clean)
    assert cli.main(["panels", "--check", "--game", "hexrailway", "--runs-root",
                     str(RUNS)]) == 0
    out = capsys.readouterr().out
    assert "ok: every panel glob matches" in out and GAMES[1] in out
    assert cli.main(["panels", "--game", "hexrailway", "--runs-root", str(RUNS)]) == 2


def test_panels_check_bad_refs_and_invalid(core):
    _set(dict(DASH, metrics={"gone": "fixtures.dash.no_such_module:fn"},
              passive=["discard"]))
    rep = panels_check.check(core, "hx_ts_mixaug")
    m = rep["modules"][0]
    gone = [r for r in m["refs"] if r["name"] == "gone"][0]
    assert not gone["ok"] and "ModuleNotFoundError" in gone["error"]
    assert any("passive['discard'] matches no action_mix move" in w for w in m["warnings"])
    _set({"panels": [{"id": "Bad Id", "series": ["x"]}]})
    rep = panels_check.check(core, "hx_ts_mixaug")
    assert rep["problems"] == 1 and "INVALID" in panels_check.render(rep)
    _set(None)
    rep = panels_check.check(core, "hx_ts_mixaug")
    assert rep["problems"] == 0 and "no GameHooks.dash declaration" in panels_check.render(rep)

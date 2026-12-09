"""GameHooks validation, the one model seam and game_path for any package
layout."""

from __future__ import annotations

import dataclasses
import sys
import types

import pytest

import bgrl
from bgrl.core.errors import ConfigError
from bgrl.core.game import GameHooks, check_requires_bgrl, load_game
from bgrl.core.play import game_path
from bgrl.games.goofspiel import GOOFSPIEL


def test_shaping_hook_is_implemented():
    # shaping_potential is consumed (self-play logs Phi, targets use it)
    GameHooks(shaping_potential=lambda s: {"win": [0.5, 0.5]})
    GameHooks(aux_targets={"x": lambda r, t: (0.0, 1.0)})


def test_kingmaking_diag_raises():
    with pytest.raises(ConfigError, match="kingmaking_diag.*diag_game.*summarize_round"):
        GameHooks(kingmaking_diag=lambda s: {})
    GameHooks(kingmaking_diag=None)


def _requires(spec):
    return dataclasses.replace(GOOFSPIEL, requires_bgrl=spec)


@pytest.mark.parametrize("have,spec,ok", [
    ("0.3.0", ">=0.3,<0.4", True), ("0.3.0", ">=0.4,<0.6", False), ("0.6.0", ">=0.4,<0.6", False),
    ("0.5.9", ">=0.4,<0.6", True), ("0.10.0", ">=0.9", True), ("0.3.7", "~=0.3.2", True),
    # a pre-release counts as its release ...
    ("0.4.0rc1", ">=0.4", True), ("0.4.0.dev2", ">=0.4,<0.6", True), ("0.5.0a1", ">=0.4", True),
    ("0.6.0rc1", ">=0.4,<0.6", False), ("0.4.0rc1", ">=0.5", False),
    # ... unless the specifier is about pre-releases
    ("0.4.0rc1", ">=0.4rc2", False), ("0.4.0rc2", ">=0.4rc2", True)])
def test_requires_bgrl_range(monkeypatch, have, spec, ok):
    monkeypatch.setattr(bgrl, "__version__", have)
    gm = _requires(spec)                    # out of range still constructs
    if ok:
        return check_requires_bgrl(gm)
    with pytest.raises(ConfigError) as e:
        check_requires_bgrl(gm)
    assert all(x in str(e.value) for x in ("goofspiel", spec, have))


@pytest.mark.parametrize("spec", ["0.4", ">=abc", "", "  ", 0.4, (0, 4)])
def test_requires_bgrl_malformed(spec):
    with pytest.raises(ConfigError, match="goofspiel.*requires_bgrl.*PEP 440"):
        _requires(spec)


def test_requires_bgrl_none_needs_no_packaging(monkeypatch):
    for m in ("packaging", "packaging.specifiers", "packaging.version"):
        monkeypatch.setitem(sys.modules, m, None)       # importing it would raise
    monkeypatch.setattr(bgrl, "__version__", "not a version")
    assert GOOFSPIEL.requires_bgrl is None
    check_requires_bgrl(_requires(None))
    assert load_game("bgrl.games.goofspiel:GOOFSPIEL") is GOOFSPIEL


def test_requires_bgrl_in_load_game_and_bgrl_test(monkeypatch, capsys):
    from bgrl.testing.cli import main
    mod = types.ModuleType("fbgate")
    mod.OLD, mod.NOW = _requires("<0.1"), _requires(f"=={bgrl.__version__}")
    monkeypatch.setitem(sys.modules, "fbgate", mod)
    assert load_game("fbgate:NOW") is mod.NOW
    with pytest.raises(ConfigError, match="requires bgrl <0.1"):
        load_game("fbgate:OLD")
    assert main(["--game", "fbgate:OLD", "--only", "T1"]) == 2
    err = capsys.readouterr().err
    assert "requires bgrl <0.1" in err and bgrl.__version__ in err


def test_model_builder_is_the_one_model_seam():
    """The model a game trains is defaults['model.builder'] (the reference
    trunk when unset); there is no second seam on the GameModule."""
    assert GOOFSPIEL.model_builder_path is None
    gm = dataclasses.replace(GOOFSPIEL, defaults={"model.builder": "pkg.model:build"})
    assert gm.model_builder_path == "pkg.model:build"
    with pytest.raises(ConfigError, match="module:function"):
        dataclasses.replace(GOOFSPIEL, defaults={"model.builder": "no_colon"})


def test_game_path_finds_game_defined_away_from_new_state(monkeypatch):
    """GAME in pkg.game, new_state in pkg.engine (the documented layout)."""
    engine = types.ModuleType("fbpkg.engine")

    def new_state(spec, seed, cfg):
        return GOOFSPIEL.new_state(spec, seed, cfg)
    new_state.__module__ = "fbpkg.engine"
    engine.new_state = new_state
    gm = dataclasses.replace(GOOFSPIEL, new_state=new_state)
    game = types.ModuleType("fbpkg.game")
    game.GAME = gm
    pkg = types.ModuleType("fbpkg")
    monkeypatch.setitem(sys.modules, "fbpkg", pkg)
    monkeypatch.setitem(sys.modules, "fbpkg.engine", engine)
    monkeypatch.setitem(sys.modules, "fbpkg.game", game)
    assert game_path(gm) == "fbpkg.game:GAME"
    assert load_game("fbpkg.game:GAME").game_ref == "fbpkg.game:GAME"
    assert game_path(gm) == "fbpkg.game:GAME"

"""GameHooks.dash declarations (core.dashdecl), the T25 kit check and the
bgrl-dash command table."""

import dataclasses

import pytest

from bgrl.core import dashdecl as D
from bgrl.core.errors import ConfigError
from bgrl.core.game import GameHooks

GOOD = {
    "panels": [
        {"id": "premiums", "title": "Auction premiums", "kind": "line",
         "series": ["game_diag.premium_*"], "split_by": "family",
         "thresholds": [0, {"value": 1.0, "label": "par"}],
         "help": "Premiums should settle, not oscillate."},
        {"id": "first_seat", "tab": "health", "kind": "stat",
         "series": ["game_diag.first_seat_win"]},
    ],
    "labels": {"game_diag.first_seat_win": {"label": "first seat wins", "kind":
                                           "per_seat_share", "fmt": ".1%"},
               "game_diag.money_*": "money"},
    "passive": ["pass", "bid/stop*"],
    "rules": {"rule_keys": ["game.map", "spec.num_players"],
              "shares_rules_with": ["nogame.game", "nogame.variant:GAME_B"]},
    "states": "nogame.dash:states",
    "metrics": {"route_lengths": "nogame.dash:route_lengths"},
    "figures": {"board_heat": "nogame.dash:board_heat"},
}


def test_dashdecl_valid_and_invalid():
    d = D.validate(GOOD)
    assert [p.id for p in d.panels] == ["premiums", "first_seat"]
    assert d.panels[0].series == ("game_diag.premium_*",) and d.panels[1].tab == "health"
    assert d.labels["game_diag.money_*"] == D.LabelDecl(label="money")
    assert d.labels["game_diag.first_seat_win"].kind == "per_seat_share"
    assert d.rules.shares_rules_with == ("nogame.game", "nogame.variant:GAME_B")
    assert d.validate() is d and D.validate(d) == d          # a DashDecl round-trips
    assert D.validate(None) == D.DashDecl()
    # references are strings: nothing is imported (nogame.dash does not exist)
    assert d.metrics["route_lengths"] == "nogame.dash:route_lengths"
    assert D.validate({"states": lambda: []}).states is not None   # a callable is fine

    def bad(change, match):
        with pytest.raises(ConfigError, match=match) as ei:
            D.validate(change)
        return ei.value
    bad({"panels": [{**GOOD["panels"][0], "kind": "pie"}]}, r"dash\.panels\[0\]\.kind")
    bad({"panels": [{"id": "x", "series": ["game_diag.[ab"]}]}, r"series\[0\].*unclosed")
    bad({"panels": [{"id": "x", "series": []}]}, "at least one series")
    bad({"panels": [{"id": "Bad Id", "series": ["a"]}]}, r"panels\[0\]\.id")
    bad({"panels": [{"id": "x", "series": ["a"]}, {"id": "x", "series": ["b"]}]},
        "duplicate panel id")
    bad({"panels": [{"id": "x", "series": ["a"], "colour": "red"}]}, "unknown field")
    bad({"panels": [{"id": "x", "series": ["a"], "thresholds": ["high"]}]},
        r"thresholds\[0\]")
    bad({"labels": {"k": {"label": "x", "kind": "percent"}}}, r"labels\['k'\]\.kind")
    bad({"labels": {"bad glob": "x"}}, "without spaces")
    bad({"states": "nogame.dash.states"}, r"dash\.states.*module:attr")
    bad({"metrics": {"m": "no_colon"}}, r"metrics\['m'\]")
    bad({"figures": {"Fig": "a:b"}}, r"dash\.figures")
    bad({"rules": {"rule_keys": "game.map"}}, r"rules\.rule_keys.*list")
    bad({"rules": {"shares_rules_with": ["a:b:c"]}}, r"shares_rules_with\[0\]")
    bad({"panel": []}, "unknown field")
    e = bad([], "expected a dict")
    assert e.context["field"] == "dash"


def test_dashdecl_fanout_allow_display_name():
    """The optional fanout / allow / display_name fields."""
    d = D.validate({"fanout": {"game_diag.by_side": ["side"], "game_diag.cells": ["row", "col"]},
                    "allow": ["perf.actor.*", "game_diag.raw"],
                    "display_name": "  Side Game  ",
                    "panels": [{"id": "by_side", "series": ["game_diag.by_side.*"],
                                "split_by": "side"}],
                    "timeout_s": 2.5})
    assert d.fanout == {"game_diag.by_side": ("side",), "game_diag.cells": ("row", "col")}
    assert d.fanout_dims == ("col", "row", "side")
    assert d.allow == ("perf.actor.*", "game_diag.raw")
    assert d.display_name == "Side Game"                       # stripped
    assert d.panels[0].split_by == "side"                      # a declared dim is a split
    assert d.timeout_s == 2.5 and D.validate(d) == d           # round-trips (timeout kept)
    empty = D.validate({})
    assert empty.fanout == {} and empty.allow == () and empty.display_name is None

    def bad(change, match):
        with pytest.raises(ConfigError, match=match):
            D.validate(change)
    bad({"fanout": ["game_diag"]}, r"fanout.*dict")
    bad({"fanout": {"game_diag.x": []}}, "at least one dimension")
    bad({"fanout": {"game_diag.x": ["Side"]}}, r"fanout\['game_diag.x'\]\[0\]")
    bad({"fanout": {"game_diag.x": ["a", "a"]}}, "repeated dimension")
    bad({"fanout": {"game_diag..x": ["a"]}}, "no empty ones")
    bad({"allow": ["bad glob"]}, r"allow\[0\]")
    bad({"display_name": "two\nlines"}, "display_name")
    bad({"display_name": ""}, "display_name")
    bad({"display_name": "x" * 61}, "display_name")
    bad({"panels": [{"id": "x", "series": ["a"], "split_by": "side"}]}, r"split_by")
    bad({"fanout": {"a.b": ["c"]}, "displayname": "x"}, "unknown field")


def test_split_by_seat_rejected_with_hint():
    """'seat' is not a split; the error carries the hint."""
    assert "seat" not in D.SPLIT_BY and "role" in D.SPLIT_BY and "row_role" in D.SPLIT_BY
    with pytest.raises(ConfigError) as ei:
        D.validate({"panels": [{"id": "x", "series": ["game_diag.a"], "split_by": "seat"}]})
    assert D.SEAT_HINT in str(ei.value) and "panels[0].split_by" in str(ei.value)
    assert D.SEAT_HINT == ("no framework key has a seat dimension; use role or a declared "
                           "fanout")
    # a game whose own fanout declares a 'seat' dimension may split by it
    d = D.validate({"fanout": {"game_diag.by_seat": ["seat"]},
                    "panels": [{"id": "x", "series": ["game_diag.by_seat.*"],
                                "split_by": "seat"}]})
    assert d.panels[0].split_by == "seat"


def test_gamehooks_dash_field():
    h = GameHooks(dash=GOOD)
    assert h.dash is GOOD                       # stored as given; validated by the kit
    assert "dash" in {f.name for f in dataclasses.fields(GameHooks)}
    with pytest.raises(TypeError):
        GameHooks(dashboard={})                 # a misspelt hook is still a TypeError


def test_kit_t25():
    from bgrl.testing import conformance as C
    from bgrl.games.goofspiel import GOOFSPIEL
    assert "T25" in C.check_names() and "dashboard" in C.TITLES["T25"]
    r = C.check_t25(GOOFSPIEL, C.KitConfig())
    assert r.passed and r.details.startswith("not applicable")
    good = dataclasses.replace(GOOFSPIEL, hooks=dataclasses.replace(GOOFSPIEL.hooks,
                                                                     dash=GOOD))
    r = C.check_t25(good, C.KitConfig())
    assert r.passed and r.stats["panels"] == 2
    bad = dataclasses.replace(GOOFSPIEL, hooks=dataclasses.replace(
        GOOFSPIEL.hooks, dash={"panels": [{"id": "x", "kind": "pie", "series": ["a"]}]}))
    r = C.check_t25(bad, C.KitConfig())
    assert not r.passed and "panels[0].kind" in r.details


def test_cli_no_stubs_left(capsys):
    from bgrl.dash import cli
    # every subcommand has a handler; never call them here with a real game:
    # without --runs-root they would read the real runs root
    assert set(cli.COMMANDS) == set(cli.HELP)
    assert not hasattr(cli, "OWNERS") and not hasattr(cli, "IMPLEMENTED")
    with pytest.raises(SystemExit) as ex:               # states needs an action and a run
        cli.main(["states", "--game", "mygame"])
    assert ex.value.code == 2 and "states" in capsys.readouterr().err

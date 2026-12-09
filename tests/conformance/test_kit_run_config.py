"""Generator params from a run, summary_splits (T26) and planning_bots in the
conformance kit."""

import dataclasses
import json

import pytest

from bgrl.core.errors import ConfigError
from bgrl.core.game import GameHooks
from bgrl.games.goofspiel import GOOFSPIEL
from bgrl.testing import conformance as C
from bgrl.testing.cli import main as cli_main

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"


def recording(params_seen, gen=GOOFSPIEL.spec_generators["default"]):
    def fn(rng, params, cfg):
        params_seen.append(json.loads(json.dumps(params)))
        spec = gen(rng, params, cfg)
        params.clear()                              # must not reach the next draw
        return spec
    return dataclasses.replace(GOOFSPIEL, spec_generators={
        "default": fn, "small": GOOFSPIEL.spec_generators["small"]})


def with_splits(splits, **kw):
    return dataclasses.replace(GOOFSPIEL, hooks=GameHooks(summary_splits=splits), **kw)


# ---- generator_params ------------------------------------------------------
def test_params_reach_the_generator_in_the_same_number_of_draws():
    ps = [{"num_players": 2}, {"num_players": 3}, {"num_players": 4, "n_cards": 5}]
    seen = []
    gm = recording(seen)
    kit = C.KitConfig(games=6, generator_params={"default": ps})
    specs = C._specs(gm, kit, "T1", 6, 0)
    assert len(specs) == 12 and len(seen) == 6
    assert all(seen.count(p) == 2 for p in ps)
    assert [s for f, s in specs if f == "small"] == [{"num_players": 2, "n_cards": 4}] * 6
    assert sorted(s["num_players"] for f, s in specs if f == "default") == [2, 2, 3, 3, 4, 4]
    # checks with one draw do not all take the first entry
    firsts = {C._specs(gm, kit, f"T{i}", 1, 0)[0][1]["num_players"] for i in range(1, 25)}
    assert firsts == {2, 3, 4}


def test_no_params_draws_as_before():
    """The default: {} for every generator, the same specs as a plain loop."""
    seen = []
    kit = C.KitConfig(games=8)
    got = [s for f, s in C._specs(recording(seen), kit, "T1", 8, 0) if f == "default"]
    rng = C._rng(kit, "T1", "gen:default")
    assert got == [GOOFSPIEL.spec_generators["default"](rng, {}, None) for _ in range(8)]
    assert seen == [{}] * 8
    for empty in ({}, {"default": []}):
        assert C._specs(GOOFSPIEL, C.KitConfig(generator_params=empty), "T1", 3, 1) \
            == C._specs(GOOFSPIEL, C.KitConfig(), "T1", 3, 1)


def test_bad_kit_raises():
    kit = C.KitConfig(generator_params={"nope": [{}]})
    for call in (lambda: C.run_check(GOOFSPIEL, "T1", kit),
                 lambda: C.run_conformance(GOOFSPIEL, kit, only=["T8"])):
        with pytest.raises(ConfigError, match="unknown spec generators.*nope"):
            call()
    with pytest.raises(ConfigError, match="list of params"):
        C.KitConfig(generator_params={"default": {"num_players": 2}})
    with pytest.raises(ConfigError, match="planning_bots"):
        C.KitConfig(planning_bots="never")


def test_t1_warns_when_games_do_not_cover_the_params():
    kit = C.KitConfig(games=1, generator_params={"default": [{"n_cards": 3}, {"n_cards": 4}]})
    r = C.run_check(GOOFSPIEL, "T1", kit)
    assert r.passed and "some were not played" in r.details


# ---- T26 -------------------------------------------------------------------
def test_t26_good_bad_and_absent_keys():
    r = C.run_check(with_splits(["num_players"]), "T26")
    assert r.passed and r.stats["splits"] == 1 and r.stats["generators"] == 2
    r = C.run_check(with_splits(lambda: ["num_players", "players"]), "T26")
    assert not r.passed and "'players' is not a key" in r.details
    assert "'default'" in r.details and "'small'" in r.details and "num_players" in r.details
    assert len(r.details.splitlines()) == 2
    r = C.run_check(GOOFSPIEL, "T26")
    assert r.passed and "not applicable" in r.details


def test_t26_uses_every_param_of_the_kit():
    def gen(rng, params, cfg):
        return {"num_players": 2, "n_cards": 4, **({"map": 1} if params.get("i") != 19 else {})}
    gm = with_splits(["map"], spec_generators={"default": gen})
    assert C.run_check(gm, "T26", C.KitConfig(games=2)).passed
    kit = C.KitConfig(games=2, generator_params={"default": [{"i": i} for i in range(20)]})
    r = C.run_check(gm, "T26", kit)
    assert not r.passed and '{"i":19}' in r.details


# ---- planning_bots ---------------------------------------------------------
def test_skip_omits_planners_and_says_so():
    from fixtures.tictactoe import TICTACTOE
    skip = C.KitConfig(games=4, planning_bots="skip")
    r = C.run_check(TICTACTOE, "T1", skip)
    assert r.passed and r.stats["bots"] == ["bot:" + b for b in TICTACTOE.bots]
    assert "planning bots (greedy1, minimax) skipped" in r.details
    assert "planning_bots=skip" in r.line()
    r = C.run_check(GOOFSPIEL, "T1", skip)
    assert r.stats["bots"] == ["bot:match"]             # registered bots still play
    r = C.run_check(GOOFSPIEL, "T9", skip)
    assert r.passed and "skipped" in r.details and not r.stats["applicable"]
    r = C.run_check(GOOFSPIEL, "T9", C.KitConfig(games=4))
    assert r.passed and r.stats["planners"] == ["bot:greedy1"] and "skipped" not in r.details


def test_skip_keeps_registered_planners_in_t9():
    def planner(state, rng):
        return min(state.legal_moves())
    planner.planning = True
    gm = dataclasses.replace(GOOFSPIEL, bots={"mine": planner})
    r = C.run_check(gm, "T9", C.KitConfig(games=4, planning_bots="skip"))
    assert r.passed and r.stats["planners"] == ["bot:mine"] and "skipped" in r.details


# ---- CLI -------------------------------------------------------------------
def test_cli_run_config(tmp_path, capsys):
    specs = [{"family": "ramp", "gen": "default", "params": {"num_players": [2, 3]}},
             {"family": "k5", "gen": "default", "params": {"n_cards": 5},
              "param_schedules": {"num_players": {"clock": "cycle", "at": [0, 9],
                                                  "value": [2, 4]}}}]
    f, out = tmp_path / "f.json", tmp_path / "res.json"
    f.write_text(json.dumps({"game": GOOF, "run": "r", "set": {"selfplay.specs": specs[:1]}}))
    argv = ["--run-config", str(f), "--only", "T26,T1", "--games", "4", "--planning-bots",
            "skip", "--json", str(out)]
    rc = cli_main(argv)
    text = capsys.readouterr().out
    assert rc == 0, text
    assert '{"num_players": [2, 3]}' in text and "skipped" in text
    kit = json.loads(out.read_text())["kit"]
    assert kit["generator_params"] == {"default": [{"num_players": [2, 3]}]}
    assert kit["planning_bots"] == "skip"

    # a run's config.json: needs --game; scheduled params at both ends
    from bgrl.core.game import load_game
    from bgrl.runtime.config import fresh_config, save_run_config
    c = tmp_path / "config.json"
    save_run_config(c, fresh_config(load_game(GOOF), ["selfplay.specs=" + json.dumps(specs)]))
    assert cli_main(["--run-config", str(c)]) == 2
    assert "--game not given" in capsys.readouterr().err
    cli_main(["--game", GOOF, "--run-config", str(c), "--only", "T8", "--json", str(out)])
    assert json.loads(out.read_text())["kit"]["generator_params"] == {"default": [
        {"num_players": [2, 3]}, {"n_cards": 5, "num_players": 2.0},
        {"n_cards": 5, "num_players": 4.0}]}


def test_cli_run_config_errors(tmp_path, capsys):
    f = tmp_path / "f.json"
    for d, msg in (({"set": {"selfplay.specs": [{"family": "x", "gen": "nope"}]}},
                    "unknown generator 'nope'"),
                   ({"set": {"learner.nope": 1}}, "unknown config key"),
                   ({"cycles": 1}, "unknown keys")):
        f.write_text(json.dumps({"game": GOOF, **d}))
        assert cli_main(["--run-config", str(f)]) == 2
        assert msg in capsys.readouterr().err
    assert cli_main(["--only", "T1"]) == 2

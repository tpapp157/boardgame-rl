"""Run files, and the generator params of a spec mixture."""

import json

import pytest

from bgrl.core.config import Schedule
from bgrl.core.errors import ConfigError
from bgrl.core.game import load_game
from bgrl.core.mixture import SpecEntry
from bgrl.runtime.config import RunConfig, fresh_config, save_run_config
from bgrl.runtime.runfile import (generator_params, load_run_file, load_run_source,
                                  resolved_config)

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"


def write(p, d, **kw):
    p.write_text(json.dumps(d), **{"encoding": "utf-8", **kw})
    return p


def test_load_keeps_order_types_and_data(tmp_path):
    d = {"_doc": "why", "tags": ["a"], "game": GOOF, "run": "r",
         "set": {"learner.lr": 1e-4, "train.device": "cpu", "selfplay.k": None,
                 "eval.anchors": ["bot:random"], "learner.lam": {"win": 0.8}}}
    for enc in ("utf-8", "utf-8-sig"):                  # with and without a BOM
        rf = load_run_file(write(tmp_path / "f.json", d, encoding=enc))
        assert (rf.game, rf.run, rf.data) == (GOOF, "r", d)
    assert rf.sets == ["learner.lr=0.0001", 'train.device="cpu"', "selfplay.k=null",
                       'eval.anchors=["bot:random"]', 'learner.lam={"win": 0.8}']
    assert load_run_file(write(tmp_path / "e.json", {})).sets == []


@pytest.mark.parametrize("d,match", [
    ({"sets": {}}, "unknown keys.*sets"),
    ({"learner.lr": 1}, "unknown keys.*inside \"set\""),
    ({"set": ["a=1"]}, "'set' must be an object"),
    ({"set": {"a=b": 1}}, "without '='"),
    ({"game": 3}, "'game' must be"),
    ({"run": ""}, "'run' must be"),
    ({"tags": "x"}, "'tags' must be"),
    ({"_doc": ["x"]}, "'_doc' must be"),
    ([1], "expected a JSON object"),
])
def test_bad_files_raise(tmp_path, d, match):
    with pytest.raises(ConfigError, match=match):
        load_run_file(write(tmp_path / "f.json", d))


def test_unreadable_files_raise(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_run_file(tmp_path / "nope.json")
    (tmp_path / "f.json").write_text("{,}")
    with pytest.raises(ConfigError, match="not valid JSON"):
        load_run_file(tmp_path / "f.json")


def test_generator_params_constants_and_schedules():
    ramp = Schedule("cycle", (4, 18, 34), (0, 10, 20))
    down = Schedule("step", (0, 1000), (1.0, 0.5))
    got = generator_params([
        SpecEntry(family="plain", gen="a"),
        SpecEntry(family="a3", gen="a", params={"n": 3}),
        SpecEntry(family="a3_again", gen="a", params={"n": 3}),         # no repeats
        SpecEntry(family="mix", gen="b", params={"n": 2, "opts": {"x": [1]}},
                  param_schedules={"cost": ramp, "p": down}),
        SpecEntry(family="flat", gen="c", param_schedules={"cost": Schedule("cycle", (0,), (5,))}),
    ])
    assert got == {"a": [{}, {"n": 3}],
                   "b": [{"n": 2, "opts": {"x": [1]}, "cost": 0.0, "p": 1.0},
                         {"n": 2, "opts": {"x": [1]}, "cost": 20.0, "p": 0.5}],
                   "c": [{"cost": 5.0}]}
    assert generator_params(()) == {}


def test_run_source_file_or_config_json(tmp_path):
    gm = load_game(GOOF)
    specs = [{"family": "s", "gen": "small"}]
    f = write(tmp_path / "f.json", {"set": {"selfplay.specs": specs}})
    cfg = resolved_config(gm, load_run_source(f))
    assert cfg == fresh_config(gm, ["selfplay.specs=" + json.dumps(specs)])
    save_run_config(tmp_path / "config.json", cfg)
    src = load_run_source(tmp_path / "config.json")
    assert isinstance(src, RunConfig) and resolved_config(gm, src) == cfg

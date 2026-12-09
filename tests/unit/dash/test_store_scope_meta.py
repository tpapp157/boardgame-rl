"""The dashboard store, scope resolution and run metadata, on the
fixture runs_root tests/fixtures/dash/runs (recorded fixture):
hx_v1_3p (rollback, run_file.json), hx_ts_mixaug (fork of
hx_ts_3p/130000, an attached ABR run), lt_v4 (another package), plus '_'
and '.' dirs that are ignored."""

import json
from pathlib import Path

import pytest

from bgrl.core.errors import ConfigError
from bgrl.dash import meta as M
from bgrl.dash.scope import Scope, resolve_scope
from bgrl.dash.store import STORE_ENV, Store, default_settings
from support.fixture_copy import copy_fixture

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"


# ---- scope ------------------------------------------------------------------------
def test_scope_package_and_module():
    s = resolve_scope("hexrailway")
    assert s == Scope("hexrailway") and s.label == "hexrailway"
    assert s.matches("hexrailway.game:GAME") and s.matches("hexrailway.game3:GAME_V3")
    assert not s.matches("lotsocards.game:GAME") and not s.matches("hexrailwayx.game:G")
    assert not s.matches(None)
    m = resolve_scope("hexrailway.game3")
    assert m.matches("hexrailway.game3:GAME_V3") and not m.matches("hexrailway.game:GAME")
    g = resolve_scope("hexrailway.game3:GAME_V3")
    assert g.label == "hexrailway.game3:GAME_V3"
    assert g.matches("hexrailway.game3:GAME_V3") and not g.matches("hexrailway.game3:GAME")
    for bad in ("", "hex railway", "hexrailway:", "a..b", "x:1y"):
        with pytest.raises(ConfigError, match="--game"):
            resolve_scope(bad)
    # on the fixture runs_root
    ids = [m.run_id for m in M.list_runs(RUNS, resolve_scope("hexrailway"))]
    assert ids == ["hx_ts_mixaug", "hx_v1_3p"]          # no ABR, no '_' / '.' dirs
    assert [m.run_id for m in M.list_runs(RUNS, resolve_scope("hexrailway.game"))] == \
        ["hx_v1_3p"]
    assert [m.run_id for m in M.list_runs(RUNS, resolve_scope("lotsocards"))] == ["lt_v4"]
    assert M.list_runs(RUNS / "nope", resolve_scope("lotsocards")) == []


# ---- meta -------------------------------------------------------------------------
def _runs():
    return {m.run_id: m for m in M.list_runs(RUNS, resolve_scope("hexrailway"))}


def test_meta_latest_segment_and_changed_keys():
    runs = _runs()
    mix, v1 = runs["hx_ts_mixaug"], runs["hx_v1_3p"]
    assert mix.module == "hexrailway.game3:GAME_V3" and mix.pkg == "hexrailway"
    assert mix.schema_hash and len(mix.schema_hash) == 64
    # config.json is the latest segment: the fork's 3-5p specs, flattened
    assert mix.config["selfplay.specs.5.params.num_players"] == 5
    assert mix.config["eval.families"] == ["3p", "4p", "5p"]
    # the fork's own setup (selfplay.specs, eval.families at its first cycle)
    # is not a mid-run change; the later ratio_tol change is
    assert mix.changed_keys == ["learner.ratio_tol"]
    c = mix.changed_mid_run[0]
    assert c["step"] > mix.fork_step and c["class"] and "old" in c and "new" in c
    assert mix.parent == "hx_ts_3p/130000" and mix.parent_run == "hx_ts_3p"
    assert mix.fork_step == 130000
    # a change before any training step (cycle 0, step 0) is the start config
    assert "learner.batch_size" not in v1.changed_keys
    assert "learner.steps_per_epoch" in v1.changed_keys
    assert v1.parent is None and v1.fork_step is None
    assert v1.seeds == {"learner.seed": 0}
    assert v1.doc.startswith("first 3p") and v1.tags == ["baseline", "3p"]
    assert mix.doc == "" and mix.tags == []
    js = mix.to_json()
    assert json.loads(json.dumps(js))["fork_step"] == 130000


def test_abr_runs_hidden_and_attached():
    runs = _runs()
    assert "abr_hx_ts_mixaug_132000" not in runs
    assert runs["hx_ts_mixaug"].abr_runs == ["abr_hx_ts_mixaug_132000"]
    a = M.run_meta(RUNS / "abr_hx_ts_mixaug_132000")
    assert a.kind == "abr" and a.abr_target == "hx_ts_mixaug/132000"
    # id parsing without abr.json, with run ids holding underscores
    assert M.abr_target_of("abr_hx_ts_mixaug_132000_warm", None) == "hx_ts_mixaug/132000"
    assert M.abr_target_of("abr_main_40000", None) == "main/40000"
    assert M.abr_target_of("abr_main", None) is None
    assert M.abr_target_of("main_40000", None) is None


def test_flatten():
    assert M.flatten({"a": {"b": 1, "c": [1, 2]}, "d": [{"x": 1}, {"y": {}}], "e": []}) == \
        {"a.b": 1, "a.c": [1, 2], "d.0.x": 1, "d.1.y": {}, "e": []}


def test_meta_tolerates_broken_dirs(tmp_path):
    (tmp_path / "nostate").mkdir()
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "state.json").write_text("{torn")
    copy_fixture(RUNS / "lt_v4", tmp_path / "lt_v4")
    (tmp_path / "lt_v4" / "config.json").write_text("{torn")
    assert M.run_meta(tmp_path / "nostate") is None and M.run_meta(tmp_path / "bad") is None
    m = M.run_meta(tmp_path / "lt_v4")
    assert m is not None and m.config == {}


# ---- store ------------------------------------------------------------------------
def test_store_override_env(tmp_path, monkeypatch):
    monkeypatch.delenv(STORE_ENV, raising=False)
    s = Store(tmp_path / "runs", "hexrailway")
    assert s.root == tmp_path / "runs" / "_dash" / "hexrailway" and not s.overridden
    monkeypatch.setenv(STORE_ENV, str(tmp_path / "scratch"))
    s = Store(tmp_path / "runs", "hexrailway")
    assert s.root == tmp_path / "scratch" / "hexrailway" and s.overridden
    assert Store(tmp_path / "runs", "hexrailway", override=tmp_path / "x").root == \
        tmp_path / "x" / "hexrailway"
    s.ensure()
    assert s.derived.is_dir() and s.computed.is_dir() and s.user.is_dir()
    assert not (tmp_path / "runs").exists()               # nothing under the runs root
    with pytest.raises(ConfigError):
        Store(tmp_path, "../evil")
    with pytest.raises(ConfigError):
        s.run_derived("../x")
    assert s.run_derived("hx_v1_3p") == s.derived / "runs" / "hx_v1_3p"


def test_rebuild_keeps_user_and_computed(tmp_path):
    s = Store(tmp_path, "hexrailway", override=tmp_path / "store").ensure()
    (s.derived / "runs").mkdir()
    (s.derived / "runs" / "t.json").write_text("{}")
    (s.computed / "probe.npz").write_bytes(b"x")
    settings = default_settings()
    settings["run_colours"] = {"hx_v1_3p": 2}
    settings["future_key"] = {"kept": True}
    s.save_settings(settings)
    s.rebuild()
    assert s.derived.is_dir() and not any(s.derived.iterdir())
    assert (s.computed / "probe.npz").is_file()
    got = s.load_settings()
    assert got["run_colours"] == {"hx_v1_3p": 2} and got["future_key"] == {"kept": True}
    assert set(default_settings()) <= set(got)
    s.settings_path.write_text(json.dumps({"pools": []}))
    with pytest.raises(ConfigError, match="'pools' must be a dict"):
        s.load_settings()
    s.settings_path.write_text(json.dumps({"version": 9}))
    with pytest.raises(ConfigError, match="version"):
        s.load_settings()
    assert Store(tmp_path, "hexrailway", override=tmp_path / "empty").load_settings() == \
        default_settings()

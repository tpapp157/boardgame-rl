"""LearnerConfig (torch-free section) keeps the readers' defaults."""

import dataclasses

import pytest

from bgrl.core.config import Schedule, apply_overrides
from bgrl.core.errors import ConfigError
from bgrl.core.game import load_game
from bgrl.learn.sampling import SamplingConfig, as_window
from bgrl.learn.targets import TargetConfig
from bgrl.nn.epoch import EpochOptions
from bgrl.nn.learner import LearnerOptions
from bgrl.nn.learner_config import LearnerConfig
from bgrl.nn.metrics import alarm_config, kl_stop_config
from bgrl.runtime.config import (RunConfig, hashes, load_run_config, save_run_config)
from bgrl.runtime.configchange import classify

_NORMALISE = {"kl_stop": kl_stop_config, "alarms": alarm_config}


def test_defaults_match_reader_defaults():
    """Every field the readers declare and LearnerConfig carries has the same
    default. A reader field LearnerConfig lacks still works (getattr falls
    back to the reader's default) but cannot be set from config.json: add
    it to LearnerConfig (listed by this test's `missing`)."""
    opts = LearnerConfig().as_options()
    checked = 0
    missing = []
    for cls in (LearnerOptions, EpochOptions, SamplingConfig, TargetConfig):
        ref = cls()
        for f in dataclasses.fields(cls):
            if f.name == "log_others":
                continue
            if not hasattr(opts, f.name):
                missing.append(f"{cls.__name__}.{f.name}")
                continue
            want, got = getattr(ref, f.name), getattr(opts, f.name)
            if f.name in ("window", "value_window") and want is not None:
                want, got = as_window(want), as_window(got)
            elif f.name in _NORMALISE:          # None and {} / full dict mean the same
                want, got = _NORMALISE[f.name](want), _NORMALISE[f.name](got)
            elif isinstance(want, tuple) or isinstance(got, tuple):
                want, got = tuple(want), tuple(got)
            elif isinstance(want, dict) or isinstance(got, dict):
                want, got = dict(want), dict(got)
            assert got == want, (cls.__name__, f.name, got, want)
            checked += 1
    assert checked > 40 and len(missing) <= 3, missing


def test_as_options_converts_json_keys():
    c = LearnerConfig(entropy_floor={"0": 0.2}, phase_cap={"1": 3, "bid": 2})
    o = c.as_options("value")
    assert o.entropy_floor == {0: 0.2} and o.phase_cap == {1: 3, "bid": 2}
    assert o.log_others == "value" and isinstance(o.refs[0], dict)


def test_trust_region_fields_reach_options():
    """probe_every / kl_stop / alarms
    are config fields with the documented defaults and reach as_options()."""
    o = LearnerConfig().as_options()
    assert o.probe_every == 100
    assert o.kl_stop == {"mode": "off", "kl_target": 0.1, "lr_factor": 0.5}
    assert o.alarms == {}
    c = LearnerConfig(probe_every=7, kl_stop={"mode": "lr_cut", "kl_target": 0.05,
                                              "lr_factor": 0.25},
                      alarms={"probe_kl_max": None})
    o = c.as_options()
    assert o.probe_every == 7 and kl_stop_config(o.kl_stop)["mode"] == "lr_cut"
    assert alarm_config(o.alarms)["probe_kl_max"] is None
    o.kl_stop["mode"] = "stop"                 # a copy: the frozen config is untouched
    assert c.kl_stop["mode"] == "lr_cut"


def test_k_shape_and_cap_unit_round_trip(tmp_path):
    """Scalar, Schedule and per-stream k_shape survive --set and config.json."""
    sched = '{"clock": "step", "at": [0, 10], "value": [1, 0]}'
    for text, want in (("0.5", 0.5),
                       (sched, Schedule("step", (0, 10), (1, 0))),
                       ('{"win": 0.5, "margin": %s}' % sched,
                        {"win": 0.5, "margin": Schedule("step", (0, 10), (1, 0))})):
        cfg = apply_overrides(RunConfig(), [f"learner.k_shape={text}", "learner.cap_unit=seat"])
        save_run_config(tmp_path / "c.json", cfg)
        back = load_run_config(tmp_path / "c.json")
        assert back == cfg and back.learner.as_options().k_shape == want
        assert back.learner.as_options().cap_unit == "seat"
    with pytest.raises(ConfigError, match="cap_unit"):
        LearnerConfig(cap_unit="table")
    with pytest.raises(ConfigError, match="k_shape"):
        apply_overrides(RunConfig(), ['learner.k_shape={"win": "much"}'])


def test_config_without_cap_unit_resumes_unchanged(tmp_path):
    """A config.json without learner.cap_unit loads, shows no config change and
    keeps its data hash; switching the unit is FREE (no new segment)."""
    import json
    gm = load_game("bgrl.games.goofspiel:GOOFSPIEL")
    cfg = RunConfig()
    p = tmp_path / "config.json"
    save_run_config(p, cfg)
    d = json.loads(p.read_text())
    del d["learner"]["cap_unit"]
    p.write_text(json.dumps(d))
    applied: list = []
    old = load_run_config(p, defaults_applied=applied)
    assert applied == ["learner.cap_unit"] and old.learner.cap_unit == "game"
    assert classify(old, cfg, gm) == [] and hashes(old, gm) == hashes(cfg, gm)
    new = apply_overrides(old, ["learner.cap_unit=seat", 'learner.k_shape={"win": 0.1}'])
    assert {r["path"]: r["class"] for r in classify(old, new, gm)} == {
        "learner.cap_unit": "FREE", "learner.k_shape": "FREE"}
    assert hashes(new, gm)[0] == hashes(old, gm)[0]


def test_balance_setting():
    import bgrl.learn.strata as ST
    assert LearnerConfig().balance == dataclasses.asdict(ST.BalanceSpec())
    cfg = apply_overrides(RunConfig(), ["learner.balance.mode=log", "learner.balance.n0=0.5"])
    spec = ST.BalanceSpec.of(cfg.learner.as_options().balance)
    assert (spec.mode, spec.n0, spec.min_rows) == ("log", 0.5, 8)
    # a partial dict is enough: missing keys take their defaults
    assert ST.BalanceSpec.of(LearnerConfig(balance={"mode": "log"}).balance).n0 == 1.0
    with pytest.raises(ConfigError, match="unknown keys"):
        LearnerConfig(balance={"modes": "log"})
    with pytest.raises(ConfigError, match="every drawn row is a value"):
        LearnerConfig(balance={"mode": "log"}, value_rows_per_seat_game=0)
    LearnerConfig(balance={"mode": "log", "value_rows": "balanced"}, value_rows_per_seat_game=0)


def test_balance_refuses_the_epoch_wide_advantage_scale():
    LearnerConfig(adv_epoch_mode="rms_to_mc")
    with pytest.raises(ConfigError, match="adv_epoch_mode"):
        LearnerConfig(adv_epoch_mode="rms_to_mc", balance={"mode": "log"})

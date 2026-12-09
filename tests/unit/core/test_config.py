import dataclasses
import json

import pytest

from bgrl.core import config as C
from bgrl.core.config import (PlayConfig, RunClocks, Schedule, config_section, knob)
from bgrl.core.errors import ConfigError


@config_section
class GameCfg:
    board: int = knob(5, cls="data", doc="board size read by new_state")
    gen_lo: int = knob(2, doc="generator range (lands in the spec)")


@config_section
class Ref:
    name: str = knob("magnet")
    alpha: float | Schedule = knob(0.05)


@config_section
class Learner:
    lr: float = knob(4e-5, doc="learning rate")
    window: int = knob(0, cls="data", compatible=True, unit="steps")
    lam: dict[str, float] = knob({"win": 1.0})
    refs: tuple[Ref, ...] = knob((Ref(),))
    betas: tuple[float, float] = knob((0.9, 0.999))


@config_section
class Model:
    dim: int = knob(64, cls="structural")
    blocks: int = knob(2)


@config_section
class Top:
    config_version: int = knob(2)
    play: PlayConfig = knob(PlayConfig())
    learner: Learner = knob(Learner())
    model: Model = knob(Model(), cls="structural")
    game: GameCfg = knob(GameCfg())
    tag: str = knob("run")
    extra: dict = knob({})


# ---------------------------------------------------------------- types
def test_types():
    with pytest.raises(ConfigError, match="unsupported"):
        @config_section
        class Bad:
            x: set = knob(None)

    with pytest.raises(ConfigError, match="unsupported"):
        @config_section
        class Bad2:
            x: object = knob(None)

    with pytest.raises(ConfigError, match="keys must be str"):
        @config_section
        class Bad3:
            x: dict[int, float] = knob({})

    cfg = Learner()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.lr = 1.0
    with pytest.raises(TypeError):
        Model(128)                      # kw_only
    assert Learner(lr=1).lr == 1.0 and isinstance(Learner(lr=1).lr, float)
    with pytest.raises(ConfigError, match="Learner.lr"):
        Learner(lr="x")
    with pytest.raises(ConfigError):
        Model(dim=True)                 # bool is not int
    assert Learner(betas=[0.5, 0.6]).betas == (0.5, 0.6)   # list frozen to tuple
    with pytest.raises(ConfigError, match="choices|not in"):
        PlayConfig(bootstrap="nope")
    # mutable defaults are per instance
    a, b = Learner(), Learner()
    assert a.lam == b.lam and a.lam is not b.lam


def test_plain_mutable_default_and_required():
    @config_section
    class S:
        family: str
        params: dict = {}

    s = S(family="x")
    assert s.params == {} and s.params is not S(family="y").params
    with pytest.raises(ConfigError, match="missing required config key family"):
        C.from_dict(S, {})
    assert "<required>" in C.explain(S)


# ---------------------------------------------------------------- json
def test_json_roundtrip():
    sch = Schedule(clock="step", at=(0, 100), value=(1.0, 0.0))
    cfg = Top(play=PlayConfig(temperature=Schedule(clock="epoch", at=(0,), value=(2.0,)),
                              bootstrap="heuristic_blend", bootstrap_blend=sch),
              learner=Learner(refs=(Ref(alpha=sch), Ref(name="b"))),
              extra={"a": [1, {"b": None}]})
    d = C.to_dict(cfg)
    text = json.dumps(d)
    back = C.from_dict(Top, json.loads(text))
    assert back == cfg
    assert isinstance(back.learner.refs[0].alpha, Schedule)
    assert isinstance(back.learner.refs[1].alpha, float)
    assert d["play"]["temperature"] == {"clock": "epoch", "at": [0.0], "value": [2.0]}
    assert C.loads(Top, C.dumps(cfg)) == cfg


def test_unknown_and_defaults():
    with pytest.raises(ConfigError, match="play.temprature"):
        C.from_dict(Top, {"play": {"temprature": 1.0}})
    ignored: list = []
    C.from_dict(Top, {"bogus": 1}, strict=False, ignored=ignored)
    assert ignored == ["bogus"]
    applied: list = []
    cfg = C.from_dict(Top, {"play": {"greedy": True}, "learner": {}}, defaults_applied=applied)
    assert cfg.play.greedy is True
    assert "play.temperature" in applied and "learner.lr" in applied
    assert "model" in applied and "play.greedy" not in applied
    with pytest.raises(ConfigError, match="learner.lr"):
        C.from_dict(Top, {"learner": {"lr": "fast"}})


def test_migrations(monkeypatch):
    def v1_to_v2(d):
        d["tag"] = d.pop("name")
        return d
    monkeypatch.setitem(C.MIGRATIONS, 1, v1_to_v2)
    cfg = C.from_dict(Top, {"config_version": 1, "name": "old"})
    assert cfg.tag == "old" and cfg.config_version == 2
    with pytest.raises(ConfigError, match="no migration"):
        C.from_dict(Top, {"config_version": 0})
    with pytest.raises(ConfigError, match="newer"):
        C.from_dict(Top, {"config_version": 3})


# ---------------------------------------------------------------- overrides
def test_overrides():
    cfg = Top()
    new = C.apply_overrides(cfg, ["play.temperature=0.5", "tag=123", "learner.lam.seat=0.5",
                                  "play.log_others=value"])
    assert new.play.temperature == 0.5 and new.tag == "123"
    assert new.learner.lam == {"win": 1.0, "seat": 0.5}
    assert new.play.log_others == "value"
    assert cfg.play.temperature == 1.0          # original untouched
    s = C.apply_overrides(cfg, ['play.temperature={"clock":"cycle","at":[0,10],"value":[2,1]}'])
    assert s.play.temperature == Schedule(clock="cycle", at=(0, 10), value=(2, 1))
    t = C.apply_overrides(cfg, ["learner.refs.0.alpha=0.2", "model.dim=128"])
    assert t.learner.refs[0].alpha == 0.2 and t.model.dim == 128
    # both knobs of a cross-field rule change together
    hb = C.apply_overrides(cfg, ["play.bootstrap=heuristic_blend",
                                 'play.bootstrap_blend={"clock":"step","at":[0,5],"value":[1,0]}'])
    assert hb.play.bootstrap == "heuristic_blend"
    with pytest.raises(ConfigError, match="model.dim"):
        C.apply_overrides(cfg, ["model.dim=wide"])
    with pytest.raises(ConfigError, match="play.nope"):
        C.apply_overrides(cfg, ["play.nope=1"])
    with pytest.raises(ConfigError, match="path=value"):
        C.apply_overrides(cfg, ["play.temperature"])
    with pytest.raises(ConfigError, match="play.temperature"):
        C.apply_overrides(cfg, ['play.temperature={"clock":"step","at":[1,0],"value":[1,1]}'])


# ---------------------------------------------------------------- hashes / diff
def test_hashes():
    base = Top()
    d0, f0 = C.config_hashes(base)
    assert len(d0) == 64 and len(C.short_hash(d0)) == 16
    free = C.apply_overrides(base, ["learner.lr=1e-3"])
    d1, f1 = C.config_hashes(free)
    assert d1 == d0 and f1 != f0
    data = C.apply_overrides(base, ["learner.window=5"])
    d2, f2 = C.config_hashes(data)
    assert d2 != d0 and f2 != f0
    game = C.apply_overrides(base, ["game.board=7"])
    assert C.config_hashes(game)[0] != d0
    gen = C.apply_overrides(base, ["game.gen_lo=3"])
    assert C.config_hashes(gen)[0] == d0
    # structural section: escalated, not data
    model = C.apply_overrides(base, ["model.blocks=4"])
    assert C.config_hashes(model)[0] == d0
    assert C.config_hashes(Top()) == (d0, f0)      # deterministic


def test_hashes_game_as_dict():
    @config_section
    class Run:
        play: PlayConfig = knob(PlayConfig())
        game: dict = knob({})

    a, b = Run(game={}), Run(game={"board": 5})
    assert C.config_hashes(a, GameCfg) == C.config_hashes(b, GameCfg)   # defaults filled
    c = Run(game={"board": 9})
    assert C.config_hashes(c, GameCfg)[0] != C.config_hashes(a, GameCfg)[0]
    e = Run(game={"gen_lo": 9})
    assert C.config_hashes(e, GameCfg)[0] == C.config_hashes(a, GameCfg)[0]
    assert C.diff(a, c, game_cfg_cls=GameCfg) == [("game.board", 5, 9, "data")]


def test_diff_classes():
    old = Top()
    new = C.apply_overrides(old, ["learner.lr=0.1", "learner.window=3", "model.blocks=3",
                                  "play.symmetry=true", "learner.refs.0.name=x"])
    got = {p: (o, n, c) for p, o, n, c in C.diff(old, new)}
    assert got == {"learner.lr": (4e-5, 0.1, "free"),
                   "learner.window": (0, 3, "data"),
                   "model.blocks": (2, 3, "structural"),
                   "play.symmetry": (False, True, "data"),
                   "learner.refs.0.name": ("magnet", "x", "free")}
    assert C.diff(old, Top()) == []
    eff, meta = C.meta_at(Top, "learner.window")
    assert eff == "data" and meta.compatible and meta.unit == "steps"
    assert C.meta_at(old, "model.blocks")[0] == "structural"
    assert C.meta_at(old, "learner.refs.0.alpha")[0] == "free"
    assert C.meta_at(old, "learner.lam.win")[1] is not None


# ---------------------------------------------------------------- schedules
def test_schedule():
    s = Schedule(clock="step", at=(10, 20, 40), value=(1.0, 0.0, 0.5))
    assert s(RunClocks(step=0)) == 1.0                 # hold before
    assert s(RunClocks(step=10)) == 1.0
    assert s(RunClocks(step=15)) == pytest.approx(0.5)
    assert s(RunClocks(step=20)) == 0.0
    assert s(RunClocks(step=30)) == pytest.approx(0.25)
    assert s(RunClocks(step=1000)) == 0.5              # hold after
    assert s.value_at({"step": 15}) == pytest.approx(0.5)
    one = Schedule(clock="cycle", at=(5,), value=(0.3,))
    assert one(RunClocks(cycle=0)) == one(RunClocks(cycle=99)) == 0.3
    e = Schedule(clock="epoch", at=(0, 2), value=(0, 1))
    assert e(RunClocks(step=999, epoch=1)) == 0.5      # reads its own clock
    for bad in [dict(at=(1, 1), value=(0, 0)), dict(at=(2, 1), value=(0, 0)),
                dict(at=(), value=()), dict(at=(0, 1), value=(0,)),
                dict(at=(0,), value=(float("nan"),))]:
        with pytest.raises(ConfigError):
            Schedule(clock="step", **bad)
    with pytest.raises(ConfigError):
        Schedule(clock="minute", at=(0,), value=(1,))
    assert C.resolve(0.7, RunClocks()) == 0.7
    assert C.resolve(s, RunClocks(step=15)) == pytest.approx(0.5)
    with pytest.raises(ConfigError):
        C.resolve("x", RunClocks())
    with pytest.raises(ConfigError):
        Schedule.from_json({"clock": "step", "at": [0]}, "p")


def test_clocks():
    c = RunClocks(step=3).advance(step=2, cycle=1)
    assert (c.step, c.epoch, c.cycle) == (5, 0, 1) and c["step"] == 5
    assert C.from_dict(RunClocks, C.to_dict(c)) == c
    with pytest.raises(ConfigError):
        RunClocks(step=-1)
    with pytest.raises(ConfigError):
        c.advance(minute=1)


# ---------------------------------------------------------------- PlayConfig
def test_playconfig():
    with pytest.raises(ConfigError, match="needs bootstrap_blend"):
        PlayConfig(bootstrap="heuristic_blend")
    with pytest.raises(ConfigError, match="anneal to 0"):
        PlayConfig(bootstrap="heuristic_blend",
                   bootstrap_blend=Schedule(clock="step", at=(0, 10), value=(1.0, 0.1)))
    ok = PlayConfig(bootstrap="heuristic_blend",
                    bootstrap_blend=Schedule(clock="step", at=(0, 10), value=(1.0, 0.0)))
    assert ok.bootstrap_blend.final == 0.0
    with pytest.raises(ConfigError, match="play"):
        C.from_dict(Top, {"play": {"bootstrap": "heuristic_blend"}})
    with pytest.raises(ConfigError):
        PlayConfig(temperature=0.0)
    with pytest.raises(ConfigError):
        PlayConfig(temperature=Schedule(clock="step", at=(0,), value=(0.0,)))
    with pytest.raises(ConfigError):
        PlayConfig(max_decisions=0)
    with pytest.raises(ConfigError):
        PlayConfig(turn_cap=0)


def test_explain_playconfig():
    text = C.explain(PlayConfig)
    lines = text.splitlines()
    names = [f.name for f in dataclasses.fields(PlayConfig)]
    assert len(lines) == len(names)
    for name, line in zip(names, lines):
        assert line.startswith(name + " = ")
    assert "[data choices=value|none|heuristic_blend]" in text
    full = C.explain(Top())
    assert "learner.window = 0  [data unit=steps compatible]" in full
    assert "model.dim = 64  [structural]" in full
    assert "learner.refs = " in full

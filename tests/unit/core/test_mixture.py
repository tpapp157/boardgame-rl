"""Spec and seating mixtures."""

import collections

import numpy as np
import pytest

from bgrl.core import game as G
from bgrl.core import mixture as M
from bgrl.core.config import RunClocks, Schedule, from_dict, to_dict
from bgrl.core.errors import ConfigError, EngineError
from fixtures import schemas as FX

# chi-square critical values at p = 1e-3 (no scipy in tests of core)
CHI2_CRIT_1E3 = {1: 10.828, 2: 13.816, 3: 16.266, 4: 18.467}


class FakeEncoder:
    schema = FX.SCHEMA
    actions = FX.ACTIONS
    encoder_version = FX.ENCODER_VERSION

    def encode(self, state, player, view="infoset"):
        return {}

    def move_to_cell(self, state, player, move):
        return (0, 0)


def _official(rng, params, cfg):
    return {"board": "official", "num_players": 2}


def _procgen(rng, params, cfg):
    lo, hi = params.get("nodes", [10, 20])
    params["mutated"] = True                     # must not leak into the config
    return {"board": "procgen", "nodes": int(rng.integers(lo, hi + 1)),
            "num_players": int(rng.integers(2, 4))}


def _default(rng, params, cfg):
    return {"num_players": 3}


def _bad_count(rng, params, cfg):
    return {"num_players": 9}


def _not_dict(rng, params, cfg):
    return ["x"]


def make_gm(gens=None):
    return G.GameModule(
        name="fake", max_seats=3, outcome="ffa",
        streams=(G.StreamSpec("win", "prob"),), phases=("play",), hidden_info=False,
        encoder=FakeEncoder(), new_state=lambda spec, seed, cfg: None,
        spec_generators=gens or {"default": _default, "official": _official,
                                 "procgen": _procgen, "bad": _bad_count,
                                 "notdict": _not_dict})


GM = make_gm()
C0 = RunClocks()


def chi2_ok(counts, probs, n):
    exp = np.asarray(probs) * n
    obs = np.asarray(counts, dtype=float)
    stat = float(((obs - exp) ** 2 / exp).sum())
    assert stat < CHI2_CRIT_1E3[len(probs) - 1], (stat, counts, probs)


# ---------------------------------------------------------------------------
# spec mixture
# ---------------------------------------------------------------------------
def test_draw_spec_weights():
    entries = (M.SpecEntry(family="official", gen="official", weight=0.5),
               M.SpecEntry(family="procgen", gen="procgen", weight=1.5,
                           params={"nodes": [30, 50]}))
    rng = np.random.default_rng(1)
    n = 20_000
    fams = collections.Counter()
    for _ in range(n):
        fam, spec = M.draw_spec(GM, entries, rng, None, C0)
        fams[fam] += 1
        assert spec["board"] == fam
        if fam == "procgen":
            assert 30 <= spec["nodes"] <= 50
    w = M.resolved_weights(entries, C0)
    assert w == pytest.approx((0.25, 0.75))
    chi2_ok([fams["official"], fams["procgen"]], w, n)
    assert "mutated" not in entries[1].params

    # a weight_schedule at two clocks gives two different frequencies
    sched = (M.SpecEntry(family="official", gen="official", weight=1.0),
             M.SpecEntry(family="procgen", gen="procgen",
                         weight_schedule=Schedule("cycle", (0, 20), (0.25, 3.0))))
    freqs = []
    for clocks, expect in ((RunClocks(cycle=0), 0.2), (RunClocks(cycle=40), 0.75)):
        assert M.resolved_weights(sched, clocks)[1] == pytest.approx(expect)
        c = collections.Counter(M.draw_spec(GM, sched, rng, None, clocks)[0]
                                for _ in range(n))
        chi2_ok([c["official"], c["procgen"]], (1 - expect, expect), n)
        freqs.append(c["procgen"] / n)
    assert freqs[1] - freqs[0] > 0.4
    # mapping clocks work too
    assert M.resolved_weights(sched, {"cycle": 10})[1] == pytest.approx(1.625 / 2.625)

    # empty entries -> 'default' family with spec_generators['default']
    for empty in ((), None):
        assert M.draw_spec(GM, empty, rng, None, C0) == ("default", {"num_players": 3})


def test_draw_spec_errors():
    rng = np.random.default_rng(0)
    with pytest.raises(ConfigError, match="unknown generator"):
        M.validate_mixture(GM, [M.SpecEntry(family="x", gen="nope")])
    with pytest.raises(ConfigError, match="unknown generator"):
        M.draw_spec(GM, [M.SpecEntry(family="x", gen="nope")], rng, None, C0)
    gm_nodefault = make_gm({"official": _official})
    with pytest.raises(ConfigError, match="'default'"):
        M.validate_mixture(gm_nodefault, [])
    with pytest.raises(ConfigError, match="sum to 0"):
        M.draw_spec(GM, [M.SpecEntry(family="a", gen="official", weight=0.0)], rng, None, C0)
    with pytest.raises(ConfigError):
        M.SpecEntry(family="a", weight=-1.0)
    with pytest.raises(ConfigError):
        M.SpecEntry(family="a", weight_schedule=Schedule("step", (0,), (-0.5,)))
    with pytest.raises(ConfigError, match="num_players"):
        M.draw_spec(GM, [M.SpecEntry(family="b", gen="bad")], rng, None, C0)
    with pytest.raises(EngineError):
        M.draw_spec(GM, [M.SpecEntry(family="b", gen="notdict")], rng, None, C0)


def test_draw_spec_isolation():
    entries = (M.SpecEntry(family="official", gen="official"),
               M.SpecEntry(family="procgen", gen="procgen"))
    global_state = np.random.get_state()[1].copy()
    other = np.random.default_rng(7)
    other_state = other.bit_generator.state
    a = [M.draw_spec(GM, entries, np.random.default_rng(42), None, C0) for _ in range(3)]
    assert a[0] == a[1] == a[2]                  # a function of the rng only
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    seq1 = [M.draw_spec(GM, entries, r1, None, C0) for _ in range(50)]
    seq2 = [M.draw_spec(GM, entries, r2, None, C0) for _ in range(50)]
    assert seq1 == seq2
    assert other.bit_generator.state == other_state
    assert (np.random.get_state()[1] == global_state).all()


def test_spec_entry_json_roundtrip():
    d = {"family": "procgen", "gen": "procgen", "weight": 0.5,
         "params": {"nodes": [30, 50]},
         "weight_schedule": {"clock": "cycle", "at": [0, 20], "value": [0.2, 0.5]}}
    e = from_dict(M.SpecEntry, d)
    assert e.weight_schedule.final == 0.5
    assert from_dict(M.SpecEntry, to_dict(e)) == e


def _echo(rng, params, cfg):
    return {"num_players": 2, **params}


def test_param_schedules():
    gm = make_gm({"echo": _echo})
    d = {"family": "c", "gen": "echo", "params": {"fixed": 3},
         "param_schedules": {"cost": {"clock": "cycle", "at": [0, 10], "value": [0, 20]}}}
    e = from_dict(M.SpecEntry, d)
    assert from_dict(M.SpecEntry, to_dict(e)) == e
    rng = np.random.default_rng(0)
    for cyc, want in ((0, 0.0), (5, 10.0), (10, 20.0), (99, 20.0)):
        _, spec = M.draw_spec(gm, [e], rng, None, RunClocks(cycle=cyc))
        assert spec == {"num_players": 2, "fixed": 3, "cost": want}
        assert M.entry_params(e, {"cycle": cyc}) == {"fixed": 3, "cost": want}
    assert e.params == {"fixed": 3}                  # config not mutated
    with pytest.raises(ConfigError, match="both params"):
        M.SpecEntry(family="c", gen="echo", params={"cost": 1},
                    param_schedules={"cost": Schedule("cycle", (0,), (0,))})


# ---------------------------------------------------------------------------
# seating mixture
# ---------------------------------------------------------------------------
def _seat(entries, n=5, family="default", rng=None, clocks=C0, resolver=None):
    return M.draw_seating(entries, family=family, num_players=n,
                          rng_seating=rng if rng is not None else np.random.default_rng(0),
                          clocks=clocks, pool_resolver=resolver)


def test_seating():
    rng = np.random.default_rng(3)
    bot = (M.OtherSource(agent="bot:random"),)

    # learner_slots int
    for _ in range(200):
        d = _seat([M.SeatingEntry(name="planner", learner_slots=1, others=bot)], rng=rng)
        assert d.entry == "planner" and len(d.learner_seats) == 1
        assert sorted(d.others) == [s for s in range(5) if s not in d.learner_seats]
        assert set(d.others.values()) == {"bot:random"}
    # learner seat uniform over seats
    c = collections.Counter(
        _seat([M.SeatingEntry(name="p", learner_slots=1, others=bot)], rng=rng).learner_seats[0]
        for _ in range(10_000))
    chi2_ok([c[s] for s in range(5)], [0.2] * 5, 10_000)
    # int clipped to n-1
    d = _seat([M.SeatingEntry(name="p", learner_slots=7, others=bot)], n=3, rng=rng)
    assert len(d.learner_seats) == 2 and len(d.others) == 1
    # 'all_but_one'
    d = _seat([M.SeatingEntry(name="abo", learner_slots="all_but_one", others=bot)], rng=rng)
    assert len(d.learner_seats) == 4 and len(d.others) == 1
    # dict {k: p}, JSON str keys
    e = from_dict(M.SeatingEntry, {"name": "league", "learner_slots": {"1": 0.25, "2": 0.75},
                                   "others": [{"agent": "bot:random"}]})
    ks = collections.Counter(len(_seat([e], rng=rng).learner_seats) for _ in range(10_000))
    chi2_ok([ks[1], ks[2]], [0.25, 0.75], 10_000)
    assert from_dict(M.SeatingEntry, to_dict(e)) == e

    # fill: shared gives one agent id in every other seat; independent mixes
    two = (M.OtherSource(agent="bot:a"), M.OtherSource(agent="bot:b"))
    shared = M.SeatingEntry(name="s", learner_slots=1, others=two, fill="shared")
    indep = M.SeatingEntry(name="i", learner_slots=1, others=two)
    seen_shared, mixed = set(), 0
    for _ in range(300):
        d = _seat([shared], rng=rng)
        assert len(set(d.others.values())) == 1
        seen_shared |= set(d.others.values())
        mixed += len(set(_seat([indep], rng=rng).others.values())) > 1
    assert seen_shared == {"bot:a", "bot:b"}
    assert mixed > 250                           # 1 - 2 * 0.5**4 = 0.875

    # entry weights + families / num_players filters
    entries = [M.SeatingEntry(name="mirror", weight=0.8),
               M.SeatingEntry(name="proc", weight=0.2, learner_slots=1, others=bot,
                              families=("procgen",), num_players=(3, 4, 5))]
    c = collections.Counter(_seat(entries, family="procgen", rng=rng).entry
                            for _ in range(10_000))
    chi2_ok([c["mirror"], c["proc"]], [0.8, 0.2], 10_000)
    assert {_seat(entries, family="official", rng=rng).entry for _ in range(200)} == {"mirror"}
    assert {_seat(entries, family="procgen", n=2, rng=rng).entry
            for _ in range(200)} == {"mirror"}
    # mirror draw: all seats learner
    d = _seat([M.SeatingEntry(name="mirror")], n=4)
    assert d.learner_seats == (0, 1, 2, 3) and d.others == {}

    # no applicable entry -> implicit mirror (also for empty / None entries,
    # and when the applicable entries all weigh 0 at these clocks)
    only_proc = [entries[1]]
    for es, fam in ((only_proc, "official"), ([], "x"), (None, "x")):
        d = _seat(es, family=fam, n=3)
        assert d == M.SeatingDraw(entry=M.MIRROR, learner_seats=(0, 1, 2), others={})
    ramp = M.SeatingEntry(name="ramp", learner_slots=1, others=bot,
                          weight_schedule=Schedule("cycle", (0, 10), (0.0, 1.0)))
    assert _seat([ramp], clocks=RunClocks(cycle=0)).entry == M.MIRROR
    assert _seat([ramp], clocks=RunClocks(cycle=5)).entry == "ramp"
    # a one-player game cannot seat others
    assert _seat([entries[1]], family="procgen", n=1).learner_seats == (0,)

    # pool source expanded through a fake pool_resolver
    calls = []

    def resolver(pool, clocks):
        calls.append((dict(pool), clocks))
        return [("runA/100", 3.0), ("runA/200", 1.0)]

    league = M.SeatingEntry(name="league", learner_slots=1,
                            others=(M.OtherSource(pool={"select": "recent", "n": 2}),))
    agents = collections.Counter()
    for _ in range(2_000):
        calls.clear()
        d = _seat([league], rng=rng, resolver=resolver)
        agents.update(d.others.values())
        assert len(calls) == 1 and calls[0][0] == {"select": "recent", "n": 2}
    total = sum(agents.values())
    chi2_ok([agents["runA/100"], agents["runA/200"]], [0.75, 0.25], total)
    with pytest.raises(ConfigError, match="pool_resolver"):
        _seat([league])
    with pytest.raises(ConfigError, match="no agents"):
        _seat([league], resolver=lambda p, c: [])
    with pytest.raises(ConfigError, match="non-empty str"):
        _seat([league], resolver=lambda p, c: [("", 1.0)])


def test_seating_isolation():
    entries = [M.SeatingEntry(name="mirror", weight=0.5),
               M.SeatingEntry(name="l", weight=0.5, learner_slots={"1": 0.5, "2": 0.5},
                              others=(M.OtherSource(agent="bot:a"),
                                      M.OtherSource(agent="bot:b", w=2.0)))]
    global_state = np.random.get_state()[1].copy()
    r1, r2 = np.random.default_rng(11), np.random.default_rng(11)
    a = [_seat(entries, rng=r1) for _ in range(100)]
    b = [_seat(entries, rng=r2) for _ in range(100)]
    assert a == b
    assert {d.entry for d in a} == {"mirror", "l"}
    assert (np.random.get_state()[1] == global_state).all()


def test_validate_seating():
    e = M.SeatingEntry(name="x", learner_slots=1, others=(M.OtherSource(agent="bot:a"),))
    M.validate_seating([e])
    with pytest.raises(ConfigError):
        M.validate_seating([e, e])                                  # the name twice
    with pytest.raises(ConfigError, match="needs non-empty `others`"):
        M.SeatingEntry(name="x", learner_slots=1)
    with pytest.raises(ConfigError, match="no seat"):
        M.SeatingEntry(name="x", others=(M.OtherSource(agent="bot:a"),))
    with pytest.raises(ConfigError, match="duplicate"):
        M.validate_seating([M.SeatingEntry(name="m"), M.SeatingEntry(name="m")])
    with pytest.raises(ConfigError, match="exactly one"):
        M.OtherSource()
    with pytest.raises(ConfigError, match="exactly one"):
        M.OtherSource(agent="bot:a", pool={"select": "recent"})
    with pytest.raises(ConfigError):
        M.SeatingEntry(name="x", learner_slots="some", others=(M.OtherSource(agent="b"),))
    with pytest.raises(ConfigError):
        M.SeatingEntry(name="x", learner_slots=0, others=(M.OtherSource(agent="b"),))
    with pytest.raises(ConfigError, match="keys must be ints"):
        M.SeatingEntry(name="x", learner_slots={"one": 1.0}, others=(M.OtherSource(agent="b"),))
    with pytest.raises(ConfigError, match="positive mass"):
        M.SeatingEntry(name="x", learner_slots={"1": 0.0}, others=(M.OtherSource(agent="b"),))
    with pytest.raises(ConfigError):
        M.SeatingEntry(name="x", fill="mixed")
    with pytest.raises(ConfigError, match="positive total w"):
        M.SeatingEntry(name="x", learner_slots=1, others=(M.OtherSource(agent="b", w=0.0),))
    with pytest.raises(ConfigError):
        M.SeatingEntry(name="x", families=())
    with pytest.raises(ConfigError):
        M.SeatingEntry(name="x", weight=-0.1)
    # a valid mixture passes
    M.validate_seating([M.SeatingEntry(name="mirror", weight=0.8),
                        M.SeatingEntry(name="planner", learner_slots=1,
                                       others=(M.OtherSource(agent="bot:planner"),))])
    M.validate_seating(None)

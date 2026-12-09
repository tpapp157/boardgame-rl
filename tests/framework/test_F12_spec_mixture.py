"""F12: spec mixture frequencies, schedules and
seed-stream isolation, through the self-play stage's own token builder."""

import numpy as np
import pytest

from bgrl.core.config import RunClocks, Schedule, apply_overrides
from bgrl.core.game import load_game
from bgrl.core.mixture import SpecEntry
from bgrl.core.rng import GameSeeds, derive_key
from bgrl.runtime.config import RunConfig
from bgrl.runtime.mixture import SpecMixture
from bgrl.runtime.selfplay import make_token

GOOF = load_game("bgrl.games.goofspiel:GOOFSPIEL")
# chi-square critical values at p = 0.001 by degrees of freedom
CHI2_001 = {1: 10.83, 2: 13.82, 3: 16.27}


def _tokens(cfg, n, clocks=RunClocks()):
    mix = SpecMixture.from_config(cfg.selfplay.specs, GOOF)
    return [make_token(GOOF, mix, cfg, None, clocks, "f12", 3, i, "f12/0") for i in range(n)]


def _cfg(specs):
    import json
    return apply_overrides(RunConfig(), [f"selfplay.specs={json.dumps(specs)}"])


def test_frequencies_match_resolved_weights():
    cfg = _cfg([{"family": "a", "gen": "small", "weight": 1},
                {"family": "b", "gen": "default", "weight": 2},
                {"family": "c", "gen": "default", "weight": 5, "params": {"num_players": 4}}])
    n = 20_000
    toks = _tokens(cfg, n)
    fams = [t["family"] for t in toks]
    w = SpecMixture.from_config(cfg.selfplay.specs, GOOF).weights_at(RunClocks())
    obs = np.array([fams.count(f) for f in w], np.float64)
    exp = np.array([w[f] * n for f in w])
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    assert chi2 < CHI2_001[len(w) - 1], (chi2, obs, exp)
    # the family's generator produced the spec
    for t in toks[:200]:
        if t["family"] == "a":
            assert t["spec"] == {"num_players": 2, "n_cards": 4} and t["gen"] == "small"
        elif t["family"] == "c":
            assert t["spec"]["num_players"] == 4


def test_schedule_interpolates_and_holds():
    sched = Schedule(clock="cycle", at=(0, 4, 8), value=(0.0, 2.0, 6.0))
    es = [SpecEntry(family="a", gen="small", weight_schedule=sched),
          SpecEntry(family="b", gen="small", weight=2.0)]
    m = SpecMixture.from_config(es, GOOF)
    for cyc, wa in ((0, 0.0), (2, 1.0), (4, 2.0), (6, 4.0), (8, 6.0), (100, 6.0)):
        assert m.weights_at(RunClocks(cycle=cyc))["a"] == pytest.approx(wa / (wa + 2.0))
    # clock 0: weight 0 -> never drawn
    cfg = apply_overrides(RunConfig(), [])
    mix = m
    toks = [make_token(GOOF, mix, cfg, None, RunClocks(cycle=0), "f12", 0, i, "x/0")
            for i in range(300)]
    assert {t["family"] for t in toks} == {"b"}


def test_mixture_change_leaves_engine_and_action_streams():
    a = _tokens(_cfg([{"family": "a", "gen": "small", "weight": 1}]), 40)
    b = _tokens(_cfg([{"family": "x", "gen": "default", "weight": 1},
                      {"family": "y", "gen": "small", "weight": 3}]), 40)
    for ta, tb in zip(a, b):
        assert ta["game_idx"] == tb["game_idx"] and ta["seeds_key"] == tb["seeds_key"]
        sa, sb = GameSeeds.from_key(ta["seeds_key"]), GameSeeds.from_key(tb["seeds_key"])
        assert sa.engine == sb.engine
        for p in ("action", "opening", "sym", "bootstrap"):
            assert (sa.gen(p).integers(0, 2**62, 4) == sb.gen(p).integers(0, 2**62, 4)).all()
    # the spec stream is the game's own purpose: identical across mixtures too
    k = a[5]["seeds_key"]
    assert (np.random.Generator(np.random.PCG64(derive_key(k, "spec"))).random(3)
            == np.random.Generator(np.random.PCG64(derive_key(b[5]["seeds_key"], "spec")))
            .random(3)).all()

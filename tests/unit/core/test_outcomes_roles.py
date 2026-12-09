"""outcome='coop', GameModule.decision_cap, per-phase timers, game roles and
the mini-eval score intervals."""

import dataclasses

import numpy as np
import pytest

from bgrl.core.agents import NNAgent, SeatAssignment
from bgrl.core.config import PlayConfig
from bgrl.core.errors import ConfigError, EngineError
from bgrl.core.game import GameModule, StreamSpec, check_returns
from bgrl.core.metrics import PERF
from bgrl.core.play import play_game, run_sync, uniform_forward_for
from bgrl.core.rng import GameSeeds
from bgrl.eval import ledger as L
from bgrl.eval import mini, stats
from bgrl.eval import tournament as T
from bgrl.runtime.report import mini_eval_line
from bgrl.runtime.selfplay import add_phase_timers
from bgrl.testing.conformance import KitConfig, _role_perm, check_t11
from tests.fixtures.coopgame import DUO, SOLO, CoopEncoder, new_state
from tests.fixtures.tictactoe import TICTACTOE


def play(gm, n, i=0, cfg=None):
    seats = SeatAssignment.mirror(NNAgent(gm, "m"), n)
    gen = play_game(gm, {"num_players": n}, "default", GameSeeds.for_game("t", 0, i), seats,
                    cfg or PlayConfig(), context=0, game_idx=i, bootstrap_model="m")
    return run_sync([gen], uniform_forward_for(gm))[0]


# ---------------------------------------------------------------- coop outcome
def test_coop_module_validation():
    assert SOLO.outcome == "coop" and SOLO.stream(SOLO.primary_stream).kind == "real"
    with pytest.raises(ConfigError, match="outcome='coop'"):
        dataclasses.replace(SOLO, outcome="ffa")             # real primary needs coop
    with pytest.raises(NotImplementedError, match="teams"):
        dataclasses.replace(DUO, outcome="teams")


def test_coop_returns_are_shared():
    check_returns(DUO, {"win": np.ones(2), "score": np.full(2, 6.0)}, 2)
    check_returns(DUO, {"win": np.zeros(2), "score": np.zeros(2)}, 2)   # a team LOSS
    with pytest.raises(EngineError, match="shares one result"):
        check_returns(DUO, {"win": np.array([1.0, 0.0]), "score": np.full(2, 6.0)}, 2)
    check_returns(SOLO, {"score": np.array([3.0]), "win": np.array([0.0])}, 1)


@pytest.mark.parametrize("gm,n", [(SOLO, 1), (DUO, 2)])
def test_coop_games_play_end_to_end(gm, n):
    rec = play(gm, n)
    m = rec["meta"]
    assert m["finished"] and not m["abandoned"]
    for s in gm.streams:
        v = np.asarray(rec["returns"][s.name])
        assert v.shape == (n,) and np.ptp(v) == 0


@pytest.mark.parametrize("gm", [SOLO, DUO])
def test_t11_coop_shared_return_check(gm):
    res = check_t11(gm, KitConfig(games=8, max_seconds=30))
    assert res.passed, res
    assert res.stats["outcome"] == "coop" and res.stats["terminals"] > 0


def test_unshared_coop_returns_abandon_the_game():
    class Bad(type(new_state({"num_players": 2}, 0))):
        def returns(self):
            r = super().returns()
            if r is not None:
                r["score"] = np.arange(self.num_players, dtype=float)
            return r

    def bad_new(spec, seed, cfg=None):
        s = new_state(spec, seed, cfg)
        s.__class__ = Bad
        return s

    gm = dataclasses.replace(DUO, new_state=bad_new)
    # the play loop's check_returns catches it at the terminal state
    rec = play(gm, 2)
    assert rec["meta"]["abandoned"]
    assert "shares one result" in rec["meta"]["error"]["message"]


# ---------------------------------------------------------------- decision_cap / timers
def test_decision_cap_is_a_hard_error():
    gm = dataclasses.replace(SOLO, decision_cap=lambda spec: 2)
    rec = play(gm, 1)
    assert rec["meta"]["abandoned"]
    assert "decision_cap=2" in rec["meta"]["error"]["message"]
    # the run-level max_decisions still TRUNCATES (not an error)
    rec2 = play(SOLO, 1, cfg=PlayConfig(max_decisions=2))
    assert rec2["meta"]["truncated"] and rec2["meta"]["truncation_reason"] == "decision_cap"


def test_per_phase_timers():
    PERF.reset()
    play(SOLO, 1)
    snap = PERF.snapshot()
    assert snap["encode@pick"]["calls"] >= 4 and snap["apply@pick"]["calls"] == 4
    assert snap["cells@pick"]["calls"] >= 4
    per = add_phase_timers({"pick": {"decisions_frac": 1.0}}, PERF)
    assert {"encode_ms", "cells_ms", "apply_ms", "decisions_frac"} <= set(per["pick"])


# ---------------------------------------------------------------- roles
ROLED = dataclasses.replace(TICTACTOE, role_of=lambda spec, seat: "x" if seat == 0 else "o")


def test_roles():
    assert TICTACTOE.roles({}) is None
    assert ROLED.roles({}) == ["x", "o"]
    with pytest.raises(ConfigError, match="role_of"):
        dataclasses.replace(TICTACTOE, role_of="x")
    bad = dataclasses.replace(TICTACTOE, role_of=lambda spec, seat: "")
    with pytest.raises(ConfigError, match="non-empty str"):
        bad.roles({})


def test_role_perm_moves_seats_within_a_role_only():
    rng = np.random.default_rng(0)
    roles = ["hider", "seeker", "seeker", "seeker"]
    for _ in range(20):
        p = _role_perm(rng, 4, roles)
        assert sorted(p) == [0, 1, 2, 3] and p[0] == 0
        assert [roles[x] for x in p] == roles
    assert sorted(_role_perm(rng, 3, None)) == [0, 1, 2]


def row(i, slots, win):
    return L.make_row(study="s", game="g", game_idx=i, slots=slots,
                      returns={"win": win}, finished=True)


def test_ledger_keeps_roles_and_summary_splits_by_role():
    rows = []
    for i in range(6):
        a, b = ("A", "B") if i % 2 == 0 else ("B", "A")
        rows.append(row(i, [{"seat": 0, "entrant": a, "role": "x"},
                            {"seat": 1, "entrant": b, "role": "o"}], [1.0, 0.0]))
    assert rows[0]["slots"][0]["role"] == "x"
    assert "role" not in row(9, [{"seat": 0, "entrant": "A"}, {"seat": 1, "entrant": "B"}],
                             [1.0, 0.0])["slots"][0]
    s = T.summarize(rows)
    br = s["by_role"]
    assert br["default|2p|x|A"]["mean"] == 1.0 and br["default|2p|o|A"]["mean"] == 0.0
    assert br["default|2p|x|A"]["n"] == 3
    assert "by game role" in T.format_report(s)
    assert s["by_agent"]["default|2p|A"]["lo"] is not None


# ---------------------------------------------------------------- intervals / mini-eval
def test_wilson_interval():
    lo, hi = stats.wilson(0.5, 32)
    assert 0.32 < lo < 0.35 and 0.65 < hi < 0.68
    lo, hi = stats.wilson(1.0, 8)
    assert hi == 1.0 and 0.6 < lo < 0.7
    assert stats.wilson(0.3, 0) == (0.0, 1.0)
    m, lo, hi, n = stats.mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and lo < 2.0 < hi and n == 3
    assert stats.mean_ci([]) == (None, None, None, 0)


def test_mini_scores_and_report_lines():
    rows = [row(i, [{"seat": 0, "entrant": "run/2"}], [float(i % 2)]) for i in range(10)]
    rows += [row(10 + i, [{"seat": 0, "entrant": "run/1"}], [0.0]) for i in range(4)]
    sc = mini._scores(rows, "win")
    assert sc["run/2"]["mean"] == 0.5 and sc["run/2"]["n"] == 10 and sc["run/1"]["n"] == 4
    line = mini_eval_line({"latest": "run/2", "prev": "run/1", "scores": sc, "primary": "win",
                           "vs_prev": {"diff": 0.5, "n": 10}})
    assert "mean win 0.5" in line and "vs prev +0.5" in line and "run/1" in line
    ev = {"latest": "L", "prev": "P", "anchor": "bot:random",
          "ratings": {"L": {"elo": 100.0, "lo": 50.0, "hi": 150.0}},
          "vs_prev": {"score": 0.56, "score_lo": 0.39, "score_hi": 0.72, "n": 32,
                      "elo": 40.0, "lo": -60.0, "hi": 160.0},
          "vs": {"bot:random": {"score": 0.62, "score_lo": 0.45, "score_hi": 0.77, "n": 32}}}
    line = mini_eval_line(ev)
    assert "score 0.56 [0.39, 0.72] (32)" in line
    assert "vs bot:random 0.62 [0.45, 0.77] (32)" in line
    # events without an interval print too
    assert "vs B 0.62 (16)" in mini_eval_line({"latest": "L", "vs": {"B": {"score": 0.62,
                                                                          "n": 16}}})


def test_mini_vs_carries_wilson_interval():
    rows = [row(i, [{"seat": 0, "entrant": "L"}, {"seat": 1, "entrant": "B"}],
                [1.0, 0.0] if i % 4 else [0.0, 1.0]) for i in range(32)]
    v = mini._vs(rows, "L", "B", "win")
    assert v["n"] == 32 and v["score_lo"] < v["score"] < v["score_hi"]


def test_mini_plan_coop_tables_are_single_entrant():
    class Cfg:
        game = None

        class eval:
            families = None
            games_per_cell = 2

    plan = mini.build_plan(DUO, Cfg, 3, "run/2", ["run/1"])
    comps = {tuple(sorted(c["composition"].items())) for c in plan.cells}
    assert comps and all(len(c) == 1 for c in comps)


def test_ffa_still_requires_a_prob_primary():
    with pytest.raises(ConfigError, match="kind 'prob'"):
        GameModule(name="x", max_seats=2, outcome="ffa",
                   streams=(StreamSpec("score", "real"),), primary_stream="score",
                   phases=("p",), hidden_info=False, encoder=CoopEncoder(),
                   new_state=new_state)

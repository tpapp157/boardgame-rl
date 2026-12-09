"""The built-in planning bots greedy1 and minimax_k."""

import dataclasses

import numpy as np
import pytest

from bgrl.core.agents import Greedy1, Minimax, RandomBot, SeatAssignment, make_agent
from bgrl.core.config import PlayConfig
from bgrl.core.errors import ConfigError
from bgrl.core.play import play_game, run_sync, uniform_forward_for
from bgrl.core.rng import GameSeeds
from bgrl.games import goofspiel as gs
from bgrl.games.goofspiel import GOOFSPIEL
from fixtures.tictactoe import TICTACTOE, TTTState


def scripted_goofspiel():
    """2p, K=4, round 2 of 4. Seat 0 has bid 3 (pending, hidden) and holds 2;
    seat 1 holds {1, 4} and is to move. Bidding 4 takes the prize-4 round
    whatever seat 0 bid, and wins the game 4 : 3; bidding 1 loses it."""
    s = gs.new_state({"num_players": 2, "n_cards": 4}, 0)
    s.round, s.prizes, s.points = 2, [1, 2, 4, 3], [0, 0]
    s.hands, s.pending, s.current_player = [[2], [1, 4]], [3], 1
    s.history = [(1, (1, 1), -1), (2, (4, 2), -1)]   # nobody scored (bookkeeping only)
    return s


def test_make_agent_ids():
    g = make_agent(GOOFSPIEL, "bot:greedy1")
    assert isinstance(g, Greedy1) and g.id == "bot:greedy1" and g.planning
    m = make_agent(TICTACTOE, "bot:minimax_3")
    assert isinstance(m, Minimax) and m.k == 3 and m.id == "bot:minimax_3"
    assert m.planning and m.cost == "slow"


def test_greedy1_goofspiel():
    s = scripted_goofspiel()
    g = make_agent(GOOFSPIEL, "bot:greedy1")
    for seed in range(20):
        assert g(s, np.random.default_rng(seed)) == 4


def test_greedy1_hidden_uses_resample():
    s = scripted_goofspiel()
    calls = {"resample": 0, "raw_clone": 0}
    inside = [False]
    orig_resample, orig_clone = s.resample_hidden, s.clone

    def resample(p, rng):
        calls["resample"] += 1
        inside[0] = True
        try:
            return orig_resample(p, rng)
        finally:
            inside[0] = False

    def clone():
        if not inside[0]:
            calls["raw_clone"] += 1
        return orig_clone()

    s.resample_hidden, s.clone = resample, clone
    g = Greedy1(GOOFSPIEL)
    for i in range(3):
        g(s, np.random.default_rng(i))
        assert calls == {"resample": i + 1, "raw_clone": 0}


def _bare_clone(cls, s):
    c = cls.__new__(cls)
    c.board, c.current_player, c.turn = list(s.board), s.current_player, s.turn
    return c


def test_greedy1_needs_heuristic():
    body = {k: v for k, v in vars(TTTState).items() if k != "heuristic_value"}
    Bare = type("Bare", (), body)
    s = Bare()
    s.clone = lambda: _bare_clone(Bare, s)
    with pytest.raises(ConfigError, match="heuristic_value"):
        Greedy1(TICTACTOE)(s, np.random.default_rng(0))


def test_greedy1_takes_a_win():
    s = TTTState()
    for m in (0, 3, 1, 4):             # X threatens 2
        s.apply(m)
    assert Greedy1(TICTACTOE)(s, np.random.default_rng(0)) == 2


def test_minimax_refusals():
    with pytest.raises(ConfigError, match="hidden_info"):
        make_agent(dataclasses.replace(TICTACTOE, hidden_info=True), "bot:minimax_2")
    with pytest.raises(ConfigError, match="2-seat"):
        make_agent(dataclasses.replace(TICTACTOE, max_seats=3), "bot:minimax_2")
    with pytest.raises(ConfigError, match="2-seat"):
        make_agent(GOOFSPIEL, "bot:minimax_2")
    chance = dataclasses.replace(TICTACTOE, has_chance=True)
    m = make_agent(chance, "bot:minimax_2")          # refusal needs the state
    with pytest.raises(ConfigError, match="chance_outcomes"):
        m(TTTState(), np.random.default_rng(0))


def test_minimax_blocks_and_wins():
    s = TTTState()
    for m in (0, 4, 1):                # X threatens 2; O must block
        s.apply(m)
    assert make_agent(TICTACTOE, "bot:minimax_2")(s, np.random.default_rng(0)) == 2
    s = TTTState()
    for m in (0, 3, 1, 4):
        s.apply(m)
    assert make_agent(TICTACTOE, "bot:minimax_1")(s, np.random.default_rng(0)) == 2


def _minimax_vs_random(n):
    mm = make_agent(TICTACTOE, "bot:minimax_9")
    gens = []
    for i in range(n):
        agents = (mm, RandomBot()) if i % 2 == 0 else (RandomBot(), mm)
        seats = SeatAssignment(agents=agents, learner_seats=frozenset())
        gens.append(play_game(TICTACTOE, {}, "default", GameSeeds.for_game("ttt", 0, i),
                              seats, PlayConfig(), game_idx=i))
    recs = run_sync(gens, uniform_forward_for(TICTACTOE))
    for i, r in enumerate(recs):
        assert r["meta"]["finished"], r["meta"]
        assert r["returns"]["win"][i % 2] >= 0.5, (i, r["moves"])


def test_minimax_tictactoe_quick():
    _minimax_vs_random(30)


@pytest.mark.slow
def test_minimax_tictactoe():
    _minimax_vs_random(200)          # ~20 s: full-depth search from the empty board

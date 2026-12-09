"""The PettingZoo-AEC-shaped script wrapper."""

import inspect

import numpy as np
import pytest

from bgrl.core.errors import AgentError
from bgrl.core.policy import observe
from bgrl.games.goofspiel import GOOFSPIEL
from bgrl.games.kuhn import KUHN2 as KUHN
from bgrl.play import aec
from bgrl.play.aec import AECEnv, head_offsets

SPEC = {"num_players": 2, "n_cards": 4}


def _random_game(env, rng, seed):
    env.reset(seed=seed)
    final = {}
    steps = 0
    for agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()
        if term or trunc:
            final[agent] = (reward, info)
            env.step(None)
            continue
        mask = obs["action_mask"]
        assert mask.dtype == np.int8 and mask.sum() >= 1
        env.step(int(rng.choice(np.flatnonzero(mask))))
        steps += 1
    return final, steps


def test_aec_random_loop_50_goofspiel_games_constant_sum():
    env = AECEnv(GOOFSPIEL, SPEC)
    rng = np.random.default_rng(7)
    for g in range(50):
        final, steps = _random_game(env, rng, seed=g)
        assert set(final) == set(env.possible_agents) and steps > 0
        rewards = [final[a][0] for a in env.possible_agents]
        assert sum(rewards) == pytest.approx(1.0)          # ffa: primary stream sums to 1
        info = final["player_0"][1]
        assert set(info["returns"]) == {"win", "margin"}   # other streams in info
        assert info["returns"]["win"] == pytest.approx(rewards)
        assert env.agents == [] and env.agent_selection is None


def test_aec_action_space_is_flat_cells_with_head_offsets():
    env = AECEnv(GOOFSPIEL, SPEC)
    env.reset(seed=3)
    a = env.agent_selection
    seat = env.possible_agents.index(a)
    o = observe(GOOFSPIEL, env.state, seat)
    off = head_offsets(GOOFSPIEL, o.sizes)
    mask = env.observe(a)["action_mask"]
    assert mask.size == off[-1]
    expect = sorted(off[int(h)] + int(f) for h, f in zip(o.cell_head, o.cell_flat))
    assert list(np.flatnonzero(mask)) == expect
    for k, v in o.enc.items():
        assert np.array_equal(env.observe(a)["tensor"][k], v)
    other = [x for x in env.possible_agents if x != a][0]
    assert env.observe(other)["action_mask"].sum() == 0     # not to move
    bad = int(np.flatnonzero(mask == 0)[0]) if (mask == 0).any() else mask.size
    with pytest.raises(AgentError):
        env.step(bad)


def test_aec_other_game_and_reset_options():
    env = AECEnv(KUHN)
    rng = np.random.default_rng(0)
    for g in range(10):
        final, _ = _random_game(env, rng, seed=g)
        assert sum(r for r, _ in final.values()) == pytest.approx(1.0)
    env = AECEnv(GOOFSPIEL, SPEC)
    env.reset(seed=1, options={"spec": {"num_players": 3, "n_cards": 3}})
    assert env.possible_agents == ["player_0", "player_1", "player_2"]


def test_aec_truncation_reward_zero():
    env = AECEnv(GOOFSPIEL, SPEC, max_decisions=3)
    final, steps = _random_game(env, np.random.default_rng(1), seed=0)
    assert steps == 3
    assert all(r == 0.0 for r, _ in final.values())
    assert all(i.get("truncated") for _, i in final.values())


def test_aec_is_not_the_training_path_and_has_no_gymnasium():
    assert "NOT THE TRAINING PATH" in aec.__doc__
    src = inspect.getsource(aec)
    assert "import gymnasium" not in src and "import pettingzoo" not in src

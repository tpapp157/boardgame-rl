"""Tournament fast parts: token expansion (CRN keys), dispatch windows, the
actor's rotation-salted action stream, summary; no processes."""

import pytest

from bgrl.core.errors import ConfigError
from bgrl.core.rng import GameSeeds
from bgrl.eval import design, tournament as T
from bgrl.runtime.actor import _game_seeds


def _plan():
    comp = {"bot:a": 2, "bot:b": 1}
    return design.plan(list(comp), [], {"f": [{"num_players": 3}, {"num_players": 3, "x": 1}]},
                       2, table_sizes=(), study="s", compositions=[comp])


def test_expand_crn_keys():
    plan = _plan()
    tasks = T.expand(plan, T.TournamentConfig(opening_plies=2, turn_cap=7))
    assert len(tasks) == plan.n_games == 2 * 2 * 3
    assert [t.game_idx for t in tasks] == list(range(len(tasks)))
    for t in tasks:
        assert list(t.seed_key) == plan.cells[t.cell]["seed_key"] + [t.game_in_cell]
        assert t.token["seeds_key"] == list(t.seed_key)
        assert t.token["limits"]["turn_cap"] == 7 and t.token["opening_plies"] == 2
        assert t.token["temperature"]["greedy"] is True
        assert t.token["seating"]["agents"] == list(t.seats)


def test_rotation_salt_only_changes_action_stream():
    tok = {"seeds_key": [1, 2, 3]}
    a = _game_seeds(tok)
    b = _game_seeds({**tok, "action_salt": 1})
    c = _game_seeds({**tok, "action_salt": 2})
    ref = GameSeeds.from_key([1, 2, 3])
    assert a.engine == ref.engine == b.engine
    assert a.gen("action").integers(1 << 30) == ref.gen("action").integers(1 << 30)
    assert a.gen("opening").integers(1 << 30) == b.gen("opening").integers(1 << 30)
    draws = {g.gen("action").integers(1 << 30) for g in (a, b, c)}
    assert len(draws) == 3


def test_dispatch_windows_respect_capacity():
    ids = [f"r/{i}" for i in range(6)] + ["bot:x"]
    ents = {i: T.Entrant(i, "bot" if i.startswith("bot") else "run", path="p") for i in ids}
    comps = [{f"r/{i}": 1, f"r/{i + 1}": 1} for i in range(5)] + [{"r/0": 1, "bot:x": 1}]
    plan = design.plan(ids, [], {"f": [{}]}, 1, table_sizes=(), study="w", compositions=comps)
    tasks = T.expand(plan, T.TournamentConfig())
    wins = T.dispatch_windows(tasks, ents, 3)
    assert sum(len(ts) for _m, ts in wins) == len(tasks)
    for models, ts in wins:
        assert len(models) <= 3
        assert all(set(t.models(ents)) <= set(models) for t in ts)
    with pytest.raises(ConfigError, match="max_resident_models"):
        T.dispatch_windows(tasks, ents, 1)


def test_block_order_covers_all_groups():
    keys = [("a", "b"), ("c",), (), ("a", "c"), ("b", "c", "d")]
    out = T.block_order_groups(keys, 2)
    assert sorted(out) == sorted(keys) and out[0] == ()
    assert T.window_span(T.dispatch_order(keys, 2), 2) <= T.window_span(keys, 2)


def test_summarize_and_duplicate_key():
    rows = [{"spec_family": "f", "num_players": 2, "finished": True, "duplicate_of": None,
             "returns": {"win": [1.0, 0.0]},
             "slots": [{"seat": 0, "entrant": "A"}, {"seat": 1, "entrant": "B"}]},
            {"spec_family": "f", "num_players": 2, "finished": False, "duplicate_of": None,
             "returns": {"win": [0.0, 0.0]},
             "slots": [{"seat": 0, "entrant": "B"}, {"seat": 1, "entrant": "A"}]}]
    s = T.summarize(rows)
    assert s["truncated"] == 1 and s["by_agent"]["f|2p|A"] == {"mean": 1.0, "n": 1,
                                                               "lo": 1.0, "hi": 1.0}

    class Det:
        has_chance, hidden_info = False, False

    class Seeded:
        has_chance, hidden_info = False, True

    assert T.duplicate_key(Det, {}, ["A", "B"], "h", 1) == T.duplicate_key(Det, {}, ["A", "B"],
                                                                             "h", 2)
    assert T.duplicate_key(Seeded, {}, ["A", "B"], "h", 1) != T.duplicate_key(
        Seeded, {}, ["A", "B"], "h", 2)


def test_config_refusals():
    with pytest.raises(ConfigError):
        T.TournamentConfig(device="tpu")
    with pytest.raises(ConfigError):
        T.TournamentConfig(truncated_as="loss")

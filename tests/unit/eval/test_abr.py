"""ABR (approximate best response) unit tests: overrides, plan, result aggregation, refusals.
The end-to-end job is tests/integration/test_abr_toy.py (slow)."""

import json

import numpy as np
import pytest

from bgrl.core.config import apply_overrides
from bgrl.core.errors import ConfigError
from bgrl.core.game import StreamSpec
from bgrl.eval import abr
from bgrl.runtime.config import RunConfig

WIN = (StreamSpec("win", "prob"), StreamSpec("chips", "real", scale=2.0))


def row(cell, g, seats, win, chips=None, *, finished=True, dup=None, n=2):
    return {"study": "abr_00000010", "cell": cell, "game_in_cell": g, "num_players": n,
            "slots": [{"seat": i, "entrant": e} for i, e in enumerate(seats)],
            "returns": {"win": list(win), "chips": list(chips or [0.0] * n)},
            "finished": finished, "duplicate_of": dup}


def test_abr_sets_turn_target_config_into_exploiter_config():
    base = RunConfig()
    cfg = apply_overrides(base, abr.abr_sets(base, "main/40") + ["learner.lr=0.01"])
    (entry,) = cfg.selfplay.seating
    assert entry.name == "abr" and entry.learner_slots == 1
    assert [o.agent for o in entry.others] == ["main/40"]
    assert all(dict(r)["alpha"] == 0.0 for r in cfg.learner.refs)
    assert cfg.learner.prox["mode"] == "off" and cfg.learner.prox["coef"] == 0.0
    assert cfg.eval.enabled is False and cfg.learner.lr == 0.01
    assert cfg.model == base.model                       # architecture untouched


def test_run_ids_and_config_refusals(tmp_path):
    assert abr.exploiter_run_id("main/40") == "abr_main_40"
    assert abr.exploiter_run_id("main/40", warm=True) == "abr_main_40_warm"
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ConfigError):
            abr.AbrConfig(cycles=bad)
    with pytest.raises(ConfigError, match="not a checkpoint id"):
        abr.resolve_target("bot:random", tmp_path)
    with pytest.raises(ConfigError, match="run-id"):
        abr.run_series("main", "all", abr.AbrConfig(cycles=1, run_id="x"), runs_root=tmp_path)


def test_plan_seats_exploiter_once_per_table_size():
    specs = {"a": [{"num_players": 2}, {"num_players": 3}], "b": [{"num_players": 3}]}
    p = abr.build_plan("x/5", "t/1", specs, 4, study="abr_00000005")
    comps = sorted((c["num_players"], c["spec_family"], json.dumps(c["composition"],
                                                                  sort_keys=True))
                   for c in p.cells)
    assert comps == [(2, "a", '{"t/1": 1, "x/5": 1}'), (3, "a", '{"t/1": 2, "x/5": 1}'),
                     (3, "b", '{"t/1": 2, "x/5": 1}')]
    for c in p.cells:
        assert c["games_per_cell"] == 4
        assert all(r.count("x/5") == 1 for r in c["rotations"])
    assert len(abr.build_plan("x/5", "t/1", specs, 4, study="s", families=["b"]).cells) == 1


def test_exploiter_result_mean_ci_truncation_and_duplicates():
    rows = []
    for g in range(40):                      # exploiter wins 3 of 4 games, both seats
        w = 1.0 if g % 4 else 0.0
        rows.append(row(0, g, ["x/5", "t/1"], [w, 1 - w], [2 * w - 1, 1 - 2 * w]))
        rows.append(row(0, g, ["t/1", "x/5"], [1 - w, w], [1 - 2 * w, 2 * w - 1]))
    rows.append(row(0, 99, ["x/5", "t/1"], [1.0, 0.0], dup=3))                # dropped
    rows.append(row(0, 98, ["x/5", "t/1"], [1.0, 0.0], finished=False))      # truncated
    rows.append(row(0, 97, ["x/5", "x/5"], [1.0, 0.0]))                       # not ABR seating
    res = abr.exploiter_result(rows, "x/5", streams=WIN, primary_stream="win", n_boot=300)
    r2 = res["2"]
    assert r2["games"] == 81 and r2["truncated"] == 1
    assert r2["primary"]["mean"] == pytest.approx((60 + 0.5) / 81)
    assert r2["primary"]["lo"] < r2["primary"]["mean"] < r2["primary"]["hi"]
    assert r2["fair"] == 0.5 and r2["excess"] == pytest.approx(r2["primary"]["mean"] - 0.5)
    assert r2["streams"]["chips"] == pytest.approx((2 * 60 - 80) / 81)   # truncated: mean 0
    assert r2["elo"]["elo"] > 0
    ex = abr.exploiter_result(rows, "x/5", streams=WIN, primary_stream="win",
                              truncated_as="exclude", n_boot=50)
    assert ex["2"]["games"] == 80 and ex["2"]["primary"]["mean"] == pytest.approx(0.75)
    with pytest.raises(ConfigError):
        abr.exploiter_result(rows, "x/5", streams=WIN, primary_stream="win", truncated_as="x")


def test_exploiter_result_three_players_and_ci_clusters():
    rows = [row(0, g, ["t/1", "x/5", "t/1"], [0.0, 1.0, 0.0], n=3) for g in range(5)]
    rows += [row(0, g, ["x/5", "t/1", "t/1"], [0.0, 0.0, 1.0], n=3) for g in range(5)]
    res = abr.exploiter_result(rows, "x/5", streams=WIN, primary_stream="win", n_boot=100)
    r3 = res["3"]
    assert r3["primary"]["mean"] == pytest.approx(0.5) and r3["fair"] == pytest.approx(1 / 3)
    assert "elo" not in r3
    # every game_in_cell cluster has mean 0.5 -> the cluster bootstrap CI is degenerate
    assert r3["primary"]["lo"] == pytest.approx(0.5) and r3["primary"]["hi"] == pytest.approx(0.5)
    assert abr._headline(res)["num_players"] == 3


def _fake_ckpt(root, run, step):
    d = root / run / "archive" / f"{step:08d}"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"step": step, "weights_hash": f"h{step}"}))


def test_series_targets(tmp_path):
    for s in (0, 10, 20):
        _fake_ckpt(tmp_path, "main", s)
    assert abr.series_targets("main", "all", tmp_path) == ["main/0", "main/10", "main/20"]
    assert abr.series_targets("main/20", "20,10", tmp_path) == ["main/20", "main/10"]
    with pytest.raises(ConfigError, match="no checkpoint at steps"):
        abr.series_targets("main", "5", tmp_path)
    with pytest.raises(ConfigError, match="integers"):
        abr.series_targets("main", "x", tmp_path)


def test_existing_non_abr_run_is_refused(tmp_path):
    _fake_ckpt(tmp_path, "main", 10)
    (tmp_path / "main" / "state.json").write_text(json.dumps({"game": "bgrl.games.kuhn:KUHN2"}))
    other = tmp_path / "abr_main_10"
    other.mkdir()
    (other / "state.json").write_text(json.dumps(
        {"run_id": "abr_main_10", "game": "bgrl.games.kuhn:KUHN2", "schema_hash": "s"}))
    with pytest.raises(ConfigError, match="not an ABR run"):
        abr.train_exploiter("main/10", abr.AbrConfig(cycles=1), runs_root=tmp_path)


def test_study_name_changes_with_how_games_are_played():
    from bgrl.core.config import PlayConfig
    from bgrl.eval.tournament import TournamentConfig
    specs = {"default": [{"num_players": 2}]}
    samp = TournamentConfig(play=PlayConfig(temperature=1.0, greedy=False, bootstrap="none"))
    greedy = TournamentConfig(play=PlayConfig(greedy=True, bootstrap="none"))
    c = abr.AbrConfig(cycles=1, games=10)
    a = abr.study_name(10, "t/1", specs, c, samp)
    assert a.startswith("abr_00000010_") and a == abr.study_name(10, "t/1", specs, c, samp)
    assert a != abr.study_name(10, "t/1", specs, c, greedy)
    assert a != abr.study_name(10, "t/1", specs, abr.AbrConfig(cycles=1, games=20), samp)
    assert a != abr.study_name(10, "t/2", specs, c, samp)


def test_ci_helper_edge_cases():
    lo, hi = abr._ci(np.asarray([]), np.asarray([]), 10, 0)
    assert np.isnan(lo) and np.isnan(hi)
    assert abr._ci(np.asarray([0.2, 0.4]), np.asarray(["a", "a"]), 10, 0) == (
        pytest.approx(0.3), pytest.approx(0.3))

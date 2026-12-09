"""Cross-seed matrix (matched steps, full design, JPC-style gap
with a cluster bootstrap CI, 'cross_seed' eval event)."""

import json
import types

import numpy as np
import pytest

from bgrl.core import metrics
from bgrl.core.errors import ConfigError
from bgrl.eval import crossseed as X
from bgrl.eval import design
from bgrl.eval import ledger as L

IDS = ["rA/100", "rB/100", "rC/120"]


def _ledger(ids, n, games, boost, seed=0, study="xs"):
    """Rows of the full cross-seed design; the winner is drawn with seat
    weight 1 + boost * (other seats of the same run)."""
    rng = np.random.default_rng(seed)
    specs = {"default": [{"num_players": n}]}
    plan = X.build_plan(ids, specs, games, study=study, table_sizes=(n,))
    rows, gidx = [], 0
    for cell in plan.cells:
        for g in range(cell["games_per_cell"]):
            for r, seats in enumerate(cell["rotations"]):
                runs = [X.group_of(e) for e in seats]
                w = np.array([1.0 + boost * (runs.count(x) - 1) for x in runs])
                win = np.zeros(n)
                win[rng.choice(n, p=w / w.sum())] = 1.0
                rows.append(L.make_row(
                    study=study, game="g:G", game_idx=gidx, cell=cell["cell"], rotation=r,
                    slots=[{"seat": s, "entrant": e} for s, e in enumerate(seats)],
                    returns={"win": win.tolist()}, finished=True,
                    seed_key=cell["seed_key"] + [g], game_in_cell=g))
                gidx += 1
    return plan, rows


def test_planted_diagonal_advantage_ci_excludes_zero():
    _, rows = _ledger(IDS, 3, 60, boost=1.0, seed=1)
    res = X.analyze(rows, n_boot=400, seed=0)["3p"]
    assert res["runs"] == ["rA", "rB", "rC"]
    assert res["gap"] > 0 and res["lo"] > 0, res
    assert res["diag"] > res["offdiag"]
    print(X.format_report({"3p": res}))


def test_no_planted_advantage_ci_covers_zero():
    _, rows = _ledger(IDS, 3, 60, boost=0.0, seed=2)
    res = X.analyze(rows, n_boot=400, seed=0)["3p"]
    assert res["lo"] <= 0 <= res["hi"], res
    assert res["clusters"] == 9 * 60                    # rotations share a cluster


def test_two_player_constant_sum_gap_is_zero_matrix_shows_strength():
    rng = np.random.default_rng(0)
    plan = X.build_plan(IDS, {"d": [{"num_players": 2}]}, 40, study="h2h")
    strength = {"rA": 2.0, "rB": 1.0, "rC": 1.0}
    rows = []
    for cell in plan.cells:
        for g in range(cell["games_per_cell"]):
            for r, seats in enumerate(cell["rotations"]):
                w = np.array([strength[X.group_of(e)] for e in seats])
                win = np.zeros(2)
                win[rng.choice(2, p=w / w.sum())] = 1.0
                rows.append(L.make_row(study="h2h", game="g:G", game_idx=len(rows),
                                       cell=cell["cell"], rotation=r,
                                       slots=[{"seat": s, "entrant": e}
                                              for s, e in enumerate(seats)],
                                       returns={"win": win.tolist()}, finished=True,
                                       game_in_cell=g))
    res = X.analyze(rows, n_boot=100)["2p"]
    M = np.array([[np.nan if v is None else v for v in row] for row in res["matrix"]])
    assert np.allclose(np.diag(M), 0.0) and abs(res["gap"]) < 1e-12
    assert np.allclose(M, -M.T, equal_nan=True)
    assert M[0, 1] > 0.05 and M[0, 2] > 0.05          # rA beats both


def test_compositions_and_plan_are_full():
    comps = X.compositions(IDS, (2, 3))
    assert {json.dumps(c, sort_keys=True) for c in comps} >= {
        json.dumps({"rA/100": 2}), json.dumps({"rA/100": 1, "rB/100": 2}, sort_keys=True)}
    assert len(comps) == (3 + 3) + (3 + 6)
    plan = X.build_plan(IDS, {"d": [{"num_players": 2}, {"num_players": 3}]}, 2,
                        table_sizes=(2, 3))
    assert len(plan.cells) == len(comps)
    assert isinstance(plan, design.Plan) and set(plan.entrants) == set(IDS)
    with pytest.raises(ConfigError):
        X.build_plan(["rA/1"], {"d": [{}]}, 1)
    with pytest.raises(ConfigError):
        X.compositions(IDS, (1,))


def _ckpt(root, run, step, game="g:G"):
    d = root / run / "archive" / f"{step:08d}"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"game": game, "step": step}), encoding="utf-8")


def test_matched_entrants(tmp_path):
    for s in (100, 200, 300):
        _ckpt(tmp_path, "s1", s)
    for s in (150, 250):
        _ckpt(tmp_path, "s2", s)
    assert X.matched_entrants(["s1", "s2"], 200, tmp_path) == {"s1": "s1/200", "s2": "s2/150"}
    # default target: the newest step both reached (250) -> s1 nearest 200/300 tie -> lower
    assert X.matched_entrants(["s1", "s2"], None, tmp_path) == {"s1": "s1/200", "s2": "s2/250"}
    assert X.nearest_step([10, 30], 20) == 10
    with pytest.raises(ConfigError, match=">= 2 runs"):
        X.matched_entrants(["s1", "s1"], None, tmp_path)
    _ckpt(tmp_path, "other", 200, game="h:H")
    with pytest.raises(ConfigError, match="different games"):
        X.matched_entrants(["s1", "other"], 200, tmp_path)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ConfigError, match="without checkpoints"):
        X.matched_entrants(["s1", "empty"], 200, tmp_path)


def test_duplicates_and_truncation():
    _, rows = _ledger(IDS[:2], 3, 5, boost=0.0)
    trunc = dict(rows[0], finished=False, returns={"win": [1.0, 0.0, 0.0]})
    dup = dict(rows[1], duplicate_of=0)
    base = X.analyze(rows[2:], n_boot=0)["3p"]
    tie = X.analyze([trunc, dup] + rows[2:], n_boot=0)["3p"]
    exc = X.analyze([trunc, dup] + rows[2:], n_boot=0, truncated_as="exclude")["3p"]
    assert exc["games"] == base["games"] and exc["matrix"] == base["matrix"]
    assert tie["games"] == base["games"] + 1          # truncated tie kept (all-zero scores)
    with pytest.raises(ConfigError):
        X.analyze(rows, truncated_as="nope")


def test_run_cross_seed_logs_event(tmp_path, monkeypatch):
    for r in ("s1", "s2"):
        _ckpt(tmp_path / "runs", r, 100, game="bgrl.games.goofspiel:GOOFSPIEL")
    from bgrl.eval import tournament as T

    def fake_run_study(study, plan, cfg, *, game, eval_root, runs_root=None):
        rows = []
        for cell in plan.cells:
            for r, seats in enumerate(cell["rotations"]):
                n = len(seats)
                rows.append(L.make_row(study=study, game=game, game_idx=len(rows),
                                       cell=cell["cell"], rotation=r,
                                       slots=[{"seat": s, "entrant": e}
                                              for s, e in enumerate(seats)],
                                       returns={"win": [1.0 / n] * n}, finished=True,
                                       game_in_cell=0))
        path = tmp_path / "ledger.jsonl"
        L.Ledger(path).append(rows)
        return types.SimpleNamespace(ledger_path=path, played=len(rows), abandoned=0)

    monkeypatch.setattr(T, "run_study", fake_run_study)
    metrics.drain()
    ev = X.run_cross_seed(["s1", "s2"], game="bgrl.games.goofspiel:GOOFSPIEL",
                          runs_root=tmp_path / "runs", eval_root=tmp_path / "eval",
                          games_per_cell=1, table_sizes=(2, 3), n_boot=10)
    assert ev["kind"] == "cross_seed" and ev["entrants"] == {"s1": "s1/100", "s2": "s2/100"}
    assert set(ev["splits"]) == {"2p", "3p"} and ev["splits"]["3p"]["gap"] == 0.0
    logged = [e for e in metrics.drain() if e.get("kind") == "eval"]
    assert logged and logged[-1]["job"] == "cross_seed" and logged[-1]["study"] == ev["study"]

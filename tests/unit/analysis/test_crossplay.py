"""Cross-play analysis (pure part) and the replay hook (CPU, in-process).
The full round robin on the CPU server is tests/integration/test_crossplay.py."""

import json

import numpy as np
import pytest

from bgrl.analysis import crossplay as CP
from bgrl.analysis import replay as AR
from bgrl.core import gamelog as GL
from bgrl.core.errors import ConfigError
from bgrl.core.game import load_game
from bgrl.core.records import read_shard, replay_to
from bgrl.eval import ledger as L

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"


def _row(i, a, b, a_wins):
    win = [1.0, 0.0] if a_wins else [0.0, 1.0]
    return L.make_row(study="x", game=GOOF, game_idx=i, finished=True, returns={"win": win},
                      slots=[{"seat": 0, "entrant": a}, {"seat": 1, "entrant": b}])


def _rows(beats, n=4):
    rows, i = [], 0
    for a, b in beats:
        for g in range(n):
            # seats alternate; `a` wins 3 of 4
            first = g % 2 == 0
            rows.append(_row(i, a if first else b, b if first else a,
                             (g != 3) == first))
            i += 1
    return rows


def test_analyze_flags_a_three_cycle():
    ids = ["r/10", "r/20", "r/30"]
    cyc = CP.analyze(_rows([(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])]), ids,
                     n_boot=20)
    assert cyc["intransitive"] is True and cyc["triangles"] == 1 and len(cyc["cycles"]) == 1
    assert cyc["matrix"][0][1] == pytest.approx(0.75) and cyc["matrix"][1][0] == pytest.approx(0.25)
    assert cyc["matrix"][0][0] is None and set(cyc["ratings"]) == set(ids)
    assert cyc["anchor"] == ids[0] and cyc["ratings"][ids[0]]["elo"] == pytest.approx(0.0)
    tr = CP.analyze(_rows([(ids[2], ids[1]), (ids[1], ids[0]), (ids[2], ids[0])]), ids,
                    n_boot=20)
    assert tr["intransitive"] is False and tr["cycles"] == [] and tr["triangles"] == 1
    assert tr["ratings"][ids[2]]["elo"] > tr["ratings"][ids[1]]["elo"] > 0
    json.dumps(tr, allow_nan=False)
    text = CP.format_report(cyc)
    assert "intransitive: YES" in text and "cycle:" in text


def test_plan_is_a_round_robin():
    gm = load_game(GOOF)
    ids = ["r/1", "r/2", "r/3"]
    assert CP.compositions(ids, [2]) == [{"r/1": 1, "r/2": 1}, {"r/1": 1, "r/3": 1},
                                         {"r/2": 1, "r/3": 1}]
    assert {"r/1": 2, "r/2": 1} in CP.compositions(ids, [3])
    plan = CP.build_plan(gm, ids, study="cp", games_per_cell=1)
    assert plan.study == "cp"
    two = [c for c in plan.cells if c["num_players"] == 2]
    assert {tuple(sorted(c["composition"])) for c in two} == {
        ("r/1", "r/2"), ("r/1", "r/3"), ("r/2", "r/3")}
    assert all(len(c["rotations"]) == 2 for c in two)               # both seatings
    n2 = sum(1 for f in gm.eval_specs(None).values() for s in f
             if s.get("num_players", 2) == 2)
    assert len(two) == 3 * n2                                       # every pair x every spec


def test_last_k_needs_two(toy_run):
    assert CP.last_k("toy", 2, toy_run.runs_root) == ["toy/10", "toy/20"]
    assert CP.last_k("toy", 9, toy_run.runs_root) == ["toy/0", "toy/10", "toy/20"]
    with pytest.raises(ConfigError):
        CP.last_k("toy", 1, toy_run.runs_root)


def test_record_to_gamelog_roundtrip(toy_run, tmp_path):
    gm = load_game(GOOF)
    path = toy_run.shard_path(0)
    _, recs, _ = read_shard(path)
    for rec in recs[:6]:
        log = GL.record_to_gamelog(rec, gm, game=GOOF)
        end = replay_to(gm, log.spec, log.seed, log.moves())
        assert end.is_terminal()
        for k, v in rec["returns"].items():
            np.testing.assert_allclose(end.returns()[k], v)
        back = GL.read(log.write(tmp_path / "g.json"))
        assert GL.verify_replay(gm, back).ok
    # the shard route: header game path -> gm, digests + labels filled
    log = AR.gamelog_of(path, 2)
    assert log.game == GOOF and all(p["digest"] and p["label"] for p in log.plies)


def test_replay_hook_delegates_to_bgrl_replay(toy_run, tmp_path, capsys):
    path = toy_run.shard_path(1)
    out = tmp_path / "frames"
    assert AR.main([str(path), "3", "--out", str(out), "--viewer", "seat:0"]) == 0
    n = len(AR.gamelog_of(path, 3).plies)
    assert len(list(out.glob("frame_*.png"))) == n + 1
    man = json.loads((out / "replay.json").read_text())
    assert man["viewer"] == "seat:0" and man["n_plies"] == n
    assert f"{n + 1} frames" in capsys.readouterr().out

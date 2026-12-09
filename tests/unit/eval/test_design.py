"""Tournament design unit tests: ladder designs, rotations, plan."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pytest

from bgrl.core.errors import ConfigError
from bgrl.eval import design as D

CKPTS = [f"runA/{1000 * (i + 1)}" for i in range(30)]
ANCHORS = ["bot:random", "bot:greedy"]


def test_balanced_rotations():
    comp = D.Composition.of({"A": 2, "B": 3})
    assert D.n_arrangements(comp) == 10
    rots = D.rotations(comp, 5, max_rotations=5)
    assert len(rots) == 5
    for e, c in (("A", 2), ("B", 3)):
        for seat in range(5):
            assert sum(r[seat] == e for r in rots) == c
    for r in rots:
        assert Counter(r) == {"A": 2, "B": 3}
    allr = D.rotations(comp, 5, max_rotations=1000)
    assert len(allr) == 10 and len(set(allr)) == 10


def test_balanced_rotations_multiple_blocks():
    comp = D.Composition.of({"A": 2, "B": 3})
    rots = D.rotations(comp, 5, max_rotations=9)       # 9 // 5 = 1 block
    assert len(rots) == 5
    comp6 = D.Composition.of({"A": 1, "B": 2, "C": 3})   # 60 arrangements
    rots6 = D.rotations(comp6, 6, max_rotations=18)
    assert len(rots6) == 18 and len(set(rots6)) == 18
    for e, c in comp6.counts:
        for seat in range(6):
            assert sum(r[seat] == e for r in rots6) == 3 * c


def test_rotations_wrong_seat_count():
    with pytest.raises(ConfigError):
        D.rotations(D.Composition.of({"A": 2}), 3)


def test_ladder_connected():
    pairs = D.build_pairs(CKPTS, ANCHORS, k=2, chords=1, seed=0)
    ids = sorted(set(CKPTS) | set(ANCHORS))
    rep = D.report(ids, pairs, 50, anchors=ANCHORS)
    assert rep["connected"] and rep["components"] == 1
    se = D.resistance_se(ids, pairs, 50)
    assert np.isfinite(se).all()
    assert rep["units"] < rep["round_robin_pairs"]
    # incremental: a longer archive only adds edges
    longer = D.build_pairs(CKPTS + ["runA/31000"], ANCHORS, k=2, chords=1, seed=0)
    assert set(pairs) <= set(longer)
    # and games_to_match is finite against the round robin
    rr = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]]
    assert np.isfinite(D.games_to_match(ids, pairs, rr, 50, anchors=ANCHORS))


def test_tables_connected_and_distinct():
    for n in (3, 4, 5):
        tabs = D.build_tables(CKPTS, n, ANCHORS, k=2, seed=1)
        assert tabs and all(len(set(t)) == n for t in tabs)
        ids = sorted(set(CKPTS) | set(ANCHORS))
        rep = D.report(ids, tabs, 20, anchors=ANCHORS)
        assert rep["connected"] and rep["se_heuristic"]


def test_disconnected_design_has_inf_se():
    se = D.resistance_se(["a", "b", "c", "d"], [("a", "b"), ("c", "d")], 10)
    assert np.isinf(se[0, 2]) and np.isfinite(se[0, 1])


SPECS = {"std": [{"num_players": 2}, {"num_players": 3}],
         "alt": [{"num_players": 2, "variant": "x"}]}


def test_family_weights():
    p1 = D.plan(CKPTS[:6], ANCHORS, SPECS, 10, {"std": 1.0, "alt": 2.5}, (2,))
    by_fam = Counter()
    for c in p1.cells:
        by_fam[c["spec_family"]] = c["games_per_cell"]
        assert c["num_players"] == 2
    assert by_fam == {"std": 10, "alt": 25}
    p0 = D.plan(CKPTS[:6], ANCHORS, SPECS, 10, {"alt": 0.0}, (2,))
    assert {c["spec_family"] for c in p0.cells} == {"std"}
    with pytest.raises(ConfigError):
        D.plan(CKPTS[:6], ANCHORS, SPECS, 10, families=["nope"])


def test_plan_json_roundtrip_with_compositions(tmp_path):
    pl = D.plan(CKPTS[:5], ANCHORS, SPECS, {2: 4, 3: 2}, None, (2, 3),
                compositions=[{"runA/5000": 2, "bot:greedy": 1}], max_rotations=3,
                study="s1")
    multi = [c for c in pl.cells if c["composition"] == {"runA/5000": 2, "bot:greedy": 1}]
    assert len(multi) == 1 and len(multi[0]["rotations"]) == 3
    assert all(c["seed_key"][1] == c["cell"] for c in pl.cells)
    path = tmp_path / "plan.json"
    pl.write(path)
    back = D.Plan.from_json(json.loads(path.read_text()))
    assert back.to_json() == pl.to_json()
    assert pl.n_games == sum(len(c["rotations"]) * c["games_per_cell"] for c in pl.cells)


def test_spine_and_anchors():
    spines, anc = D.spine_and_anchors(["r/200", "r/100", "bot:x", "q/5", "r/300"],
                                      anchors=["r/300"])
    assert spines == {"q": ["q/5"], "r": ["r/100", "r/200"]}
    assert anc == ["bot:x", "r/300"]

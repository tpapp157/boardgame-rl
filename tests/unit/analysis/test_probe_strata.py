"""analysis.probe: the phase-stratified draw,
per-item distances, and PolicyRecord <-> plain arrays (the dashboard stores
records through its own NPZ)."""

import numpy as np
import pytest

from bgrl.analysis import probe as P


def test_stratified_indices_even_split_and_water_filling():
    rng = np.random.default_rng(0)
    groups = np.array([0] * 1000 + [1] * 30 + [2] * 5)
    idx = P.stratified_indices(groups, 60, rng)
    assert len(idx) == 60 and len(set(idx)) == 60 and list(idx) == sorted(idx)
    counts = np.bincount(groups[idx], minlength=3)
    assert counts[2] == 5 and counts[1] == 27 and counts[0] == 28    # the rare phase is in
    idx = P.stratified_indices(groups, 10_000, rng)
    assert len(idx) == len(groups)                                    # capped at the rows
    assert len(P.stratified_indices(np.array([], int), 5, rng)) == 0


def _rec(p, phase=(0, 0, 1)):
    probs = np.array([x for q in p for x in (q, 1 - q)], np.float32)
    off = np.arange(0, 2 * len(p) + 1, 2)
    ent = np.full(len(p), np.nan)
    return P.PolicyRecord(ckpt="r/1", probe_id="x", heads=["h"], phase_names=["a", "b"],
                          phase=np.asarray(phase), probs={"h": probs}, off={"h": off},
                          entropy={"joint": ent, "h": ent},
                          values={"win": np.array([0.1, 0.2, 0.3], np.float32)})


def test_item_distances_and_array_round_trip():
    a, b = _rec([0.9, 0.5, 0.2]), _rec([0.1, 0.5, 0.2])
    d = P.item_distances(a, b, metric="tv")
    assert d["joint"].tolist() == pytest.approx([0.8, 0.0, 0.0])
    assert P.policy_distance(a, b, metric="tv", by=None) == pytest.approx(0.8 / 3)
    back = P.PolicyRecord.from_arrays(a.to_arrays())
    assert back.ckpt == a.ckpt and back.phase_names == ["a", "b"]
    assert np.array_equal(back.probs["h"], a.probs["h"]) and np.array_equal(back.phase, a.phase)
    assert back.values["win"].tolist() == pytest.approx([0.1, 0.2, 0.3])
    bad = a.to_arrays()
    bad["meta"] = np.array('{"kind": "other", "version": 1}')
    with pytest.raises(P.SchemaError):
        P.PolicyRecord.from_arrays(bad)

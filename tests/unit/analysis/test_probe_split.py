"""Per-checkpoint policy records and pairwise distances (probe_policies,
policy_distance, PolicyRecord NPZ, build_probe out_path); distances on the
records equal the per-item kl_parts / entropies path."""

import numpy as np
import pytest

from bgrl.analysis import infer
from bgrl.analysis import probe as P
from bgrl.analysis.cpu import cpu_guard
from bgrl.core.errors import ConfigError

from fixtures.analysis_toy import GOOF

IDS = ["toy/0", "toy/10", "toy/20"]
HEADS = [h.name for h in GOOF.encoder.actions.heads]


@pytest.fixture(scope="module")
def probe_and_replies(toy_run, tmp_path_factory):
    root = toy_run.runs_root
    out = tmp_path_factory.mktemp("dashprobe") / "probe.pkl.gz"
    pr = P.build_probe("toy", n=48, seed=5, runs_root_=root, out_path=out)
    li = infer.make_local(GOOF, cpu_guard(), runs_root_=root)
    reps = {cid: infer.forward(li, cid, pr.items) for cid in IDS}
    return pr, reps


def _rec(pr, reps, cid):
    return P.probe_policies(pr, cid, forward=lambda c, items: reps[c], heads=HEADS,
                            phase_names=list(GOOF.phases))


def test_build_probe_out_path(toy_run, probe_and_replies, tmp_path):
    pr, _ = probe_and_replies
    assert pr.path.name == "probe.pkl.gz" and pr.path.is_file()
    # nothing under the run dir from this build (the session fixture may have
    # its own run-dir probe from another test: compare before / after)
    run_probe = toy_run.path / "probe" / "probe.pkl.gz"
    before = run_probe.stat().st_mtime_ns if run_probe.exists() else None
    again = P.build_probe("toy", n=3, runs_root_=toy_run.runs_root, out_path=pr.path)
    assert len(again) == 48                                   # fixed once written
    fresh = P.build_probe("toy", n=7, seed=1, runs_root_=toy_run.runs_root,
                          out_path=tmp_path / "x" / "p.pkl.gz")
    assert len(fresh) == 7 and fresh.path == tmp_path / "x" / "p.pkl.gz"
    after = run_probe.stat().st_mtime_ns if run_probe.exists() else None
    assert before == after


def test_probe_kl_unchanged(probe_and_replies):
    """The record path equals the per-item kl_parts / entropies path."""
    pr, reps = probe_and_replies
    phases = [int(it["phase"]) for it in pr.items]
    names = list(GOOF.phases)
    recs = {cid: _rec(pr, reps, cid) for cid in IDS}
    for cid in IDS:
        old_ent = P._mean_by_phase([P.entropies(it, r, HEADS)
                                    for it, r in zip(pr.items, reps[cid])], phases, names)
        assert _close(recs[cid].entropy_by_phase(), old_ent)
        for other in IDS:
            old = P._mean_by_phase([P.kl_parts(it, r, q, HEADS) for it, r, q in
                                    zip(pr.items, reps[cid], reps[other])], phases, names)
            assert _close(P.policy_distance(recs[cid], recs[other]), old)


def _close(a, b, rel=1e-9, abs_=1e-12):
    assert set(a) == set(b), (set(a), set(b))
    for k in a:
        assert set(a[k]) == set(b[k]), (k, set(a[k]), set(b[k]))
        for h in a[k]:
            assert a[k][h] == pytest.approx(b[k][h], rel=rel, abs=abs_), (k, h)
    return True


def test_distance_symmetry_and_zero(probe_and_replies):
    pr, reps = probe_and_replies
    a, b = _rec(pr, reps, "toy/0"), _rec(pr, reps, "toy/20")
    for m in P.METRICS:
        assert P.policy_distance(a, a, metric=m, by=None) == pytest.approx(0, abs=1e-12)
        d = P.policy_distance(a, b, metric=m, by=None)
        assert d > 0
        if m != "kl":
            assert d == pytest.approx(P.policy_distance(b, a, metric=m, by=None), rel=1e-12)
    tv = P.policy_distance(a, b, metric="tv", by="head")
    assert 0 < tv["joint"] <= 1 and set(tv) <= {"joint", *HEADS}
    js = P.policy_distance(a, b, metric="js", by=None)
    assert js <= np.log(2) + 1e-12
    byp = P.policy_distance(a, b, metric="tv", by="phase")
    assert byp["all"]["joint"] == pytest.approx(tv["joint"])
    with pytest.raises(ConfigError, match="metric"):
        P.policy_distance(a, b, metric="l2")
    with pytest.raises(ConfigError, match="by must be"):
        P.policy_distance(a, b, by="seat")


def test_records_need_one_probe(probe_and_replies, toy_run, tmp_path):
    pr, reps = probe_and_replies
    a = _rec(pr, reps, "toy/0")
    other = P.build_probe("toy", n=48, seed=9, runs_root_=toy_run.runs_root,
                          out_path=tmp_path / "o.pkl.gz")
    with pytest.raises(ConfigError, match="probe"):
        P.policy_distance(a, a, other)
    b = P.PolicyRecord(**{**a.__dict__, "probe_id": "elsewhere"})
    with pytest.raises(ConfigError, match="different probe sets"):
        P.policy_distance(a, b)


def test_policy_record_roundtrip(probe_and_replies, tmp_path):
    pr, reps = probe_and_replies
    a = _rec(pr, reps, "toy/10")
    assert len(a) == 48 and set(a.values) == {s.name for s in GOOF.streams}
    p = a.save(tmp_path / "rec" / "toy_10.npz")
    b = P.PolicyRecord.load(p)
    assert (b.ckpt, b.probe_id, b.heads, b.phase_names) == (a.ckpt, a.probe_id, a.heads,
                                                            a.phase_names)
    np.testing.assert_array_equal(b.phase, a.phase)
    for h in a.heads:
        np.testing.assert_array_equal(b.probs[h], a.probs[h])
        np.testing.assert_array_equal(b.off[h], a.off[h])
    for k in a.entropy:
        np.testing.assert_allclose(b.entropy[k], a.entropy[k], rtol=1e-6, equal_nan=True)
    for k in a.values:
        np.testing.assert_array_equal(b.values[k], a.values[k])
    # the probs are the model's float32 priors exactly: a loaded record gives
    # the same distances as the in-memory one
    c = _rec(pr, reps, "toy/0")
    assert P.policy_distance(b, c, by=None) == P.policy_distance(a, c, by=None)


def test_cpu_only():
    import torch
    assert not torch.cuda.is_available()

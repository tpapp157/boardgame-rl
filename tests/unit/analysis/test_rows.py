"""Discovery and the rows loader: the CPU guard, shard selection, roles,
windows, config segments and reservoir sampling."""

import math
import os

import numpy as np
import pytest

from bgrl.analysis import discover as D
from bgrl.analysis import rows as R
from bgrl.analysis.cpu import cpu_guard
from bgrl.core.errors import ConfigError
from bgrl.core.records import ROLE_LEARNER, ROLE_OTHER

from fixtures.analysis_toy import goof_records, write_shard


# ---------------------------------------------------------------------------
# cpu guard
# ---------------------------------------------------------------------------
def test_cpu_guard_hides_cuda_and_caps_threads():
    import torch
    g = cpu_guard(threads=4)
    assert g.device == "cpu" and g.cache_policy is None
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    # a cap: a lower value already set (another test, the shell) is kept
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        assert 1 <= int(os.environ[var]) <= 4
    assert torch.get_num_threads() == 4
    assert not torch.cuda.is_available()
    with pytest.raises(ConfigError):
        cpu_guard(threads=0)
    with pytest.raises(ConfigError):          # no GPU visible in the test session
        cpu_guard(gpu=True)


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------
def test_discovery_and_provenance(toy_run):
    root = toy_run.runs_root
    runs = D.discover_runs(root)
    assert [r.run_id for r in runs] == ["toy"] and runs[0].latest_step == 20
    ck = D.discover_checkpoints("toy", root)
    assert [c.step for c in ck] == [0, 10, 20]
    sel_ck = D.select_checkpoints("toy", max_ckpts=2, runs_root_=root)
    assert sel_ck.ids == ["toy/0", "toy/20"] and sel_ck.n_available == 3
    assert D.select_checkpoints("toy", steps=[10], runs_root_=root).ids == ["toy/10"]
    with pytest.raises(ConfigError):
        D.select_checkpoints("toy", steps=[5], runs_root_=root)

    shards = D.discover_shards("toy", root)
    assert [s.round for s in shards] == [0, 1]
    assert [s.generator for s in shards] == ["toy/0", "toy/10"]
    assert D.held_out_pair(shards[0], shards) == ("toy/0", "toy/10")
    assert D.held_out_pair(shards[1], shards) == ("toy/10", None)
    assert D.select(shards, "newest", 1).paths == [shards[1].path]
    assert D.select(shards, "cycle").paths == [shards[1].path]
    assert len(D.select(shards, "all")) == 2
    assert D.select(shards, "newest", 1, offset=1).paths == [shards[0].path]
    sel = D.select("toy", "all", runs_root_=root)
    prov = sel.provenance()
    assert prov["segments"] == [0] and prov["generators"] == ["toy/0", "toy/10"]
    assert "config segments: [0]" in sel.describe()
    with pytest.raises(ConfigError):
        D.select(shards, "bogus")
    # a .partial is never listed
    (toy_run.experience_dir / "shard_000009.bgrl.gz.partial").write_bytes(b"x")
    try:
        assert [s.round for s in D.discover_shards("toy", root)] == [0, 1]
    finally:
        (toy_run.experience_dir / "shard_000009.bgrl.gz.partial").unlink()


# ---------------------------------------------------------------------------
# rows: role, splits, NaN mu, window, segments
# ---------------------------------------------------------------------------
def test_default_role_learner_excludes_other(toy_run):
    sel = D.select("toy", "all", runs_root_=toy_run.runs_root)
    t = R.rows(sel)
    assert t.role == "learner" and len(t) > 0
    assert set(np.unique(t["role"])) == {ROLE_LEARNER}
    assert t.split_keys == ("spec_family", "seating_entry")
    # the vs_match games contribute their learner seat (0) only
    vs = t.filter(t["seating_entry"] == "vs_match")
    assert len(vs) > 0 and set(np.unique(vs["player"])) == {0}
    assert not t["mu_nan"].any()          # learner rows always carry mu here

    a = R.rows(sel, role="all")
    assert set(np.unique(a["role"])) == {ROLE_LEARNER, ROLE_OTHER}
    assert len(a) == len(t) + int(np.count_nonzero(a["role"] == ROLE_OTHER))
    assert a.split_keys[0] == "role"
    parts = a.split()
    roles = {k[0] for k in parts}
    assert roles == {"learner", "other"}
    assert ("other", "small", "vs_match") in parts
    assert ("other", "small", "mirror") not in parts
    for k, sub in parts.items():
        want = ROLE_LEARNER if k[0] == "learner" else ROLE_OTHER
        assert set(np.unique(sub["role"])) == {want}
    assert sum(len(s) for s in parts.values()) == len(a)

    o = R.rows(sel, role="other")
    assert len(o) == len(a) - len(t) and set(np.unique(o["player"])) == {1}
    assert o["mu_nan"].all() and o.n_mu_nan == len(o)
    with pytest.raises(ConfigError):
        R.rows(sel, role="bots")


def test_ratio_helper_drops_nan_mu_and_counts(toy_run):
    t = R.rows(D.select("toy", "all", runs_root_=toy_run.runs_root), role="all")
    n_nan = t.n_mu_nan
    assert n_nan > 0
    pi = np.where(t["mu_nan"], 0.5, t["behavior_prob"])     # pi == mu where mu exists
    ratios, dropped = R.pi_mu_ratio(t, pi)
    assert dropped == n_nan
    assert ratios.size == len(t) - n_nan
    np.testing.assert_allclose(ratios, 1.0, rtol=1e-6)
    (mu,), d2 = R.drop_nan_mu(t)
    assert d2 == n_nan and np.isfinite(mu).all()
    kl, d3 = R.kl_behaviour_estimate(t, pi)
    assert d3 >= n_nan and abs(kl) < 1e-6


def test_rows_columns_and_window(toy_run):
    sel = D.select("toy", "newest", 1, runs_root_=toy_run.runs_root)
    t = R.rows(sel)
    assert t.n_games == 16 and len(t.records) == 16
    for c in ("progress", "n_legal", "value:win", "ret:win", "ret:margin", "finished",
              "generator", "round"):
        assert c in t.cols and t[c].shape == (len(t),)
    assert set(np.unique(t["generator"])) == {"toy/10"}
    assert (t["progress"] >= 0).all() and (t["progress"] <= 1).all()
    assert (t["n_legal"] >= 1).all()
    fin = t["finished"]
    assert np.isfinite(t["ret:win"][fin]).all()
    # 'ret' is the acting seat's return
    i = 0
    rec = t.record_of(i)
    assert t["ret:win"][i] == pytest.approx(float(rec["returns"]["win"][t["player"][i]]))
    assert "config segments: [0]" in t.describe()

    w = R.rows(sel, window={"unit": "own_steps", "size": 1})
    # one step per (game, seat)
    keys = set(zip(w["game"].tolist(), w["player"].tolist()))
    assert len(keys) == len(w)
    assert len(w) == 10 * 2 + 6
    # the kept step is the seat's LAST one
    for g, p, tt in zip(w["game"], w["player"], w["t"]):
        pl = w.records[g]["steps"]["player"]
        assert tt == np.flatnonzero(pl == p)[-1]


def test_pooling_two_segments_requires_cross_segment(tmp_path):
    a = write_shard(tmp_path / "shard_000000.bgrl.gz", goof_records(3, generator="r/0"),
                    round_=0, generator="r/0", segment=0)
    b = write_shard(tmp_path / "shard_000001.bgrl.gz",
                    goof_records(3, generator="r/0", round_=1), round_=1,
                    generator="r/0", segment=1)
    with pytest.raises(ConfigError) as ei:
        R.rows([a, b])
    assert "cross_segment" in str(ei.value) and ei.value.context["segments"] == [0, 1]
    t = R.rows([a, b], cross_segment=True)
    assert t.n_games == 6 and set(t["config_segment"].tolist()) == {0, 1}
    sel = D.select(D.discover_shards(str(tmp_path)), "all")
    with pytest.raises(ConfigError):
        R.rows(sel)
    assert len(R.rows(D.select(D.discover_shards(str(tmp_path)), "newest", 1))) > 0


# ---------------------------------------------------------------------------
# reservoir sampling
# ---------------------------------------------------------------------------
def _ks_uniform_discrete(x, n):
    """KS statistic of integer samples against the discrete uniform on 0..n-1
    (conservative for discrete data)."""
    x = np.sort(np.asarray(x))
    grid = np.arange(n)
    emp = np.searchsorted(x, grid, side="right") / x.size
    cdf = (grid + 1) / n
    return float(np.max(np.abs(emp - cdf)))


def test_reservoir_sample_uniform_over_games(tmp_path):
    n_games, k = 60, 8
    path = write_shard(tmp_path / "shard_000000.bgrl.gz",
                       goof_records(n_games, generator="r/0"), round_=0, generator="r/0")
    # the shard path: uniform over game_idx, k distinct games in file order
    picked = []
    for seed in range(40):
        recs = R.sample_games(path, k, seed=seed)
        idx = [r["meta"]["game_idx"] for r in recs]
        assert len(idx) == k and len(set(idx)) == k and idx == sorted(idx)
        picked.extend(idx)
    d = _ks_uniform_discrete(picked, n_games)
    assert d < 1.36 / math.sqrt(len(picked)), d       # alpha = 0.05
    # the head of the file is not favoured: mean index near the middle
    assert abs(np.mean(picked) - (n_games - 1) / 2) < 4.0
    # Algorithm R itself, many draws (cheap, in memory)
    rng = np.random.default_rng(0)
    big = []
    for _ in range(2000):
        big.extend(i for i, _ in R.reservoir_sample(range(100), 5, rng))
    assert _ks_uniform_discrete(big, 100) < 1.36 / math.sqrt(len(big))
    # same seed -> same sample; whole shard when k is None
    a = [r["meta"]["game_idx"] for r in R.sample_games(path, k, seed=3)]
    b = [r["meta"]["game_idx"] for r in R.sample_games(path, k, seed=3)]
    assert a == b
    assert len(R.sample_games(path)) == n_games
    t = R.rows([path], games_per_shard=k, seed=1)
    assert t.n_games == k and t.provenance["games_per_shard"] == k

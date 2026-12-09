"""Probe-set KL / entropy across checkpoints and action-mix drift."""

import numpy as np
import pytest

from bgrl.analysis import action_mix as A
from bgrl.analysis import discover as D
from bgrl.analysis import probe as P
from bgrl.analysis import rows as R
from bgrl.analysis.cpu import cpu_guard
from bgrl.core.metrics import MetricsWriter

from fixtures.analysis_toy import GOOF


def test_probe_stored_once_and_kl_entropy(toy_run):
    root = toy_run.runs_root
    sel = D.select("toy", "newest", 1, runs_root_=root)                 # generator toy/10
    pr = P.build_probe("toy", sel, n=40, seed=3, runs_root_=root)
    assert len(pr) == 40 and pr.path == toy_run.path / "probe" / "probe.pkl.gz"
    assert pr.path.is_file()
    mtime = pr.path.stat().st_mtime_ns
    again = P.build_probe("toy", n=5, runs_root_=root)                   # fixed per run
    assert len(again) == 40 and pr.path.stat().st_mtime_ns == mtime
    assert [it["t"] for it in again.items] == [it["t"] for it in pr.items]
    assert again.header["provenance"]["generators"] == ["toy/10"]
    assert all(it["seating_entry"] in ("mirror", "vs_match") for it in pr.items)

    res = P.probe_kl("toy", ["toy/0", "toy/10", "toy/20"], guard=cpu_guard(),
                     runs_root_=root)
    heads = [h.name for h in GOOF.encoder.actions.heads]
    phase = GOOF.phases[0]
    assert res["ckpts"] == ["toy/0", "toy/10", "toy/20"]
    assert res["kl_prev"]["toy/0"] is None
    for cid in res["ckpts"]:
        ent = res["entropy"][cid]
        assert set(ent) == {phase, "all"}
        assert 0 < ent[phase]["joint"] <= 1 + 1e-9
        assert set(ent[phase]) <= {"joint", *heads}
    assert res["kl_last"]["toy/20"][phase]["joint"] == pytest.approx(0, abs=1e-9)
    assert res["kl_prev"]["toy/10"][phase]["joint"] > 0
    kl = res["kl_prev"]["toy/20"][phase]
    assert kl["joint"] == pytest.approx(sum(kl[h] for h in heads), rel=1e-9)
    assert "KL_prev" in P.report_probe(res)

    # the generator's policy on the probe reproduces the logged behaviour prob
    from bgrl.analysis import infer
    li = infer.make_local(GOOF, cpu_guard(), runs_root_=root)
    reps = infer.forward(li, "toy/10", pr.items)
    for it, rep in zip(pr.items, reps):
        h, flat = it["cell"]
        p = float(np.asarray(rep["priors"][heads[h]]).reshape(-1)[flat])
        assert p == pytest.approx(it["behavior_prob"], abs=1e-5)


def test_action_mix_from_events_and_rows(toy_run, tmp_path):
    from bgrl.runtime.config import fresh_config, init_run_dir
    from bgrl.runtime.rundir import RunDir
    from fixtures.analysis_toy import GOOF_REF, TINY
    rd = RunDir("mix", tmp_path)
    init_run_dir(rd, GOOF_REF, fresh_config(GOOF, TINY))
    w = MetricsWriter(rd.metrics_path, "selfplay")
    for r, mix in enumerate([{"bid/a": 0.5, "bid/b": 0.5},
                             {"bid/a": 0.5, "bid/b": 0.5},
                             {"bid/a": 0.9, "bid/b": 0.1}]):
        w.write("round", None, {"round": r, "action_mix": mix, "entropy_norm": {"bid": 0.7}})
    res = A.action_mix_drift("mix", runs_root_=tmp_path)
    rows_ = res["rounds"]
    assert [x["round"] for x in rows_] == [0, 1, 2]
    assert rows_[0]["tv_prev"]["bid"] is None
    assert rows_[1]["tv_prev"]["bid"] == pytest.approx(0.0)
    assert rows_[2]["tv_prev"]["bid"] == pytest.approx(0.4)
    assert rows_[2]["tv_first"]["bid"] == pytest.approx(0.4)
    assert rows_[2]["entropy_norm"] == {"bid": 0.7}
    assert "tv_prev" in A.report_action_mix(res)

    # from the shards: learner rows only by default, per-phase mixes sum to 1
    r2 = A.action_mix_drift("toy", source="rows", runs_root_=toy_run.runs_root)
    assert [x["round"] for x in r2["rounds"]] == [0, 1] and r2["role"] == "learner"
    for row in r2["rounds"]:
        for ph, d in row["mix"].items():
            assert sum(d.values()) == pytest.approx(1.0)
    t = R.rows(D.select("toy", "all", runs_root_=toy_run.runs_root))
    mixes = A.mix_from_table(t, [h.name for h in GOOF.encoder.actions.heads])
    assert set(mixes) == {0, 1}
    assert sum(mixes[0].values()) == pytest.approx(1.0)


def test_report_hides_heads_without_any_decision():
    """A head no round ever used (never legal in this variant) is not
    printed; one used in some round stays, and the data keeps both."""
    rounds = A.drift({0: {"play/a": 0.6, "play/b": 0.4, "play/dead": 0.0},
                      1: {"play/a": 1.0, "play/b": 0.0, "play/dead": 0.0}})
    text = A.report_action_mix({"run_id": "r", "source": "events", "role": "as logged",
                                "rounds": rounds})
    assert "dead" not in text and text.count("b 0.") == 2
    assert all("dead" in r["mix"]["play"] for r in rounds)

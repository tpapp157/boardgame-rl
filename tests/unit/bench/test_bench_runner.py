"""Bench runner fast checks: compositions, aggregation, results files, gate logic."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from bgrl.core.errors import ConfigError
from bgrl.testing.bench import compositions as C
from bgrl.testing.bench import gate as G
from bgrl.testing.bench.cli import main as cli_main
from bgrl.testing.bench.run import (Budget, CellResult, aggregate, bootstrap_ci, iqm,
                                    load_results, run_cell, table)


# ---------------------------------------------------------------------------
# compositions
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("game", sorted(C.GAMES))
@pytest.mark.parametrize("comp", sorted(C.COMPOSITIONS))
def test_every_composition_resolves(game, comp):
    r = C.resolve(game, comp)
    o = r.learner.as_options()
    assert o.stream_weights == C.NASHCONV_STREAM_WEIGHTS
    assert o.batch_size == C.GAMES[game].learner["batch_size"]
    json.dumps(r.describe())


def test_default_is_the_default_defaults():
    from bgrl.nn.learner_config import LearnerConfig
    from bgrl.nn.model_config import ModelConfig
    r = C.resolve("kuhn2", "default")
    d = LearnerConfig()
    assert r.learner.operator == d.operator == "neurd"
    assert r.learner.adv_norm == "none" and r.learner.prox["mode"] == "off"
    assert r.learner.kl_stop["mode"] == "off"
    (ref,) = r.learner.refs
    assert ref["kind"] == "ema" and ref["alpha"] == d.refs[0]["alpha"]
    assert dict(r.model.value_family) == dict(ModelConfig().value_family) == {}
    assert not r.composition.seat_targets


def test_composition_overrides():
    assert C.resolve("kuhn2", "ppo_mmd_batch").learner.operator == "ppo_mmd"
    assert C.resolve("kuhn2", "ppo_mmd_batch").learner.adv_norm == "batch"
    assert C.resolve("kuhn2", "ppo_mmd").learner.adv_norm == "none"
    assert C.resolve("kuhn2", "neurd_prox").learner.prox["mode"] == "adaptive"
    assert C.resolve("kuhn2", "kl_stop").learner.kl_stop["mode"] == "stop"
    assert C.resolve("kuhn2", "kl_lr_cut").learner.kl_stop["mode"] == "lr_cut"
    mix = C.resolve("leduc", "uniform_mix").learner.refs
    assert [r["kind"] for r in mix] == ["ema", "mix"]
    assert mix[0]["alpha"] == 0.0 and mix[1]["eps"] == 0.1 and mix[1]["alpha"] == 0.05
    assert mix[0]["lag"] == C.GAMES["leduc"].learner["refs"][0]["lag"]
    sv = C.resolve("kuhn3", "seat_vector")
    assert sv.composition.seat_targets and set(sv.model.value_family.values()) == {"seat_vector"}
    assert C.resolve("leduc", "hlgauss").model.value_family == {"chips": "hlgauss"}
    assert C.get("seat_vector").applies_to("kuhn3") and not C.get("seat_vector").applies_to("leduc")


def test_resolve_refusals():
    with pytest.raises(ConfigError):
        C.resolve("kuhn9", "default")
    with pytest.raises(ConfigError):
        C.resolve("kuhn2", "nope")
    with pytest.raises(ConfigError):
        C.resolve("kuhn2", "default", learner_extra={"not_a_field": 1})


@pytest.mark.parametrize("comp", sorted(C.COMPOSITIONS))
def test_every_composition_builds_a_learner(comp):
    """Configs are accepted by the torch side too (Learner + model build)."""
    from bgrl.core.game import load_game
    from bgrl.nn.learner import Learner
    from bgrl.nn.model import build_for_game
    game = C.get(comp).games[0] if C.get(comp).games else "kuhn2"
    r = C.resolve(game, comp)
    gm = load_game(r.game.game)
    L = Learner(lambda: build_for_game(gm, r.model), gm.encoder.schema, gm.encoder.actions,
                gm.streams, r.learner.as_options())
    assert set(L.refs) >= {"magnet"}


def test_budget_validation():
    with pytest.raises(ConfigError):
        Budget(epochs=None, seconds=None)
    with pytest.raises(ConfigError):
        Budget(epochs=0)
    with pytest.raises(ConfigError):
        Budget(eval_every=0)
    assert Budget(epochs=None, seconds=5.0).seconds == 5.0


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
def test_iqm_and_bootstrap():
    assert iqm([1.0, 2.0, 3.0]) == 2.0                      # n < 4: the mean
    assert iqm([100.0, 1, 2, 3, 4, 5, 6, -100.0]) == 3.5    # cuts 2 from each end
    assert math.isnan(iqm([]))
    lo, hi = bootstrap_ci([5.0])
    assert lo == hi == 5.0
    v = np.random.default_rng(1).normal(1.0, 0.1, size=20)
    lo, hi = bootstrap_ci(v, n_boot=500, rng=np.random.default_rng(0))
    assert lo < iqm(v) < hi and hi - lo < 0.2


def _cell(game="kuhn2", comp="default", seed=0, curve=(0.8, 0.6, 0.5, 0.4), budget=None):
    r = CellResult(game=game, composition=comp, seed=seed,
                   budget=(budget or Budget(epochs=len(curve), eval_every=1)).to_json(),
                   uniform=11 / 12)
    r.curve = [{"epoch": i + 1, "step": i, "games": 0, "wall_s": 0.0, "nashconv": v}
               for i, v in enumerate(curve)]
    r.epochs = [{"epoch": i + 1} for i in range(len(curve))]
    r.stopped, r.wall_s = "epochs", 1.0
    return r


def test_tail_final_and_roundtrip(tmp_path):
    r = _cell(curve=(0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2))
    assert r.final == 0.2
    assert r.tail == pytest.approx(np.mean([0.4, 0.3, 0.2]))     # epochs 6..8 >= 0.75 * 8
    p = tmp_path / "x.jsonl"
    r.write(p)
    back = CellResult.read(p)
    assert back.final == r.final and back.tail == r.tail and back.stopped == "epochs"
    assert back.budget == r.budget and back.key == "kuhn2/default"
    (tmp_path / "junk.jsonl").write_text("{}\n")
    unfinished = _cell(seed=9)
    unfinished.stopped = ""
    unfinished.write(tmp_path / "unfinished.jsonl")
    assert [x.seed for x in load_results(tmp_path)] == [0]


def test_aggregate_groups_seeds_and_aligns_curves():
    rs = [_cell(seed=s, curve=(0.8, 0.6 + 0.01 * s)) for s in range(4)]
    rs.append(_cell(comp="ppo_mmd", seed=0, curve=(0.9, 0.7)))
    agg = aggregate(rs, n_boot=200)
    a = agg["kuhn2/default"]
    assert a["seeds"] == [0, 1, 2, 3] and a["final"]["n"] == 4
    assert a["final"]["iqm"] == pytest.approx(np.mean([0.61, 0.62]))
    assert [p["epoch"] for p in a["curve"]] == [1, 2]
    assert a["final"]["lo"] <= a["final"]["iqm"] <= a["final"]["hi"]
    text = table(agg, "tail")
    assert "kuhn2" in text and "ppo_mmd" in text
    with pytest.raises(ConfigError):
        table(agg, "best")


def test_run_cell_tiny(tmp_path):
    """2 epochs of Kuhn 2p write a finished results file with a curve."""
    r = run_cell("kuhn2", "default", 0, Budget(epochs=2, eval_every=1), out_dir=tmp_path)
    assert r.stopped == "epochs" and len(r.epochs) == 2 and len(r.curve) == 2
    assert r.uniform == pytest.approx(11 / 12, abs=1e-9)
    assert all(0 <= p["nashconv"] < 2 for p in r.curve)
    back = CellResult.read(tmp_path / "kuhn2_default_0.jsonl")
    assert back.final == r.final and back.config["learner"]["stream_weights"] == \
        C.NASHCONV_STREAM_WEIGHTS


# ---------------------------------------------------------------------------
# gate
# ---------------------------------------------------------------------------
def _gate_results(means, comp="default"):
    return [_cell(comp=comp, seed=s, curve=(m,) * 4) for s, m in enumerate(means)]


def test_gate_compare_verdicts():
    budget = Budget(epochs=4, eval_every=1)
    base = G.make_baseline(_gate_results([0.50, 0.52, 0.48])
                           + _gate_results([1.0, 1.0, 1.0], comp="ppo_mmd"),
                           budget, [0, 1, 2])
    assert base["cells"]["kuhn2/default"]["mean"] == pytest.approx(0.5)
    # margin = max(2 x sd 0.02, 10% x 0.5) = 0.05
    rep = G.compare(_gate_results([0.54, 0.54, 0.54]), base, budget=budget, seeds=[0, 1, 2])
    assert rep.ok and rep.rows[0]["status"] == "ok"
    assert rep.rows[0]["limit"] == pytest.approx(0.55)
    rep = G.compare(_gate_results([0.56, 0.56, 0.56]), base)
    assert not rep.ok and rep.rows[0]["status"] == "REGRESSED"
    rep = G.compare(_gate_results([0.40, 0.40, 0.40]), base)
    assert rep.ok and rep.rows[0]["status"] == "improved"
    rep = G.compare(_gate_results([0.4], comp="adv_batch"), base)
    assert rep.ok and rep.rows[0]["status"] == "new"
    assert "PASSED" in rep.table()
    # wide seed spread: 2 x sd dominates
    wide = G.make_baseline(_gate_results([0.3, 0.5, 0.7]), budget, [0, 1, 2])
    assert G.compare(_gate_results([0.85] * 3), wide).ok
    assert not G.compare(_gate_results([0.95] * 3), wide).ok


def test_gate_refuses_other_budget_or_seeds():
    budget = Budget(epochs=4, eval_every=1)
    base = G.make_baseline(_gate_results([0.5, 0.5]), budget, [0, 1])
    with pytest.raises(ConfigError):
        G.compare([], base, budget=Budget(epochs=8, eval_every=1))
    with pytest.raises(ConfigError):
        G.compare([], base, seeds=[0, 1, 2])


def test_gate_passes_against_its_own_baseline():
    budget = Budget(epochs=4, eval_every=1)
    rs = _gate_results([0.5, 0.6, 0.55])
    assert G.compare(rs, G.make_baseline(rs, budget, [0, 1, 2]), budget=budget).ok


def test_parse_cells():
    assert G.parse_cells(None) == G.GATE_CELLS
    assert G.parse_cells("kuhn2/default") == (("kuhn2", "default"),)
    assert set(G.parse_cells("leduc")) == {gc for gc in G.GATE_CELLS if gc[0] == "leduc"}
    with pytest.raises(ConfigError):
        G.parse_cells("kuhn2/nope")
    with pytest.raises(ConfigError):
        G.parse_cells("chess")


def test_committed_baseline_matches_the_gate():
    b = G.load_baseline()
    assert b["budget"] == G.GATE_BUDGET.to_json() and b["seeds"] == list(G.GATE_SEEDS)
    assert set(b["cells"]) == {f"{g}/{c}" for g, c in G.GATE_CELLS}
    for k, cell in b["cells"].items():
        assert len(cell["values"]) == len(G.GATE_SEEDS)
        assert 0 <= cell["mean"] < cell["uniform"], k       # every cell learns something


def test_cli_list_and_missing_baseline(tmp_path, capsys):
    assert cli_main(["list"]) == 0
    assert "default" in capsys.readouterr().out
    assert cli_main(["gate", "--baseline", str(tmp_path / "none.json")]) == 2
    assert cli_main(["table", str(tmp_path)]) == 2

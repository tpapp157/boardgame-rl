"""Bench runner smoke (slow, CPU, in-process): a ~20 s Kuhn 2p default run writes
a results file and NashConv falls from uniform (11/12); the gate passes
against a baseline written by itself (runs are deterministic per seed)."""

from __future__ import annotations

import pytest

from bgrl.testing.bench import gate as G
from bgrl.testing.bench.cli import main as cli_main
from bgrl.testing.bench.run import Budget, CellResult, run_cell

pytestmark = pytest.mark.slow

UNIFORM_KUHN2 = 11 / 12


def test_kuhn2_default_20s_learns(tmp_path):
    r = run_cell("kuhn2", "default", 0, Budget(epochs=None, seconds=20.0, eval_every=2),
                 out_dir=tmp_path)
    assert r.stopped == "seconds" and 19.0 <= r.wall_s < 40.0
    path = tmp_path / "kuhn2_default_0.jsonl"
    back = CellResult.read(path)
    assert back.stopped == "seconds" and len(back.curve) >= 5
    assert back.uniform == pytest.approx(UNIFORM_KUHN2, abs=1e-9)
    # typically ~0.2-0.4 after 20 s (uniform 0.917), so 0.75 x uniform has room
    assert back.final < 0.75 * UNIFORM_KUHN2, [p["nashconv"] for p in back.curve]
    assert back.tail < 0.75 * UNIFORM_KUHN2


def test_gate_passes_against_its_own_baseline(tmp_path):
    cells = (("kuhn2", "default"), ("kuhn2", "ppo_mmd"))
    budget = Budget(epochs=6, eval_every=2)
    base = tmp_path / "baseline.json"
    rep, first = G.run_gate(cells=cells, seeds=(0, 1), budget=budget, baseline_path=base,
                            out_dir=tmp_path / "a", write_baseline=True)
    assert rep.ok and base.exists() and len(first) == 4
    rep2, again = G.run_gate(cells=cells, seeds=(0, 1), budget=budget, baseline_path=base,
                             out_dir=tmp_path / "b")
    assert rep2.ok and [r["status"] for r in rep2.rows] == ["ok", "ok"]
    def ncs(rs):
        return [[p["nashconv"] for p in r.curve] for r in rs]
    assert ncs(again) == ncs(first)                                    # deterministic
    # the committed gate refuses a baseline made with another budget
    assert cli_main(["gate", "--baseline", str(base), "--cells", "kuhn2/default",
                     "--out", str(tmp_path / "c")]) == 2

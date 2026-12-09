"""ABR job end to end: on Kuhn 2p an ABR against a FIXED uniform-random policy checkpoint reaches
a result above the analytic best-response value minus a tolerance.

The target is a real checkpoint whose policy readout is zeroed, so its
priors are exactly uniform over the legal moves (asserted through the
bench's model_policy_from). The analytic value is the exact best response
to THAT checkpoint's policy on the primary stream 'win', averaged over the
two seats (bench treewalk): 0.6875 (uniform vs uniform: 0.5).

TOL = 0.06: with this setup (2 cycles x 200 steps x 64 rows, lr 2e-3) a
fresh exploiter scores about 0.67 (95% CI half-width ~0.02 over 1000
games). TOL leaves ~2.5 half-widths below that and stays far above the
untrained 0.5.
"""

import contextlib
import io
import json

import pytest
import torch

from bgrl.core import metrics
from bgrl.core.game import load_game
from bgrl.eval.cli import main as eval_main
from bgrl.nn import checkpoint as ck
from bgrl.runtime import train
from bgrl.runtime.config import fresh_config, init_run_dir
from bgrl.runtime.rundir import RunDir
from bgrl.testing.bench.nashconv import model_policy_from
from bgrl.testing.bench.treewalk import GameTree

pytestmark = pytest.mark.slow

KUHN = "bgrl.games.kuhn:KUHN2"
TOL = 0.06
SETS = ["train.device=cpu", "selfplay.server.device=cpu", "eval.enabled=false",
        "gpumon.enabled=false", "model.dim=32", "model.blocks=1", "model.heads=4",
        "selfplay.actors=2", "selfplay.k=32", "selfplay.target_rows=4096",
        "learner.batch_size=64", "learner.steps_per_epoch=200", "learner.lr=0.002",
        "learner.probe_rows=64", "selfplay.ready_timeout_s=120"]


@pytest.fixture(autouse=True)
def _reset_metrics():
    yield
    metrics.configure(None)


def uniform_target(root):
    """Run 'tgt' with one checkpoint (step 0) whose policy is exactly uniform;
    its config (the SETS above) is what the exploiter inherits."""
    gm = load_game(KUHN)
    rd = RunDir("tgt", root)
    cfg = fresh_config(gm, SETS)
    st = init_run_dir(rd, KUHN, cfg)
    torch.manual_seed(0)
    learner = train.build_learner(gm, cfg, torch.device("cpu"))
    with torch.no_grad():
        for name, p in learner.net.named_parameters():
            if name.startswith("readout.policy"):
                p.zero_()
    ck.save(learner, rd.path, meta_extra=train._meta_extra(rd, cfg, st, {"steps": 0}))
    return gm, rd


def abr_cli(root, *args):
    buf, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        rc = eval_main(["abr", *args, "--runs-root", str(root), "--json", "--n-boot", "200"])
    assert rc == 0, err.getvalue()[-4000:]
    return json.loads(buf.getvalue().strip().splitlines()[-1])


def test_abr_beats_uniform_target_near_best_response(tmp_path):
    gm, trd = uniform_target(tmp_path)
    tree = GameTree.build(gm)
    pol = model_policy_from(tree, gm, trd.checkpoint_dir(0))
    assert all(abs(float(p.max()) - 1.0 / len(p)) < 1e-6 for p in pol.values())
    br = sum(tree.best_response(pol, s, "win")[0] for s in range(2)) / 2
    assert br == pytest.approx(0.6875)

    ev = abr_cli(tmp_path, "tgt/0", "--cycles", "2", "--games", "500")
    res = ev["result"]
    assert ev["target"] == "tgt/0" and ev["exploiter_run"] == "abr_tgt_0"
    assert ev["cycles_trained"] == 2 and ev["warm"] is False and ev["sampled"] is True
    assert res["num_players"] == 2 and res["games"] == 1000 and res["fair"] == 0.5
    lo, mean, hi = res["primary"]["lo"], res["primary"]["mean"], res["primary"]["hi"]
    assert lo <= mean <= hi
    assert mean > br - TOL, (mean, br)

    # the exploiter run: ABR seating, no magnet, budget; the event in ITS metrics
    rd = RunDir("abr_tgt_0", tmp_path)
    cfg = json.loads(rd.config_json.read_text())
    (entry,) = cfg["selfplay"]["seating"]
    assert entry["learner_slots"] == 1 and [o["agent"] for o in entry["others"]] == ["tgt/0"]
    assert all(r["alpha"] == 0.0 for r in cfg["learner"]["refs"])
    assert cfg["learner"]["prox"]["mode"] == "off" and cfg["eval"]["enabled"] is False
    assert cfg["model"] == json.loads(trd.config_json.read_text())["model"]
    meta = json.loads((rd.path / "abr.json").read_text())
    assert meta["target"] == "tgt/0" and meta["cycles"] == 2 and not meta["warm"]
    recs = [json.loads(x) for x in rd.metrics_path.read_text().splitlines()]
    (e,) = [r for r in recs if r["kind"] == "eval"]
    assert e["job"] == "abr" and e["target_step"] == 0 and e["exploiter"] == ev["exploiter"]
    assert e["result"]["primary"]["mean"] == mean
    rounds = [r for r in recs if r["kind"] == "round"]
    assert len(rounds) == 2 and all(r["seating"] == {"abr": 1.0} for r in rounds)
    assert not (trd.path / "logs" / "metrics.jsonl").exists()   # the target run untouched

    # rerun: budget reached -> no training, the study is already ledgered
    ev2 = abr_cli(tmp_path, "tgt/0", "--cycles", "2", "--games", "500")
    assert ev2["played"] == 0 and ev2["result"]["primary"]["mean"] == mean
    assert rd.read_state().cycle == 2


def test_abr_warm_fork_lineage_and_series(tmp_path):
    """--warm forks the target (--init model --clock reset): lineage in
    state.json and every exploiter checkpoint meta. Run through --series
    (one step) so the series table is exercised too."""
    uniform_target(tmp_path)
    out = abr_cli(tmp_path, "tgt", "--series", "0", "--cycles", "1", "--warm", "--games", "20",
                  "--greedy", "--set", "learner.steps_per_epoch=20")
    (row,) = out["series"]
    assert row["target"] == "tgt/0" and row["games"] == 40 and row["exploiter"] == "abr_tgt_0_warm/20"
    series = json.loads((tmp_path / "_eval" / out["study"] / "series.json").read_text())
    assert series["series"] == out["series"]
    (srec,) = [json.loads(x) for x in
               (tmp_path / "_eval" / out["study"] / "metrics.jsonl").read_text().splitlines()]
    assert srec["kind"] == "eval" and srec["job"] == "abr" and srec["series"] == out["series"]
    (ev,) = out["events"]
    assert ev["exploiter_run"] == "abr_tgt_0_warm" and ev["warm"] is True
    assert ev["sampled"] is False and ev["result"]["games"] == 40
    rd = RunDir("abr_tgt_0_warm", tmp_path)
    st = rd.read_state()
    assert st.parent["ckpt_id"] == "tgt/0" and st.cycle == 1
    steps = sorted(int(p.name) for p in rd.archive_dir.iterdir())
    assert steps == [0, 20]
    for s in steps:
        assert ck.read_meta(rd.checkpoint_dir(s))["parent"]["ckpt_id"] == "tgt/0"
    assert (ck.read_meta(rd.checkpoint_dir(0))["weights_hash"]
            == ck.read_meta(RunDir("tgt", tmp_path).checkpoint_dir(0))["weights_hash"])
    cfg = json.loads(rd.config_json.read_text())
    assert cfg["learner"]["steps_per_epoch"] == 20
    assert all(r["alpha"] == 0.0 for r in cfg["learner"]["refs"])
    # same run id in the other mode -> refused (exit 2)
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        rc = eval_main(["abr", "tgt/0", "--cycles", "1", "--run-id", "abr_tgt_0_warm",
                        "--runs-root", str(tmp_path)])
    assert rc == 2 and "warm" in err.getvalue()

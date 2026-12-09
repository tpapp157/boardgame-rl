"""F6b fork:
--init-from copies exactly what --init names and rebuilds the rest from the
model, --clock continue / reset, a STRUCTURAL diff vs the parent is refused,
lineage lands in state.json and the first checkpoint meta, the first
config_change event is the diff vs the parent, and seeds differ from the
parent's. The run driver uses stage stubs; the parent's checkpoint is a
real (tiny, CPU) learner checkpoint."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from bgrl.core import metrics
from bgrl.core.config import RunClocks
from bgrl.core.game import load_game
from bgrl.core.rng import GameSeeds, seeds_key
from bgrl.nn import checkpoint as ck
from bgrl.runtime import run, train
from bgrl.runtime.config import load_run_config
from bgrl.runtime.gpumon import GpuMonitor
from bgrl.runtime.rundir import RunDir

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
TESTS = str(Path(__file__).resolve().parents[1])
STUBS = {"selfplay": "fixtures.stub_selfplay", "train": "fixtures.stub_train"}
TINY = ["model.dim=32", "model.blocks=1", "model.heads=4", "train.device=cpu"]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    pp = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", TESTS + (os.pathsep + pp if pp else ""))
    yield
    metrics.configure(None)


def drive(tmp_path, run_id, *extra):
    out = io.StringIO()
    rc = run.main(["--game", GOOF, "--run", run_id, "--runs-root", str(tmp_path), *extra,
                   "--no-mini-eval"], stage_modules=STUBS, out=out,
                  gpumon=GpuMonitor(enabled=False))
    return rc, out.getvalue()


def events(rd):
    return [e for e in (json.loads(x) for x in rd.metrics_path.read_text().splitlines())
            if e["kind"] == "event"]


@pytest.fixture
def parent(tmp_path):
    """Run 'p' after 2 stub cycles plus a real checkpoint at step 120 (epoch
    3, written in cycle 1) with optimizer state and a magnet that differs
    from the model."""
    sets = sum((["--set", s] for s in TINY), [])
    assert drive(tmp_path, "p", "--cycles", "2", *sets)[0] == 0
    rd = RunDir("p", tmp_path)
    cfg = load_run_config(rd.config_json)
    st = rd.read_state()
    gm = load_game(GOOF)
    torch.manual_seed(0)
    L = train.build_learner(gm, cfg, torch.device("cpu"))
    loss = sum((p.float().pow(2).sum() for p in L.net.parameters()), torch.zeros(()))
    loss.backward()
    L.optimizer.step()                                  # optimizer state exists
    L.optimizer.zero_grad()
    for r in L.refs.values():                           # magnet != model
        if hasattr(r, "model"):
            with torch.no_grad():
                for q in r.model.parameters():
                    q.add_(0.25)
    L.clocks = RunClocks(step=120, epoch=3, cycle=1)
    d = ck.save(L, rd.path, meta_extra=train._meta_extra(rd, cfg, st, {"steps": 120}))
    return rd, d


def test_fork_continue_copies_named_components_and_records_lineage(tmp_path, parent):
    prd, pd = parent
    rc, text = drive(tmp_path, "f", "--cycles", "1", "--init-from", "p/latest",
                     "--init", "model,refs", "--set", "learner.lr=0.002",
                     "--set", "selfplay.play.random_opening_plies=1")
    assert rc == 0, text
    assert "forked from p/120" in text
    rd = RunDir("f", tmp_path)
    nd = rd.path / "archive" / "00000120"
    pm, nm = ck.read_meta(pd), ck.read_meta(nd)
    assert ck.verify(nd) and rd.latest_step() == 120
    # exactly what --init names: model + refs bytes, no optimizer state
    assert nm["weights_hash"] == pm["weights_hash"]
    assert (nd / ck.MODEL_FILE).read_bytes() == (pd / ck.MODEL_FILE).read_bytes()
    for n in pm["refs"]:
        assert (nd / "refs" / f"{n}.safetensors").read_bytes() == \
            (pd / "refs" / f"{n}.safetensors").read_bytes()
    st_file = torch.load(nd / ck.STATE_FILE, map_location="cpu", weights_only=True)
    assert "optimizer" not in st_file
    assert "optimizer" in torch.load(pd / ck.STATE_FILE, map_location="cpu",
                                     weights_only=True)
    # the new run's learner: snapshot rebuilt from the model, fresh optimizer,
    # the NEW config's lr re-asserted
    cfg = load_run_config(rd.config_json)
    assert cfg.learner.lr == 0.002 and cfg.selfplay.play.random_opening_plies == 1
    M = train.build_learner(load_game(GOOF), cfg, torch.device("cpu"))
    ck.load_learner(M, nd)
    for k, v in M.net.state_dict().items():
        assert torch.equal(v, M.snapshot.model.state_dict()[k]), k
    assert M.optimizer_state_by_name()["state"] == {}
    assert all(g["lr"] == pytest.approx(0.002) for g in M.optimizer.param_groups)
    # --clock continue (default): step / epoch / cycle carry on
    assert nm["clocks"] == {"step": 120, "epoch": 3, "cycle": 1}
    st = rd.read_state()
    assert st.cycle == 3                         # forked at 2 (= the parent's), +1 stub cycle
    assert json.loads(rd.clocks_json.read_text()) == {"step": 120, "epoch": 3, "cycle": 2}
    # lineage: state.json and the first checkpoint meta
    lineage = {"ckpt_id": "p/120", "weights_hash": pm["weights_hash"]}
    assert st.parent == lineage and nm["parent"] == lineage
    assert nm["run_id"] == "f" and nm["config_segment"] == 0
    assert nm["config"]["learner"]["lr"] == 0.002
    # the first config_change event is the diff vs the parent; then 'fork'
    evs = events(rd)
    assert [e["name"] for e in evs][:2] == ["config_change", "fork"]
    cc = evs[0]
    assert {r["path"]: r["class"] for r in cc["diff"]} == {
        "learner.lr": "FREE", "selfplay.play.random_opening_plies": "DATA"}
    assert cc["parent"] == "p/120" and cc["fork"] is True
    assert evs[1]["components"] == ["model", "refs"] and evs[1]["clock"] == "continue"
    (hist,) = rd.read_config_history()
    assert hist["config"]["learner"]["lr"] == 0.0005 and len(hist["diff"]) == 2
    assert rd.read_segments()[0]["config_segment"] == 0 and st.config_segment == 0
    assert rd.shard_path(0).exists()             # the fork's own round 0
    # fresh seeds: derived from the new run id
    for r_, g in ((0, 0), (0, 7), (3, 1)):
        a = GameSeeds.from_key(seeds_key("f", r_, g))
        b = GameSeeds.from_key(seeds_key("p", r_, g))
        assert a.engine != b.engine
        assert not np.array_equal(a.gen("action").integers(1 << 30, size=4),
                                  b.gen("action").integers(1 << 30, size=4))
    # the parent is untouched; NEW exists now -> --init-from refused, plain resume works
    assert prd.read_state().cycle == 2
    rc, text = drive(tmp_path, "f", "--cycles", "0", "--init-from", "p/latest")
    assert rc == 2 and "already exists" in text
    rc, text = drive(tmp_path, "f", "--cycles", "0")
    assert rc == 0 and "resumed" in text


def test_fork_clock_reset_and_default_components(tmp_path, parent):
    _prd, pd = parent
    rc, text = drive(tmp_path, "g", "--cycles", "0", "--init-from", "p/120",
                     "--clock", "reset")
    assert rc == 0, text
    rd = RunDir("g", tmp_path)
    nd = rd.path / "archive" / "00000000"
    nm = ck.read_meta(nd)
    assert rd.latest_step() == 0 and nm["clocks"] == {"step": 0, "epoch": 0, "cycle": 0}
    assert nm["init"]["components"] == ["model", "refs", "snapshot"]
    assert nm["refs"] == ck.read_meta(pd)["refs"]
    st = rd.read_state()
    assert st.cycle == 0 and st.round == 0 and st.parent["ckpt_id"] == "p/120"
    (cc,) = [e for e in events(rd) if e["name"] == "config_change"]
    assert cc["diff"] == [] and rd.read_config_history() == []


def test_fork_refusals_write_nothing(tmp_path, parent):
    rc, text = drive(tmp_path, "h", "--cycles", "1", "--init-from", "p/latest",
                     "--set", "model.dim=64")
    assert rc == 2 and "STRUCTURAL" in text and "model.dim" in text
    assert not (tmp_path / "h").exists()
    for extra, msg in ((["--init", "refs"], "must include 'model'"),
                       (["--init", "model,ema"], "unknown components"),
                       (["--skip-selfplay-first"], "no shard")):
        rc, text = drive(tmp_path, "h", "--cycles", "1", "--init-from", "p/latest", *extra)
        assert rc == 2 and msg in text, text
        assert not (tmp_path / "h").exists()
    rc, text = drive(tmp_path, "h", "--cycles", "1", "--init-from", "p/999")
    assert rc == 2 and "not found" in text
    rc, text = drive(tmp_path, "h", "--cycles", "1", "--init-from", "bot:random")
    assert rc == 2 and "not a checkpoint id" in text
    rc, text = drive(tmp_path, "p", "--cycles", "1", "--init-from", "p/latest")
    assert rc == 2 and "already exists" in text


REAL = TINY + ["selfplay.server.device=cpu", "selfplay.actors=2", "selfplay.k=8",
               "selfplay.target_rows=64", "selfplay.min_games=16", "learner.batch_size=16",
               "learner.steps_per_epoch=4", "learner.probe_rows=16",
               "selfplay.ready_timeout_s=120",
               'selfplay.specs=[{"family": "small", "gen": "small"}]']


@pytest.mark.slow
def test_fork_then_real_cycle(tmp_path):
    """Real stages: parent 'p' trains 1 cycle (ckpts 0, 4); 'f' forks p/latest
    with --init model (optimizer + refs rebuilt) and trains 1 cycle from it:
    its self-play generator is f/4, its train stage resumes the forked
    checkpoint and writes f/8 carrying the lineage."""
    def real(run_id, *extra):
        out = io.StringIO()
        rc = run.main(["--game", GOOF, "--run", run_id, "--runs-root", str(tmp_path),
                       *extra, "--no-mini-eval"], out=out, gpumon=GpuMonitor(enabled=False))
        return rc, out.getvalue()
    sets = [x for s in REAL for x in ("--set", s)]
    rc, text = real("p", "--cycles", "1", *sets)
    assert rc == 0, text
    rc, text = real("f", "--cycles", "1", "--init-from", "p/latest", "--init", "model",
                    "--set", "learner.lr=0.001")
    assert rc == 0, text
    rd = RunDir("f", tmp_path)
    assert sorted(p.name for p in rd.archive_dir.iterdir()) == ["00000004", "00000008"]
    m8 = ck.read_meta(rd.checkpoint_dir(8))
    assert m8["parent"]["ckpt_id"] == "p/4" and m8["run_id"] == "f"
    assert m8["clocks"]["step"] == 8 and m8["config"]["learner"]["lr"] == 0.001
    rnd = [e for e in (json.loads(x) for x in rd.metrics_path.read_text().splitlines())
           if e["kind"] == "round"]
    assert rnd and rnd[0]["generator"] == "f/4"
    assert rd.read_state().cycle == 2


@pytest.mark.slow
def test_fork_driver_stays_torch_free(tmp_path, parent):
    code = ("import sys, io; from bgrl.runtime import run; "
            f"rc = run.main(['--game', {GOOF!r}, '--run', 'f', '--runs-root', "
            f"{str(tmp_path)!r}, '--cycles', '0', '--no-mini-eval', '--init-from', "
            f"'p/latest'], stage_modules={STUBS!r}, out=io.StringIO()); "
            "print('RC', rc, 'TORCH', 'torch' in sys.modules)")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ}, timeout=300)
    assert "RC 0 TORCH False" in p.stdout, p.stdout + p.stderr
    assert RunDir("f", tmp_path).latest_step() == 120

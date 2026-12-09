"""Probe KL, KL stop / LR cut, epoch metrics and alarms."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from bgrl.core.agents import InferReply, NNAgent, SeatAssignment
from bgrl.core.batching import collate, slice_back
from bgrl.core.config import PlayConfig, RunClocks
from bgrl.core.errors import ConfigError
from bgrl.core.play import play_game, run_sync
from bgrl.core.rng import GameSeeds
from bgrl.games.goofspiel import GOOFSPIEL
from bgrl.nn import metrics as M
from bgrl.nn.epoch import run_epoch
from bgrl.nn.learner import Learner, LearnerOptions
from bgrl.nn.model import ModelConfig, build_for_game

ENC = GOOFSPIEL.encoder
MCFG = ModelConfig(dim=16, blocks=1, heads=2)


# ---------------------------------------------------------------- helpers
def model_forward(pv):
    def fwd(model_id, reqs):
        batch, sizes = collate(ENC.schema, [r.enc for r in reqs], legal=[r.legal for r in reqs],
                               actions=ENC.actions)
        with torch.no_grad():
            out = pv(batch)
        reps = []
        for i, r in enumerate(reqs):
            vals = {s: float(out["value"][s][i]) for s in out["value"]}
            pr = None if r.want == "value" else slice_back(
                ENC.actions, {h: out["probs"][h].numpy() for h in out["probs"]}, sizes, i)
            reps.append(InferReply(priors=pr, values=vals))
        return reps
    return fwd


def make_learner(lr=1e-3, refs=None, prox=None):
    torch.manual_seed(0)
    kw = {} if refs is None else {"refs": refs}
    if prox is not None:
        kw["prox"] = prox
    return Learner(lambda: build_for_game(GOOFSPIEL, MCFG), ENC.schema, ENC.actions,
                   GOOFSPIEL.streams, LearnerOptions(lr=lr, **kw))


class Cfg:
    def __init__(self, **kw):
        base = dict(steps_per_epoch=12, batch_size=8, cap=16, value_rows_per_seat_game=2,
                    probe_rows=32, probe_every=1, lr=1e-3)
        base.update(kw)
        self.__dict__.update(base)


def records(learner, n=16):
    seats = SeatAssignment.mirror(NNAgent(GOOFSPIEL, "m"), 2)
    gens = [play_game(GOOFSPIEL, {"num_players": 2, "n_cards": 5}, "default",
                      GameSeeds.for_game("tr", 0, i), seats, PlayConfig(), context=0,
                      game_idx=i, generator="snap0", bootstrap_model="m") for i in range(n)]
    return {(0, i): r for i, r in enumerate(run_sync(gens, model_forward(learner.model)))}


def run(L, recs, cfg, seed=0, snapshot_id="snap0"):
    L.cfg = cfg
    L.reassert_hyperparams()                     # the optimizer takes cfg.lr now
    return run_epoch(L, recs, cfg, np.random.default_rng(seed), RunClocks(),
                     snapshot_id=snapshot_id)


# ---------------------------------------------------------------- KL stop
def test_kl_stop_fires_at_the_threshold_with_an_inflated_lr():
    L0 = make_learner()
    recs = records(L0)
    # stop off: the full epoch at 100x the default LR; the probe KL grows
    off = run(L0, recs, Cfg(lr=0.05, steps_per_epoch=12))
    assert off.stopped == "steps" and off.kl_stop["fired"] is None
    traj = [t["mean"] for t in off.probe_kl]
    assert [t["step"] for t in off.probe_kl] == list(range(1, 13))
    k = next(i for i in range(2, len(traj)) if traj[i] > max(traj[:i]))
    target = (max(traj[:k]) + traj[k]) / 2               # first crossed at step k + 1

    # same learner init, records and rng with the stop on: stops exactly there
    L = make_learner()
    res = run(L, recs, Cfg(lr=0.05, steps_per_epoch=12,
                           kl_stop={"mode": "stop", "kl_target": target}))
    assert res.stopped == "kl_stop" and res.steps == k + 1
    fired = res.kl_stop["fired"]
    assert fired["action"] == "stop" and fired["step"] == k + 1
    assert fired["kl"] == pytest.approx(traj[k]) and fired["kl"] > target
    assert [t["mean"] for t in res.probe_kl] == pytest.approx(traj[:k + 1])
    assert L.clocks.step == k + 1
    json.dumps(res.to_dict())


def test_lr_cut_halves_lr_for_the_rest_of_the_epoch_only():
    L = make_learner()
    recs = records(L)
    lrs: list[float] = []
    orig = L.train_step

    def spy(*a, **k):
        r = orig(*a, **k)
        lrs.append(r.lr)
        return r
    L.train_step = spy
    cfg = Cfg(lr=0.3, steps_per_epoch=20, kl_stop={"mode": "lr_cut", "kl_target": 0.02})
    res = run(L, recs, cfg)
    f = res.kl_stop["fired"]
    assert f is not None and f["action"] == "lr_cut"
    assert f["lr_after"] == pytest.approx(f["lr_before"] / 2)
    assert res.stopped in ("steps", "pool_dry") and res.steps > f["step"]
    assert lrs[:f["step"]] == [pytest.approx(0.3)] * f["step"]
    assert lrs[f["step"]:] == [pytest.approx(0.15)] * (res.steps - f["step"])
    assert L.lr == pytest.approx(0.3)                          # restored at epoch end
    lrs.clear()
    run(L, recs, Cfg(lr=0.3, steps_per_epoch=2), snapshot_id=None)   # records now stale
    assert lrs and lrs[0] == pytest.approx(0.3)


def test_epoch_metrics_and_probe_kl_wiring():
    refs = ({"kind": "ema", "name": "magnet", "alpha": 0.05,
             "lag": {"unit": "steps", "value": 4}},
            {"kind": "rnad_discrete", "name": "rn", "alpha": 0.0, "every": 1})
    L = make_learner(refs=refs, prox={"mode": "adaptive", "coef": 0.1, "kl_target": 0.02})
    recs = records(L)
    res = run(L, recs, Cfg(steps_per_epoch=6, probe_every=3,
                           alarms={"probe_kl_max": 0.0, "ratio_p95_max": None}))
    assert [t["step"] for t in res.probe_kl] == [3, 6]
    t0 = res.probe_kl[0]
    assert t0["mean"] > 0 and set(t0) >= {"by_phase", "by_head", "by_phase_head", "lr"}
    assert sum(t0["by_head"].values()) == pytest.approx(t0["mean"], rel=1e-9)
    m = res.metrics
    assert m["probe_kl_end"] == pytest.approx(res.probe_kl[-1]["mean"])
    assert res.prox["kl"] == pytest.approx(m["probe_kl_end"])  # probe KL feeds prox
    assert set(m["ref_kl"]) == {"magnet", "rn"}
    lag = m["effective_lag"]["magnet"]
    assert lag == pytest.approx(m["ref_kl"]["magnet"] / m["probe_kl_end"])
    assert m["ref_kl"]["rn"] == pytest.approx(m["probe_kl_end"], rel=1e-5)  # rn == snapshot
    assert m["refs"]["rn"]["replaced"] is True
    for ph, d in m["entropy"].items():
        assert 0 <= d["joint"] <= 1 + 1e-9
    assert set(m["neurd"]) == {"neurd_clip_frac", "neurd_gate_frac"}
    assert 0 <= m["sign_agreement"]["agreement"] <= 1 and m["sign_agreement"]["groups"] > 0
    assert sum(m["trained_rows"]["by_role"].values()) == 6 * 8
    assert [a["name"] for a in res.alarms] == ["probe_kl_max"]
    assert "bss" in res.held_out["win"]
    json.dumps(res.to_dict())


def test_probe_off_without_probe_rows():
    L = make_learner()
    res = run(L, records(L, n=6), Cfg(steps_per_epoch=2, probe_rows=0))
    assert res.probe_kl is None and res.metrics["probe_kl_end"] is None
    assert res.metrics["effective_lag"] == {}


# ---------------------------------------------------------------- known values
def _out(pi, legal, offs, heads=("a", "b")):
    pi = torch.tensor(pi, dtype=torch.float64)
    legal = torch.tensor(legal, dtype=torch.bool)
    lp = torch.where(legal, torch.log(torch.clamp(pi, min=1e-300)), torch.full_like(pi, -1e9))
    return {"flat_probs": pi, "flat_logp": lp, "flat_legal": legal, "head_offsets": offs,
            "logp": {h: None for h in heads}}


PI = [[0.5, 0.25, 0.25, 0.0], [0.1, 0.0, 0.6, 0.3], [0.0, 0.0, 0.5, 0.5]]
LEGAL = [[1, 1, 1, 0], [1, 0, 1, 1], [0, 0, 1, 1]]
REF = [[0.25, 0.25, 0.5, 0.0], [0.2, 0.0, 0.4, 0.4], [0.0, 0.0, 0.9, 0.1]]
OFFS = [0, 2, 4]                               # head a = cells 0-1, head b = cells 2-3
PHASE = [0, 1, 1]


def test_probe_kl_breakdown_hand_values():
    out = _out(PI, LEGAL, OFFS)
    ref = torch.tensor(REF, dtype=torch.float64)
    ref_lp = torch.where(out["flat_legal"], torch.log(torch.clamp(ref, min=1e-300)),
                         torch.full_like(ref, -1e9))
    acc = M.KLAccumulator()
    acc.add(out, ref_lp, PHASE)
    s = acc.summary(["bid", "play"])
    p, r, lg = np.array(PI), np.array(REF), np.array(LEGAL, bool)
    cell = np.where(lg, p * (np.log(np.where(lg, p, 1) + (p == 0)) - np.log(np.where(lg, r, 1))),
                    0.0)
    cell[p == 0] = 0.0
    rows = cell.sum(1)
    assert s["mean"] == pytest.approx(rows.mean())
    assert s["max_row"] == pytest.approx(rows.max())
    assert s["by_phase"] == {"bid": pytest.approx(rows[0]),
                             "play": pytest.approx(rows[1:].mean())}
    assert s["by_head"]["a"] == pytest.approx(cell[:, :2].sum(1).mean())
    assert s["by_head"]["b"] == pytest.approx(cell[:, 2:].sum(1).mean())
    assert s["by_phase_head"]["play"]["b"] == pytest.approx(cell[1:, 2:].sum(1).mean())


def test_entropy_breakdown_hand_values():
    out = _out(PI, LEGAL, OFFS)
    e = M.entropy_breakdown([out], [np.array(PHASE)], ["bid", "play"])

    def hn(p):
        p = np.asarray(p, float)
        p = p / p.sum()
        q = p[p > 0]
        return float(-(q * np.log(q)).sum() / np.log(len(p)))
    # joint over legal cells
    assert e["bid"]["joint"] == pytest.approx(hn([0.5, 0.25, 0.25]))
    assert e["play"]["joint"] == pytest.approx(np.mean([hn([0.1, 0.6, 0.3]), hn([0.5, 0.5])]))
    # head a: row 0 has 2 legal cells (conditional 2/3, 1/3); rows 1, 2 have < 2
    assert e["bid"]["a"] == pytest.approx(hn([0.5, 0.25]))
    assert math.isnan(e["play"]["a"])
    # head b: row 0 has 1 legal cell; rows 1 and 2 have 2
    assert e["play"]["b"] == pytest.approx(np.mean([hn([0.6, 0.3]), hn([0.5, 0.5])]))


def test_split_half_sign_agreement_hand_values():
    # 2 games -> one per half; keys x (agree), y (disagree), z (only one half)
    game = [0, 0, 0, 1, 1, 1]
    key = ["x", "y", "z", "x", "y", "x"]
    adv = [1.0, 2.0, 5.0, 0.5, -1.0, 0.1]
    r = M.split_half_sign_agreement(game, key, adv, np.random.default_rng(0))
    assert r == {"agreement": 0.5, "groups": 2, "rows": 6}
    assert math.isnan(M.split_half_sign_agreement([0, 0], ["x", "x"], [1, 1],
                                                  np.random.default_rng(0))["agreement"])


def test_held_out_grad_norm_hand_values():
    v = np.array([0.8, 0.2, 0.6, 0.4])
    y = np.array([1.0, 0.0, 1.0, 0.0])
    pr = np.array([0.05, 0.15, 0.95, 0.99])
    h = M.held_out({"win": [(v, y, pr)], "pts": [(v * 10, y * 10 + v, pr)]},
                   {"win": "prob", "pts": "real"})
    brier = float(np.mean((v - y) ** 2))
    assert h["win"]["brier"] == pytest.approx(brier)
    assert h["win"]["bss"] == pytest.approx(1 - brier / 0.25)
    assert h["win"]["by_decile"][0] == pytest.approx(0.04)
    assert h["win"]["by_decile"][1] == pytest.approx(0.04)
    assert h["win"]["by_decile"][9] == pytest.approx(np.mean([0.16, 0.16]))
    assert math.isnan(h["win"]["by_decile"][5])
    yy = y * 10 + v
    assert h["pts"]["explained_variance"] == pytest.approx(1 - np.var(yy - v * 10) / np.var(yy))
    g = M.grad_norm_stats([1.0, 2.0, 3.0, float("nan")])
    assert g == {"median": 2.0, "sd": pytest.approx(np.std([1, 2, 3])),
                 "p99": pytest.approx(np.quantile([1, 2, 3], 0.99))}
    assert M.grad_norm_stats([]) == {}


def test_kl_stop_and_alarm_logic():
    s = M.KLStop({"mode": "stop", "kl_target": 0.1})
    assert s.check(0.1, 1) is None                       # not above the target
    assert s.check(0.11, 2) == "stop" and s.fired["step"] == 2
    assert s.check(0.5, 3) is None                       # once per epoch
    assert M.KLStop(None).check(9.0, 1) is None          # default off
    with pytest.raises(ConfigError):
        M.KLStop({"mode": "halt"})
    with pytest.raises(ConfigError):
        M.KLStop({"mode": "lr_cut", "lr_factor": 1.5})
    with pytest.raises(ConfigError):
        M.KLStop({"mode": "stop", "kl_targt": 0.1})

    m = {"probe_kl_end": 1.2, "ratio": {"p05": 0.5, "p95": 2.6},
         "entropy": {"bid": {"joint": 0.05}, "play": {"joint": 0.9}},
         "neurd": {"neurd_clip_frac": 0.3}, "grad_norm": {"p99": 10.0},
         "sign_agreement": {"agreement": 0.4}, "held_out": {"win": {"brier": 0.3}}}
    names = [a["name"] for a in M.evaluate_alarms(m)]
    assert names == ["probe_kl_max", "ratio_p95_max"]       # defaults
    al = M.evaluate_alarms(m, {"probe_kl_max": None, "ratio_p05_min": 0.8,
                               "entropy_min": 0.1, "neurd_clip_frac_max": 0.1,
                               "grad_norm_p99_max": 5.0, "sign_agreement_min": 0.6,
                               "brier_max": 0.25},
                           entropy_floor={1: 0.95}, phase_names=["bid", "play"])
    got = {(a["name"], a["where"]) for a in al}
    assert got == {("ratio_p95_max", ""), ("ratio_p05_min", ""), ("entropy_min", "bid"),
                   ("entropy_floor", "play"), ("neurd_clip_frac_max", ""),
                   ("grad_norm_p99_max", ""), ("sign_agreement_min", ""),
                   ("brier_max", "win")}
    with pytest.raises(ConfigError, match="unknown keys"):
        M.evaluate_alarms(m, {"kl": 0.1})

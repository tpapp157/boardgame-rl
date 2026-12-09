"""Value families hlgauss and seat_vector, the privileged baseline: heads,
wrapper transforms, loss terms
against float64 numpy, and the Learner wiring."""

import math

import numpy as np
import pytest
import torch

from bgrl.core.batching import collate
from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.game import StreamSpec
from bgrl.games.goofspiel import GOOFSPIEL
from bgrl.learn.aux_targets import final_returns
from bgrl.learn.targets import TargetConfig, build_targets
from bgrl.nn.learner import Learner, LearnerOptions
from bgrl.nn.loss import LossConfig, compute_loss
from bgrl.nn.model import ModelConfig, build_for_game, build_model, check_outputs
from bgrl.nn.testing import sample_items
from bgrl.nn.wrap import (PolicyValue, hlgauss_centers, hlgauss_target, seat_live,
                          value_transform)
from fixtures.tinynet import ACTIONS, SCHEMA, STREAMS, make_batch

FAMS = {"win": "seat_vector", "margin": "hlgauss"}
CFG = ModelConfig(dim=16, blocks=1, heads=2, value_family=FAMS, max_seats=3,
                  hlgauss={"margin": {"lo": -2.0, "hi": 2.0, "bins": 21}})


def _phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _np_hlgauss_target(y, lo, hi, K):
    w = (hi - lo) / K
    sig = 0.75 * w
    y = np.clip(y, lo, hi)
    e = lo + w * np.arange(K + 1)
    c = _phi((e[None, :] - y[:, None]) / sig)
    t = c[:, 1:] - c[:, :-1]
    return t / t.sum(1, keepdims=True)


def _model(seed=0, cfg=CFG):
    torch.manual_seed(seed)
    return build_model(SCHEMA, ACTIONS, STREAMS, cfg)


# ---------------------------------------------------------------------------
# hlgauss
def test_hlgauss_target_sums_to_one_and_mean_recovers_y():
    lo, hi, K = -1.0, 1.0, 41
    y = torch.linspace(lo, hi, 201, dtype=torch.float64)
    t = hlgauss_target(y, lo, hi, K)
    assert torch.allclose(t.sum(1), torch.ones_like(y), atol=1e-12)
    assert (t >= 0).all()
    mean = (t * hlgauss_centers(lo, hi, K, t)).sum(1)
    assert float((mean - y).abs().max()) < (hi - lo) / K          # within a bin
    # exact away from the edges; within ~3 sigma of an edge the renormalised
    # (truncated) Gaussian biases the mean inward (1.8e-4 at lo + 0.1, K = 41)
    inner = (y > lo + 0.25) & (y < hi - 0.25)                    # >= 6.8 sigma
    assert float((mean - y)[inner].abs().max()) < 1e-6
    np.testing.assert_allclose(t.numpy(), _np_hlgauss_target(y.numpy(), lo, hi, K), atol=1e-12)
    # out-of-range targets are clamped to the edge bins
    t2 = hlgauss_target(torch.tensor([5.0, -5.0], dtype=torch.float64), lo, hi, K)
    assert t2[0, -1] > 0.4 and t2[1, 0] > 0.4


def test_hlgauss_head_wrapper_and_loss():
    m = _model().eval()
    assert m.value_params["margin"] == {"lo": -2.0, "hi": 2.0, "bins": 21}
    pv = PolicyValue(m, ACTIONS, STREAMS)
    assert pv.value_family == FAMS
    batch = make_batch(pv, n=10, seed=3)
    batch["player_count"] = np.array([3, 2] * 5, np.int8)
    tb = {k: torch.as_tensor(v) for k, v in batch.items()}
    raw = m(tb)
    check_outputs(raw, tb, ACTIONS, m.streams, m.value_family, m.value_params)
    assert raw["value_logits"]["margin"].shape == (10, 21)
    out = pv(tb)
    l = out["value_raw"]["margin"].double()
    c = hlgauss_centers(-2.0, 2.0, 21, l)
    assert torch.allclose(out["value"]["margin"].double(), (torch.softmax(l, -1) * c).sum(-1),
                          atol=1e-6)
    cfg = LossConfig(alpha={}, value_family=FAMS, value_params=pv.value_params,
                     value_coef={"win": 0.0})
    _, parts = compute_loss(out, tb, {}, cfg)
    y = batch["v_hat:margin"].astype(np.float64)
    vw = batch["value_w"].astype(np.float64)
    t = _np_hlgauss_target(np.where(vw > 0, y, 0.0), -2.0, 2.0, 21)
    ls = torch.log_softmax(l, -1).detach().numpy()
    exp = (vw * -(t * ls).sum(1)).sum() / 10
    assert float(parts["L_v:margin"]) == pytest.approx(exp, rel=1e-5)
    assert "L_v:win" not in parts


# ---------------------------------------------------------------------------
# seat_vector
def test_seat_vector_transform_live_mask_and_slot0():
    torch.manual_seed(0)
    logits = torch.randn(4, 3, dtype=torch.float64)
    batch = {"player_count": np.array([3, 2, 1, 3], np.int8)}
    v, seats = value_transform("seat_vector", {"mode": "softmax", "max_seats": 3},
                               logits, batch)
    live = seat_live(batch, 4, 3, logits.device)
    assert torch.equal(live, torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 1, 1]]).bool())
    assert torch.allclose(seats.sum(1), torch.ones(4, dtype=torch.float64))
    assert (seats[~live] == 0).all()
    assert torch.equal(v, seats[:, 0])                     # slot 0 = the acting seat
    assert float(v[2]) == pytest.approx(1.0)               # 1 live seat
    ref = torch.softmax(logits[1, :2], 0)
    assert torch.allclose(seats[1, :2], ref)
    v2, s2 = value_transform("seat_vector", {"mode": "sigmoid", "max_seats": 3}, logits, {})
    assert torch.allclose(v2, torch.sigmoid(logits[:, 0])) and (s2 > 0).all()
    v3, _ = value_transform("seat_vector", {"mode": "identity", "max_seats": 3}, logits, {})
    assert torch.equal(v3, logits[:, 0])


def test_seat_vector_slot0_is_the_acting_seat_end_to_end():
    """final_returns (relative order) feeds the seat_vector loss;
    slot 0 of its target is the acting player's return, and fitting the
    logits makes the wrapper's value (slot 0) the acting seat's outcome."""
    rec = {"steps": {"player": np.array([0, 1, 2, 0, 1])},
           "meta": {"finished": True}, "returns": {"win": np.array([0.0, 1.0, 0.0])}}
    (tgt_builder,) = final_returns([StreamSpec("win", "prob")], max_seats=3)
    tgt, msk = tgt_builder.build(rec)
    ret = rec["returns"]["win"]
    np.testing.assert_array_equal(tgt[:, 0], ret[rec["steps"]["player"]])
    assert (msk == 1).all()
    T = len(msk)
    logits = torch.zeros(T, 3, requires_grad=True)
    out = {"flat_logits": torch.zeros(T, 1), "flat_probs": torch.ones(T, 1),
           "flat_logp": torch.zeros(T, 1), "flat_legal": torch.ones(T, 1, dtype=torch.bool),
           "head_offsets": [0, 1], "logp": {"x": torch.zeros(T, 1)},
           "value_raw": {"win": logits}}
    batch = {"aux:returns:win": torch.as_tensor(tgt), "aux_mask:returns:win": torch.as_tensor(msk),
             "v_hat:win": torch.as_tensor(tgt[:, 0]), "value_w": torch.ones(T),
             "policy_w": torch.zeros(T), "mu": torch.ones(T), "adv": torch.zeros(T),
             "act_index": torch.full((T,), -1), "player_count": torch.full((T,), 3)}
    cfg = LossConfig(alpha={}, value_family={"win": "seat_vector"},
                     value_params={"win": {"mode": "softmax", "max_seats": 3}})
    opt = torch.optim.Adam([logits], lr=0.2)
    for _ in range(300):
        out["value_raw"] = {"win": logits}
        loss, _ = compute_loss(out, batch, {}, cfg)
        opt.zero_grad()
        loss.backward()
        opt.step()
    v, seats = value_transform("seat_vector", {"mode": "softmax"}, logits.detach(),
                               {"player_count": batch["player_count"]})
    np.testing.assert_allclose(v.numpy(), ret[rec["steps"]["player"]], atol=0.02)
    np.testing.assert_allclose(seats.numpy(), tgt, atol=0.02)


@pytest.mark.parametrize("mode", ["softmax", "sigmoid", "identity"])
def test_seat_vector_loss_vs_numpy(mode):
    g = np.random.default_rng(5)
    B, S = 8, 4
    l = torch.as_tensor(g.normal(size=(B, S)))
    pc = np.array([4, 3, 2, 1, 4, 3, 2, 4])
    vec = g.random((B, S)) if mode != "identity" else g.normal(size=(B, S))
    has = np.array([1, 1, 0, 1, 0, 1, 1, 0], np.float64)
    vw = np.array([1, 0, 1, 1, 1, 1, 0.5, 1])
    yv = g.random(B)
    out = {"flat_logits": torch.zeros(B, 1, dtype=torch.float64),
           "flat_probs": torch.ones(B, 1, dtype=torch.float64),
           "flat_logp": torch.zeros(B, 1, dtype=torch.float64),
           "flat_legal": torch.ones(B, 1, dtype=torch.bool), "head_offsets": [0, 1],
           "logp": {"x": torch.zeros(B, 1)}, "value_raw": {"s": l}}
    batch = {"v_seats:s": vec, "v_seats_mask:s": has, "v_hat:s": yv, "value_w": vw,
             "policy_w": np.zeros(B), "mu": np.ones(B), "adv": np.zeros(B),
             "act_index": np.full(B, -1), "player_count": pc}
    cfg = LossConfig(alpha={}, value_family={"s": "seat_vector"},
                     value_params={"s": {"mode": mode, "max_seats": S}})
    _, parts = compute_loss(out, batch, {}, cfg)
    L = l.numpy()
    live = np.arange(S)[None, :] < pc[:, None]
    exp = 0.0
    for b in range(B):
        lv = live[b]
        if mode == "softmax":
            z = np.where(lv, L[b], -np.inf)
            lq = z - np.log(np.exp(z - z.max()).sum()) - z.max()
            if has[b]:
                t = np.where(lv, np.maximum(vec[b], 0), 0)
                t = t / t.sum()
                el = -(t[lv] * lq[lv]).sum()
            else:
                q0 = np.exp(lq[0])
                y = yv[b]
                el = -(y * lq[0] + ((1 - y) * np.log(1 - q0) if lv.sum() > 1 else 0.0))
        elif mode == "sigmoid":
            def bce(x, t):
                return np.maximum(x, 0) - x * t + np.log1p(np.exp(-abs(x)))
            el = bce(L[b], np.clip(vec[b], 0, 1))[lv].sum() if has[b] else bce(L[b, 0], yv[b])
        else:
            el = ((L[b] - vec[b]) ** 2)[lv].sum() if has[b] else (L[b, 0] - yv[b]) ** 2
        exp += vw[b] * el
    assert float(parts["L_v:s"]) == pytest.approx(exp / B, rel=1e-9)


# ---------------------------------------------------------------------------
# privileged baseline
def _goof_priv_batch(pv, seed=0):
    items, legal = sample_items(GOOFSPIEL, view="privileged", seed=seed, max_items=8)
    enc = GOOFSPIEL.encoder
    batch, _ = collate(enc.schema, items, view="privileged", legal=legal, actions=enc.actions)
    tb = {k: torch.as_tensor(v) for k, v in batch.items()}
    B = len(items)
    g = np.random.default_rng(seed)
    with torch.no_grad():
        o = pv(tb)
    a = torch.as_tensor([int(torch.multinomial(o["flat_probs"][b], 1)) for b in range(B)])
    tb.update({"act_index": a, "mu": o["flat_probs"].gather(1, a[:, None])[:, 0],
               "adv": torch.as_tensor(g.normal(size=B)),
               "value_w": torch.as_tensor((g.random(B) < 0.6).astype(np.float32)),
               "v_hat:win": torch.as_tensor(g.random(B).astype(np.float32)),
               "v_hat:margin": torch.as_tensor(g.normal(size=B).astype(np.float32))})
    return tb


def test_privileged_baseline_loss_and_refusals():
    torch.manual_seed(0)
    m = build_for_game(GOOFSPIEL, ModelConfig(dim=16, blocks=1, heads=2))
    pv = PolicyValue(m, GOOFSPIEL.encoder.actions, GOOFSPIEL.streams)
    tb = _goof_priv_batch(pv)
    out = pv(tb)
    assert set(out["privileged_value"]) == {"win", "margin"}
    cfg = LossConfig(alpha={}, value_family=pv.value_family, c_pb=0.5)
    _, parts = compute_loss(out, tb, {}, cfg)
    vw = tb["value_w"].double().numpy()
    B = len(vw)
    lw = out["privileged_value_raw"]["win"].detach().double().numpy()
    y = np.where(vw > 0, tb["v_hat:win"].double().numpy(), 0)
    bce = np.maximum(lw, 0) - lw * y + np.log1p(np.exp(-abs(lw)))
    assert float(parts["L_pb:win"]) == pytest.approx(0.5 * (vw * bce).sum() / B, rel=1e-5)
    lm = out["privileged_value_raw"]["margin"].detach().double().numpy()
    ym = np.where(vw > 0, tb["v_hat:margin"].double().numpy(), 0)
    assert float(parts["L_pb:margin"]) == pytest.approx(0.5 * (vw * (lm - ym) ** 2).sum() / B,
                                                        rel=1e-5)
    assert float(parts["L_pb"]) == pytest.approx(float(parts["L_pb:win"] + parts["L_pb:margin"]))
    # 'ret:<s>' overrides v_hat as the baseline target
    tb2 = dict(tb, **{"ret:win": torch.ones(B)})
    _, p2 = compute_loss(out, tb2, {}, cfg)
    assert float(p2["L_pb:win"]) != pytest.approx(float(parts["L_pb:win"]))
    # infoset-view batch: no privileged outputs -> refused
    info = {k: v for k, v in tb.items() if k != "opp_bids"}
    with pytest.raises(SchemaError, match="privileged"):
        compute_loss(pv(info), info, {}, cfg)
    with pytest.raises(ConfigError):
        LossConfig(c_pb=-1.0)
    # the baseline is refused at lam < 1 (Baisero & Amato)
    rec = {"meta": {"finished": True, "seed": 0}, "returns": {"win": np.array([1.0, 0.0])},
           "steps": {"player": np.array([0, 1]), "behavior_prob": np.array([0.5, 0.5]),
                     "temperature": np.ones(2), "sampled": np.ones(2, bool),
                     "value:win": np.array([0.5, 0.5])}}
    with pytest.raises(ConfigError, match="lam"):
        build_targets(rec, [StreamSpec("win", "prob", lam=0.9)],
                      TargetConfig(targets="gae", privileged_baseline=True))


def test_learner_with_new_families_and_privileged_baseline():
    """Learner wiring: value_params and c_pb reach LossConfig; train_step
    runs on hlgauss + seat_vector heads; the privileged critic trains."""
    torch.manual_seed(0)
    L = Learner(lambda: _model(), SCHEMA, ACTIONS, STREAMS, LearnerOptions(lr=1e-2))
    assert L._loss_base.value_params["margin"]["bins"] == 21
    batch = make_batch(L.model, n=12, seed=4)
    batch["player_count"] = np.full(12, 3, np.int8)
    res = L.train_step(batch)
    assert {"L_v:win", "L_v:margin"} <= set(res.parts)
    assert all(math.isfinite(v) for v in res.parts.values())

    gcfg = ModelConfig(dim=16, blocks=1, heads=2)
    G = Learner(lambda: build_for_game(GOOFSPIEL, gcfg), GOOFSPIEL.encoder.schema,
                GOOFSPIEL.encoder.actions, GOOFSPIEL.streams, LearnerOptions(lr=1e-2, c_pb=1.0))
    tb = _goof_priv_batch(G.model, seed=1)
    tb["policy_w"] = torch.ones(len(tb["mu"]))
    before = {n: p.detach().clone() for n, p in G.net.named_parameters()
              if n.startswith("priv_value")}
    res = G.train_step({k: v.numpy() for k, v in tb.items()})
    assert "L_pb" in res.parts
    after = dict(G.net.named_parameters())
    assert any(not torch.equal(before[n], after[n]) for n in before)


def test_value_params_errors():
    with pytest.raises(ConfigError, match="hlgauss"):
        LossConfig(value_family={"x": "hlgauss"})
    with pytest.raises(ConfigError, match="hi > lo"):
        build_model(SCHEMA, ACTIONS, STREAMS, ModelConfig(
            dim=8, heads=2, value_family={"margin": "hlgauss"},
            hlgauss={"lo": 1.0, "hi": 0.0}))
    with pytest.raises(ConfigError, match="max_seats"):
        build_model(SCHEMA, ACTIONS, STREAMS, ModelConfig(
            dim=8, heads=2, value_family={"win": "seat_vector"}))   # ACTIONS has none
    with pytest.raises(ConfigError, match="value_params"):
        PolicyValue(torch.nn.Linear(1, 1), ACTIONS, STREAMS,
                    value_family={"win": "sigmoid_scalar", "margin": "hlgauss"})
    # build_for_game fills max_seats from the GameModule
    m = build_for_game(GOOFSPIEL, ModelConfig(dim=8, heads=2,
                                              value_family={"win": "seat_vector"}))
    assert m.value_params["win"] == {"max_seats": GOOFSPIEL.max_seats, "mode": "softmax"}
    assert '"max_seats":' + str(GOOFSPIEL.max_seats) in m.builder_config.replace(" ", "")

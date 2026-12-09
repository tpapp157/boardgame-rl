"""ppo_mmd / pg operators, batch advantage norms, prox (fixed /
adaptive), entropy floor, ce_to_target -- each vs float64 numpy."""

import numpy as np
import pytest
import torch

from bgrl.core.errors import ConfigError, SchemaError
from bgrl.nn.learner import Learner, LearnerOptions
from bgrl.nn.loss import LossConfig, compute_loss
from bgrl.nn.wrap import joint_softmax
from fixtures.tinynet import ACTIONS, SCHEMA, STREAMS, build_tiny, make_batch

W1, W2 = 4, 3
C = W1 + W2


def make(B=8, seed=0):
    g = np.random.default_rng(seed)
    raw = torch.tensor(g.normal(size=(B, C)) * 2.0, dtype=torch.float64, requires_grad=True)
    legal = torch.tensor(g.random((B, C)) < 0.7)
    for b in range(B):
        legal[b, g.integers(W1)] = True
        legal[b, W1 + g.integers(W2)] = True
    legal[0] = False                                  # row 0: exactly one legal cell
    legal[0, 1] = True
    z, probs, logp, _ = joint_softmax(raw, legal)
    chosen = np.zeros((B, C), bool)
    for b in range(B):
        chosen[b, g.choice(np.flatnonzero(legal[b].numpy()))] = True
    out = {"flat_logits": z, "flat_legal": legal, "flat_probs": probs, "flat_logp": logp,
           "head_offsets": [0, W1, C], "logp": {"a": logp[:, :W1], "b": logp[:, W1:]},
           "value": {}, "value_raw": {}}
    batch = {"act:a": torch.tensor(chosen[:, :W1]), "act:b": torch.tensor(chosen[:, W1:]),
             "mu": torch.tensor(g.uniform(0.05, 1.0, B)),
             "adv": torch.tensor(g.normal(size=B)),
             "policy_w": torch.tensor((g.random(B) < 0.8).astype(float)),
             "row_w": torch.tensor(g.uniform(0.5, 1.5, B)),
             "phase": torch.tensor(g.integers(0, 2, B)),
             "value_w": torch.zeros(B)}
    batch["policy_w"][1] = 1.0
    return out, batch, chosen


def np_view(out, batch, chosen):
    pi = out["flat_probs"].detach().numpy()
    lp = out["flat_logp"].detach().numpy()
    L = out["flat_legal"].numpy()
    a = chosen.argmax(1)
    B = len(a)
    pa = pi[np.arange(B), a]
    mu, A = batch["mu"].numpy(), batch["adv"].numpy()
    p = batch["policy_w"].numpy()
    w = p * batch["row_w"].numpy()
    A = np.where(p > 0, A, 0.0)
    return pi, lp, L, a, pa, lp[np.arange(B), a], mu, A, p, w


def cfgx(**kw):
    return LossConfig(**kw)


def test_ppo_mmd_matches_numpy():
    out, batch, ch = make()
    _, parts = compute_loss(out, batch, {}, cfgx(operator="ppo_mmd", ppo_clip=0.2))
    pi, lp, L, a, pa, lpa, mu, A, p, w = np_view(out, batch, ch)
    r = pa / np.maximum(mu, 1e-8)
    want = -(w * np.minimum(r * A, np.clip(r, 0.8, 1.2) * A)).sum() / len(r)
    assert parts["L_pol"].item() == pytest.approx(want, rel=1e-10)
    frac = ((np.abs(r - 1) > 0.2) & (p > 0)).sum() / (p > 0).sum()
    assert parts["ppo_clip_frac"].item() == pytest.approx(frac)


def test_pg_matches_numpy_and_ratio_has_no_grad():
    out, batch, ch = make(seed=1)
    loss, parts = compute_loss(out, batch, {}, cfgx(operator="pg", pg_rho_bar=1.0))
    pi, lp, L, a, pa, lpa, mu, A, p, w = np_view(out, batch, ch)
    c = np.minimum(pa / mu, 1.0)
    want = -(w * c * A * lpa).sum() / len(c)
    assert parts["L_pol"].item() == pytest.approx(want, rel=1e-10)
    # gradient wrt logp(a) only (ratio stop-gradient): d/dz equals -(w c A /B) dlogpi/dz
    z = out["flat_logits"]
    g, = torch.autograd.grad(loss, z)
    pi_t = out["flat_probs"].detach().numpy()
    oh = ch.astype(float)
    Lf = L.astype(float)
    exp = -(w * c * A)[:, None] * (oh - pi_t) * Lf / len(c)
    np.testing.assert_allclose(g.numpy() * Lf, exp, atol=1e-10)


@pytest.mark.parametrize("mode", ["batch", "batch_scale"])
def test_batch_adv_norms(mode):
    out, batch, ch = make(seed=2)
    _, parts = compute_loss(out, batch, {}, cfgx(operator="pg", adv_norm=mode,
                                                 pg_rho_bar=100.0))
    pi, lp, L, a, pa, lpa, mu, A, p, w = np_view(out, batch, ch)
    pol = p > 0
    if mode == "batch":
        An = (A - A[pol].mean()) / (A[pol].std() + 1e-8)
    else:
        An = A / (np.sqrt((A[pol] ** 2).mean()) + 1e-8)
    An = np.where(pol, An, 0.0)
    want = -(w * (pa / mu) * An * lpa).sum() / len(A)
    assert parts["L_pol"].item() == pytest.approx(want, rel=1e-9)


def test_prox_and_entropy_and_ce():
    out, batch, ch = make(seed=3)
    snap_out, _, _ = make(seed=4)
    snap = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in snap_out.items()}
    snap["flat_legal"] = out["flat_legal"]
    B = len(ch)
    t = np.zeros((B, C))
    t[2, 0], t[2, W1] = 0.6, 0.4
    tm = np.zeros(B, bool)
    tm[2] = True
    batch["target_policy:a"] = torch.tensor(t[:, :W1])
    batch["target_policy:b"] = torch.tensor(t[:, W1:])
    batch["target_policy_mask"] = torch.tensor(tm)
    floor = {0: 0.9, 1: 0.5}
    c = cfgx(prox_coef=0.3, entropy_floor=floor, c_ent=2.0, c_ce=0.7)
    loss, parts = compute_loss(out, batch, {}, c, snapshot=snap)
    pi, lp, L, *_ = np_view(out, batch, ch)
    slp = snap["flat_logp"].numpy()
    kl = np.where(L, pi * (lp - slp), 0).sum(1).mean()
    assert parts["kl:prox"].item() == pytest.approx(kl, rel=1e-10)
    assert parts["L_prox"].item() == pytest.approx(0.3 * kl, rel=1e-10)
    n = L.sum(1)
    H = -np.where(L, pi * lp, 0).sum(1) / np.log(np.maximum(n, 2))
    H = np.where(n > 1, H, 1.0)
    fl = np.array([floor[int(ph)] for ph in batch["phase"].numpy()])
    fl = np.where(n > 1, fl, 0.0)                     # one-legal row: no penalty
    assert parts["L_ent"].item() == pytest.approx(2.0 * np.maximum(fl - H, 0).sum() / B,
                                                  rel=1e-10)
    ce = (tm * np.where(L, -t * lp, 0).sum(1)).sum() / B
    assert parts["L_ce"].item() == pytest.approx(0.7 * ce, rel=1e-10)
    with pytest.raises(SchemaError):
        compute_loss(out, batch, {}, c)                # prox without snapshot


def test_config_checks():
    for kw in ({"operator": "x"}, {"adv_norm": "x"}, {"ppo_clip": 0.0}, {"pg_rho_bar": 0},
               {"prox_coef": -1}, {"entropy_floor": {"draw": 0.5}},
               {"entropy_floor": {0: 1.5}}):
        with pytest.raises(ConfigError):
            LossConfig(**kw)


def learner(**prox):
    torch.manual_seed(0)
    return Learner(lambda: build_tiny(SCHEMA, ACTIONS, STREAMS, {}), SCHEMA, ACTIONS, STREAMS,
                   LearnerOptions(lr=1e-2, prox=prox))


def test_prox_zero_right_after_sync_and_positive_after_steps():
    L = learner(mode="fixed", coef=0.5, kl_target=0.02)
    batch = make_batch(L.model, seed=1)
    r0 = L.train_step(batch)
    assert r0.parts["kl:prox"] == pytest.approx(0.0, abs=1e-12)
    r1 = L.train_step(batch)
    assert r1.parts["kl:prox"] > 0 and r1.parts["L_prox"] == pytest.approx(
        0.5 * r1.parts["kl:prox"])
    L.sync_snapshot()
    assert L.train_step(batch).parts["kl:prox"] == pytest.approx(0.0, abs=1e-12)
    assert L.end_epoch() is None                       # fixed: no adaptation
    assert L.prox_coef == 0.5


def test_adaptive_coef_doubles_and_halves():
    L = learner(mode="adaptive", coef=0.4, kl_target=0.02)
    assert L.adapt_prox(0.031)["coef"] == pytest.approx(0.8)      # > 1.5 * target
    assert L.adapt_prox(0.029)["coef"] == pytest.approx(0.8)      # inside the band
    assert L.adapt_prox(0.0134)["coef"] == pytest.approx(0.8)     # >= target / 1.5
    assert L.adapt_prox(0.013)["coef"] == pytest.approx(0.4)      # < target / 1.5
    L._prox_kls = [0.1, 0.2]
    rep = L.end_epoch()
    assert rep["kl"] == pytest.approx(0.15) and L.prox_coef == pytest.approx(0.8)
    assert L.end_epoch(prox_kl=0.001)["coef"] == pytest.approx(0.4)
    with pytest.raises(ConfigError):
        learner(mode="fixed", coef=0.0)
    off = learner()
    assert off.prox_coef == 0.0 and off.end_epoch() is None


@pytest.mark.parametrize("op", ["neurd", "ppo_mmd", "pg"])
@pytest.mark.parametrize("norm", ["none", "batch", "batch_scale"])
def test_balance_weight_equals_repeating_rows(op, norm):
    """A row with balance_w = 2 counts like the row twice with weight 1, in the
    policy, KL, entropy-floor and cross-entropy terms. Ones change nothing."""
    out, batch, ch = make(seed=3)
    B = len(ch)
    t = np.zeros((B, C))
    t[:, 0] = 1.0
    batch["target_policy:a"] = torch.tensor(t[:, :W1])
    batch["target_policy:b"] = torch.tensor(t[:, W1:])
    ref = torch.where(out["flat_legal"], out["flat_logp"].detach() * 1.3, out["flat_logp"].detach())
    c = cfgx(operator=op, adv_norm=norm, alpha={"m": 0.5}, prox_coef=0.3,
             entropy_floor={0: 0.99, 1: 0.99}, c_ent=2.0, c_ce=0.7)

    def parts(o, b, r):
        return compute_loss(o, b, {"m": r}, c, snapshot={"flat_logp": r})[1]

    def take(d, idx):
        return {k: v[idx] if torch.is_tensor(v) and v.dim() and v.shape[0] == B else
                take(v, idx) if isinstance(v, dict) else v for k, v in d.items()}
    weight = torch.tensor([2.0 if i % 3 == 0 else 1.0 for i in range(B)], dtype=torch.float64)
    got = parts(out, {**batch, "balance_w": weight}, ref)
    idx = torch.tensor([i for i in range(B) for _ in range(int(weight[i]))])
    want = parts(take(out, idx), take(batch, idx), ref[idx])
    plain = parts(out, batch, ref)
    ones = parts(out, {**batch, "balance_w": torch.ones(B, dtype=torch.float64)}, ref)
    for k in ("L_pol", "kl:m", "L_prox", "L_ent", "L_ce"):
        assert got[k].item() * B == pytest.approx(want[k].item() * len(idx), rel=1e-9), k
        assert got[k].item() != pytest.approx(plain[k].item(), rel=1e-4), k
        assert ones[k].item() == pytest.approx(plain[k].item(), rel=1e-12), k

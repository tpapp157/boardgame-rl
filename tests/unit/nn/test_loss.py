"""compute_loss: neurd, reference KL, values, aux."""

import numpy as np
import pytest
import torch

from bgrl.core.errors import ConfigError, SchemaError
from bgrl.nn.loss import AuxLossSpec, LossConfig, compute_loss
from bgrl.nn.wrap import joint_softmax

W1, W2 = 5, 3                      # two heads, flat widths
C = W1 + W2


def make(B=6, seed=0, dtype=torch.float64, shift=0.0):
    g = np.random.default_rng(seed)
    raw = torch.tensor(g.normal(size=(B, C)) * 2.0 + shift, dtype=dtype,
                       requires_grad=True)
    legal = torch.tensor(g.random((B, C)) < 0.7)
    for b in range(B):                               # every row: >= 1 legal per head
        legal[b, g.integers(W1)] = True
        legal[b, W1 + g.integers(W2)] = True
    z, probs, logp, _ = joint_softmax(raw, legal)
    chosen = np.zeros((B, C), bool)
    for b in range(B):
        idx = np.flatnonzero(legal[b].numpy())
        chosen[b, g.choice(idx)] = True
    out = {"flat_logits": z, "flat_legal": legal, "flat_probs": probs, "flat_logp": logp,
           "head_offsets": [0, W1, C], "logp": {"a": logp[:, :W1], "b": logp[:, W1:]},
           "value": {}, "value_raw": {}, "n_all_illegal": (~legal.any(1)).sum()}
    batch = {"act:a": torch.tensor(chosen[:, :W1]), "act:b": torch.tensor(chosen[:, W1:]),
             "mu": torch.tensor(g.uniform(0.05, 1.0, B)),
             "adv": torch.tensor(g.normal(size=B)),
             "policy_w": torch.tensor((g.random(B) < 0.8).astype(float)),
             "row_w": torch.tensor(g.uniform(0.5, 1.5, B)),
             "value_w": torch.tensor((g.random(B) < 0.5).astype(float))}
    return raw, out, batch, g


def np_neurd(out, batch, beta=2.0, clip=100.0, eps=1e-8):
    z = out["flat_logits"].detach().numpy().astype(np.float64)
    L = out["flat_legal"].numpy().astype(np.float64)
    pi = out["flat_probs"].detach().numpy()
    oh = np.concatenate([batch["act:a"].numpy(), batch["act:b"].numpy()], 1).astype(float)
    mu, A = batch["mu"].numpy(), batch["adv"].numpy()
    w = batch["policy_w"].numpy() * batch["row_w"].numpy()
    g = A / np.maximum(mu, eps)
    pa = (pi * oh).sum(1)
    y = np.clip(g[:, None] * (oh - pa[:, None]), -clip, clip) * L
    zbar = (z * L).sum(1) / np.maximum(L.sum(1), 1)
    zh = (z * L - zbar[:, None]) * L
    yg = (zh < beta) * np.maximum(y, 0) + (zh > -beta) * np.minimum(y, 0)
    return -(w * (yg * zh).sum(1)).sum() / len(w)


def cfg(**kw):
    kw.setdefault("value_family", {"win": "sigmoid_scalar", "score": "real_scalar"})
    return LossConfig(**kw)


def test_neurd_matches_numpy():
    _, out, batch, _ = make()
    loss, parts = compute_loss(out, batch, {}, cfg())
    assert abs(parts["L_pol"].item() - np_neurd(out, batch)) < 1e-10
    assert torch.isclose(loss.detach(), parts["loss"])
    assert 0.0 <= parts["neurd_clip_frac"].item() <= 1.0
    assert 0.0 <= parts["neurd_gate_frac"].item() <= 1.0
    # tighter clip / beta exercise the diagnostics against numpy as well
    _, p2 = compute_loss(out, batch, {}, cfg(neurd_clip=0.3, neurd_beta=0.5))
    assert abs(p2["L_pol"].item() - np_neurd(out, batch, beta=0.5, clip=0.3)) < 1e-10
    assert p2["neurd_clip_frac"].item() > 0


def test_neurd_gradient_sign():
    raw, out, batch, _ = make(B=1, seed=3)
    batch.update(adv=torch.tensor([1.0]), policy_w=torch.tensor([1.0]),
                 row_w=torch.tensor([1.0]), mu=torch.tensor([0.5]))
    loss, _ = compute_loss(out, batch, {}, cfg(neurd_beta=1e9))
    loss.backward()
    a = int(torch.cat([batch["act:a"], batch["act:b"]], 1)[0].nonzero()[0, 0])
    legal = out["flat_legal"][0]
    gr = raw.grad[0]
    assert gr[a] < 0                                 # gradient descent raises z_a
    others = [c for c in range(C) if legal[c] and c != a]
    assert all(gr[c] > 0 for c in others)
    assert all(gr[c] == 0 for c in range(C) if not legal[c])


def test_centering_spans_heads():
    _, o1, b1, _ = make(seed=5)
    _, o2, b2, _ = make(seed=5, shift=3.7)           # constant shift of ALL heads
    l1 = compute_loss(o1, b1, {}, cfg())[1]["L_pol"]
    l2 = compute_loss(o2, b2, {}, cfg())[1]["L_pol"]
    assert abs(l1.item() - l2.item()) < 1e-9


def test_gate_blocks_increase_above_beta():
    raw, out, batch, _ = make(B=1, seed=7)
    a = int(torch.cat([batch["act:a"], batch["act:b"]], 1)[0].nonzero()[0, 0])
    with torch.no_grad():
        raw[0, a] += 50.0                            # centered z_a >> beta
    z, probs, logp, _ = joint_softmax(raw, out["flat_legal"])
    out.update(flat_logits=z, flat_probs=probs, flat_logp=logp)
    batch.update(adv=torch.tensor([1.0]), policy_w=torch.tensor([1.0]))
    loss, parts = compute_loss(out, batch, {}, cfg())
    loss.backward()
    assert raw.grad[0, a] >= 0                       # the increase is blocked
    assert parts["neurd_gate_frac"].item() > 0


def test_nan_mu_policy_row_raises_value_row_ok():
    _, out, batch, _ = make()
    batch["policy_w"] = torch.tensor([1.0, 0, 1, 1, 1, 1])
    mu = batch["mu"].clone()
    mu[1] = float("nan")
    batch["mu"] = mu
    loss, _ = compute_loss(out, batch, {}, cfg())
    assert torch.isfinite(loss)
    mu = mu.clone()
    mu[0] = float("nan")
    batch["mu"] = mu
    with pytest.raises(SchemaError):
        compute_loss(out, batch, {}, cfg())


def test_ref_kl_matches_numpy_and_alpha():
    _, out, batch, g = make()
    rl = torch.tensor(g.normal(size=(6, C)))
    _, _, ref_logp, _ = joint_softmax(rl, out["flat_legal"])
    _, parts = compute_loss(out, batch, {"magnet": ref_logp}, cfg(alpha={"magnet": 0.05}))
    pi = out["flat_probs"].detach().numpy()
    lp = out["flat_logp"].detach().numpy()
    L = out["flat_legal"].numpy()
    kl = np.where(L, pi * (lp - ref_logp.numpy()), 0).sum(1).mean()
    assert abs(parts["kl:magnet"].item() - kl) < 1e-10
    assert abs(parts["L_ref"].item() - 0.05 * kl) < 1e-12
    # KL to itself is zero
    _, p0 = compute_loss(out, batch, {"m": out["flat_logp"].detach()}, cfg(alpha={"m": 1.0}))
    assert abs(p0["kl:m"].item()) < 1e-12
    with pytest.raises(ConfigError):
        compute_loss(out, batch, {}, cfg(alpha={"magnet": 0.05}))


def _with_values(out, batch, g):
    B = batch["mu"].shape[0]
    lw = torch.tensor(g.normal(size=B), requires_grad=True)
    ls = torch.tensor(g.normal(size=B), requires_grad=True)
    out["value_raw"] = {"win": lw, "score": ls}
    out["value"] = {"win": torch.sigmoid(lw), "score": ls}
    batch["v_hat:win"] = torch.tensor(g.uniform(-0.1, 1.1, B))
    batch["v_hat:score"] = torch.tensor(g.normal(size=B))
    return lw.detach().numpy(), ls.detach().numpy()


def test_values_match_numpy():
    _, out, batch, g = make()
    lw, ls = _with_values(out, batch, g)
    v = batch["value_w"].numpy()
    y = np.clip(batch["v_hat:win"].numpy(), 0, 1)
    p = 1 / (1 + np.exp(-lw))
    bce = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    ys = batch["v_hat:score"].numpy()
    _, parts = compute_loss(out, batch, {}, cfg(value_coef={"win": 1.0, "score": 0.5}))
    assert abs(parts["L_v:win"].item() - (v * bce).sum() / 6) < 1e-10
    assert abs(parts["L_v:score"].item() - 0.5 * (v * (ls - ys) ** 2).sum() / 6) < 1e-10
    _, ph = compute_loss(out, batch, {}, cfg(value_loss={"score": "huber"}, huber_delta=0.5))
    d = np.abs(ls - ys)
    hub = np.where(d < 0.5, 0.5 * d * d, 0.5 * (d - 0.25))
    assert abs(ph["L_v:score"].item() - (v * hub).sum() / 6) < 1e-10


def test_value_mask_halving_halves_loss():
    _, out, batch, g = make()
    _with_values(out, batch, g)
    batch["value_w"] = torch.ones(6, dtype=torch.float64)
    full = compute_loss(out, batch, {}, cfg())[1]
    batch["value_w"] = torch.full((6,), 0.5, dtype=torch.float64)
    half = compute_loss(out, batch, {}, cfg())[1]
    for s in ("win", "score"):
        assert abs(half[f"L_v:{s}"].item() - 0.5 * full[f"L_v:{s}"].item()) < 1e-12
    # zero rows stay in the 1/B and NaN targets on them are harmless
    batch["value_w"] = torch.tensor([1.0, 0, 0, 0, 0, 0], dtype=torch.float64)
    vh = batch["v_hat:win"].clone()
    vh[3] = float("nan")
    batch["v_hat:win"] = vh
    one = compute_loss(out, batch, {}, cfg())[1]
    assert torch.isfinite(one["L_v:win"])


def test_aux():
    _, out, batch, g = make()
    B = 6
    pred = torch.tensor(g.normal(size=(B, 4, 1)))
    t = torch.tensor(g.normal(size=(B, 4)))
    m = torch.tensor((g.random((B, 4)) < 0.5).astype(float))
    cl = torch.tensor(g.normal(size=(B, 3)))
    ct = torch.tensor(g.integers(3, size=B))
    cm = torch.ones(B, dtype=torch.float64)
    out["aux"] = {"prog": pred, "cls": cl}
    batch.update({"aux:prog": t, "aux_mask:prog": m, "aux:cls": ct, "aux_mask:cls": cm})
    c = cfg(aux=(AuxLossSpec("prog", "mse", 2.0), AuxLossSpec("cls", "ce", 1.0, out_dim=3)))
    _, parts = compute_loss(out, batch, {}, c)
    mse = 2.0 * (((pred[..., 0] - t) ** 2) * m).sum() / m.sum()
    assert abs(parts["L_aux:prog"].item() - mse.item()) < 1e-10
    lsm = torch.log_softmax(cl, -1)
    assert abs(parts["L_aux:cls"].item() + lsm[torch.arange(B), ct].mean().item()) < 1e-10


def test_config_errors():
    for kw in ({"operator": "bogus"}, {"adv_norm": "bogus"}, {"ppo_clip": 1.5},
               {"value_family": {"win": "hlgauss"}}):
        with pytest.raises(ConfigError):
            LossConfig(**kw)

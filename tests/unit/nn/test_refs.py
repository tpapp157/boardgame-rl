"""References ema (lag units, by name), rnad_discrete, mix, frozen,
teacher; effective lag; checkpoint round trip."""

import math

import numpy as np
import pytest
import torch

from bgrl.core.errors import ConfigError
from bgrl.nn import checkpoint as ck
from bgrl.nn.learner import Learner, LearnerOptions, to_torch
from bgrl.nn.refs import (EPS_TEACHER, EmaReference, FrozenReference, MixReference,
                          RnadReference, TeacherReference, build_refs, effective_lag,
                          ema_decay, kl_rows)
from bgrl.nn.wrap import PolicyValue
from fixtures.tinynet import ACTIONS, SCHEMA, STREAMS, build_tiny, make_batch


def pv(seed=0, reverse=False):
    torch.manual_seed(seed)
    return PolicyValue(build_tiny(SCHEMA, ACTIONS, STREAMS, {"reverse": reverse}), ACTIONS,
                       STREAMS)


def learner(refs, lr=1e-2, seed=0, **kw):
    torch.manual_seed(seed)
    return Learner(lambda: build_tiny(SCHEMA, ACTIONS, STREAMS, {}), SCHEMA, ACTIONS, STREAMS,
                   LearnerOptions(lr=lr, refs=tuple(refs)), **kw)


def params(m):
    return {k: v.detach().clone() for k, v in m.named_parameters()}


def same_weights(a, b):
    pa, pb = params(a), params(b)
    return set(pa) == set(pb) and all(torch.equal(pa[k], pb[k]) for k in pa)


# ---------------------------------------------------------------- ema
def test_ema_by_name_survives_registration_order():
    src = pv(seed=1)                                     # learner: normal order
    refs = build_refs([{"kind": "ema", "name": "m", "lag": {"unit": "steps", "value": 3}}],
                      src, lambda: pv(seed=2, reverse=True), steps_per_epoch=10, batch_size=4)
    ref = refs["m"]
    names = [n for n, _ in ref.model.named_parameters()]
    assert names != [n for n, _ in src.named_parameters()]        # order differs
    assert same_weights(ref.model, src)                            # copied by name
    old = params(ref.model)
    with torch.no_grad():
        for p in src.parameters():
            p.add_(1.0)
    ref.on_step(None, None)
    d = ema_decay(3.0)
    new, s = params(ref.model), params(src)
    for k in new:
        assert torch.allclose(new[k], d * old[k] + (1 - d) * s[k], atol=1e-6), k


def test_lag_units_give_the_same_decay():
    src = pv()
    specs = [{"kind": "ema", "name": "a", "lag": {"unit": "steps", "value": 1000}},
             {"kind": "ema", "name": "b", "lag": {"unit": "epochs", "value": 2}},
             {"kind": "ema", "name": "c", "lag": {"unit": "rows", "value": 64000}}]
    refs = build_refs(specs, src, steps_per_epoch=500, batch_size=64)
    assert refs["a"].decay == refs["b"].decay == refs["c"].decay == ema_decay(1000)
    assert refs["a"].lag_in_steps == 1000


# ---------------------------------------------------------------- rnad
def _epoch(L, n=2, seed=0):
    for s in range(n):
        L.train_step(make_batch(L.model, seed=100 * seed + s))
    L.end_epoch()


def test_rnad_replaces_exactly_every_m_epochs():
    L = learner([{"kind": "rnad_discrete", "name": "r", "alpha": 0.1, "every": 2}])
    r = L.refs["r"]
    assert isinstance(r, RnadReference) and same_weights(r.model, L.model)
    held = params(r.model)
    replaced = []
    for e in range(1, 7):
        before = params(r.model)
        _epoch(L, seed=e)
        changed = not all(torch.equal(before[k], v) for k, v in params(r.model).items())
        replaced.append(changed)
        if changed:
            assert same_weights(r.model, L.model)
            held = params(r.model)
        else:
            assert all(torch.equal(held[k], v) for k, v in params(r.model).items())
            assert not same_weights(r.model, L.model)       # learner moved on
        assert r.report()["replaced"] == changed
        assert math.isfinite(r.report()["epoch_kl"])
    assert replaced == [False, True, False, True, False, True]
    assert r.replacements == 3


def test_rnad_tol_replaces_when_kl_settles():
    L = learner([{"kind": "rnad_discrete", "name": "r", "alpha": 0.1, "every": 100,
                  "tol": 1e9}])
    r = L.refs["r"]
    reasons = []
    for e in range(4):
        _epoch(L, seed=e)
        reasons.append(r.report()["reason"])
    # epoch 1 has no previous KL; then every second epoch (tol restarts)
    assert reasons == [None, "tol", None, "tol"]


def test_rnad_probe_calls_do_not_count():
    L = learner([{"kind": "rnad_discrete", "name": "r", "every": 5}])
    r = L.refs["r"]
    b = to_torch(make_batch(L.model, seed=3), L.device)
    with torch.no_grad():
        r.logp(b, L.model(b))                   # a probe-style call: no on_step
    assert r._kl_n == 0
    L.train_step(make_batch(L.model, seed=4))
    assert r._kl_n == 12


# ---------------------------------------------------------------- mix
def test_mix_sums_to_one_on_legal_cells():
    L = learner([{"kind": "ema", "name": "magnet"},
                 {"kind": "mix", "name": "mx", "base": "magnet", "eps": 0.3},
                 {"kind": "mix", "name": "uni", "base": "uniform"}])
    assert list(L.refs) == ["magnet", "mx", "uni"]
    b = to_torch(make_batch(L.model, seed=5), L.device)
    with torch.no_grad():
        out = L.model(b)
        legal = out["flat_legal"]
        base = L.refs["magnet"].logp(b, out)
        mx = L.refs["mx"].logp(b, out)
        uni = L.refs["uni"].logp(b, out)
    n = legal.sum(1, keepdim=True).double()
    for lp in (mx, uni):
        p = torch.where(legal, lp.double().exp(), torch.zeros_like(lp, dtype=torch.float64))
        assert torch.allclose(p.sum(1), torch.ones(p.shape[0], dtype=torch.float64),
                              atol=1e-5)
        assert torch.isfinite(lp).all()
    exp = 0.7 * base.double().exp() * legal + 0.3 / n
    assert torch.allclose(mx.double().exp()[legal], exp[legal], atol=1e-6)
    assert torch.allclose(uni.double().exp()[legal], (1.0 / n).expand_as(uni)[legal],
                          atol=1e-6)
    assert L.refs["mx"].base is L.refs["magnet"]
    # the mix reuses the base's cached tensor within a step
    assert L.refs["magnet"].logp(b, out) is base
    res = L.train_step(make_batch(L.model, seed=6))
    assert all(math.isfinite(res.parts[f"kl:{n}"]) for n in ("magnet", "mx", "uni"))


def test_mix_config_errors():
    src = pv()
    with pytest.raises(ConfigError, match="not a configured reference"):
        build_refs([{"kind": "mix", "name": "m", "base": "nope", "eps": 0.1}], src,
                   steps_per_epoch=1, batch_size=1)
    with pytest.raises(ConfigError, match="needs eps"):
        build_refs([{"kind": "ema", "name": "a"}, {"kind": "mix", "name": "m", "base": "a"}],
                   src, steps_per_epoch=1, batch_size=1)
    with pytest.raises(ConfigError, match="cycle"):
        build_refs([{"kind": "mix", "name": "a", "base": "b", "eps": 0.1},
                    {"kind": "mix", "name": "b", "base": "a", "eps": 0.1}], src,
                   steps_per_epoch=1, batch_size=1)
    with pytest.raises(ConfigError, match=r"\[0, 1\]"):
        build_refs([{"kind": "mix", "name": "m", "base": "uniform", "eps": 1.5}], src,
                   steps_per_epoch=1, batch_size=1)
    with pytest.raises(ConfigError, match="unknown keys"):
        build_refs([{"kind": "mix", "name": "m", "base": "uniform", "lag": {}}], src,
                   steps_per_epoch=1, batch_size=1)


# ---------------------------------------------------------------- frozen
def test_frozen_loads_and_never_changes(tmp_path):
    src = learner([], seed=7)
    src.train_step(make_batch(src.model, seed=1))
    d = ck.save(src, tmp_path / "other")
    L = learner([{"kind": "frozen", "name": "fz", "alpha": 0.2, "ckpt": "ck7"}],
                ckpt_resolver=lambda cid: d if cid == "ck7" else None)
    fz = L.refs["fz"]
    assert isinstance(fz, FrozenReference) and same_weights(fz.model, src.model)
    for s in range(3):
        res = L.train_step(make_batch(L.model, seed=10 + s))
        assert math.isfinite(res.parts["kl:fz"]) and res.parts["kl:fz"] > 0
    L.end_epoch()
    assert same_weights(fz.model, src.model)
    assert not any(p.requires_grad for p in fz.model.parameters())
    # a directory path works without a resolver
    L2 = learner([{"kind": "frozen", "name": "fz", "ckpt": str(d)}])
    assert same_weights(L2.refs["fz"].model, src.model)
    with pytest.raises(ConfigError, match="needs ckpt"):
        learner([{"kind": "frozen", "name": "fz"}])


# ---------------------------------------------------------------- teacher
def _teacher_batch(L, seed, frac=0.75):
    """make_batch + a ONE-HOT teacher policy on the chosen cell for `frac`
    of the rows (dense padded per head, as rows.collate_rows writes it)."""
    b = make_batch(L.model, seed=seed)
    B = b["mu"].shape[0]
    has = np.arange(B) < int(frac * B)
    for h in ACTIONS.heads:
        t = b[f"act:{h.name}"].astype(np.float32).copy()
        t[~has] = 0.0
        b[f"ref_policy:teacher:{h.name}"] = t
    b["ref_policy_mask:teacher"] = has
    return b, has


def test_teacher_one_hot_gives_finite_kl():
    L = learner([{"kind": "teacher", "name": "teacher", "bot": "bot:greedy1", "alpha": 0.5}])
    t = L.refs["teacher"]
    assert isinstance(t, TeacherReference) and t.eps == EPS_TEACHER
    b_np, has = _teacher_batch(L, seed=2)
    b = to_torch(b_np, L.device)
    with torch.no_grad():
        out = L.model(b)
        lp = t.logp(b, out)
        kl = kl_rows(out, lp)
    assert torch.isfinite(kl).all()
    assert torch.all(kl[torch.from_numpy(~has)] == 0)             # no policy -> KL 0
    # float64 by hand: p' = (1 - e) onehot + e / |L|
    pi = out["flat_probs"].double().numpy()
    lpi = out["flat_logp"].double().numpy()
    legal = out["flat_legal"].numpy()
    onehot = np.concatenate([b_np[f"act:{h.name}"].reshape(len(has), -1)
                             for h in ACTIONS.heads], axis=1).astype(np.float64)
    for i in np.flatnonzero(has):
        lg = legal[i]
        p = (1 - EPS_TEACHER) * onehot[i] + EPS_TEACHER / lg.sum()
        exp = float(np.sum(pi[i, lg] * (lpi[i, lg] - np.log(p[lg]))))
        assert kl[i].item() == pytest.approx(exp, rel=1e-4, abs=1e-6)
    res = L.train_step(b_np)
    assert math.isfinite(res.parts["kl:teacher"]) and res.parts["kl:teacher"] > 0
    L.end_epoch()
    assert t.report() == {"bot": "bot:greedy1", "rows_with_policy": int(has.sum()),
                          "rows": len(has)}


def test_collate_rows_writes_logged_teacher_policy():
    """A record's 'ref_policy:teacher' columns reach the batch as dense
    padded per-head arrays + a mask, aligned with the chosen-cell one-hot."""
    from bgrl.core.agents import InferReply, NNAgent, SeatAssignment
    from bgrl.core.batching import collate, slice_back
    from bgrl.core.config import PlayConfig
    from bgrl.core.play import play_game, run_sync
    from bgrl.core.rng import GameSeeds
    from bgrl.games.goofspiel import GOOFSPIEL
    from bgrl.learn.rows import Row, collate_rows
    from bgrl.nn.model import ModelConfig, build_for_game

    enc = GOOFSPIEL.encoder
    torch.manual_seed(0)
    model = PolicyValue(build_for_game(GOOFSPIEL, ModelConfig(dim=8, blocks=1, heads=2)),
                        enc.actions, GOOFSPIEL.streams)

    def fwd(model_id, reqs):
        batch, sizes = collate(enc.schema, [r.enc for r in reqs],
                               legal=[r.legal for r in reqs], actions=enc.actions)
        with torch.no_grad():
            out = model(batch)
        reps = []
        for i, r in enumerate(reqs):
            vals = {s: float(out["value"][s][i]) for s in out["value"]}
            pr = None if r.want == "value" else slice_back(
                enc.actions, {h: out["probs"][h].numpy() for h in out["probs"]}, sizes, i)
            reps.append(InferReply(priors=pr, values=vals))
        return reps

    seats = SeatAssignment.mirror(NNAgent(GOOFSPIEL, "m"), 2)
    gen = play_game(GOOFSPIEL, {"num_players": 2, "n_cards": 4}, "default",
                    GameSeeds.for_game("t", 0, 0), seats, PlayConfig(), context=0,
                    game_idx=0, generator="g", bootstrap_model="m")
    rec = run_sync([gen], fwd)[0]
    st = rec["steps"]
    T = len(st["player"])
    taught = np.arange(T) % 2 == 0                      # every other step logged
    st["ref_policy:teacher:head"] = np.asarray(st["cell_head"])[taught].astype(np.int8)
    st["ref_policy:teacher:flat"] = np.asarray(st["cell_flat"])[taught].astype(np.int32)
    st["ref_policy:teacher:prob"] = np.ones(int(taught.sum()), np.float32)
    off = np.zeros(T + 1, np.int64)
    np.cumsum(taught, out=off[1:])
    st["ref_policy:teacher:offsets"] = off
    rows = [Row(game=(0, 0), step=t) for t in range(T)]
    b = collate_rows(rows, {(0, 0): rec}, enc.schema, enc.actions, GOOFSPIEL.streams)
    assert np.array_equal(b["ref_policy_mask:teacher"], taught)
    for h in enc.actions.heads:
        t = b[f"ref_policy:teacher:{h.name}"]
        a = b[f"act:{h.name}"]
        assert np.array_equal(t[taught] > 0, a[taught])
        assert not t[~taught].any()


def test_teacher_without_logged_policy_is_zero():
    L = learner([{"kind": "teacher", "name": "teacher"}])
    res = L.train_step(make_batch(L.model, seed=3))
    assert res.parts["kl:teacher"] == 0.0


# ---------------------------------------------------------------- metric
def test_effective_lag():
    assert effective_lag(0.2, 0.1) == pytest.approx(2.0)
    assert effective_lag(0.2, 0.0) is None and effective_lag(None, 0.1) is None
    assert effective_lag(float("nan"), 0.1) is None


# ---------------------------------------------------------------- checkpoint
ALL = [{"kind": "ema", "name": "magnet", "alpha": 0.05, "lag": {"unit": "steps", "value": 4}},
       {"kind": "rnad_discrete", "name": "rn", "alpha": 0.05, "every": 3},
       {"kind": "mix", "name": "mx", "base": "magnet", "eps": 0.1, "alpha": 0.01},
       {"kind": "teacher", "name": "teacher", "alpha": 0.0}]


def test_reference_state_roundtrips_through_a_checkpoint(tmp_path):
    other = learner([], seed=9)
    fdir = ck.save(other, tmp_path / "other")
    specs = ALL + [{"kind": "frozen", "name": "fz", "ckpt": str(fdir), "alpha": 0.01}]
    L = learner(specs)
    for e in range(2):
        _epoch(L, seed=e)
    assert L.refs["rn"].replacements == 0 and L.refs["rn"].epochs_since == 2
    d = ck.save(L, tmp_path / "run")
    L2 = learner(specs, seed=5)
    rep = ck.load_learner(L2, d)
    assert rep.get("refs_resynced", []) == []
    for n in ("magnet", "rn", "fz"):
        assert same_weights(L2.refs[n].model, L.refs[n].model), n
    assert L2.refs["rn"].epochs_since == 2 and L2.refs["rn"].replacements == 0
    assert L2.refs["rn"].prev_kl == pytest.approx(L.refs["rn"].prev_kl)
    _epoch(L2, seed=7)                                  # third epoch -> replace
    assert L2.refs["rn"].replacements == 1


def test_dataclass_spec_and_unknown_kind():
    import dataclasses

    @dataclasses.dataclass(frozen=True)
    class Ref:
        kind: str = "ema"
        name: str = "magnet"
        alpha: float = 0.05
        lag: dict = dataclasses.field(default_factory=lambda: {"unit": "steps", "value": 9})

    refs = build_refs([Ref()], pv(), steps_per_epoch=1, batch_size=1)
    assert isinstance(refs["magnet"], EmaReference) and refs["magnet"].lag_in_steps == 9
    with pytest.raises(ConfigError, match="unknown reference kind"):
        build_refs([{"kind": "magic"}], pv(), steps_per_epoch=1, batch_size=1)
    with pytest.raises(ConfigError, match="reserved"):
        build_refs([{"kind": "ema", "name": "uniform"}], pv(), steps_per_epoch=1, batch_size=1)
    assert isinstance(MixReference("m", None), MixReference)

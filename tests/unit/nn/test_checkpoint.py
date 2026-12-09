"""Checkpoints: save, load, init_from and save_weights."""

import dataclasses
import json
import os

import numpy as np
import pytest
import torch
from torch import nn

from bgrl.core.batching import collate
from bgrl.core.errors import ConfigError, InfraError, SchemaError
from bgrl.games import goofspiel as G
from bgrl.nn import checkpoint as ck
from bgrl.nn.builders import mark_baked
from bgrl.nn.learner import Learner, LearnerOptions
from bgrl.nn.model import build_for_game
from bgrl.nn.model_config import ModelConfig
from fixtures.tinynet import ACTIONS, SCHEMA, STREAMS, TinyNet, build_tiny, make_batch

SMALL = ModelConfig(dim=32, blocks=1, heads=4)


def tiny_learner(seed=0, reverse=False, net_cls=None, lr=1e-2):
    torch.manual_seed(seed)

    def b():
        if net_cls is not None:
            return net_cls(SCHEMA, ACTIONS, STREAMS)
        return build_tiny(SCHEMA, ACTIONS, STREAMS, {"reverse": reverse})
    return Learner(b, SCHEMA, ACTIONS, STREAMS, LearnerOptions(lr=lr))


def trained(steps=2, **kw):
    L = tiny_learner(**kw)
    for s in range(steps):
        L.train_step(make_batch(L.model, seed=s))
    return L


def sd_equal(a, b):
    assert set(a) == set(b)
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_roundtrip_bit_exact(tmp_path):
    L = trained()
    d = ck.save(L, tmp_path, meta_extra={"run_id": "r1", "config_segment": 3,
                                         "parent": {"ckpt_id": "x@5", "weights_hash": "ab"}})
    assert d == tmp_path / "archive" / "00000002"
    assert ck.verify(d) and ck.read_latest(tmp_path) == 2
    meta = ck.read_meta(d)
    assert meta["config_segment"] == 3 and meta["run_id"] == "r1"
    assert meta["builder"] == "fixtures.tinynet:build_tiny"
    assert meta["clocks"] == {"step": 2, "epoch": 0, "cycle": 0}
    assert meta["heads"] == ["pick", "pass"] and meta["streams"] == ["win", "margin"]
    assert meta["weights_format"] == "safetensors" and meta["refs"] == ["magnet"]
    M = tiny_learner(seed=7)
    rep = ck.load_learner(M, d)
    assert rep["optimizer"]["new"] == [] and rep["optimizer"]["dropped"] == []
    sd_equal(L.net.state_dict(), M.net.state_dict())
    sd_equal(L.refs["magnet"].state_dict(), M.refs["magnet"].state_dict())
    sd_equal(L.net.state_dict(), M.snapshot.model.state_dict())
    sa, sb = L.optimizer_state_by_name()["state"], M.optimizer_state_by_name()["state"]
    for n in sa:
        sd_equal(sa[n], sb[n])
    assert M.clocks == L.clocks
    batch = make_batch(L.model, seed=9)
    L.train_step(batch)
    M.train_step(batch)
    sd_equal(L.net.state_dict(), M.net.state_dict())


def test_reordered_model_loads_optimizer_by_name(tmp_path):
    L = trained()
    d = ck.save(L, tmp_path)
    M = tiny_learner(reverse=True)
    assert list(dict(M.net.named_parameters())) != list(dict(L.net.named_parameters()))
    rep = ck.load_learner(M, d)
    assert rep["optimizer"]["kept"] == sorted(L.param_names)
    sa, sb = L.optimizer_state_by_name()["state"], M.optimizer_state_by_name()["state"]
    for n in sa:
        sd_equal(sa[n], sb[n])


class WithAux(TinyNet):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.aux = nn.ModuleDict({"extra": nn.Linear(16, 1)})


def test_added_aux_head_gets_fresh_state(tmp_path):
    d = ck.save(trained(), tmp_path)
    M = tiny_learner(net_cls=WithAux)
    fresh = M.net.state_dict()["aux.extra.weight"].clone()
    rep = ck.load_learner(M, d)
    assert rep["model"]["aux_fresh"] == ["aux.extra.bias", "aux.extra.weight"]
    assert {"aux.extra.bias", "aux.extra.weight"} <= set(rep["optimizer"]["new"])
    assert torch.equal(M.net.state_dict()["aux.extra.weight"], fresh)
    # and back: the aux model saved, loaded into a model without aux -> dropped
    M.train_step(make_batch(M.model, seed=3))
    d2 = ck.save(M, tmp_path / "b")
    N = tiny_learner()
    rep2 = ck.load_learner(N, d2)
    assert rep2["model"]["aux_dropped"] == ["aux.extra.bias", "aux.extra.weight"]


def test_tampered_fails_verify(tmp_path):
    d = ck.save(trained(), tmp_path)
    p = d / "model.safetensors"
    data = bytearray(p.read_bytes())
    data[-1] ^= 0xFF
    p.write_bytes(bytes(data))
    assert not ck.verify(d)
    with pytest.raises(SchemaError):
        ck.load_learner(tiny_learner(), d)


def test_tmp_dirs_ignored_and_cleaned(tmp_path):
    junk = tmp_path / "archive" / ".tmp_00000009_1_abc"
    junk.mkdir(parents=True)
    (junk / "model.safetensors").write_bytes(b"partial")
    assert ck.read_latest(tmp_path) is None
    L = trained()
    ck.save(L, tmp_path)
    assert not junk.exists()
    assert sorted(p.name for p in (tmp_path / "archive").iterdir()) == ["00000002"]
    with pytest.raises(InfraError):
        ck.save(L, tmp_path)                             # same step again
    ck.save(L, tmp_path, overwrite=True)


def test_latest_pointer_and_retry(tmp_path, monkeypatch):
    L = trained(steps=1)
    ck.save(L, tmp_path)
    L.train_step(make_batch(L.model, seed=5))
    real = os.replace
    calls = {"n": 0}

    def flaky(a, b):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError(32, "sharing violation")
        return real(a, b)
    monkeypatch.setattr(os, "replace", flaky)
    ck.save(L, tmp_path)
    monkeypatch.setattr(os, "replace", real)
    assert calls["n"] > 1
    latest = json.loads((tmp_path / "latest.json").read_text())
    prev = json.loads((tmp_path / "latest.prev.json").read_text())
    assert latest["step"] == 2 and prev["step"] == 1
    assert latest["path"] == "archive/00000002"
    assert ck.latest_dir(tmp_path) == tmp_path / "archive" / "00000002"


def test_save_refuses_baked(tmp_path):
    L = trained(steps=1)
    mark_baked(L.model)
    with pytest.raises(ConfigError):
        ck.save(L, tmp_path)


# ---------------------------------------------------------------------------
# real model (reference trunk) on Goofspiel
def _goof_batch(seed=0):
    enc = G.ENCODER
    items, legal = [], []
    rng = np.random.default_rng(seed)
    for k in range(8):
        st = G.new_state({"num_players": 3, "n_cards": 6}, seed + k)
        for _ in range(int(rng.integers(0, 6))):
            if st.is_terminal():
                break
            st.apply(int(rng.choice(st.legal_moves())))
        if st.is_terminal():
            continue
        p = st.current_player
        items.append(enc.encode(st, p))
        _, flat = enc.legal_cells(st, p)
        m = np.zeros(G.K_MAX, dtype=bool)
        m[flat] = True
        legal.append({"bid": m})
    batch, _ = collate(enc.schema, items, legal=legal, actions=enc.actions)
    return {k: torch.from_numpy(v) for k, v in batch.items()}


def goof_learner():
    torch.manual_seed(0)
    return Learner(lambda: build_for_game(G.GOOFSPIEL, SMALL), G.SCHEMA,
                   G.GOOFSPIEL.encoder.actions, G.GOOFSPIEL.streams)


def test_load_model_real_trunk(tmp_path):
    L = goof_learner()
    d = ck.save(L, tmp_path, meta_extra={"game": "bgrl.games.goofspiel:GOOFSPIEL"})
    pv, meta = ck.load_model(d)                          # game from meta
    assert meta["schema_hash"] == L.net.schema_hash
    assert not pv.training
    b = _goof_batch()
    L.model.eval()
    with torch.no_grad():
        a, c = L.model(b), pv(b)
    assert torch.equal(a["flat_probs"], c["flat_probs"])
    for s in a["value"]:
        assert torch.equal(a["value"][s], c["value"][s])
    baked, _ = ck.load_model(d, gm=G.GOOFSPIEL, baked=True)
    with pytest.raises(ConfigError):
        baked.train()
    assert all(not p.requires_grad for p in baked.parameters())


def test_load_model_checks_requires_bgrl(tmp_path):
    d = ck.save(goof_learner(), tmp_path)
    ck.load_model(d, gm=dataclasses.replace(G.GOOFSPIEL, requires_bgrl=">=0.1"))
    with pytest.raises(ConfigError, match="goofspiel.*requires bgrl <0.1"):
        ck.load_model(d, gm=dataclasses.replace(G.GOOFSPIEL, requires_bgrl="<0.1"))


def test_load_model_refuses_schema_mismatch(tmp_path):
    d = ck.save(goof_learner(), tmp_path)
    with pytest.raises(SchemaError):
        ck.load_model(d, gm=G.GOOFSPIEL_PTR)
    with pytest.raises(SchemaError):
        ck.load_learner(Learner(lambda: build_for_game(G.GOOFSPIEL_PTR, SMALL), G.SCHEMA,
                                G.GOOFSPIEL_PTR.encoder.actions, G.GOOFSPIEL.streams), d)


# ---- init_from (forks) ---------------------------------------------------------------
def _parent(tmp_path):
    L = trained(steps=3)
    L.clocks = L.clocks.__class__(step=3, epoch=2, cycle=1)
    d = ck.save(L, tmp_path / "p", meta_extra={"run_id": "p", "config_segment": 4})
    return L, d


def _state(d):
    return torch.load(d / ck.STATE_FILE, map_location="cpu", weights_only=True)


def test_init_from_copies_exactly_the_named_components(tmp_path):
    L, d = _parent(tmp_path)
    new = tmp_path / "n"
    res = ck.init_from(d, ["model", "refs"], new, "continue",
                       meta_extra={"run_id": "n", "config_segment": 0})
    nd = new / "archive" / "00000003"
    assert res["dir"] == str(nd) and res["step"] == 3 and ck.verify(nd)
    assert ck.read_latest(new) == 3
    pm, nm = ck.read_meta(d), ck.read_meta(nd)
    assert nm["weights_hash"] == pm["weights_hash"] == res["weights_hash"]
    assert (nd / ck.MODEL_FILE).read_bytes() == (d / ck.MODEL_FILE).read_bytes()
    assert (nd / "refs" / "magnet.safetensors").read_bytes() == \
        (d / "refs" / "magnet.safetensors").read_bytes()
    assert nm["parent"] == {"ckpt_id": "p/3", "weights_hash": pm["weights_hash"]}
    assert nm["run_id"] == "n" and nm["config_segment"] == 0 and nm["metrics"] is None
    assert nm["clocks"] == {"step": 3, "epoch": 2, "cycle": 1}
    assert nm["init"]["components"] == ["model", "refs"] and nm["init"]["clock"] == "continue"
    assert nm["builder"] == pm["builder"] and nm["refs"] == ["magnet"]
    st = _state(nd)
    assert "optimizer" not in st and st["clocks"] == {"step": 3, "epoch": 2, "cycle": 1}
    M = tiny_learner(seed=5)
    rep = ck.load_learner(M, nd)
    sd_equal(L.net.state_dict(), M.net.state_dict())
    sd_equal(L.refs["magnet"].state_dict(), M.refs["magnet"].state_dict())
    sd_equal(M.net.state_dict(), M.snapshot.model.state_dict())     # snapshot = model
    assert M.optimizer_state_by_name()["state"] == {}               # fresh optimizer
    assert rep["refs_resynced"] == [] and M.clocks == L.clocks


def test_init_from_rebuilds_refs_and_resets_clocks(tmp_path):
    L, d = _parent(tmp_path)
    new = tmp_path / "n"
    ck.init_from(d, ("model",), new, "reset")
    nd = new / "archive" / "00000000"
    nm = ck.read_meta(nd)
    assert nm["clocks"] == {"step": 0, "epoch": 0, "cycle": 0} and nm["refs"] == []
    assert not (nd / "refs" / "magnet.safetensors").exists()
    assert nm["init"]["parent_clocks"] == {"step": 3, "epoch": 2, "cycle": 1}
    M = tiny_learner(seed=5)
    rep = ck.load_learner(M, nd)
    assert rep["refs_resynced"] == ["magnet"]
    # the magnet is rebuilt from the copied model, not the parent's (trained) magnet
    fresh = tiny_learner(seed=5)
    ck.load_learner(fresh, d, components=("model",))
    fresh.refs["magnet"].resync(fresh.model)
    sd_equal(fresh.refs["magnet"].state_dict(), M.refs["magnet"].state_dict())
    with pytest.raises(AssertionError):
        sd_equal(L.refs["magnet"].state_dict(), M.refs["magnet"].state_dict())
    assert M.clocks.step == 0 and M.clocks.epoch == 0


def test_init_from_optim_copies_optimizer_state(tmp_path):
    L, d = _parent(tmp_path)
    new = tmp_path / "n"
    ck.init_from(d, ["model", "refs", "snapshot", "optim"], new, "continue")
    nd = new / "archive" / "00000003"
    assert set(_state(nd)) == {"optimizer", "prox_coef", "clocks"}
    M = tiny_learner(seed=5, lr=0.5)                 # the NEW config's lr wins
    rep = ck.load_learner(M, nd)
    assert rep["optimizer"]["new"] == [] and rep["optimizer"]["dropped"] == []
    sa, sb = L.optimizer_state_by_name()["state"], M.optimizer_state_by_name()["state"]
    assert sa and set(sa) == set(sb)
    for n in sa:
        sd_equal(sa[n], sb[n])
    assert all(g["lr"] == pytest.approx(0.5) for g in M.optimizer.param_groups)


def test_init_from_refusals(tmp_path):
    _L, d = _parent(tmp_path)
    with pytest.raises(ConfigError, match="model"):
        ck.init_from(d, ["refs"], tmp_path / "a", "continue")
    with pytest.raises(ConfigError, match="unknown"):
        ck.init_from(d, ["model", "ema"], tmp_path / "a", "continue")
    with pytest.raises(ConfigError, match="clock"):
        ck.init_from(d, ["model"], tmp_path / "a", "later")
    with pytest.raises(ConfigError, match="already has a checkpoint"):
        ck.init_from(d, ["model"], tmp_path / "p", "continue")
    assert ck.parse_components(None) == ck.DEFAULT_INIT
    assert ck.parse_components("optim, model") == ("model", "optim")


def test_save_weights_imported_checkpoint(tmp_path):
    """save_weights (for weight converters): weights-only checkpoint that
    load_model, load_learner (model/refs/snapshot) and init_from accept."""
    L = trained(steps=2)
    sd = L.state_dict()
    meta = {k: v for k, v in ck.read_meta(ck.save(L, tmp_path / "ref")).items()
            if k in ("builder", "builder_config", "schema_hash", "streams", "heads",
                     "value_family")}
    meta["source"] = {"note": "imported"}
    mag = {k[len("model."):]: v for k, v in sd["refs"]["magnet"].items()}
    d = ck.save_weights(tmp_path / "w", sd["model"], meta, refs={"magnet": mag})
    assert d == tmp_path / "w" / "archive" / "00000000" and ck.verify(d)
    m = ck.read_meta(d)
    assert m["refs"] == ["magnet"] and m["step"] == 0 and m["source"] == {"note": "imported"}
    assert m["builder"] == "fixtures.tinynet:build_tiny"
    assert set(_state(d)) == {"clocks"}
    pv, _ = ck.load_model(d, schema=SCHEMA, actions=ACTIONS, streams=STREAMS)
    sd_equal(pv.model.state_dict(), L.net.state_dict())
    M = tiny_learner(seed=5)
    ck.load_learner(M, d, components=("model", "refs", "snapshot"))
    sd_equal(M.net.state_dict(), L.net.state_dict())
    sd_equal(M.refs["magnet"].state_dict(), L.refs["magnet"].state_dict())
    res = ck.init_from(d, ["model", "refs"], tmp_path / "fork", "continue")
    assert res["weights_hash"] == m["weights_hash"]
    with pytest.raises(InfraError):
        ck.save_weights(tmp_path / "w", sd["model"], meta)
    with pytest.raises(ConfigError):
        ck.save_weights(tmp_path / "x", sd["model"], {})
    bad = dict(sd["model"])
    bad.pop(next(iter(bad)))
    with pytest.raises(SchemaError):
        ck.save_weights(tmp_path / "y", sd["model"], meta, refs={"magnet": bad})


def test_fork_constants_mirror_checkpoint():
    from bgrl.runtime import fork
    assert fork.FORK_COMPONENTS == ck.COMPONENTS and fork.DEFAULT_INIT == ck.DEFAULT_INIT
    assert fork.CLOCK_MODES == ck.CLOCK_MODES
    for spec in (None, "model", "refs,model,optim", ["snapshot", "model"]):
        assert fork.parse_init(spec) == ck.parse_components(spec)

"""Forwarder and LocalInference."""

import numpy as np
import pytest
import torch

from bgrl.core.agents import InferRequest, NNAgent, SeatAssignment
from bgrl.core.batching import collate, slice_back
from bgrl.core.config import PlayConfig
from bgrl.core.errors import InfraError
from bgrl.core.play import play_game, run_sync
from bgrl.core.rng import GameSeeds
from bgrl.games import goofspiel as G
from bgrl.nn import checkpoint as ck
from bgrl.nn.learner import Learner
from bgrl.nn.local import LocalInference
from bgrl.nn.model import build_for_game
from bgrl.nn.model_config import ModelConfig
from bgrl.nn.wrap import PolicyValue
from fixtures.tinynet import ACTIONS, SCHEMA, STREAMS, build_tiny, make_items

SMALL = ModelConfig(dim=32, blocks=1, heads=4)


def tiny_pv(seed=0):
    torch.manual_seed(seed)
    return PolicyValue(build_tiny(SCHEMA, ACTIONS, STREAMS, {}), ACTIONS, STREAMS)


def requests(model_id, n=6, seed=0):
    items, legal = make_items(n, seed)
    return [InferRequest(model_id, it, lg) for it, lg in zip(items, legal)], items, legal


def local_with(*pairs, **kw):
    li = LocalInference(**kw)
    for mid, pv in pairs:
        li.add_model(mid, pv, schema=SCHEMA)
    return li


def test_reply_equals_policyvalue_sliced():
    pv = tiny_pv()
    li = local_with(("a", pv))
    reqs, items, legal = requests("a", n=7)
    reps = li(reqs)
    batch, sizes = collate(SCHEMA, items, legal=legal, actions=ACTIONS)
    pv.eval()
    with torch.no_grad():
        out = pv({k: torch.from_numpy(v) for k, v in batch.items()})
    probs = {h: t.numpy() for h, t in out["probs"].items()}
    for i, rep in enumerate(reps):
        exp = slice_back(ACTIONS, probs, sizes, i)
        assert set(rep["priors"]) == {"pick", "pass"}
        for h in exp:
            assert rep["priors"][h].dtype == np.float32
            assert rep["priors"][h].shape == np.asarray(legal[i][h]).reshape(-1).shape
            np.testing.assert_allclose(rep["priors"][h], exp[h], atol=1e-7)
            assert np.all(rep["priors"][h][~np.asarray(legal[i][h]).reshape(-1)] == 0)
        tot = sum(float(p.sum()) for p in rep["priors"].values())
        assert tot == pytest.approx(1.0, abs=1e-5)
        assert rep["values"]["win"] == pytest.approx(float(out["value"]["win"][i]), abs=1e-7)
        assert 0.0 < rep["values"]["win"] < 1.0
    # the served copy is baked; the original module is untouched
    assert not hasattr(pv, "_bgrl_baked")


def test_padding_invariance_mixed_sizes():
    li = local_with(("a", tiny_pv()))
    reqs, _, _ = requests("a", n=8, seed=3)
    together = li(reqs)
    for r, rep in zip(reqs, together):
        alone = li([r])[0]
        for h in alone["priors"]:
            np.testing.assert_allclose(rep["priors"][h], alone["priors"][h], atol=1e-6)
        for s in alone["values"]:
            assert rep["values"][s] == pytest.approx(alone["values"][s], abs=1e-6)


def test_two_models_kept_apart_and_value_only():
    li = local_with(("a", tiny_pv(0)), ("b", tiny_pv(1)))
    ra, _, _ = requests("a", n=4, seed=5)
    rb, _, _ = requests("b", n=4, seed=6)
    mixed = [x for pair in zip(ra, rb) for x in pair]
    reps = li(mixed)
    sep_a, sep_b = li(ra), li(rb)
    for k, r in enumerate(mixed):
        exp = (sep_a if r.model_id == "a" else sep_b)[k // 2]
        for h in exp["priors"]:
            np.testing.assert_allclose(reps[k]["priors"][h], exp["priors"][h], atol=1e-6)
        assert reps[k]["values"]["win"] == pytest.approx(exp["values"]["win"], abs=1e-6)
    v = InferRequest("a", ra[0].enc, ra[0].legal, want="value")
    rep = li([v])[0]
    assert rep["priors"] is None and set(rep["values"]) == {"win", "margin"}


def test_lru_evicts_unpinned_only():
    li = LocalInference(max_models=2)
    li.add_model("learner", tiny_pv(0), schema=SCHEMA, pinned=True)
    li.add_model("x", tiny_pv(1), schema=SCHEMA)
    li.add_model("y", tiny_pv(2), schema=SCHEMA)
    assert li.loaded == ["learner", "y"]
    li.forward("learner", requests("learner", 2)[0])      # touch: learner most recent
    li.add_model("z", tiny_pv(3), schema=SCHEMA)
    assert li.loaded == ["learner", "z"]
    with pytest.raises(InfraError):
        li.forward("x", requests("x", 1)[0])
    # a resolver loads unknown ids on demand (and evicts the oldest unpinned)
    li.resolver = lambda mid: tiny_pv(9)
    li.schema = SCHEMA
    assert len(li.forward("q", requests("q", 2)[0])) == 2
    assert li.loaded == ["learner", "q"]


# ---------------------------------------------------------------------------
def test_run_sync_drives_goofspiel_real_model(tmp_path):
    """core.play.run_sync drives Goofspiel games with LocalInference on the
    reference trunk, served from a checkpoint."""
    torch.manual_seed(0)
    L = Learner(lambda: build_for_game(G.GOOFSPIEL, SMALL), G.SCHEMA,
                G.GOOFSPIEL.encoder.actions, G.GOOFSPIEL.streams)
    d = ck.save(L, tmp_path, meta_extra={"game": "bgrl.games.goofspiel:GOOFSPIEL"})
    li = LocalInference()
    li.add_model("m", d)                                  # game from meta
    seats = SeatAssignment.mirror(NNAgent(G.GOOFSPIEL, "m"), 3)
    gens = [play_game(G.GOOFSPIEL, {"num_players": 3, "n_cards": 6}, "default",
                      GameSeeds.for_game("t", 0, i), seats, PlayConfig(), context=0,
                      game_idx=i, bootstrap_model="m") for i in range(3)]
    recs = run_sync(gens, li.forward)
    assert len(recs) == 3
    for r in recs:
        assert r["meta"]["finished"] and not r["meta"].get("abandoned")
        mu = r["steps"]["behavior_prob"]
        assert np.all((mu > 0) & (mu <= 1))
        assert np.all(np.isfinite(r["steps"]["value:win"]))

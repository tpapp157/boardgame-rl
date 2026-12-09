"""Instruments: token distinctness, policy width and the NeuRD gate
(nn/metrics.py, nn/trunk.py, nn/epoch.py) and their dashboard keys."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from bgrl.core.agents import InferReply, NNAgent, SeatAssignment
from bgrl.core.batching import collate, slice_back
from bgrl.core.config import PlayConfig, RunClocks
from bgrl.core.play import play_game, run_sync
from bgrl.core.rng import GameSeeds
from bgrl.games import goofspiel as G
from bgrl.nn import builders
from bgrl.nn import epoch as E
from bgrl.nn import metrics as M
from bgrl.nn.builders import QKNormAttention, attention_stats
from bgrl.nn.learner import Learner, LearnerOptions
from bgrl.nn.loss import LossConfig, _neurd
from bgrl.nn.model import ModelConfig, build_for_game
from bgrl.nn.trunk import ReferenceTrunk
from bgrl.nn.wrap import PolicyValue

GAME = G.GOOFSPIEL
ENC = GAME.encoder
MCFG = ModelConfig(dim=16, blocks=2, heads=2)


# ---------------------------------------------------------------- helpers
class Cfg:
    def __init__(self, **kw):
        self.__dict__.update(dict(steps_per_epoch=6, batch_size=8, cap=16, probe_rows=48,
                                  value_rows_per_seat_game=2, probe_every=2, lr=1e-3), **kw)


def make_learner(build=lambda: build_for_game(GAME, MCFG), **kw):
    torch.manual_seed(0)
    return Learner(build, ENC.schema, ENC.actions, GAME.streams, LearnerOptions(lr=1e-3, **kw))


def forward_fn(pv):
    def fwd(model_id, reqs):
        batch, sizes = collate(ENC.schema, [r.enc for r in reqs], legal=[r.legal for r in reqs],
                               actions=ENC.actions)
        with torch.no_grad():
            out = pv(batch)
        return [InferReply(priors=None if r.want == "value" else slice_back(
                               ENC.actions, {h: out["probs"][h].numpy() for h in out["probs"]},
                               sizes, i),
                           values={s: float(v[i]) for s, v in out["value"].items()})
                for i, r in enumerate(reqs)]
    return fwd


@pytest.fixture(scope="module")
def recs():
    seats = SeatAssignment.mirror(NNAgent(GAME, "m"), 2)
    gens = [play_game(GAME, {"num_players": 2, "n_cards": 5}, "default",
                      GameSeeds.for_game("ins", 0, i), seats, PlayConfig(), context=0,
                      game_idx=i, generator="snap0", bootstrap_model="m") for i in range(16)]
    return {(0, i): r for i, r in enumerate(run_sync(gens, forward_fn(make_learner().model)))}


def run(L, recs, **kw):
    rng = np.random.default_rng(3)
    return E.run_epoch(L, recs, Cfg(**kw), rng, RunClocks(), snapshot_id="snap0"), rng


def batch_of(recs, n=12):
    from bgrl.learn.rows import Row, collate_rows
    rows = [Row(game=k, step=0 if i % 2 else 5) for i, k in enumerate(list(recs)[:n])]
    return {k: torch.as_tensor(v) for k, v in
            collate_rows(rows, recs, ENC.schema, ENC.actions, GAME.streams).items()}


def streams(x_in, x_out, mask=None):
    mask = torch.ones(x_out.shape[:-1], dtype=torch.bool) if mask is None else mask
    return {"cards": {"input": x_in, "resid": 7.0 * x_out, "out": x_out, "mask": mask}}


def token_alarms(st, **cfg):
    acc = M.TokenAccumulator()
    acc.add(st)
    return M.evaluate_alarms({"tokens": acc.summary()}, cfg or None), acc.summary()


# ---------------------------------------------------------------- the trunk's streams
def test_token_streams_only_on_request_and_outputs_unchanged(recs):
    torch.manual_seed(1)
    m = build_for_game(GAME, MCFG).eval()
    b = batch_of(recs)
    with torch.no_grad():
        plain, asked = m(b), m(b, token_streams=True)
    assert "token_streams" not in plain and m._capture is None
    assert set(asked) - set(plain) == {"token_streams", "trunk_stats"}
    for part in ("logits", "value_logits"):
        for k in plain[part]:
            assert torch.equal(plain[part][k], asked[part][k])
    t = asked["token_streams"]["hand"]
    assert torch.equal(t["mask"], b["hand_mask"].bool())
    with torch.no_grad():
        assert torch.equal(t["out"], m(b, embeddings=True)["embeddings"]["hand"])
        live = t["mask"]
        assert torch.equal(m.out_norm["hand"](t["resid"])[live], t["out"][live])
        feats = torch.cat([b[n].float().reshape(*live.shape, -1) for n in m.set_tensors["hand"]],
                          -1)
        assert torch.allclose(m.stem["hand"](feats)[live], t["input"][live])
    m.emit_token_streams = True                       # the attribute, through the wrapper
    with torch.no_grad():
        assert "token_streams" in PolicyValue(m, ENC.actions, GAME.streams)(b)


# ---------------------------------------------------------------- inside the trunk
def test_attention_stats_hand_values():
    w = torch.tensor([[[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]],      # two queries, the same mix
                      [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],      # each its own key
                      [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]],      # second query is padding
                      [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])     # one open key
    keys = torch.tensor([[1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 0, 0]], dtype=torch.bool)
    live = torch.tensor([[1, 1], [1, 1], [1, 0], [1, 1]], dtype=torch.bool)
    s = attention_stats(w[:, None], keys[:, None, None].expand(4, 1, 2, 3), live)
    assert s["entropy"].tolist() == pytest.approx([1.0, 0.0, 1.0, math.nan], nan_ok=True)
    assert s["query_diff"].tolist() == pytest.approx([0.0, 0.5, math.nan, 0.0], nan_ok=True)


def test_attention_stats_use_the_weights_of_the_forward_pass():
    """The weights rebuilt for the numbers give the attention's own output."""
    torch.manual_seed(0)
    att = QKNormAttention(8, 2)
    q, kv, bias = torch.randn(3, 4, 8), torch.randn(3, 5, 8), torch.randn(6, 4, 5)
    bias[:, :, 4] = -torch.inf
    seen = {}

    def spy(w, keys, queries):
        seen.update(w=w, keys=keys)
        return {}
    with pytest.MonkeyPatch.context() as mp, torch.no_grad():
        mp.setattr(builders, "attention_stats", spy)
        att.stats(q, kv, bias, torch.ones(3, 4, dtype=torch.bool))
        v = att._split(att.kv_proj(kv).chunk(2, dim=-1)[1])
        out = att.out_proj((seen["w"] @ v).transpose(1, 2).reshape(3, 4, 8))
        assert torch.allclose(out, att(q, kv, bias), atol=1e-5)
    assert seen["keys"][..., :4].all() and not seen["keys"][..., 4].any()


def test_trunk_stats_per_block(recs):
    torch.manual_seed(1)
    m = build_for_game(GAME, MCFG).eval()
    b = batch_of(recs)
    acc = M.TrunkAccumulator()
    with torch.no_grad():
        out = m(b, token_streams=True)
    acc.add(out["trunk_stats"])
    s = acc.summary()
    assert set(s) == {"1", "2"} and set(s["1"]) == {"global", *m.set_names, *m.grid_names}
    assert set(s["1"]["global"]) == {"resid_rms", "bridge_entropy"}
    h = s["2"]["hand"]
    assert {"resid_rms", "resid_growth", "self_entropy", "self_query_diff"} <= set(h)
    assert all(0 <= v <= 1 + 1e-6 for k, v in h.items() if k.endswith(("_entropy", "_diff")))
    t = out["token_streams"]["hand"]                 # the last block's output, live tokens
    per_item = [x[k].square().mean() for x, k in zip(t["resid"], t["mask"]) if k.any()]
    assert h["resid_rms"] == pytest.approx(math.sqrt(float(torch.stack(per_item).mean())))
    assert h["resid_growth"] == pytest.approx(h["resid_rms"] / s["1"]["hand"]["resid_rms"])
    assert not any(x.probe or x.attn_stats is not None for x in m.modules()
                   if isinstance(x, (builders.SetBlock, builders.CrossBlock)))


def test_trunk_accumulator_skips_nan_items_and_empty_numbers():
    nan = math.nan
    acc = M.TrunkAccumulator()
    for v in ([1.0, nan], [4.0, 7.0]):
        acc.add({"1": {"hand": {"resid": torch.tensor(v), "self_entropy": torch.tensor([nan, nan])}}})
    assert acc.summary() == {"1": {"hand": {"resid_rms": pytest.approx(2.0)}}}
    acc.add(None)
    assert M.TrunkAccumulator().summary() == {}


# ---------------------------------------------------------------- token distinctness
def test_token_spread_hand_values_and_masked_tokens_ignored():
    x = torch.tensor([[[1.0, 1.0], [3.0, 1.0], [99.0, -99.0]],       # 2 live, one garbage
                      [[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]],          # 3 identical
                      [[5.0, 1.0], [math.nan, 0.0], [7.0, 7.0]]])    # 1 live
    mask = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=torch.bool)
    n, ms, var = M.token_spread(x, mask)
    assert n.tolist() == [2, 3, 1]
    assert ms[:2].tolist() == pytest.approx([3.0, 4.0])              # (1+1+9+1)/4
    assert var.tolist() == pytest.approx([0.5, 0.0, 0.0])            # feature 0: 1, feature 1: 0
    acc = M.TokenAccumulator()
    acc.add(streams(x, x, mask))
    s = acc.summary()["cards"]
    assert s["items"] == 2 and s["items_distinct"] == 1              # the 1-token item is out
    assert s["token_std_distinct"] == pytest.approx(math.sqrt(0.5 / 3.0))
    assert s["resid_rms"] == pytest.approx(7 * math.sqrt(3.5))
    grid, gm = x[:, None], mask[:, None]                             # (B, H, W, d): same numbers
    assert all(torch.equal(a, b) for a, b in zip(M.token_spread(grid, gm), (n, ms, var)))


def test_alarm_tells_a_trunk_collapse_from_tokens_that_enter_identical():
    g = torch.Generator().manual_seed(0)
    distinct = torch.randn(32, 5, 16, generator=g)
    common = torch.randn(32, 1, 16, generator=g).expand(32, 5, 16)
    collapsed = common + 0.003 * distinct
    fired, s = token_alarms(streams(distinct, collapsed))
    assert [(a["name"], a["where"]) for a in fired] == [("token_std_min", "cards")]
    assert 0 < s["cards"]["token_std"] < 0.005 and s["cards"]["token_std_in"] > 0.5
    assert token_alarms(streams(distinct, distinct))[0] == []
    # entered identical: nothing to keep apart, no alarm, the input number says why
    fired, s = token_alarms(streams(common, collapsed))
    assert fired == [] and s["cards"]["token_std_in"] < M.TOKEN_IN_MIN
    assert "token_std_distinct" not in s["cards"] and s["cards"]["items_distinct"] == 0
    # k of 32 items enter distinct: 8 are too few to judge, 16 decide alone
    for k, out, want in ((8, collapsed, 0), (16, collapsed, 1), (16, distinct, 0)):
        x_in, x_out = common.clone(), common.clone()
        x_in[:k], x_out[:k] = distinct[:k], out[:k]
        assert len(token_alarms(streams(x_in, x_out))[0]) == want, k
    assert token_alarms(streams(distinct, collapsed), token_std_min=None)[0] == []
    assert token_alarms(None) == ([], {})


# ---------------------------------------------------------------- policy width
def _out(rows, sizes):
    """Outputs of given per-head logits (None = illegal)."""
    z = torch.tensor([[0.0 if v is None else v for v in r] for r in rows], dtype=torch.float64)
    legal = torch.tensor([[v is not None for v in r] for r in rows])
    p = torch.softmax(torch.where(legal, z, -torch.inf), 1)
    off = np.concatenate([[0], np.cumsum(list(sizes.values()))]).tolist()
    return {"flat_logits": torch.where(legal, z, -1e9), "flat_legal": legal, "flat_probs": p,
            "head_offsets": off, "logp": dict.fromkeys(sizes)}


def test_width_buckets_top_probability_and_gate_on_a_hand_made_batch():
    x = None
    rows = [[3.0, 0.0, 0.0, x, x, x, x, x, x],          # N 3: centred top 2.0 = at the gate
            [2.9, 0.0, 0.0, x, x, x, x, x, x],          # N 3: just below
            [0.0, 0.0, 0.0, 0.0, 9.0, x, x, x, 0.0],    # N 6: 9 - 1.5 = 7.5
            [1.0, x, x, x, x, x, x, x, x],              # forced: not counted
            [0.0, 0.0, x, x, x, x, x, x, 4.0]]          # phase 1; head b has one cell
    acc = M.WidthAccumulator()
    out = _out(rows, {"a": 8, "b": 1})
    acc.add({k: (v[:2] if isinstance(v, torch.Tensor) else v) for k, v in out.items()}, [0, 0])
    acc.add({k: (v[2:] if isinstance(v, torch.Tensor) else v) for k, v in out.items()}, [0, 0, 1])
    s = acc.summary(["play", "bid"], beta=2.0)
    j = s["play"]["joint"]
    assert set(j) == {"all", "2-4", "5-8"}
    p = [math.exp(3) / (math.exp(3) + 2), math.exp(2.9) / (math.exp(2.9) + 2)]
    assert j["2-4"]["n"] == 2 and j["2-4"]["gate_top"] == 0.5
    assert j["2-4"]["p_top"] == pytest.approx(np.mean(p))
    assert j["2-4"]["logit_std"] == pytest.approx(np.mean([np.std([3.0, 0, 0]), np.std([2.9, 0, 0])]))
    assert j["2-4"]["p_top_p90"] == pytest.approx(np.quantile(p, 0.9))
    assert j["5-8"]["n"] == 1 and j["5-8"]["gate_top"] == 1.0
    assert j["all"]["n"] == 3 and j["all"]["legal_median"] == 3 and \
        j["all"]["legal_p90"] == pytest.approx(5.4)
    # a head: its own cells and conditional probability, the JOINT centring
    a = s["bid"]["a"]["all"]
    assert a["logit_std"] == 0.0 and s["bid"]["joint"]["all"]["logit_std"] > 1
    assert a["p_top"] == pytest.approx(0.5) and a["gate_top"] == 0.0 and a["legal_median"] == 2
    assert s["bid"]["joint"]["all"]["gate_top"] == 1.0 and "b" not in s["bid"]
    assert s["play"]["a"]["5-8"]["n"] == 1                           # head N 5, joint N 6
    assert "gate_top" not in acc.summary(beta=None)["0"]["joint"]["all"]
    bounds = [(lo, hi) for _, lo, hi in M.WIDTH_BUCKETS]
    assert bounds == [(2, 4), (5, 8), (9, 16), (17, 32), (33, math.inf)]


# ---------------------------------------------------------------- the NeuRD gate is no cap
@pytest.mark.parametrize("n", [3, 11, 14, 30])
def test_neurd_gate_does_not_cap_the_top_probability(n):
    """One state, one best cell (gap 0.2), exact expectation over actions:
    the top cell passes the probability it has where its DIRECT push stops
    (all others equal), because the others are still pushed down to -beta."""
    beta = 2.0
    stop = 1 / (1 + (n - 1) * math.exp(-beta * n / (n - 1)))
    cfg = LossConfig(neurd_beta=beta)
    z = torch.zeros(1, n, dtype=torch.float64, requires_grad=True)
    q = torch.zeros(n, dtype=torch.float64)
    q[0] = 0.2
    a = torch.arange(n)
    for _ in range(3000):
        pi = torch.softmax(z, 1)
        out = {"flat_logits": z.expand(n, n), "flat_probs": pi.expand(n, n),
               "flat_legal": torch.ones(n, n, dtype=torch.bool)}
        p = pi[0].detach()
        loss = n * _neurd(out, a, q - (p * q).sum(), p, p, cfg, {})    # weight pi(a): exact
        g, = torch.autograd.grad(loss, z)
        with torch.no_grad():
            z -= 0.2 * g
    top = torch.softmax(z.detach(), 1)[0, 0].item()
    assert top > 0.99 and top > stop + 0.05


# ---------------------------------------------------------------- run_epoch
def test_epoch_reports_tokens_and_width(recs):
    L = make_learner()
    res, _ = run(L, recs)
    t = res.metrics["tokens"]["hand"]
    assert set(t) == {"token_std", "token_std_in", "token_std_distinct", "resid_rms", "items",
                      "items_distinct"} and t["items"] <= res.counters["probe_rows"]
    assert set(res.metrics["trunk"]) == {"1", "2"}
    w = res.metrics["policy_width"]["0"]
    assert set(w) == {"joint", "bid"} and 0 <= w["joint"]["all"]["gate_top"] <= 1
    assert w["joint"] == w["bid"]                                  # one head
    assert L.net.emit_token_streams is False
    json.dumps(res.to_dict())
    res, _ = run(make_learner(operator="ppo_mmd"), recs)
    assert "gate_top" not in res.metrics["policy_width"]["0"]["joint"]["all"]


def test_epoch_alarms_on_a_collapsed_stream(recs):
    L = make_learner()

    def collapse(mod, args, out):
        return out.mean(dim=1, keepdim=True) + 1e-3 * out
    L.net.out_norm["hand"].register_forward_hook(collapse)
    L.snapshot.model.out_norm["hand"].register_forward_hook(collapse)
    res, _ = run(L, recs)
    hit = [a for a in res.alarms if a["name"] == "token_std_min"]
    assert [a["where"] for a in hit] == ["hand"] and hit[0]["threshold"] == 0.02


def _state(L, rng):
    flat = [v.detach().clone() for v in L.model.state_dict().values()]
    for r in L.refs.values():
        flat += [v.detach().clone() for m in vars(r).values() if isinstance(m, nn.Module)
                 for v in m.state_dict().values()]
    for st in L.optimizer.state_dict()["state"].values():
        flat += [torch.as_tensor(v).clone() for v in st.values()]
    return flat + [torch.get_rng_state()], rng.bit_generator.state


def test_training_is_bit_identical_without_the_instruments(recs, monkeypatch):
    """Weights, optimizer, references, rng state and every other metric after
    an epoch are the same with the instruments cut out; they add no forward."""
    calls = []
    orig = ReferenceTrunk.forward

    def counted(self, *a, **k):
        calls.append(self.emit_token_streams)
        return orig(self, *a, **k)
    monkeypatch.setattr(ReferenceTrunk, "forward", counted)

    def go():
        calls.clear()
        L = make_learner()
        res, rng = run(L, recs)
        d = res.to_dict()
        d.pop("timing")
        inst = {k: d["metrics"].pop(k) for k in ("tokens", "trunk", "policy_width")}
        return _state(L, rng), repr(d), inst, list(calls)

    (w1, r1), d1, inst, c1 = go()
    assert all(inst.values())
    outs = E._Probe._learner_outs
    monkeypatch.setattr(E._Probe, "_learner_outs", lambda self, tokens=False: outs(self))
    monkeypatch.setattr(M.WidthAccumulator, "add", lambda *a: None)
    (w2, r2), d2, none, c2 = go()
    assert none == {"tokens": {}, "trunk": {}, "policy_width": {}}
    assert len(w1) == len(w2) and all(torch.equal(a, b) for a, b in zip(w1, w2))
    assert r1 == r2 and d1 == d2
    assert len(c1) == len(c2) and sum(c1) == 1 and sum(c2) == 0    # one probe chunk asked


class _Custom(nn.Module):
    """A custom network that knows nothing of token streams."""

    def __init__(self):
        super().__init__()
        self.inner = build_for_game(GAME, MCFG)
        self.value_family, self.value_params = self.inner.value_family, self.inner.value_params

    def forward(self, batch):
        return self.inner(batch)


class _OwnEncode(ReferenceTrunk):
    """A subclass whose encode() does not fill the capture."""

    def encode(self, batch):
        cap, self._capture = self._capture, None
        out = super().encode(batch)
        self._capture = cap
        return out


@pytest.mark.parametrize("build", [_Custom, lambda: _OwnEncode(ENC.schema, ENC.actions,
                                                               GAME.streams, MCFG)])
def test_custom_model_without_streams_reports_nothing(recs, build):
    res, _ = run(make_learner(build), recs)
    assert res.metrics["tokens"] == res.metrics["trunk"] == {} and res.metrics["policy_width"]
    assert not [a for a in res.alarms if a["name"] == "token_std_min"]


# ---------------------------------------------------------------- dashboard
def test_dashboard_keys_help_and_worst_set_series():
    from bgrl.dash import helptext
    from bgrl.dash import keys as K
    from bgrl.dash.tables import TableBuilder
    from bgrl.dash.views import health as H
    from bgrl.runtime.report import CycleFold
    assert H.LEARNER_ALARMS["token_std_min"] == M.DEFAULT_ALARMS["token_std_min"]
    assert H.TOKEN_MIN_ITEMS == M.TOKEN_MIN_ITEMS

    def tok(v, n=100):
        return {"token_std": v, "token_std_in": 0.5, "token_std_distinct": v, "resid_rms": 2.0,
                "items": 100, "items_distinct": n}
    acc = M.WidthAccumulator()
    acc.add(_out([[1.0, 0.0, 0.0]], {"a": 3}), [0])
    attn = {f"{k}_{n}": 0.5 for k in ("self", "bridge", "relation")
            for n in ("entropy", "query_diff")}
    trunk = {"2": {"hand": {"resid_rms": 3.0, "resid_growth": 1.5, **attn}}}
    evs = [{"kind": "epoch", "cycle": c, "round": c, "step": 1000 * c, "ts": 1.0 + c,
            "metrics": {"tokens": t, "trunk": trunk, "policy_width": acc.summary(["play"], 2.0)}}
           for c, t in ((1, {"hand": tok(0.3), "board": tok(0.5)}),
                        (2, {"hand": tok(0.2), "board": tok(0.01), "few": tok(0.001, 3)}))]
    trip = K.normalise(evs[0])
    assert ("metrics.tokens.token_std", (("token_set", "hand"),), 0.3) in trip
    assert ("metrics.trunk.resid_rms", (("block", "2"), ("token_set", "hand")), 3.0) in trip
    assert ("metrics.policy_width.gate_top",
            (("head", "joint"), ("phase", "play"), ("width", "2-4")), 0.0) in trip
    for key, dims, _ in trip:
        assert key in helptext.METRICS and {d for d, _ in dims} <= set(K.SPLIT_DIMS), key
    f, tb = CycleFold(), TableBuilder()
    f.feed(evs)
    tb.update(f)
    v = SimpleNamespace(tables=tb.tables(f), meta=SimpleNamespace(config={}), episodes=[])
    assert [p[2] for p in H.token_std(v, "step")[""]] == [0.3, 0.01]
    assert H.sub_help("token distinctness (worst set)")

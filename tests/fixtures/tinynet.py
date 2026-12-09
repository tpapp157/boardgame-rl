"""A tiny hand-written BGRLModel for learner / checkpoint / inference tests,
independent of the reference trunk.

TinyNet(schema, actions, streams, dim, reverse): 'global'-role tensors ->
Linear stem; each 'entities:<set>' -> Linear stem + global, masked; heads
from bgrl.nn.heads with single Linear layers. `reverse` registers the same
submodules in the opposite order (same names), to test that EMA, snapshot and
optimizer state are keyed by parameter name. build_tiny is a 'module:fn' builder (fn(schema, actions,
streams, cfg)) so checkpoints can rebuild it: 'fixtures.tinynet:build_tiny'.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from bgrl.core.batching import collate
from bgrl.core.game import StreamSpec
from bgrl.core.schema import ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec
from bgrl.nn.builders import masked
from bgrl.nn.heads import Heads

BUILDER = "fixtures.tinynet:build_tiny"

# a small synthetic schema: ragged hand (pointer head) + a fixed head
SCHEMA = TensorSchema(
    axes=(AxisSpec("hand"),),
    tensors=(TensorSpec("hand_x", ("hand", 3), "float32", role="entities:hand"),
             TensorSpec("global", (6,), "float32", role="global")))
ACTIONS = ActionSchema(heads=(HeadSpec("pick", "pointer", ("hand",), source="hand"),
                              HeadSpec("pass", "fixed", (2,), source="global")))
STREAMS = (StreamSpec("win", "prob"), StreamSpec("margin", "real", scale=10.0))


def _families(streams) -> dict[str, str]:
    return {s.name: ("real_scalar" if s.kind == "real" else "sigmoid_scalar") for s in streams}


class TinyNet(nn.Module):
    def __init__(self, schema, actions, streams, dim: int = 16, reverse: bool = False):
        super().__init__()
        view = schema.tensors_for("infoset")
        self.g_tensors = [t for t in view if t.role == "global"]
        sets: dict[str, list] = {}
        for t in view:
            if t.role and t.role.startswith("entities:"):
                sets.setdefault(t.role.split(":", 1)[1], []).append(t)
        self.sets = sets
        g_in = sum(math.prod(t.shape) for t in self.g_tensors)
        mods = [("g_stem", nn.Linear(g_in, dim)),
                ("set_stem", nn.ModuleDict({s: nn.Linear(sum(t.shape[-1] for t in ts), dim)
                                            for s, ts in sets.items()})),
                ("heads", Heads(actions, [s.name for s in streams], dim,
                                value_family=_families(streams), layers=1))]
        if reverse:
            mods = mods[::-1]
        for n, m in mods:
            self.add_module(n, m)
        self.value_family = _families(streams)
        self.builder = BUILDER
        self.builder_config = {"dim": dim, "reverse": reverse}

    def forward(self, batch):
        B = next(iter(batch[t.name] for t in self.g_tensors if t.name in batch)).shape[0]
        parts = []
        for t in self.g_tensors:
            x = batch.get(t.name)
            if x is None:
                x = torch.zeros((B, math.prod(t.shape)))
            parts.append(torch.as_tensor(x).reshape(B, -1).float())
        g = torch.tanh(self.g_stem(torch.cat(parts, dim=1)))
        sources, masks = {"global": g}, {}
        for s, ts in self.sets.items():
            x = torch.cat([torch.as_tensor(batch[t.name]).float() for t in ts], dim=-1)
            m = torch.as_tensor(batch[f"{ts[0].shape[0]}_mask"]).bool()
            sources[s] = masked(torch.tanh(self.set_stem[s](x)) + g[:, None, :], m)
            masks[s] = m
        return self.heads(sources, masks)


def build_tiny(schema, actions, streams, cfg=None):
    cfg = dict(cfg or {})
    return TinyNet(schema, actions, streams, dim=int(cfg.get("dim", 16)),
                   reverse=bool(cfg.get("reverse", False)))


# ----------------------------------------------------------------------------
# synthetic items and training batches for SCHEMA / ACTIONS
# ----------------------------------------------------------------------------
def make_items(n: int, seed: int = 0):
    """n items with hand sizes in 0..4; every item has >= 1 legal cell."""
    g = np.random.default_rng(seed)
    items, legal = [], []
    for _ in range(n):
        h = int(g.integers(0, 5))
        items.append({"hand_x": g.normal(size=(h, 3)).astype(np.float32),
                      "global": g.normal(size=6).astype(np.float32)})
        pick = g.random(h) < 0.6
        pas = g.random(2) < 0.5
        if not pick.any() and not pas.any():
            pas[0] = True
        legal.append({"pick": pick, "pass": pas})
    return items, legal


def make_batch(pv, n: int = 12, seed: int = 0, *, mu_from=None, policy_frac: float = 0.8,
               value_frac: float = 0.5):
    """A collated numpy training batch for SCHEMA / ACTIONS. The chosen cell is
    sampled from `mu_from` (a PolicyValue; default pv) and mu is its prob, so
    with mu_from == the learner's snapshot pi/mu == 1."""
    g = np.random.default_rng(seed + 1000)
    items, legal = make_items(n, seed)
    batch, sizes = collate(SCHEMA, items, legal=legal, actions=ACTIONS)
    gen = mu_from if mu_from is not None else pv
    with torch.no_grad():
        out = gen({k: torch.from_numpy(v) for k, v in batch.items()})
    probs = out["flat_probs"].double().numpy()
    offs = out["head_offsets"]
    acts = {h.name: np.zeros(batch[f"legal:{h.name}"].shape, bool) for h in ACTIONS.heads}
    mu = np.zeros(n, np.float32)
    for b in range(n):
        p = probs[b] / probs[b].sum()
        c = int(g.choice(len(p), p=p))
        hi = max(i for i in range(len(offs) - 1) if offs[i] <= c)
        name = ACTIONS.heads[hi].name
        acts[name][b].reshape(-1)[c - offs[hi]] = True
        mu[b] = probs[b, c]
    for k, v in acts.items():
        batch[f"act:{k}"] = v
    batch["mu"] = mu
    batch["adv"] = g.normal(size=n).astype(np.float32)
    batch["policy_w"] = (g.random(n) < policy_frac).astype(np.float32)
    batch["value_w"] = (g.random(n) < value_frac).astype(np.float32)
    batch["row_w"] = np.ones(n, np.float32)
    batch["v_hat:win"] = g.random(n).astype(np.float32)
    batch["v_hat:margin"] = g.normal(size=n).astype(np.float32)
    batch["temperature"] = np.ones(n, np.float32)
    batch["sampled"] = np.ones(n, bool)
    return batch

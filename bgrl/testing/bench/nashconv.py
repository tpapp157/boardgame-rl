"""Exact NashConv for the bench games.

  NashConv(pi) = sum_p (BR_p(pi_-p) - V_p(pi))

computed on the 'chips' stream by default (Kuhn and Leduc declare
'win' (primary) and 'chips'; NashConv is in chips). For 2-player
zero-sum games exploitability = NashConv / 2 (the usual convention).

Policies:
  * tabular: {infoset key: probs} over a GameTree (treewalk.py);
  * a model: model_policy(tree, gm, forward, model_id) queries every
    infoset ONCE through `forward` (a LocalInference.forward or any
    core.play Forward) with the exact NNAgent request and decode path
    (observe -> InferRequest -> infoset_policy at temperature T).
    model_policy_from(tree, gm, src) wraps a PolicyValue or checkpoint
    dir in a CPU LocalInference, imported lazily (this module stays
    torch-free, layering T8).

Typical bench use:
    tree = GameTree.build(KUHN2)                  # once per game
    r = nashconv(tree, model_policy(tree, KUHN2, li.forward, 'learner'))
    r.nashconv, r.values, r.br_values, r.gains
"""

from __future__ import annotations

import os
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

import numpy as np

from bgrl.core.agents import InferRequest, _reply_parts
from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.policy import infoset_policy, observe
from bgrl.testing.bench.treewalk import GameTree, TabularPolicy, uniform_policy


@dataclass(frozen=True)
class NashConvResult:
    """nashconv = gains.sum(); values = V_p(pi); br_values = BR_p(pi_-p);
    gains = br_values - values (each >= 0 up to float error); br =
    {player: {infoset key: move index}}; stream the stream used."""
    nashconv: float
    values: np.ndarray
    br_values: np.ndarray
    gains: np.ndarray
    br: dict[int, dict[Hashable, int]]
    stream: str

    @property
    def exploitability(self) -> float:
        """NashConv / N (the usual exploitability for 2p zero-sum)."""
        return self.nashconv / len(self.values)

    def to_json(self) -> dict:
        return {"nashconv": self.nashconv, "values": self.values.tolist(),
                "br_values": self.br_values.tolist(), "gains": self.gains.tolist(),
                "stream": self.stream}


def nashconv(tree: GameTree, policy: TabularPolicy, stream: str = "chips") -> NashConvResult:
    """Exact NashConv of `policy` (every seat plays it) on `tree`."""
    pol = tree.check_policy(policy)
    values = tree.expected_returns(pol, stream)[stream]
    br_v = np.zeros(tree.num_players)
    br: dict[int, dict[Hashable, int]] = {}
    for p in range(tree.num_players):
        br_v[p], br[p] = tree.best_response(pol, p, stream)
    gains = br_v - values
    return NashConvResult(nashconv=float(gains.sum()), values=values, br_values=br_v,
                          gains=gains, br=br, stream=stream)


def uniform_nashconv(tree: GameTree, stream: str = "chips") -> NashConvResult:
    return nashconv(tree, uniform_policy(tree), stream)


# ---------------------------------------------------------------------------
# model policies
# ---------------------------------------------------------------------------
Forward = Callable[[str, list], list]


def model_policy(tree: GameTree, gm: Any, forward: Forward, model_id: str, *,
                 temperature: float = 1.0, batch: int = 1024) -> dict[Hashable, np.ndarray]:
    """{infoset key: probs} from ONE query per infoset (representative
    state, infoset view), decoded exactly as NNAgent does. The tree's key
    must make the model's input a function of the key (the default
    encode_key does)."""
    if not temperature > 0:
        raise ConfigError(f"model_policy: temperature must be > 0, got {temperature!r}")
    keys = list(tree.infosets)
    out: dict[Hashable, np.ndarray] = {}
    actions = gm.encoder.actions
    for lo in range(0, len(keys), batch):
        chunk = keys[lo:lo + batch]
        obs = []
        for k in chunk:
            info = tree.infosets[k]
            o = observe(gm, info.state, info.player)
            if len(o.moves) != len(info.moves):
                raise SchemaError(f"model_policy: observe() moves {o.moves} differ from the "
                                  f"tree's {list(info.moves)}")
            obs.append(o)
        reqs = [InferRequest(model_id, o.enc, o.legal, player_count=o.num_players)
                for o in obs]
        replies = forward(model_id, reqs)
        if replies is None or len(replies) != len(reqs):
            raise SchemaError(f"model_policy: forward returned "
                              f"{None if replies is None else len(replies)} replies for "
                              f"{len(reqs)} requests")
        for k, o, rep in zip(chunk, obs, replies):
            priors, _ = _reply_parts(rep)
            if priors is None:
                raise SchemaError("model_policy: reply has no priors")
            out[k] = infoset_policy(priors, o.cell_head, o.cell_flat, temperature,
                                    actions=actions)
    return out


def model_policy_from(tree: GameTree, gm: Any, src: str | os.PathLike | Any, *,
                      temperature: float = 1.0) -> dict[Hashable, np.ndarray]:
    """model_policy for a PolicyValue or a checkpoint dir, served by a
    fresh CPU LocalInference (torch imported here, lazily)."""
    from bgrl.nn.local import LocalInference      # lazy: keeps the bench torch-free
    li = LocalInference("cpu", gm=gm)
    li.add_model("bench", src)
    try:
        return model_policy(tree, gm, li.forward, "bench", temperature=temperature)
    finally:
        li.remove_model("bench")


def policy_table(tree: GameTree, policy: TabularPolicy) -> list[dict]:
    """JSON-friendly dump: [{player, moves, probs, key}] (key as str)."""
    rows = []
    for k, info in tree.infosets.items():
        rows.append({"player": info.player, "moves": [str(m) for m in info.moves],
                     "probs": np.asarray(policy[k], dtype=np.float64).tolist(),
                     "key": k if isinstance(k, str) else repr(k)[:200]})
    return rows


__all__ = ["NashConvResult", "nashconv", "uniform_nashconv", "model_policy",
           "model_policy_from", "policy_table", "Forward"]

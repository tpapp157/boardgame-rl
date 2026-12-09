"""Exact game-tree utilities for the bench. Numpy only.

GameTree.build(gm, spec) expands the WHOLE tree of a small game once, via
clone(), legal_moves()/apply() and -- for has_chance games, in explicit-
chance mode -- chance_outcomes()/apply_chance(). Nodes are
numbered in creation order, so every child has a larger index than its
parent. Decision nodes are grouped into infosets by a key function:

  encode_key(gm)  (default) (player, bytes of the infoset-view encoding):
                  exactly what a model can condition on.
  any fn(state, player) -> hashable, e.g. bgrl.games.kuhn.infoset_key.

Every node of an infoset must have the same legal moves (SchemaError
otherwise). The key must separate true infosets (perfect recall); an
encoder that merges two of them makes best responses -- and NashConv --
too small.

A TABULAR POLICY is a mapping {infoset key: probs}, probs a 1-d array
aligned with tree.infosets[key].moves (the engine's legal-move order).
uniform_policy(tree) and policy_from_fn(tree, fn) build one.

Evaluations reuse the tree (the bench builds it once per game and calls
nashconv() every few epochs): expected_returns(policy) -> {stream: (N,)},
best_response(policy, player) -> (value, {key: move index}).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bgrl.core.errors import ConfigError, EngineError, SchemaError
from bgrl.core.game import CHANCE_PLAYER

CHANCE, DECISION, TERMINAL = 0, 1, 2
PROB_ATOL = 1e-9
KeyFn = Callable[[Any, int], Hashable]
TabularPolicy = Mapping[Hashable, np.ndarray]


def encode_key(gm: Any) -> KeyFn:
    """Infoset key = (player, the infoset-view encoding as bytes)."""
    enc = gm.encoder

    def key(state: Any, player: int) -> Hashable:
        e = enc.encode(state, player, "infoset")
        parts = []
        for name in sorted(e):
            a = np.ascontiguousarray(e[name])
            parts.append((name, a.dtype.str, a.shape, a.tobytes()))
        return (int(player), tuple(parts))
    return key


@dataclass
class Infoset:
    """One information set: its player, legal moves (engine order), the
    decision nodes in it and a representative state (for model queries)."""
    key: Hashable
    player: int
    moves: tuple
    nodes: list[int] = field(default_factory=list)
    state: Any = None


class GameTree:
    """The explicit tree of one spec. Attributes (per node index):
    kind (CHANCE / DECISION / TERMINAL), player (-1 at chance/terminal),
    key (infoset key or None), children (list of node ids; for a decision
    node aligned with its infoset's moves), chance_p (probs at chance
    nodes), returns {stream: (n_nodes, N) float64, zero off terminals}.
    infosets: {key: Infoset} in first-visit order."""

    def __init__(self) -> None:
        self.num_players = 0
        self.streams: tuple[str, ...] = ()
        self.kind: list[int] = []
        self.player: list[int] = []
        self.key: list[Hashable | None] = []
        self.children: list[list[int]] = []
        self.chance_p: list[np.ndarray | None] = []
        self.returns: dict[str, np.ndarray] = {}
        self.infosets: dict[Hashable, Infoset] = {}

    # ---- build ----------------------------------------------------------
    @classmethod
    def build(cls, gm: Any, spec: Mapping[str, Any] | None = None, *, seed: int = 0,
              key_fn: KeyFn | None = None, max_nodes: int = 2_000_000) -> GameTree:
        """Expand the full tree of `spec` (default {'num_players': max_seats}).
        has_chance games are built in explicit-chance mode; a chance node
        reached in default mode is an EngineError."""
        spec = dict(spec) if spec is not None else {"num_players": gm.max_seats}
        if gm.has_chance:
            spec["explicit_chance"] = True
        key_fn = key_fn if key_fn is not None else encode_key(gm)
        root = gm.new_state(spec, seed, gm.config_cls())
        t = cls()
        t.num_players = int(root.num_players)
        t.streams = tuple(s.name for s in gm.streams)
        rets: dict[int, dict[str, np.ndarray]] = {}
        stack = [(t._new(), root)]
        while stack:
            n, s = stack.pop()
            if len(t.kind) > max_nodes:
                raise ConfigError(f"GameTree: more than {max_nodes} nodes; the game is too "
                                  f"large for an exact walk")
            if s.is_terminal():
                t.kind[n] = TERMINAL
                r = s.returns()
                if r is None:
                    raise EngineError("GameTree: returns() is None at a terminal")
                rets[n] = {k: np.asarray(r[k], dtype=np.float64) for k in t.streams}
                continue
            if s.current_player == CHANCE_PLAYER:
                if not gm.has_chance:
                    raise EngineError("GameTree: chance node in a game with has_chance=False")
                outs = list(s.chance_outcomes())
                p = np.asarray([q for _, q in outs], dtype=np.float64)
                if not outs or np.any(p < 0) or abs(p.sum() - 1.0) > PROB_ATOL:
                    raise EngineError(f"GameTree: chance probabilities {p.tolist()} do not "
                                      f"sum to 1")
                t.kind[n] = CHANCE
                t.chance_p[n] = p
                kids = []
                for o, _ in outs:
                    c = s.clone()
                    c.apply_chance(o)
                    kids.append((t._new(), c))
                t.children[n] = [k for k, _ in kids]
                stack.extend(reversed(kids))
                continue
            p = int(s.current_player)
            moves = tuple(s.legal_moves())
            if not moves:
                raise EngineError("GameTree: no legal moves at a non-terminal decision")
            k = key_fn(s, p)
            info = t.infosets.get(k)
            if info is None:
                info = t.infosets[k] = Infoset(key=k, player=p, moves=moves, state=s.clone())
            elif info.player != p or not _same_moves(info.moves, moves):
                raise SchemaError(f"GameTree: infoset {_short(k)} has player/moves "
                                  f"{info.player}/{list(info.moves)} and "
                                  f"{p}/{list(moves)}: the key merges different infosets")
            info.nodes.append(n)
            t.kind[n], t.player[n], t.key[n] = DECISION, p, k
            kids = []
            for m in moves:
                c = s.clone()
                c.apply(m)
                kids.append((t._new(), c))
            t.children[n] = [kk for kk, _ in kids]
            stack.extend(reversed(kids))
        N = len(t.kind)
        for name in t.streams:
            arr = np.zeros((N, t.num_players), dtype=np.float64)
            for n, r in rets.items():
                arr[n] = r[name]
            t.returns[name] = arr
        return t

    def _new(self) -> int:
        self.kind.append(TERMINAL)
        self.player.append(-1)
        self.key.append(None)
        self.children.append([])
        self.chance_p.append(None)
        return len(self.kind) - 1

    # ---- info ---------------------------------------------------------------
    @property
    def n_nodes(self) -> int:
        return len(self.kind)

    def infoset_count(self, player: int | None = None) -> int:
        return sum(1 for i in self.infosets.values() if player is None or i.player == player)

    def _stream(self, stream: str) -> np.ndarray:
        if stream not in self.returns:
            raise ConfigError(f"GameTree: unknown stream {stream!r} (have {list(self.streams)})")
        return self.returns[stream]

    def check_policy(self, policy: TabularPolicy) -> dict[Hashable, np.ndarray]:
        """{key: float64 probs}; SchemaError on a missing key, wrong length,
        negative entry or a sum off 1."""
        out = {}
        for k, info in self.infosets.items():
            if k not in policy:
                raise SchemaError(f"policy has no entry for infoset {_short(k)}")
            p = np.asarray(policy[k], dtype=np.float64).reshape(-1)
            if p.shape != (len(info.moves),) or np.any(p < -PROB_ATOL) \
                    or abs(p.sum() - 1.0) > 1e-6:
                raise SchemaError(f"policy at infoset {_short(k)}: {p.tolist()} is not a "
                                  f"distribution over {len(info.moves)} moves")
            out[k] = p
        return out

    # ---- evaluation -----------------------------------------------------------
    def expected_returns(self, policy: TabularPolicy, stream: str | None = None
                         ) -> dict[str, np.ndarray]:
        """Exact expected returns (N,) per stream (all streams if None)."""
        pol = self.check_policy(policy)
        names = self.streams if stream is None else (stream,)
        R = {s: self._stream(s) for s in names}
        V = {s: np.zeros_like(R[s]) for s in names}
        for n in range(self.n_nodes - 1, -1, -1):
            kind = self.kind[n]
            if kind == TERMINAL:
                for s in names:
                    V[s][n] = R[s][n]
                continue
            w = self.chance_p[n] if kind == CHANCE else pol[self.key[n]]
            kids = self.children[n]
            for s in names:
                V[s][n] = w @ V[s][kids]
        return {s: V[s][0].copy() for s in names}

    def opponent_reach(self, policy: TabularPolicy, player: int) -> np.ndarray:
        """Per node: chance probability x the OTHER seats' policy probs."""
        pol = self.check_policy(policy)
        reach = np.zeros(self.n_nodes, dtype=np.float64)
        reach[0] = 1.0
        for n in range(self.n_nodes):
            kind = self.kind[n]
            if kind == TERMINAL:
                continue
            kids = self.children[n]
            if kind == CHANCE:
                reach[kids] = reach[n] * self.chance_p[n]
            elif self.player[n] == player:
                reach[kids] = reach[n]
            else:
                reach[kids] = reach[n] * pol[self.key[n]]
        return reach

    def best_response(self, policy: TabularPolicy, player: int, stream: str = "chips"
                      ) -> tuple[float, dict[Hashable, int]]:
        """(value of `player`'s best response to the others' `policy`,
        {player's infoset key: chosen move index}). Per infoset the BR
        picks the move maximising the opponent-reach-weighted value
        (perfect recall makes this the sequence-form best response); ties
        go to the lowest move index."""
        if not 0 <= player < self.num_players:
            raise ConfigError(f"best_response: player {player} outside 0..{self.num_players - 1}")
        pol = self.check_policy(policy)
        R = self._stream(stream)[:, player]
        reach = self.opponent_reach(pol, player)
        memo_v: dict[int, float] = {}
        choice: dict[Hashable, int] = {}
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, 10_000))

        def best(k: Hashable) -> int:
            a = choice.get(k)
            if a is None:
                info = self.infosets[k]
                q = np.zeros(len(info.moves))
                for h in info.nodes:
                    if reach[h] > 0.0:
                        q += reach[h] * np.asarray([value(c) for c in self.children[h]])
                a = choice[k] = int(np.argmax(q))
            return a

        def value(n: int) -> float:
            v = memo_v.get(n)
            if v is not None:
                return v
            kind = self.kind[n]
            if kind == TERMINAL:
                v = float(R[n])
            elif kind == CHANCE:
                v = float(sum(p * value(c) for p, c in zip(self.chance_p[n], self.children[n])))
            elif self.player[n] == player:
                v = value(self.children[n][best(self.key[n])])
            else:
                v = float(sum(p * value(c) for p, c in zip(pol[self.key[n]], self.children[n])
                              if p > 0.0))
            memo_v[n] = v
            return v

        try:
            v0 = value(0)
            for k, info in self.infosets.items():       # unreached infosets too
                if info.player == player:
                    best(k)
        finally:
            sys.setrecursionlimit(limit)
        return v0, choice


def _same_moves(a: tuple, b: tuple) -> bool:
    if len(a) != len(b):
        return False
    try:
        return all(x == y for x, y in zip(a, b))
    except Exception:  # noqa: BLE001 -- exotic move types: compare by repr
        return [repr(x) for x in a] == [repr(y) for y in b]


def _short(k: Hashable) -> str:
    if isinstance(k, str):
        return k
    if isinstance(k, tuple) and len(k) == 2 and isinstance(k[1], tuple):
        return f"(player {k[0]}, <encoding>)"
    try:
        return json.dumps(k)
    except (TypeError, ValueError):
        return repr(k)[:80]


# ---------------------------------------------------------------------------
# policies
# ---------------------------------------------------------------------------
def uniform_policy(tree: GameTree) -> dict[Hashable, np.ndarray]:
    return {k: np.full(len(i.moves), 1.0 / len(i.moves)) for k, i in tree.infosets.items()}


def policy_from_fn(tree: GameTree, fn: Callable[[Any, int, tuple], Any]
                   ) -> dict[Hashable, np.ndarray]:
    """fn(representative state, player, moves) -> probs aligned with moves,
    or a {move: prob} dict (missing moves get 0)."""
    out = {}
    for k, info in tree.infosets.items():
        r = fn(info.state, info.player, info.moves)
        if isinstance(r, Mapping):
            r = [float(r.get(m, 0.0)) for m in info.moves]
        out[k] = np.asarray(r, dtype=np.float64)
    return out


def pure_policy(tree: GameTree, choice: Mapping[Hashable, int],
                base: TabularPolicy) -> dict[Hashable, np.ndarray]:
    """`base` with the infosets in `choice` replaced by a one-hot move."""
    out = {k: np.asarray(v, dtype=np.float64) for k, v in base.items()}
    for k, a in choice.items():
        p = np.zeros(len(tree.infosets[k].moves))
        p[a] = 1.0
        out[k] = p
    return out


__all__ = ["CHANCE", "DECISION", "TERMINAL", "GameTree", "Infoset", "encode_key",
           "uniform_policy", "policy_from_fn", "pure_policy", "TabularPolicy", "KeyFn"]

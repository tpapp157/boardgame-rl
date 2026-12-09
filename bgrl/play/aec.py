"""A thin PettingZoo-AEC-shaped wrapper for scripts.

NOT THE TRAINING PATH. Batch experiments use core.play.play_game / eval
with a custom Agent; this wrapper exists so that PettingZoo-style scripts
(random loops, quick baselines) can drive any bgrl game. There is no
gymnasium / pettingzoo import: spaces are plain sizes and masks.

  env = AECEnv(gm, spec)
  env.reset(seed=0)
  for agent in env.agent_iter():
      obs, reward, terminated, truncated, info = env.last()
      action = None if terminated or truncated else \\
          int(rng.choice(np.flatnonzero(obs['action_mask'])))
      env.step(action)

ACTIONS are flat ints over the encoder's cell space for the CURRENT
decision: the heads of the ActionSchema concatenated in order, head i at
offset sum(head_size(j, sizes) for j < i) (pointer / grid heads take the
step's axis sizes, so the space may change per step; action_mask always
matches). observe(agent) = {'tensor': the encoder output for that seat
(its information set), 'action_mask': int8 over the flat space} -- the
mask is all zero unless the agent is to move. REWARDS: the primary stream
(gm.primary_stream) at the end of the game; every stream's returns go in
info['returns']; truncation (turn cap / decision cap / is_truncated) gives
reward 0 and truncated=True.
"""

from __future__ import annotations

import secrets
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from bgrl.core.errors import AgentError, ConfigError
from bgrl.core.game import CHANCE_PLAYER
from bgrl.core.policy import Observation, observe

DEFAULT_MAX_DECISIONS = 100_000


def agent_name(seat: int) -> str:
    return f"player_{int(seat)}"


def head_offsets(gm: Any, sizes: Mapping[str, int]) -> list[int]:
    """Offsets of each head in the flat cell space (+ the total last)."""
    acts = gm.encoder.actions
    out = [0]
    for i in range(len(acts.heads)):
        out.append(out[-1] + acts.head_size(i, dict(sizes)))
    return out


class AECEnv:
    """PettingZoo-AEC-shaped env over one bgrl game (see the module doc)."""

    metadata = {"name": "bgrl_aec_v0", "is_parallelizable": False}

    def __init__(self, gm: Any, spec: Mapping[str, Any] | None = None, *, game_cfg: Any = None,
                 max_decisions: int = DEFAULT_MAX_DECISIONS):
        self.gm = gm
        self.spec = dict(spec or {})
        self.game_cfg = gm.config_cls() if game_cfg is None else game_cfg
        self.max_decisions = int(max_decisions)
        n = gm.num_players(self.spec)
        self.possible_agents = [agent_name(s) for s in range(n)]
        self.agents: list[str] = []
        self.state: Any = None
        self.rewards: dict[str, float] = {}
        self._cumulative_rewards: dict[str, float] = {}
        self.terminations: dict[str, bool] = {}
        self.truncations: dict[str, bool] = {}
        self.infos: dict[str, dict] = {}
        self.agent_selection: str | None = None
        self._obs: tuple[int, Observation] | None = None
        self._decisions = 0
        self._rng = np.random.default_rng(0)

    # ---- lifecycle ------------------------------------------------------------
    def reset(self, seed: int | None = None, options: Mapping[str, Any] | None = None) -> None:
        """New game; options may carry {'spec': {...}} (seed None -> fresh)."""
        if options and "spec" in options:
            self.spec = dict(options["spec"])
            self.possible_agents = [agent_name(s) for s in range(self.gm.num_players(self.spec))]
        seed = int(seed) if seed is not None else secrets.randbits(62)
        self._rng = np.random.default_rng([seed, 0xAEC])      # explicit chance nodes only
        self.state = self.gm.new_state(dict(self.spec), seed, self.game_cfg)
        self.agents = list(self.possible_agents)
        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}
        self._decisions = 0
        self._advance()

    def close(self) -> None:
        self.state = None

    # ---- PettingZoo-shaped accessors --------------------------------------------
    def agent_iter(self, max_iter: int = 2 ** 63) -> Iterator[str]:
        for _ in range(max_iter):
            if not self.agents or self.agent_selection is None:
                return
            yield self.agent_selection

    def action_mask(self, agent: str) -> np.ndarray:
        return self.observe(agent)["action_mask"]

    def observe(self, agent: str) -> dict[str, Any]:
        seat = self._seat(agent)
        acting = self._acting()
        if acting is not None and seat == acting:
            obs = self._decision_obs(seat)
            mask = np.zeros(head_offsets(self.gm, obs.sizes)[-1], dtype=np.int8)
            mask[self._flat_cells(obs)] = 1
            return {"tensor": obs.enc, "action_mask": mask}
        obs = observe(self.gm, self.state, seat, with_moves=False)
        return {"tensor": obs.enc,
                "action_mask": np.zeros(head_offsets(self.gm, obs.sizes)[-1], dtype=np.int8)}

    def last(self, observe_: bool = True) -> tuple[Any, float, bool, bool, dict]:
        a = self.agent_selection
        if a is None:
            raise ConfigError("last(): no agent selected (call reset())")
        return (self.observe(a) if observe_ else None, float(self._cumulative_rewards[a]),
                bool(self.terminations[a]), bool(self.truncations[a]), dict(self.infos[a]))

    def step(self, action: int | None) -> None:
        a = self.agent_selection
        if a is None:
            raise ConfigError("step(): no agent selected (call reset())")
        if self.terminations[a] or self.truncations[a]:
            if action is not None:
                raise ConfigError(f"{a} is done; step(None) to remove it")
            self._remove(a)
            return
        if action is None:
            raise ConfigError(f"{a} must act (got None)")
        seat = self._seat(a)
        obs = self._decision_obs(seat)
        flats = self._flat_cells(obs)
        hits = np.flatnonzero(flats == int(action))
        if hits.size == 0:
            raise AgentError(f"action {action} is not legal for {a} (see action_mask)",
                             context={"player": seat, "action": int(action)})
        move = obs.moves[int(hits[0])]
        self._cumulative_rewards[a] = 0.0
        self.state.apply(move)
        self._decisions += 1
        self._obs = None
        self._advance()

    # ---- internals ----------------------------------------------------------------
    def _seat(self, agent: str) -> int:
        try:
            return self.possible_agents.index(agent)
        except ValueError:
            raise ConfigError(f"unknown agent {agent!r}") from None

    def _acting(self) -> int | None:
        if self.state is None or self.state.is_terminal() or any(self.truncations.values()):
            return None
        cp = int(self.state.current_player)
        return None if cp == CHANCE_PLAYER else cp

    def _decision_obs(self, seat: int) -> Observation:
        if self._obs is None or self._obs[0] != seat:
            self._obs = (seat, observe(self.gm, self.state, seat))
        return self._obs[1]

    def _flat_cells(self, obs: Observation) -> np.ndarray:
        off = np.asarray(head_offsets(self.gm, obs.sizes)[:-1], dtype=np.int64)
        return off[obs.cell_head.astype(np.int64)] + obs.cell_flat.astype(np.int64)

    def _truncated(self) -> bool:
        st = self.state
        t = getattr(st, "is_truncated", None)
        if callable(t) and t():
            return True
        cap = self.gm.turn_cap(self.spec)
        return (cap is not None and int(st.turn) >= int(cap)) or \
            self._decisions >= self.max_decisions

    def _advance(self) -> None:
        st = self.state
        while not st.is_terminal() and int(st.current_player) == CHANCE_PLAYER:
            outs = list(st.chance_outcomes())
            p = np.asarray([pr for _, pr in outs], dtype=np.float64)
            st.apply(outs[int(self._rng.choice(len(outs), p=p / p.sum()))][0])
        if st.is_terminal():
            rets = st.returns() or {}
            prim = np.asarray(rets[self.gm.primary_stream], dtype=np.float64)
            allr = {k: [float(x) for x in np.asarray(v, dtype=np.float64)]
                    for k, v in rets.items()}
            for a in self.agents:
                s = self._seat(a)
                self.rewards[a] = float(prim[s])
                self._cumulative_rewards[a] = float(prim[s])
                self.terminations[a] = True
                self.infos[a] = {"returns": allr}
            self.agent_selection = self.agents[0] if self.agents else None
            return
        if self._truncated():
            for a in self.agents:
                self.rewards[a] = 0.0
                self.truncations[a] = True
                self.infos[a] = {"returns": {}, "truncated": True}
            self.agent_selection = self.agents[0] if self.agents else None
            return
        self.agent_selection = agent_name(int(st.current_player))

    def _remove(self, agent: str) -> None:
        self.agents.remove(agent)
        self.agent_selection = self.agents[0] if self.agents else None


__all__ = ["AECEnv", "agent_name", "head_offsets"]

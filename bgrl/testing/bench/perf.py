"""Per-game perf bench.

run_perf(gm, decisions=N) plays self-play games on CPU, ONE synchronous
decision at a time (batch 1, like an actor without batching), every seat
the same model through LocalInference, every seat logged, and times each
part of a decision with the framework's own functions:

  perf:new_state      gm.new_state (+ spec draw)
  perf:observe        core.policy.observe   (sub-rows: encode, cells)
  perf:infer          LocalInference.forward (sub-rows: collate, forward:perf)
  perf:policy         infoset_policy + sample
  perf:record_append  StepBuffer.append
  perf:apply          state.apply
  perf:record_pack    returns + make_record + to_wire at game end

The top-level rows are disjoint; their sum is compared with the loop's
wall time ('accounted', the rest is loop overhead). Games are completed,
so the decision count is >= N. The global PERF counters are saved and
restored around the run. torch is imported lazily (bench stays torch-free
at module scope); CPU only, so it never competes with training for the GPU.

CLI (`bgrl-bench perf`): main(['--game', 'mod:GAME',
'--decisions', '200', '--json', 'out.json']).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bgrl.core.agents import InferRequest, _reply_parts
from bgrl.core.errors import BgrlError, ConfigError, SchemaError
from bgrl.core.game import CHANCE_PLAYER, check_returns, load_game
from bgrl.core.io import atomic_write_json
from bgrl.core.metrics import PERF
from bgrl.core.policy import infoset_policy, observe, sample
from bgrl.core.records import ROLE_LEARNER, StepBuffer, make_record, to_wire

MODEL_ID = "perf"
TOP = ("perf:new_state", "perf:observe", "perf:infer", "perf:policy",
       "perf:record_append", "perf:apply", "perf:record_pack")
SUB = {"perf:observe": ("encode", "cells"),
       "perf:infer": ("collate", f"forward:{MODEL_ID}")}


@dataclass
class PerfReport:
    game: str
    decisions: int
    games: int
    wall_s: float
    rows: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def accounted_s(self) -> float:
        return sum(self.rows[n]["total_ms"] for n in TOP if n in self.rows) / 1e3

    def to_json(self) -> dict:
        return {"game": self.game, "decisions": self.decisions, "games": self.games,
                "wall_s": self.wall_s, "accounted_s": self.accounted_s,
                "decisions_per_s": self.decisions / self.wall_s if self.wall_s else 0.0,
                "rows": self.rows}

    def table(self) -> str:
        lines = [f"perf {self.game}: {self.decisions} decisions in {self.games} games, "
                 f"wall {self.wall_s * 1e3:.1f} ms "
                 f"({self.decisions / max(self.wall_s, 1e-12):.0f} dec/s), accounted "
                 f"{100 * self.accounted_s / max(self.wall_s, 1e-12):.1f}%",
                 f"{'counter':<24}{'calls':>8}{'total ms':>11}{'mean us':>10}"
                 f"{'p99 us':>10}{'% wall':>8}"]
        for n in TOP:
            for name in (n,) + SUB.get(n, ()):
                r = self.rows.get(name)
                if r is None:
                    continue
                label = name if name == n else "  " + name
                lines.append(f"{label:<24}{r['calls']:>8d}{r['total_ms']:>11.2f}"
                             f"{r['mean_us']:>10.1f}{r['p99_us']:>10.1f}"
                             f"{100 * r['share']:>8.1f}")
        return "\n".join(lines)


def _load_model(gm: Any, model: Any, model_cfg: Any) -> Any:
    """None -> a fresh reference model (model_cfg or a small default);
    a str / PathLike -> checkpoint dir; else a PolicyValue as is."""
    if model is not None:
        return model
    import torch  # noqa: F401  -- lazy (layering T8)
    from bgrl.nn.model import build_for_game
    from bgrl.nn.model_config import ModelConfig
    from bgrl.nn.wrap import PolicyValue
    cfg = model_cfg if model_cfg is not None else ModelConfig(dim=64, blocks=2, heads=4)
    return PolicyValue(build_for_game(gm, cfg), gm.encoder.actions, gm.streams)


def run_perf(gm: Any, decisions: int = 200, *, model: Any = None, model_cfg: Any = None,
             seed: int = 0, family: str | None = None, temperature: float = 1.0
             ) -> PerfReport:
    """Play >= `decisions` synchronous decisions and return the breakdown."""
    if decisions < 1:
        raise ConfigError(f"run_perf: decisions must be >= 1, got {decisions}")
    from bgrl.nn.local import LocalInference      # lazy: torch
    fams = gm.spec_generators
    family = family if family is not None else next(iter(fams))
    if family not in fams:
        raise ConfigError(f"run_perf: unknown spec family {family!r} (have {list(fams)})")
    gen = fams[family]
    li = LocalInference("cpu", gm=gm)
    li.add_model(MODEL_ID, _load_model(gm, model, model_cfg), pinned=True)
    rng = np.random.default_rng(seed)
    enc = gm.encoder
    actions = enc.actions
    cfg = gm.config_cls()
    saved = PERF.snapshot()
    PERF.reset()
    done = games = 0
    try:
        t0 = time.perf_counter_ns()
        while done < decisions:
            with PERF.timer("perf:new_state"):
                spec = gen(rng, {}, cfg)
                state = gm.new_state(spec, int(rng.integers(2**31)), cfg)
            n = state.num_players
            buf = StepBuffer(enc.schema, actions, gm.streams, gm.phases)
            moves: list[list] = []
            while not state.is_terminal():
                p = state.current_player
                if p == CHANCE_PLAYER:
                    raise SchemaError("run_perf: chance node in default mode")
                with PERF.timer("perf:observe"):
                    obs = observe(gm, state, p)
                with PERF.timer("perf:infer"):
                    rep = li.forward(MODEL_ID, [InferRequest(
                        MODEL_ID, obs.enc, obs.legal, player_count=obs.num_players)])[0]
                with PERF.timer("perf:policy"):
                    priors, values = _reply_parts(rep)
                    probs = infoset_policy(priors, obs.cell_head, obs.cell_flat, temperature,
                                           actions=actions)
                    i = sample(probs, rng)
                with PERF.timer("perf:record_append"):
                    buf.append(player=p, role=ROLE_LEARNER, phase=state.phase,
                               turn_id=int(state.turn), ply=len(moves), cell=obs.cell(i),
                               behavior_prob=float(probs[i]), temperature=temperature,
                               sampled=True, values=values, enc=obs.enc, legal=obs.legal,
                               sizes=obs.sizes)
                move = obs.moves[i]
                moves.append([p, move])
                with PERF.timer("perf:apply"):
                    state.apply(move)
                done += 1
            with PERF.timer("perf:record_pack"):
                rets = state.returns()
                check_returns(gm, rets, n)
                meta = dict(game=gm.name, spec=dict(spec), spec_family=family, seed=0,
                            context=0, game_idx=games, num_players=n, slots=list(range(n)),
                            seat_agents=[MODEL_ID] * n, learner_seats=list(range(n)),
                            log_seats=list(range(n)), seating_entry=None, generator="perf",
                            finished=True, truncated=False, truncation_reason=None,
                            n_decisions=len(moves), n_turns=int(state.turn),
                            opening_plies=0, encoder_version=getattr(enc, "encoder_version",
                                                                     None))
                to_wire(make_record(meta=meta, moves=moves, returns=rets, buffer=buf))
            games += 1
        wall_ns = time.perf_counter_ns() - t0
        snap = PERF.snapshot()
        rows = {}
        for name, s in snap.items():
            calls = int(s["calls"])
            rows[name] = {"calls": calls, "total_ms": s["total_ns"] / 1e6,
                          "mean_us": s["total_ns"] / max(calls, 1) / 1e3,
                          "p99_us": PERF.percentile(name, 99) / 1e3,
                          "max_us": s["max_ns"] / 1e3, "share": s["total_ns"] / wall_ns}
    finally:
        PERF.reset()
        PERF.merge(saved)
        li.remove_model(MODEL_ID)
    return PerfReport(game=gm.name, decisions=done, games=games, wall_s=wall_ns / 1e9,
                      rows=rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    """bgrl-bench perf: 0 ok, 2 usage / load error."""
    ap = argparse.ArgumentParser(prog="bgrl-bench perf", description=__doc__.split("\n")[0])
    ap.add_argument("--game", required=True, help="'module:ATTR' of a GameModule")
    ap.add_argument("--decisions", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--family", default=None, help="spec generator name (default: first)")
    ap.add_argument("--ckpt", default=None, help="checkpoint dir (default: a fresh model)")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json", default=None, help="write the report here")
    a = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(a.threads))
    try:
        gm = load_game(a.game)
        import torch
        torch.set_num_threads(a.threads)
        model_cfg = None
        if a.ckpt is None:
            from bgrl.nn.model_config import ModelConfig
            model_cfg = ModelConfig(dim=a.dim, blocks=a.blocks, heads=4)
        rep = run_perf(gm, a.decisions, model=a.ckpt, model_cfg=model_cfg, seed=a.seed,
                       family=a.family)
    except BgrlError as exc:
        sys.stderr.write(f"bgrl-bench perf: {type(exc).__name__}: {exc}\n")
        return 2
    sys.stdout.write(rep.table() + "\n")
    if a.json:
        atomic_write_json(a.json, rep.to_json())
    return 0


__all__ = ["PerfReport", "run_perf", "main", "TOP", "SUB"]

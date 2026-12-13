"""The GameModules of mygame: what bgrl loads as "mygame.game:GAME"."""

from __future__ import annotations

from typing import Any

import numpy as np

from bgrl.core import GameHooks, GameModule, StreamSpec

from mygame import engine, ui
from mygame.bots import high_bot
from mygame.encoder import Encoder
from mygame.encoder_basic import BasicEncoder


def base_spec(rng: np.random.Generator, params: dict, cfg: Any) -> dict:
    """A spec for self-play. `params` come from the run's spec mixture."""
    return {"num_players": int(params.get("num_players", 2)),
            "hand_size": 3, "piles": 3, "pile_size": 3}


def long_spec(rng: np.random.Generator, params: dict, cfg: Any) -> dict:
    return {"num_players": int(params.get("num_players", 2)),
            "hand_size": 4, "piles": 4, "pile_size": 3}


def eval_specs(cfg: Any) -> dict[str, list[dict]]:
    """The specs evaluation plays, by family."""
    return {"base": [{"num_players": n} for n in (2, 3, 4)]}


def describe_move(state: engine.State, move: Any, viewer: Any = None,
                  form: str = "long") -> str:
    """A move as text. `form` is "long" (sentences) or "short" (move lists)."""
    move = tuple(move)
    if move == engine.SWAP:
        return "swap" if form == "short" else "Swap the hand"
    _, card, pile = move
    return f"{card}>{pile + 1}" if form == "short" else f"Play {card} on pile {pile + 1}"


def _module(name: str, encoder: Any) -> GameModule:
    return GameModule(
        name=name, max_seats=engine.MAX_PLAYERS, outcome="ffa",
        streams=(StreamSpec("win", "prob"),
                 StreamSpec("margin", "real", scale=10.0)),
        phases=(engine.PHASE,), hidden_info=True, has_chance=True,
        max_decisions_per_turn=1,
        encoder=encoder, new_state=engine.new_state,
        spec_generators={"base": base_spec, "long": long_spec},
        eval_specs=eval_specs,
        bots={"high": high_bot},
        hooks=GameHooks(describe_move=describe_move, **ui.HOOKS),
    )


GAME = _module("mygame", Encoder())
GAME_BASIC = _module("mygame_basic", BasicEncoder())

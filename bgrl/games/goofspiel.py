"""Goofspiel -- a small toy game that exercises the whole pipeline.

Rules: N in 2..4 seats, K prize cards (spec 'n_cards', 3..8, default 6);
every seat holds bids 1..K. The prize deck is shuffled once at setup from
rng_for('deck') (common random numbers; no later draws). Each round the
next prize is revealed and the seats bid in seat order. This is a
SERIALISED simultaneous phase: a pending bid is hidden from the
later bidders until the round resolves. Tied bids are disqualified and the
highest UNIQUE bid takes the prize's points; with no unique bid the prize
is discarded. Bids are
revealed at resolution. After K rounds the game ends. In round K every
hand holds one card, so settle() plays the whole round (C-settle).

Two modules share the engine and differ only in the policy head:
  GOOFSPIEL      'bid' fixed (K_MAX,)    cell = card - 1 (numeric head)
  GOOFSPIEL_PTR  'bid' pointer ('hand',) cell = row of the card in hand_x
so the skeleton and the conformance kit exercise both head kinds.
Moves are plain ints (the card bid).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from bgrl.core.errors import ConfigError, EngineError, SchemaError
from bgrl.core.game import EmptyGameConfig, GameHooks, GameModule, StreamSpec, settle, tie_split
from bgrl.core.rng import RngStreams
from bgrl.core.schema import ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec
from bgrl.core.seats import offset_features, to_absolute
from bgrl.games import goofspiel_ui as ui

MAX_SEATS = 4
MIN_SEATS = 2
K_MAX = 8
K_MIN = 3
K_DEFAULT = 6
PHASE = "bid"
SPEC_KEYS = ("num_players", "n_cards")
# 'margin' is scaled by the largest possible prize total, so |margin| / scale
# <= 1 for every spec (a StreamSpec scale is per game, not per spec).
MARGIN_SCALE = K_MAX * (K_MAX + 1) / 2.0


def _check_spec(spec: dict) -> tuple[int, int]:
    unknown = sorted(set(spec) - set(SPEC_KEYS))
    if unknown:
        # includes 'explicit_chance': Goofspiel has no chance after setup
        raise ConfigError(f"goofspiel: unknown spec keys {unknown} (allowed {SPEC_KEYS})")
    n = spec.get("num_players", MAX_SEATS)
    k = spec.get("n_cards", K_DEFAULT)
    for name, v, lo, hi in (("num_players", n, MIN_SEATS, MAX_SEATS),
                            ("n_cards", k, K_MIN, K_MAX)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not lo <= v <= hi:
            raise ConfigError(f"goofspiel: spec {name}={v!r} not an int in [{lo}, {hi}]")
    return int(n), int(k)


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------
class GoofspielState(RngStreams):
    """GameState for Goofspiel. Mutable; apply()
    validates, resolves a full round, and settles forced plies."""

    def __init__(self, spec: dict, seed: int):
        n, k = _check_spec(spec)
        super().__init__(seed)
        self.spec = dict(spec)
        self.num_players = n
        self.n_cards = k
        self.hands: list[list[int]] = [list(range(1, k + 1)) for _ in range(n)]
        self.prizes: list[int] = [int(x) + 1 for x in self.rng_for("deck").permutation(k)]
        self.points = [0] * n
        self.pending: list[int] = []          # bids of seats 0..len-1 this round
        self.history: list[tuple[int, tuple[int, ...], int]] = []  # (prize, bids, winner)
        self.round = 0
        self.current_player = 0
        self.phase = PHASE
        self.last_ply_blocks_undo = False
        self.trace: list | None = None
        settle(self, apply=self._apply_raw)

    # ---- protocol ---------------------------------------------------------
    @property
    def turn(self) -> int:
        """Rounds completed (turn_unit 'round')."""
        return self.round

    @property
    def prize(self) -> int:
        """The prize on the table this round (0 at a terminal)."""
        return self.prizes[self.round] if self.round < self.n_cards else 0

    def is_terminal(self) -> bool:
        return self.round >= self.n_cards

    def legal_moves(self) -> list[int]:
        if self.is_terminal():
            return []
        return list(self.hands[self.current_player])

    def apply(self, move: Any) -> None:
        self._apply_raw(move)
        settle(self, apply=self._apply_raw)

    def _apply_raw(self, move: Any) -> None:
        if self.is_terminal():
            raise EngineError("goofspiel: apply() on a terminal state")
        p = self.current_player
        hand = self.hands[p]
        if isinstance(move, bool) or not isinstance(move, (int, np.integer)) \
                or int(move) not in hand:
            raise EngineError(f"goofspiel: illegal bid {move!r} for seat {p}",
                              context={"player": p, "hand": list(hand), "round": self.round})
        move = int(move)
        hand.remove(move)
        self.pending.append(move)
        if len(self.pending) < self.num_players:
            self.current_player = len(self.pending)
            self.last_ply_blocks_undo = False
            return
        self._resolve()

    def _resolve(self) -> None:
        bids = tuple(self.pending)
        # Tied bids are disqualified; the highest UNIQUE bid takes the
        # prize; no unique bid -> prize discarded.
        unique = [b for b in bids if bids.count(b) == 1]
        winner = bids.index(max(unique)) if unique else -1
        prize = self.prizes[self.round]
        if winner >= 0:
            self.points[winner] += prize
        self.history.append((prize, bids, winner))
        if self.trace is not None:
            self.trace.append({"kind": "resolve", "round": self.round, "prize": prize,
                               "bids": list(bids), "winner": winner})
        self.pending = []
        self.round += 1
        self.current_player = 0
        # bids are revealed and the next prize is turned up
        self.last_ply_blocks_undo = True

    def returns(self) -> dict[str, np.ndarray] | None:
        if not self.is_terminal():
            return None
        pts = np.asarray(self.points, dtype=np.float64)
        return {"win": tie_split(pts), "margin": self._margin(pts)}

    def _margin(self, pts: np.ndarray) -> np.ndarray:
        n = self.num_players
        return pts - (pts.sum() - pts) / (n - 1)

    def raw_outcome(self) -> dict[str, np.ndarray]:
        return {"points": np.asarray(self.points, dtype=np.float64)}

    def clone(self) -> "GoofspielState":
        c = GoofspielState.__new__(GoofspielState)
        self._copy_streams_into(c)
        c.spec = dict(self.spec)
        c.num_players = self.num_players
        c.n_cards = self.n_cards
        c.hands = [list(h) for h in self.hands]
        c.prizes = list(self.prizes)
        c.points = list(self.points)
        c.pending = list(self.pending)
        c.history = list(self.history)
        c.round = self.round
        c.current_player = self.current_player
        c.phase = self.phase
        c.last_ply_blocks_undo = self.last_ply_blocks_undo
        c.trace = None if self.trace is None else list(self.trace)
        return c

    # ---- optional members ---------------------------------------------------
    def public_hand(self, seat: int) -> list[int]:
        """The seat's hand as everyone sees it: cards not yet revealed
        (its pending bid this round, if any, is still in it)."""
        h = list(self.hands[seat])
        if seat < len(self.pending):
            h.append(self.pending[seat])
            h.sort()
        return h

    def resample_hidden(self, player: int, rng: np.random.Generator) -> "GoofspielState":
        """A state consistent with `player`'s infoset (C-info, C-sim): other
        seats' pending bids redrawn uniformly from their public hands, the
        unrevealed prize order reshuffled."""
        c = self.clone()
        for s in range(len(c.pending)):
            if s == player:
                continue
            pub = c.public_hand(s)
            b = int(pub[int(rng.integers(len(pub)))])
            pub.remove(b)
            c.hands[s] = pub
            c.pending[s] = b
        nxt = c.round + 1
        if nxt < c.n_cards:
            tail = c.prizes[nxt:]
            c.prizes[nxt:] = [tail[i] for i in rng.permutation(len(tail))]
        return c

    def heuristic_value(self, player: int) -> dict[str, np.ndarray]:
        """Public information only: win = softmax(points * 2 / K) over the
        seats, margin on current points (game units, like returns())."""
        del player
        pts = np.asarray(self.points, dtype=np.float64)
        z = pts * 2.0 / self.n_cards
        e = np.exp(z - z.max())
        return {"win": e / e.sum(), "margin": self._margin(pts)}

    def state_digest(self) -> dict:
        return {"round": self.round, "current_player": self.current_player,
                "points": list(self.points), "hands": [list(h) for h in self.hands],
                "n_pending": len(self.pending), "prize": self.prize}


def new_state(spec: dict, seed: int, cfg: Any = None) -> GoofspielState:
    del cfg
    return GoofspielState(spec, seed)


def infoset_key(state: GoofspielState, player: int) -> str:
    """Toy-only infoset id for exact benchmarks: spec, the observer, its own
    pending bid, the revealed history and how many seats have committed.
    The current prize follows from the history only together with the
    hidden deck, so it is included explicitly."""
    own = state.pending[player] if player < len(state.pending) else None
    return json.dumps([state.num_players, state.n_cards, player, own,
                       [[p, list(b), w] for p, b, w in state.history],
                       state.prize, len(state.pending)], separators=(",", ":"))


# ---------------------------------------------------------------------------
# encoder
# ---------------------------------------------------------------------------
G_PRIZE = 0
G_ROUND = G_PRIZE + K_MAX
G_COMMITTED = G_ROUND + 1
G_POINTS = G_COMMITTED + 1
G_HANDS = G_POINTS + MAX_SEATS
G_OFFSET = G_HANDS + (MAX_SEATS - 1) * K_MAX
G_SIZE = G_OFFSET + MAX_SEATS * 2

SCHEMA = TensorSchema(
    tensors=(
        TensorSpec("hand_x", ("hand", 2), "float32", store_dtype="float16",
                   role="entities:hand"),
        TensorSpec("global", (G_SIZE,), "float32", role="global"),
        TensorSpec("rules", (2,), "float32", static=True, role="global"),
        TensorSpec("opp_bids", (MAX_SEATS - 1, K_MAX), "float32", role="privileged"),
    ),
    axes=(AxisSpec("hand"),),
)
ACTIONS_FIXED = ActionSchema(heads=(HeadSpec("bid", "fixed", (K_MAX,), source="global"),))
ACTIONS_PTR = ActionSchema(heads=(HeadSpec("bid", "pointer", ("hand",), source="hand"),))
_OFFSET = offset_features(0, MAX_SEATS, MAX_SEATS)


class GoofspielEncoder:
    """Encoder; relative seats via bgrl.core.seats.

      hand_x   (hand, 2)  own cards ascending: [value / K_MAX, 1]
      global   (G_SIZE,)  prize one-hot | round / K_MAX | committed /
                          (MAX_SEATS-1) | points per relative slot /
                          (K(K+1)/2) | public hands of relative slots
                          1..MAX_SEATS-1 (bitmask) | offset features of the
                          live slots
      rules    (2,)       static: [K / K_MAX, N / MAX_SEATS]
      opp_bids (MAX_SEATS-1, K_MAX) privileged: pending bids one-hot
    Other seats' hands are their PUBLIC hands (pending bid included), so a
    pending bid never shows (C-sim)."""

    schema = SCHEMA

    def __init__(self, pointer: bool):
        self.pointer = bool(pointer)
        self.actions = ACTIONS_PTR if pointer else ACTIONS_FIXED
        self.encoder_version = "goofspiel-1-" + ("ptr" if pointer else "fixed")

    def encode(self, state: GoofspielState, player: int, view: str = "infoset"
               ) -> dict[str, np.ndarray]:
        if view not in ("infoset", "privileged"):
            raise SchemaError(f"goofspiel: unknown view {view!r}")
        n, k = state.num_players, state.n_cards
        hand = state.hands[player]
        hx = np.empty((len(hand), 2), dtype=np.float32)
        hx[:, 0] = np.asarray(hand, dtype=np.float32) / K_MAX
        hx[:, 1] = 1.0
        g = np.zeros(G_SIZE, dtype=np.float32)
        if not state.is_terminal():
            g[G_PRIZE + state.prize - 1] = 1.0
        g[G_ROUND] = state.round / K_MAX
        g[G_COMMITTED] = len(state.pending) / (MAX_SEATS - 1)
        total = k * (k + 1) / 2.0
        for j in range(n):
            s = to_absolute(j, player, n)
            g[G_POINTS + j] = state.points[s] / total
            if j:
                base = G_HANDS + (j - 1) * K_MAX - 1
                for c in state.public_hand(s):
                    g[base + c] = 1.0
        g[G_OFFSET:G_OFFSET + 2 * n] = _OFFSET[:n].reshape(-1)
        out = {"hand_x": hx, "global": g,
               "rules": np.array([k / K_MAX, n / MAX_SEATS], dtype=np.float32)}
        if view == "privileged":
            ob = np.zeros((MAX_SEATS - 1, K_MAX), dtype=np.float32)
            for j in range(1, n):
                s = to_absolute(j, player, n)
                if s < len(state.pending):
                    ob[j - 1, state.pending[s] - 1] = 1.0
            out["opp_bids"] = ob
        return out

    def move_to_cell(self, state: GoofspielState, player: int, move: Any) -> tuple[int, int]:
        hand = state.hands[player]
        try:
            row = hand.index(int(move))
        except ValueError:
            raise EngineError(f"goofspiel: card {move!r} not in seat {player}'s hand") from None
        return (0, row) if self.pointer else (0, int(move) - 1)

    def legal_cells(self, state: GoofspielState, player: int
                    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast path, aligned with legal_moves() (ascending hand order)."""
        hand = state.hands[player]
        L = len(hand)
        head = np.zeros(L, dtype=np.int8)
        flat = np.arange(L, dtype=np.int32) if self.pointer \
            else np.asarray(hand, dtype=np.int32) - 1
        return head, flat


ENCODER = GoofspielEncoder(pointer=False)
ENCODER_PTR = GoofspielEncoder(pointer=True)


# ---------------------------------------------------------------------------
# bots, spec generators, modules
# ---------------------------------------------------------------------------
def match_bot(state: GoofspielState, rng: np.random.Generator) -> int:
    """Bid the card equal to the prize, else the nearest (lower on ties).
    Deterministic; `rng` is unused."""
    del rng
    prize = state.prize
    return min(state.legal_moves(), key=lambda c: (abs(c - prize), c))


def spec_default(rng: np.random.Generator, params: dict, cfg: Any) -> dict:
    """{'num_players': U{2..4}, 'n_cards': 6}. params may narrow it:
    num_players an int or [lo, hi]; n_cards an int."""
    np_ = params.get("num_players", (MIN_SEATS, MAX_SEATS))
    lo, hi = (np_, np_) if isinstance(np_, (int, np.integer)) else tuple(np_)
    return {"num_players": int(rng.integers(int(lo), int(hi) + 1)),
            "n_cards": int(params.get("n_cards", K_DEFAULT))}


def spec_small(rng: np.random.Generator, params: dict, cfg: Any) -> dict:
    return {"num_players": 2, "n_cards": 4}


def eval_specs(cfg: Any) -> dict[str, list[dict]]:
    return {"default": [{"num_players": n, "n_cards": K_DEFAULT}
                        for n in range(MIN_SEATS, MAX_SEATS + 1)]}


def _module(name: str, encoder: GoofspielEncoder) -> GameModule:
    return GameModule(
        name=name, max_seats=MAX_SEATS, outcome="ffa",
        streams=(StreamSpec("win", "prob"),
                 StreamSpec("margin", "real", scale=MARGIN_SCALE)),
        primary_stream="win",
        phases=(PHASE,), simultaneous_phases=(PHASE,),
        hidden_info=True, has_chance=False,
        max_decisions_per_turn=MAX_SEATS,
        encoder=encoder, new_state=new_state,
        spec_generators={"default": spec_default, "small": spec_small},
        eval_specs=eval_specs, turn_unit="round", config_cls=EmptyGameConfig,
        bots={"match": match_bot},
        hooks=HOOKS,
    )


HOOKS = GameHooks(describe_move=ui.describe_move, notation=ui.notation, parse=ui.parse,
                  move_visibility=ui.move_visibility, reveal_ply=ui.reveal_ply,
                  trace_to_events=ui.trace_to_events, view_json=ui.view_json,
                  prompt=ui.prompt, rules_text=ui.rules_text,
                  hidden_tokens=ui.hidden_tokens, render=ui.render,
                  render_static=ui.render_static, render_size=ui.render_size,
                  move_ui=ui.move_ui, describe_anchor=ui.describe_anchor,
                  legal_for=ui.legal_for, anchor_of_entity=ui.anchor_of_entity)


GOOFSPIEL = _module("goofspiel", ENCODER)
GOOFSPIEL_PTR = _module("goofspiel_ptr", ENCODER_PTR)
GAME = GOOFSPIEL          # game reference "bgrl.games.goofspiel:GAME"

__all__ = ["GOOFSPIEL", "GOOFSPIEL_PTR", "GAME", "HOOKS", "GoofspielState", "GoofspielEncoder",
           "ENCODER", "ENCODER_PTR", "SCHEMA", "new_state", "infoset_key",
           "match_bot", "spec_default", "spec_small", "eval_specs", "MAX_SEATS",
           "K_MAX", "MARGIN_SCALE"]

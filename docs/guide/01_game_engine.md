# 1. Game engine

[Map](../README.md) · Next: [2. Encoder](02_encoder.md)

By the end of this chapter you have a rules engine and a `GameModule` that
bgrl can load as `mygame.game:GAME`.
Before this: [Quickstart](../start/quickstart.md) and
[Concepts](../start/concepts.md).

**At a glance**

- A game is your own Python package. It exports one `GameModule`, and bgrl
  finds it by its path, such as `mygame.game:GAME`. There is no registry.
- The engine is a plain class with four attributes and five methods. It
  does not need to import bgrl, though a few helpers make it shorter.
- `new_state(spec, seed, cfg)` builds a game. The same spec, seed and moves
  must always give the same game.
- At the end of the game, `returns()` gives every seat a result on each
  reward stream. The primary stream `win` sums to 1 over the seats.
- End `new_state` and `apply` with `settle(...)`, so a seat is never asked
  to choose when it has only one legal move.

## Why

Training plays your game millions of times, in many processes, with no
person watching. The framework therefore needs the rules in a form it can
drive: ask whose turn it is, list the legal moves, apply one, and read the
result at the end. It also needs every game to be repeatable, so that a game
can be replayed, checked and shown later from a short record.

The engine is the only part of bgrl that knows your rules. Everything else
(self-play, training, evaluation, the dashboard, the play tools) talks to it
through the small interface on this page.

## How it works

A game is a state machine. The state says who must decide (`current_player`)
and in which part of the rules (`phase`). A move changes the state. The
framework repeats this until the state is terminal:

```mermaid
flowchart LR
    A["new_state(spec, seed)"] --> B{is_terminal?}
    B -- no --> C["legal_moves()"]
    C -- one move chosen --> D["apply(move)"]
    D --> B
    B -- yes --> E["returns()"]
```

The rest of the guide uses these words:

| Word | Meaning |
| --- | --- |
| seat | a player's position in the game, `0 .. num_players - 1` |
| decision | one choice by one seat: one move that the seat chose |
| turn | the game's own count of turns, held in `state.turn`; a turn may hold several decisions |
| phase | a named part of the rules, such as `"main"` or `"discard"`, declared in advance |
| spec | a small dict that picks a variant: the player count, a map, a rule option |
| stream | one kind of result per seat, such as `win` or `margin` |

**Interfaces.** The engine reads a spec, a seed and the game config, and
produces states. Self-play, evaluation, the conformance kit and the play
tools call it. The [encoder](02_encoder.md) reads its states.

## The minimum: a GameState

The running example is mygame, a small card game for 2 to 4 players. Each
player holds a hidden hand. On your turn you play a card onto one of the
public piles, or swap your whole hand. When a pile is full, the highest
total on it wins the pile's prize. The full code is in
[docs/examples/mygame](../examples/mygame/README.md); the top of
[engine.py](../examples/mygame/mygame/engine.py) states the rules.

A state needs these members:

| Member | What it is |
| --- | --- |
| `num_players` | the number of seats in this game |
| `current_player` | the seat that decides now |
| `turn` | an int that never decreases |
| `phase` | the name of the current phase |
| `legal_moves()` | the moves the current player may make |
| `apply(move)` | play a move; the state changes in place |
| `is_terminal()` | whether the game has ended |
| `returns()` | at a terminal: `{stream: one value per seat}`; else `None` |
| `clone()` | an exact, independent copy |

A move can be any value that converts to JSON: strings, numbers, and tuples
or lists of these. mygame uses tuples such as `("play", 7, 2)` and
`("swap",)`.

This is how mygame lists and applies its moves (shortened):

```python
def legal_moves(self):
    if self.is_terminal():
        return []
    hand = self.hands[self.current_player]
    moves = [("play", card, pile) for card in sorted(hand)
             for pile, prize in enumerate(self.prizes) if prize]
    size = sum(hand.values())
    if 0 < size <= sum(self.deck.values()):
        moves.append(SWAP)
    return moves

def apply(self, move):
    self._apply_raw(move)                     # the rules of one move
    settle(self, apply=self._apply_raw)       # then any forced moves
```

Two rules keep the engine easy to drive:

- **List moves in a stable order.** Sort them. The same state must list the
  same moves in the same order, or replays break.
- **Raise `EngineError` on an illegal move.** Never guess what was meant.

### Settling forced moves

`bgrl.core.game.settle(state)` plays every move that has no alternative,
until a seat has a real choice or the game ends. Call it at the end of
`new_state` and of `apply`. A forced move is then never recorded as a
decision, and no seat is asked to choose from a list of one. Pass your
non-settling apply as `apply=self._apply_raw`, so a long forced chain runs
as a loop.

### Results: returns and reward streams

`returns()` gives each stream as an array with one value per seat. mygame
has two streams: the win share, and the score margin against the average.

```python
def returns(self):
    if not self.is_terminal():
        return None
    s = np.asarray(self.scores, dtype=np.float64)
    return {"win": tie_split(s), "margin": s - s.mean()}
```

- **`win`** is the primary stream. In a free-for-all game its values are in
  [0, 1] and sum to 1 over the seats. `tie_split(scores)` builds it: the
  best score gets 1, and equal best scores share it.
- **A second stream** (here `margin`) is optional. It gives the network a
  richer signal than win or loss, and it lets evaluation report margins.

The module declares each stream with a `StreamSpec`: kind `"prob"` for
values in [0, 1], kind `"real"` for game units divided by a `scale`. Choose a
scale that brings typical values near 1. mygame's margins rarely pass 10, so
its scale is 10.

## The minimum: new_state and specs

`new_state(spec, seed, cfg)` builds the first position. The **spec** picks
the variant: mygame's spec sets the number of players, the hand size, the
number of piles and the cards per pile. The **seed** fixes every random
draw. `cfg` is the game's config (see Common options); mygame has none.

```python
DEFAULT_SPEC = {"num_players": 2, "hand_size": 3, "piles": 3, "pile_size": 3}

def new_state(spec, seed, cfg=None):
    return State(spec, seed)        # fills in defaults, checks limits, deals
```

`num_players` is the one spec key that bgrl reads itself. A spec without it
is played with `max_seats` players. Check the spec and raise `ConfigError`
for a bad value, so a typo in a run file fails at once.

**Same inputs, same game.** The spec, the seed and the list of moves must
fully determine the game. Records, replays, crash dumps and saved games
store only these. Two habits make this easy:

- Draw every random value from a generator seeded from `seed`. mygame
  derives from `bgrl.core.rng.RngStreams`, which gives one named stream per
  purpose: `self.rng_for("deck")`, `self.rng_for("prize")`.
- Do not depend on set iteration order, the clock, or object ids.

mygame also **draws late**: the deck is a count of the cards left, with no
order, and a card is picked at random only when one is drawn. Nothing hidden
is fixed in advance, which matters for
[hidden information](../topics/hidden_information.md).

## The GameModule

The module ties the pieces together. This is mygame's, from
[game.py](../examples/mygame/mygame/game.py) (shortened):

```python
GAME = GameModule(
    name="mygame", max_seats=4, outcome="ffa",
    streams=(StreamSpec("win", "prob"),
             StreamSpec("margin", "real", scale=10.0)),
    phases=("main",), hidden_info=True, has_chance=True,
    max_decisions_per_turn=1,
    encoder=Encoder(), new_state=engine.new_state,
    spec_generators={"base": base_spec, "long": long_spec},
    eval_specs=eval_specs,
    bots={"high": high_bot},
    hooks=GameHooks(describe_move=describe_move),
)
```

The required fields:

| Field | Meaning |
| --- | --- |
| `name` | a short id, used in logs and reports |
| `max_seats` | the largest player count; per-seat data is sized to it |
| `outcome` | `"ffa"`: every seat for itself; `"coop"`: one shared result |
| `streams` | the reward streams; the primary one is named by `primary_stream` (default `"win"`) |
| `phases` | every phase name the engine uses |
| `hidden_info` | whether any seat holds information that another cannot see |
| `encoder` | the encoder object ([chapter 2](02_encoder.md)) |
| `new_state` | the function above |

Set `has_chance=True` when the game draws random values during play. The
module checks its own fields when it is built, so a wrong field raises an
error at import, not in the middle of a run.

### Package layout

A game is an installable package that depends on `boardgame-rl[core]`,
which does not include torch. mygame's layout:

```
mygame/
  pyproject.toml
  mygame/
    engine.py         rules: State, new_state
    encoder.py        the encoder (chapter 2)
    bots.py           scripted bots
    game.py           GAME = GameModule(...)
  tests/test_mygame.py
  runs/mg_v1.json     a run file (chapter 5)
```

Install it in editable mode, so that your changes take effect at once, and
load it once to see that the module builds:

```bash
pip install -e docs/examples/mygame
python -c "from bgrl.core.game import load_game; print(load_game('mygame.game:GAME').name)"
```

Game code must not import torch at module level, nor anything from bgrl
above `bgrl.core`. Workers load the game in many processes, and the kit
checks this (T8).

## Check it

Run the conformance kit before anything else:

```bash
bgrl-test --game mygame.game:GAME --games 20
```

It plays hundreds of random games and checks the contract on this page:
legal moves, settling, returns, determinism, clones and more. The last line
should read `26/26 checks passed`. [Chapter 4](04_check_and_play.md)
explains the output and shows how to play the game yourself.

## Common options

| Option | What it does | Use it when | Default |
| --- | --- | --- | --- |
| `spec_generators` | named functions `(rng, params, cfg) -> spec` that self-play draws variants from | you train on more than one variant or player count | one generator giving `{}` |
| `eval_specs(cfg)` | `{family: [spec, ...]}`: the variants evaluation plays | evaluation should cover several variants | `{"default": [{}]}` |
| `turn_cap(spec)` | the turn after which a game is cut off and counted as unfinished | games can run very long | no cap |
| `decision_cap(spec)` | a hard limit on decisions per game; passing it is an engine error | the engine could loop by mistake | no limit |
| `max_decisions_per_turn` | the most decisions one turn may hold | you know the number; the kit then checks it | no limit |
| `bots` | `{name: fn(state, rng) -> move}`, used as `bot:<name>` | you have a scripted player to test and evaluate against | none |
| `heuristic_value(player)` | a state method: an estimate of each stream per seat | you want the built-in `bot:greedy1` (and `bot:minimax_k` in 2-player open games) | absent |
| `raw_outcome()` | a state method: final results in game units, such as the score | evaluation should report score margins | absent |
| `state_digest()` | a state method: a dict of public facts after each move | a move can leave the legal moves unchanged (see below) | absent |
| `config_cls` | a dataclass of game settings, set in runs as `game.*` | the rules have options that are not part of the spec | no settings |
| `defaults` | run settings this game needs, such as `{"model.dim": 256}` | every run of the game should start from them | `{}` |
| `requires_bgrl` | the bgrl versions the game supports, such as `">=0.4,<0.6"` | you publish the game for others | no check |

**Spec generators** turn a run's settings into specs. mygame's takes the
player count from the run:

```python
def base_spec(rng, params, cfg):
    return {"num_players": int(params.get("num_players", 2)),
            "hand_size": 3, "piles": 3, "pile_size": 3}
```

Always give a default in `params.get`: the conformance kit calls generators
with empty `params`. A run that sets no spec mixture plays the generator
named `default`; mygame has none, so its run files list `base` explicitly. [Chapter 8](08_selfplay.md) shows how a run mixes
generators.

**Bots** are plain functions. mygame's `bot:high` plays its highest card on
the pile with the largest prize. The framework gives every game
`bot:random`, and, when the state has `heuristic_value`, also `bot:greedy1`.
`bot:minimax_k` (such as `bot:minimax_2`) searches k decisions ahead; it
plays only 2-player games with open information.

**State digests** let saved games be checked move by move. Without one, a
saved game that was edited or damaged is caught only when a move turns out
to be illegal, which in mygame can be many moves later. The kit's check T17
fails in that case, so give a digest whenever a move can leave the legal
moves unchanged.

**Game diagnostics** (`GameHooks.diag_game` and `summarize_round`) add your
own numbers to each training round, such as how often the first seat wins.
See [chapter 6](06_reading_a_run.md).

## Going further

- If seats hold secrets (cards, hidden units), keep them out of the encoding
  and let planners redraw them:
  [Hidden information](../topics/hidden_information.md).
- If the game has dice, shuffles or random events, keep it replayable and
  hide the future from planners:
  [Randomness and replay](../topics/randomness_and_replay.md).
- If it has more than two players, a varying count, asymmetric sides, a
  co-op or solo mode, or tie-break rules:
  [Players, seats and roles](../topics/players_seats_roles.md).
- If seats choose at the same time, act out of turn, or a neutral party
  plays: [Modeling tricky rules](../topics/rules_modeling.md).
- If one move is made of several choices:
  [Multi-part moves](../topics/multi_part_moves.md).
- If games last hundreds of decisions with only a final result:
  [Long games](../topics/long_games.md).
- If you want to move from one variant to another during training:
  [Curricula](../topics/curricula.md).
- If a phase is so rare that random play never reaches it:
  [Rare phases and dead ends](04_check_and_play.md#rare-phases-and-dead-ends).

## Reference

- [Game module reference](../reference/game_module.md): every field, state
  member and hook, with its signature.
- The docstrings of `bgrl/core/game.py` and `bgrl/core/rng.py`.
- The bundled games in `bgrl/games` (`goofspiel.py`, `kuhn.py`, `leduc.py`)
  are short, complete examples.

## Next

[2. Encoder](02_encoder.md): turn a state into numbers, and a move into an
output of the network.

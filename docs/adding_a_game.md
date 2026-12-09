# Adding a game

[Docs index](README.md)

A game is a separate package that exports one frozen `GameModule`
(`bgrl/core/game.py`), addressed as `"package.module:GAME"`. The rules
engine implements the `GameState` protocol structurally, so the engine
itself never needs to import bgrl. The package depends only on
`boardgame-rl[core]`, which is torch-free (numpy and packaging).

## Required

| Piece | Contract |
| --- | --- |
| `GameState` | attributes `num_players`, `current_player`, `turn`, `phase`; methods `legal_moves()`, `apply(move)`, `is_terminal()`, `returns()` (at a terminal: a dict mapping each stream to a per-seat array), `clone()`. Moves must be JSON-representable. |
| `new_state(spec, seed, cfg)` | builds a state from a spec dict, a seed and the game config. End it and `apply` with `bgrl.core.game.settle(state)`, so forced moves resolve automatically. |
| Encoder | `schema` (`TensorSchema`), `actions` (`ActionSchema`), `encoder_version`, `encode(...)`, `move_to_cell(...)` (see `bgrl/core/schema.py` and [Designing an encoder](designing_an_encoder.md)) |
| `GameModule` fields | `name`, `max_seats`, `outcome` (`"ffa"` or `"coop"`), `streams`, `phases`, `hidden_info`, `encoder`, `new_state` |

`streams` declares one `StreamSpec` per reward stream. Kind `prob` holds
values in [0, 1] and uses BCE. Kind `real` uses game units divided by a
`scale`, with MSE or HL-Gauss.

- **`outcome="ffa"`** (every seat for itself): the primary stream
  (default `win`) must be of kind `prob`, and its values must sum to 1
  over the seats. The helper `tie_split(scores)` builds that vector from
  final scores.
- **`outcome="coop"`** (one shared result): every seat gets the same
  value on every stream, and the primary stream may be `prob` (team win
  or loss, no sum rule) or `real` (a score). Use it for single-agent games
  (`max_seats=1`: a solo mode, a puzzle) and for co-operative games with
  open information, often best modelled as ONE seat that controls every
  character. Evaluation then reports the mean primary return per entrant
  (with a confidence interval) instead of Elo, and each entrant fills
  every seat of its own tables. A game with both a competitive and a solo
  mode exports two `GameModule`s that share the engine and the encoder.
- `"teams"` is not implemented yet.

## Optional

These module fields all have defaults:

| Field | Purpose |
| --- | --- |
| `has_chance`, `simultaneous_phases`, `max_decisions_per_turn` | declare chance nodes, simultaneous phases and multi-decision turns |
| `spec_generators`, `eval_specs` | named spec families for self-play; the specs used in evaluation |
| `turn_cap`, `turn_unit` | truncation (a truncated game is bootstrapped, not counted as a terminal) |
| `decision_cap(spec)` | a HARD bound on decisions per game: exceeding it is an engine error (the game is abandoned with a crash dump), not a truncation. A safety net for engines that are provably finite but could loop inside one turn (auctions, follow-ups) |
| `role_of(spec, seat)` | the game ROLE of a seat in an asymmetric game (`"side_a"` / `"side_b"`, a faction fixed to a seat). Evaluation and self-play summaries then report results per role, and T11 only swaps seats of the same role. Encode the role of every relative slot, since a slot's role changes with the viewer. The dashboard then shows the role axis with no declaration ([declaring roles](dashboard_reference.md#declaring-roles)); keep `role_of` a plain function of the spec, since the dashboard calls it without torch |
| `config_cls`, `defaults` | a dataclass of game knobs (set as `game.*`); run-config defaults for this game, e.g. `{"model.grid_kernel": {"pairs": [1, 3]}}` |
| `bots` | name -> move function, used as `bot:<name>` |
| `hooks` | a `GameHooks` instance (below) |
| `requires_bgrl` | the bgrl versions the game supports (below) |

### Supported bgrl versions

Set `requires_bgrl` to a PEP 440 specifier, for example
`requires_bgrl=">=0.4,<0.6"`. Loading the game (every command, `bgrl-test`
included) or one of its checkpoints then fails with an error that names the
game, its range and the installed version. `None` (the default) means no
check. A pre-release counts as its release: 0.4.0rc1 satisfies `>=0.4`.

The check runs after the game module is imported, so a module that imports
a name the installed bgrl lacks still fails with that import error.

### Your own model

The model a run trains is `ModelConfig.builder` (`"module:function"`,
called as `fn(schema, actions, streams, cfg)`); the default is the
reference trunk. To use your own network, put its builder in the game's
`defaults["model.builder"] = "mygame.model:build"`. Training, checkpoints
and the conformance kit's model checks (T7, T13, T23) then all build the
same model.

These optional methods on the state unlock extra features:

- `resample_hidden(player, rng)`: required by planners when the game has
  hidden information or chance ([below](#re-drawing-future-chance)).
- `heuristic_value(player)`: enables the `greedy1` and `minimax_k` bots.
- `raw_outcome()`: `{name: per-seat array}` of final results in game units.
  Evaluation reports margins on the first entry, and T11 uses all of them to
  find ties.
- `chance_outcomes()` / `apply_chance(outcome)`: exact tree walks.
- `rng_for(purpose)`, `state_digest()`: determinism and replay checks.

`GameHooks` is a frozen dataclass, so a misspelled hook name fails when the
module is built. It holds three kinds of hooks:

- **Pipeline hooks:** `diag_game`, `summarize_round`,
  `cycle_report_columns`, `summary_splits` (spec keys by which the round
  summary is split), `crash_context`,
  `aux_targets`, `shaping_potential` (below), `rank_key`, `permute_seats`, ...
- **Interactive hooks:** `describe_move`, `move_visibility`, `view_json`,
  `notation` / `parse`, `render` / `render_static` / `render_size`,
  `move_ui`, `spec_options`, `queries`, `macros`, ...
- **Conformance hooks:** `fixture_states` (below).

### Hidden information

**Draw late.** A face-down deck that no seat has looked into needs no order.
Keep the cards that are left, and pick one at random when the rules reveal
it:

```python
def draw(self):                        # self.deck: the cards left, sorted
    return self.deck.pop(int(self.rng_for("deck").integers(len(self.deck))))
```

The state then stores no hidden order. If no seat holds private information
either, declare `hidden_info=False, has_chance=True`, and `resample_hidden`
is only a clone and a `reseed` ([below](#re-drawing-future-chance)).

**Keep secrets in one place.** Store what everyone sees of a unit (its
region, the size of its stack) apart from what only its owner knows (its
type, its strength, where it is heading), for example in `self.public` and
`self.secret[seat]`. The encoder then reads `public` and `secret[player]`,
and `resample_hidden` redraws only the other seats' `secret`.

**What T6 checks.** After `resample_hidden(player, rng)`, the player's
encoding, the public position (turn, phase, player to move) and the mover's
legal moves are unchanged, and the game plays on to a valid end. T6 does NOT
check that everything hidden was redrawn, or with the right odds: a plain
`clone()` passes, and planners would then see every secret. Test in your own
suite that hidden cards change, that facts the player has observed stay
true, and that the odds are right.

### Re-drawing future chance

`clone()` copies the random streams, so a clone rolls the same dice and
draws the same cards as the real game. A planner must not search that: it
would see the future. When the game has chance, `resample_hidden` therefore
also re-draws the streams from the planner's `rng`. An engine that derives
from `bgrl.core.rng.RngStreams` does it with `reseed`:

```python
def resample_hidden(self, player, rng):
    c = self.clone()
    ...                  # redraw what `player` cannot see, from rng
    c.reseed(rng)        # future chance: every stream, used so far or not
    return c
```

A deck that was shuffled at setup is state, not a stream: shuffle its
unseen part yourself.

`c.reseed(rng, ("dice",))` replaces only the named streams. Use that form
when the state still reads its seed for something public, such as a board
layout generated from it, and name every stream that play can draw from.
Conformance T6 warns when play after `resample_hidden` still draws from a
stream of the original game.

### Modelling special rules

**Rules that break ties.** `tie_split` shares the win between equal scores.
If the rules name one winner, give that seat 1 and return the whole
tie-break chain from `GameHooks.rank_key`:

```python
def rank_key(state):                   # one tuple per seat, higher is better
    return [(state.points[s], state.coins[s], s) for s in range(state.num_players)]

def returns(self):                     # at a terminal
    key = rank_key(self)
    return {"win": np.array([float(k == max(key)) for k in key])}
```

Without `rank_key`, T11 fails when `raw_outcome` shows two equal scores with
different results. Ratings also use it to order the seats that did not win.

**Decisions out of turn.** `turn` never decreases. A reaction or a
defender's choice belongs to the turn that caused it: change
`current_player` and leave `turn` alone. Turn caps and the decisions-per-turn
limit count this way.

**A party that nobody plays** (a neutral faction, an automated opponent) is
part of the engine: `apply()` plays its moves, and it has no seat. Make it a
seat only if a person or the network should also play it. Write its policy
as one function `(state, rng) -> move`, so that the engine and
`GameModule.bots` can share it:

```python
def _step(self, move):                 # one seat's move, then the party's
    self._apply_raw(move)
    while self.party_to_move and not self.is_terminal():
        self._apply_raw(party_move(self, self.rng_for("party")))

def apply(self, move):
    self._step(move)
    settle(self, apply=self._step)
```

Declare `has_chance=True` if the policy draws from its `rng`.
`selfplay.seating` draws the learner's seats at random. It cannot tie a bot
to one role, so a role that is always automated belongs in the engine.

**That party wins.** The win stream must still sum to 1 over the seats, so
give every seat `1 / n` and, if you have a `rank_key`, equal keys. Training
and ratings then see a draw. To count these games, report a flag from
`diag_game` and average it in `summarize_round`. If the seats only ever win
or lose together, use `outcome="coop"` instead.

**Curricula over named options.** Schedules are numbers. To move from one
map or rule set to another, schedule a probability and draw the option in
the spec generator:

```python
def base_spec(rng, params, cfg):
    return {"map": "large" if rng.random() < params.get("p_large", 1.0) else "small"}
```

```json
{"family": "base", "gen": "base",
 "param_schedules": {"p_large": {"clock": "cycle", "at": [0, 20], "value": [0.0, 1.0]}}}
```

The second block is one entry of `selfplay.specs`
([schedules](running.md#schedules-and-curricula)). Keep the default in
`params.get`: the conformance kit calls generators with empty `params`.

### Reward shaping

Long games with a terminal-only reward learn slowly: one bit has to
travel back over hundreds of decisions. If the game has a natural dense
estimate of how well each seat is doing (net worth, the provisional
score, objective progress), give it as a potential:

```python
def potential(state):                      # {stream: (N,)} in GAME units
    return {"margin": state.net_worth() - state.net_worth().mean()}

hooks = GameHooks(shaping_potential=potential)
```

and turn it on with `learner.k_shape` (a number, or a `Schedule` that
anneals it, e.g. `{"clock": "step", "at": [0, 200000], "value": [1, 0]}`).
To set it per stream, give `{"margin": 0.5, "win": <number or Schedule>}`;
streams you leave out are not shaped, and an unknown name is an error.
Self-play logs Phi for the acting seat at every logged step. The
ADVANTAGE then uses the shaped TD error delta_t + k (Phi(s_t+1) -
Phi(s_t)), which is GAE / v-trace with the critic V + k Phi. Value targets
stay the true returns, so the value head keeps its meaning. At lambda = 1
the extra term is a state-dependent baseline (unbiased); at lambda < 1 it
gives dense credit while V is still poor, and biases like any critic
error, which is why you anneal k. The train stage reports
`shaping.share` per stream: the fraction of the advantage the shaping
term moved. A terminal's Phi is 0 by definition. Keep Phi cheap: it runs
at every logged decision.

### A game clock

With lambda or gamma below 1, credit fades with the time between a seat's
decisions. `learner.time_unit` can count decisions, turns, or a clock that the
game defines ([Long turns](running.md#long-turns)). For the last one, give
every state a number `game_time`:

```python
@property
def game_time(self):
    k = self.actions_this_turn
    return self.turn + k / (k + 4)      # some fading within a turn, never a full step
```

- Any unit works: days on a calendar, rounds, fractions of a turn.
- It must never decrease, and the terminal state needs it too. The conformance
  kit checks both (T1), and that a clone has the same time (T3).
- It may depend only on what has happened so far. Do not divide a turn into
  `1 / n` steps for its `n` decisions: `n` is known only after the turn, so the
  credit of early decisions would depend on later events, which biases it.
- The policy never sees the clock, but the training targets depend on it. Base
  it on public facts, not on hidden cards.

Self-play logs the clock whenever the game has one. Games played before you
added it cannot be used with `learner.time_unit=game`. The bundled Leduc
poker has a clock like the one above.

### Aux targets

An aux head in `model.aux` is trained on the target of the same name. The
name can be a key of `GameHooks.aux_targets`, one of the generic targets
`own_next_action`, `opp_next_action` and `steps_to_end`, or
`returns:<stream>`. `bgrl-run` refuses an aux head whose name has no
target before any self-play starts.

```python
from bgrl.core import AuxHook        # bgrl.core: a game may import nothing above it (T8)

def flag_owner(record, final_state):          # called once per record
    T = len(record["steps"]["player"])
    ...                                       # (T, 9) classes and a (T, 9) mask
    return targets, masks

hooks = GameHooks(aux_targets={
    "flag_owner": AuxHook(flag_owner, kind="outcome", form="record"),
    "my_scalar": lambda record, t: (value, 1.0),   # per-step form
})
# run file: "model.aux": [{"name": "flag_owner", "source": "flags", "out_dim": 3, "loss": "ce"}]
```

A per-step hook (a plain callable) is called once per step with
`(record, t)`. The record form (`AuxHook(..., form="record")`) is called
once per record, with the record already replayed to its last state; use it
for outcome-like targets such as final ownership. Mark outcome-like targets
`kind="outcome"`: they are kept on value rows only, like the value label.
Mask shapes decide the reduction. A per-row target has a `(T,)` mask. A
per-token target on an entity-set source (one class per flag) has a
`(T, N)` mask.

### Fixture states

Random play may never reach a rare phase. The conformance fuzz (T1) lists
every declared phase it did not reach as a warning (`bgrl-test
--require-all-phases` makes that a failure). `GameHooks.fixture_states`,
`() -> [(spec, seed, moves)]`, supplies positions that reach those phases:
the engine moves are replayed from `new_state(spec, seed)`, and every
position along the way, including the one after the last move, joins the
state checks (T1 phase coverage, T4, T6, T9, T10, T12). T1 also looks for
[dead ends](testing.md#dead-ends) in the turn after the last move.

A game without interactive hooks can still be played as text, over the API
and by external agents.

### Dashboard declarations (optional)

The training dashboard (`bgrl-dash`) works for any game without extra code:
runs, health, strength, curves, cycling, checkpoint picking and the gallery
all read what every run logs. `GameHooks.dash` lets your game add names and
units for its metrics, the moves that mean "do nothing", which config keys
are rules, named gallery positions and panels of its own. It is plain data;
the game never imports `bgrl.dash`:

```python
hooks = GameHooks(
    ...,
    dash={
        "labels": {"game_diag.seat0_win": {"label": "first seat wins",
                                           "kind": "per_seat_share"}},
        "passive": ["pass"],
        "panels": [{"id": "prices", "series": ["game_diag.price_*"],
                    "split_by": "family"}],
    },
)
```

Check it against your runs with `bgrl-dash panels --check --game mygame`.
Every field, a worked example and the role axis for asymmetric games
(`role_of`) are in the
[dashboard reference](dashboard_reference.md#game-declarations-gamehooksdash).

## Example module file

```python
from bgrl.core import GameHooks, GameModule, StreamSpec
from mygame import engine, hooks
from mygame.encoder import ENCODER

GAME = GameModule(
    name="mygame", max_seats=2, outcome="ffa",
    streams=(StreamSpec("win", "prob"),
             StreamSpec("margin", "real", scale=50.0, loss="mse")),
    phases=("main",), hidden_info=True, has_chance=True,
    encoder=ENCODER, new_state=engine.new_state,
    spec_generators={"classic": hooks.classic_spec},
    eval_specs=hooks.eval_specs, turn_cap=hooks.turn_cap,
    bots={"greedy": hooks.greedy_bot},
    hooks=GameHooks(describe_move=hooks.describe_move),
)
```

## Workflow

```bash
pip install -e path/to/mygame
bgrl-test --game mygame.game:GAME                    # conformance kit
bgrl-play --game mygame.game:GAME --vs bot:random    # play it yourself
bgrl-run  --game mygame.game:GAME --run mygame_v1 --cycles 1 --set train.device=cpu ...
bgrl-run  --run-file runs/mygame_v1.json --cycles 40 # the same flags, kept in a file
```

The conformance kit checks the engine contracts, determinism and replay,
the encoder and schema, seat permutation, hidden-information leaks, and the
interactive hooks. Run it before training. To run it under pytest, see
[Testing](testing.md#conformance-kit).

A typical game package has these files:

```
mygame/
  engine.py        rules: new_state, GameState
  encoder.py       TensorSchema, ActionSchema, encode, move_to_cell
  game.py          GAME = GameModule(...)
  bots.py          scripted bots (optional)
  hooks.py         spec generators, eval specs, diagnostics (optional)
  interactive.py   interactive hooks (optional)
  render.py        SVG rendering (optional)
tests/test_conformance.py
runs/*.json        run files (bgrl-run --run-file)
```

The bundled games in `bgrl/games` are the smallest complete examples:
`goofspiel.py` with `goofspiel_ui.py`, `kuhn.py` and `leduc.py`. The full
contract is in the docstrings of `bgrl/core/game.py` and
`bgrl/core/schema.py`.

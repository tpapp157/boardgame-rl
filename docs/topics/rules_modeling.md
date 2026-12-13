# Modeling tricky rules

[Map](../README.md) · Used in: [1. Game engine](../guide/01_game_engine.md)

**Read this when** players choose at the same time, a player reacts out of
turn, a neutral party acts on its own, or a game could in principle run
forever. **Skip it when** your game is strict turn order, one decision at a
time, with a clear end.

## The problem

bgrl drives a game one decision at a time: one seat, one move. Many games
bend that model. Simultaneous bids, a defender's choice in the middle of
an attack, a neutral faction that moves after every turn: each can be
expressed with one seat deciding at a time, but there is a right way and a
quietly wrong way to do it.

## How it works

Three state fields carry the shape of play: `current_player` (who decides
now), `phase` (which rule applies) and `turn` (an int that never
decreases). Everything below is a way of setting these three so that the
framework sees ordinary single decisions, while the rules stay faithful.

## How to use it

### Simultaneous choices

Let the seats choose one after the other, and hide each choice until all
are in. Declare the phase in `GameModule.simultaneous_phases`:

- The engine stores each pending choice and resolves the round when the
  last seat has chosen.
- The encoding of a later chooser must not show earlier choices, only how
  many seats have already chosen.
- In interactive play, the session then lets every seat choose at once;
  `GameHooks.legal_for(state, seat)` lists each seat's moves.

The bundled Goofspiel is a short, complete example: every seat bids, the
bids stay hidden until the round resolves.

### Decisions out of turn

`turn` never decreases. A reaction or a defender's choice belongs to the
turn that caused it: change `current_player` and leave `turn` alone. Turn
caps, the decisions-per-turn limit, and the sampling windows of training
all count this way.

### A party nobody plays

A neutral faction or an automated opponent is part of the engine:
`apply()` plays its moves, and it has no seat. Make it a seat only if a
person or the network should also play it. Write its policy as one function
`(state, rng) -> move`, so the engine and `GameModule.bots` can share it:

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

**When that party wins**, the win stream must still sum to 1 over the
seats: give every seat `1 / n`. Training and ratings then see a draw. To
count such games, report a flag from `GameHooks.diag_game` and average it
in `summarize_round` ([chapter 6](../guide/06_reading_a_run.md)). If the
seats only ever win or lose together, use `outcome="coop"` instead.

### Games that might not end

| Limit | What happens when it is reached | Use it for |
| --- | --- | --- |
| `turn_cap(spec)` | the game is cut off and counted as unfinished; training estimates its result from the value head | games that can legitimately run long |
| `decision_cap(spec)` | an engine error: the game is abandoned with a crash dump | a safety net for an engine that should always end (auctions, follow-ups) |
| `max_decisions_per_turn` | the kit fails when a turn holds more | catching a loop inside one turn |

A truncated game is not a terminal: it has no `returns()`. Keep caps loose
enough that well-played games almost never reach them; the kit fails T1
when more than half of its random games end at a cap.

### Rare phases

A phase that needs an unusual position (a tie-break round, a sudden-death
rule) may never come up in random play. T1 lists unreached phases in a
note. Supply positions that reach them through `GameHooks.fixture_states`
([chapter 4](../guide/04_check_and_play.md#rare-phases-and-dead-ends)).

## Options

| Option | Default | Use it when | Effect |
| --- | --- | --- | --- |
| `simultaneous_phases` | `()` | seats choose at the same time | T10 checks hiding; sessions let seats choose in parallel |
| `GameHooks.legal_for(state, seat)` | the current player's moves | interactive play of a simultaneous phase | each seat sees its own moves |
| `turn_cap(spec)` | none | games can run long | truncation, bootstrapped from the value head |
| `decision_cap(spec)` | none | the engine should always end | engine error with a crash dump |
| `max_decisions_per_turn` | none | you know the most decisions per turn | checked by T1 |
| `GameHooks.fixture_states()` | none | a phase is rare | the kit tests positions you supply |

## Check it

- **T1**: decisions per turn, caps, phase coverage, and dead ends.
- **T10**: in a simultaneous phase, pending choices are hidden and the
  number of seats that have chosen is shown.

## Pitfalls

- **Advancing `turn` for a reaction.** Turn caps and sampling windows then
  count it as a new turn.
- **A neutral party as a seat that a bot always plays.** Self-play draws
  the learner's seats at random and may put the network there.
- **A cap that binds often.** Many truncated games mean training learns
  from estimates rather than results. Raise the cap, or see
  [Long games](long_games.md).

## Reference

- [Game module reference](../reference/game_module.md): the fields and
  hooks named here.
- [Conformance checks](../reference/conformance_checks.md): T1, T10.

# Long games

[Map](../README.md)

> **Stub.** This page is written in a later session of the documentation rewrite.

## Draft material

Moved unchanged from the old pages; a later session rewrites it into this page's template.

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
game defines ([Long turns](../running.md#long-turns)). For the last one, give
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

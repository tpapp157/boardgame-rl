# Players, seats and roles

[Map](../README.md) · Used in: [1. Game engine](../guide/01_game_engine.md), [2. Encoder](../guide/02_encoder.md), [8. Self-play](../guide/08_selfplay.md), [10. Evaluation](../guide/10_evaluation.md)

**Read this when** your game has more than two players, a varying number
of players, sides that play different rules, a co-op or solo mode, or a
tie-break rule. **Skip it when** it is a symmetric two-player game where a
tie is simply a draw.

## The problem

One network plays every seat of every game it trains on. With three or
four players, or with sides that have different pieces, the network must
know which seat it is, who sits where relative to it, and what each seat
can do. Get the bookkeeping wrong and training still runs, but on a
scrambled view of the game. Results also need care: "who won" is clear in
two-player chess, less so in a four-player game with a tie-break chain.

## How it works

- **Seats** are numbered `0 .. num_players - 1` in the engine. The spec's
  `num_players` sets the count (default `max_seats`).
- **Slots** are seats relative to the player being encoded: slot 0 is that
  player, slot 1 the next seat, and so on. Encoders write per-seat data in
  slot order ([chapter 2](../guide/02_encoder.md#seats-relative-to-the-player)).
- **Roles** name what a seat plays in an asymmetric game (`"side_a"`,
  `"side_b"`). `GameModule.role_of(spec, seat)` returns a seat's role.
  Evaluation and the round summaries then report results per role, and the
  dashboard shows a role axis.
- **Outcome** says how results relate: `"ffa"` (each seat for itself,
  win shares sum to 1) or `"coop"` (every seat gets the same result).

## How to use it

### Many players, one schema

Give every per-seat block `max_seats` slots, and leave the slots of absent
seats at zero. One schema then serves every player count, and one network
plays all of them. `bgrl.core.seats` has the helpers:

| Helper | Returns |
| --- | --- |
| `seat_map(player, n)` | the absolute seat of each slot |
| `to_relative(seat, player, n)` / `to_absolute(slot, player, n)` | one seat or slot converted |
| `rotate_to_relative(arr, player)` | a per-seat array reordered into slots |
| `offset_features(player, n, max_seats)` | a `(max_seats, 2)` block: is the slot live, and its position |

References to a seat inside other features (the owner of a pile, who holds
a card) are slots too. mygame writes every seat's total on a pile in slot
order.

To train on several player counts, mix spec families in the run
([chapter 8](../guide/08_selfplay.md)). mygame's run file plays 70% two-player
and 30% three-player games.

### Declaring seat tensors

For a tensor whose axis holds **public** per-seat blocks in slot order,
declare it on the encoder as `seat_tensors = {tensor name: axis}`. The
kit's T24 then checks that slot j of seat p's encoding equals slot 0 of
seat (p + j)'s encoding.

Declare only blocks that are the same for every viewer. Keep private
content (your own hand), relations to the viewer ("is my ally") and blocks
in role order in separate tensors that you do not declare:

```python
seat_tensors = {"seat_x": 0}                           # only seat_x is declared

def seat_blocks(state, player):
    n = state.num_players
    seat_x = np.zeros((MAX_SEATS, 2), np.float32)      # the same for every viewer
    ally_x = np.zeros((MAX_SEATS, 1), np.float32)      # relative to the viewer
    role_x = np.zeros((MAX_SEATS, 3), np.float32)      # row = role, not slot
    for j, s in enumerate(seat_map(player, n)):
        to_act = s == state.current_player
        seat_x[j] = state.score[s], to_act
        ally_x[j] = state.team[s] == state.team[player]
        role_x[state.role[s]] = state.supply[s], s == player, to_act
    return {"seat_x": seat_x, "ally_x": ally_x, "role_x": role_x}
```

### Asymmetric sides

```python
def role_of(spec, seat):
    return "side_a" if seat == 0 else "side_b"

GAME = GameModule(..., role_of=role_of)
```

- Keep `role_of` a plain function of the spec: the dashboard calls it
  without loading torch.
- Encode each slot's role: a slot's role changes with the viewer. Data
  that belongs to a fixed role (each side's own board) may stay in role
  order, so each row keeps its meaning; add "mine" and "to act" flags to
  each row.
- T11 swaps seats only between seats of the same role.

### Co-op and solo games

Use `outcome="coop"` when every seat shares one result, including
single-player games (`max_seats=1`, a puzzle or a solo mode). The primary
stream may then be `"prob"` (team win or loss) or `"real"` (a score).
Evaluation reports the mean result per player instead of a rating. A game
with both a competitive and a solo mode exports two `GameModule`s that
share the engine and the encoder. A co-op game with open information is
often best modeled as one seat that controls every character.

`outcome="teams"` is not implemented yet.

### Tie-breaks

`tie_split` shares the win between equal scores. If the rules name one
winner through a chain of tie-breaks, give that seat 1, and return the
whole chain from `GameHooks.rank_key`:

```python
def rank_key(state):                   # one tuple per seat, higher is better
    return [(state.points[s], state.coins[s], s) for s in range(state.num_players)]

def returns(self):                     # at a terminal
    key = rank_key(self)
    return {"win": np.array([float(k == max(key)) for k in key])}
```

Here the last link of the chain is the seat number, so there is always
exactly one winner. Use whatever the rules say.

Ratings use `rank_key` to order the seats that did not win.

## Options

| Option | Default | Use it when | Effect |
| --- | --- | --- | --- |
| `GameModule.outcome` | required | always | `"ffa"` or `"coop"` |
| `GameModule.role_of(spec, seat)` | `None` | sides differ | per-role results, a dashboard role axis, role-aware T11 |
| `GameHooks.rank_key(state)` | none | the rules break ties | ordered places for ratings; T11 accepts unequal results at equal scores |
| `GameHooks.permute_seats(spec, perm)` | none | the spec names seats (a seat's start position) | T11 can also test seat swaps |
| `encoder.seat_tensors` | `{}` | you have public per-seat blocks | T24 checks their rotation |
| value family `seat_vector` | off | you want a value for every seat | see [chapter 3](../guide/03_model.md#value-heads-per-stream) |

## Check it

- **T11**: in `"ffa"` games the primary stream sums to 1; in `"coop"`
  games every seat gets the same result; equal raw outcomes get equal
  results (unless `rank_key` separates them); swapping seats of one role
  swaps their results.
- **T24**: declared seat tensors rotate with the encoded player.
- Evaluation reports per-role results when `role_of` is set
  ([chapter 10](../guide/10_evaluation.md)).

## Pitfalls

- **Absolute seat order in the encoding.** The network then learns "seat
  2's score" and trains silently wrong value targets. Always use slots.
- **Spec without `num_players`.** It is played with `max_seats` players,
  which may not be what you meant.
- **A tie-break that only shows in `returns`.** Without `rank_key`, T11
  fails when two equal raw scores get different results.
- **A role tied to one automated party.** Self-play draws the learner's
  seats at random and cannot tie a bot to a role. Put an always-automated
  party in the engine ([Modeling tricky rules](rules_modeling.md#a-party-nobody-plays)).

## Reference

- [Game module reference](../reference/game_module.md): `outcome`,
  `role_of`, `rank_key`, `permute_seats`.
- [Encoder schema reference](../reference/encoder_schema.md#seat-helpers):
  `bgrl.core.seats`.
- [Dashboard reference](../reference/dashboard.md): the role axis.

# Hidden information

[Map](../README.md) · Used in: [1. Game engine](../guide/01_game_engine.md), [2. Encoder](../guide/02_encoder.md), [4. Check and play](../guide/04_check_and_play.md)

**Read this when** a seat holds something others cannot see: a hand of
cards, face-down units, a secret goal, a hidden bid. **Skip it when**
every player sees the whole position (dice and shuffles alone are covered
in [Randomness and replay](randomness_and_replay.md)).

## The problem

A network trained on what it should not see learns to cheat. It plays well
in training and badly against anyone else, and nothing crashes. A secret
can leak through the encoding, through the list of legal moves, through
the text a player is shown, or through a planning bot that searches the
real hidden cards. bgrl checks each of these paths, but only for the facts
your game tells it about.

## How it works

The same position looks different to each seat. bgrl calls one seat's view
its **infoset**: everything that seat could know.

- **Encoding.** `encode(state, player)` writes only what `player` knows.
  Self-play encodes each decision from the mover's point of view.
- **Views.** Text views, the browser view and move descriptions take a
  `viewer`. Moves by other seats are shown as "P1 acts" unless the game
  says what is public (`GameHooks.move_visibility`).
- **Planners.** A bot that searches ahead (`bot:greedy1`, and later a
  search at play time) must not search the true position. It asks the game
  for a position the player cannot tell apart from the real one:
  `state.resample_hidden(player, rng)`, which redraws everything the player
  cannot see.

Set `hidden_info=True` on the `GameModule` whenever any seat has a secret.

## How to use it

**Draw late.** A face-down deck that nobody has looked into needs no order.
Keep the cards that are left, and pick one at random when the rules reveal
it. mygame keeps its deck as a count and draws like this:

```python
def _draw_card(self):
    cards = sorted(self.deck.elements())
    card = cards[int(self.rng_for("deck").integers(len(cards)))]
    self.deck[card] -= 1
    return card
```

The state then stores no hidden order that could leak.

**Keep secrets in one place.** Store what everyone sees of a unit (where it
is, how big its stack is) apart from what only its owner knows (its type,
its strength), for example in `self.public` and `self.secret[seat]`. The
encoder reads `public` and `secret[player]`, and `resample_hidden` redraws
only the other seats' `secret`.

**Redraw for planners.** `resample_hidden(player, rng)` returns a clone in
which the hidden facts are redrawn from `rng`, consistent with everything
`player` has seen. mygame pools the cards the player has not seen (the
deck and the other hands) and deals them again:

```python
def resample_hidden(self, player, rng):
    c = self.clone()
    unseen = Counter(c.deck)
    for seat in range(c.num_players):
        if seat != player:
            unseen.update(c.hands[seat])
    pool = sorted(unseen.elements())
    order = [pool[i] for i in rng.permutation(len(pool))]
    for seat in range(c.num_players):          # same hand sizes as before
        if seat != player:
            k = sum(c.hands[seat].values())
            c.hands[seat] = Counter(order[:k])
            order = order[k:]
    c.deck = Counter(order)
    c.reseed(rng)                              # future draws differ too
    return c
```

The last line matters in any game with chance:
[Randomness and replay](randomness_and_replay.md#chance-and-planners).

**Facts the player has learned.** If a player has seen a card that has since
moved (it was revealed, then shuffled back), a redraw must respect that.
The simplest way is to store such knowledge explicitly in the state, per
seat, and redraw only what remains unknown.

## Options

| Option | Default | Use it when | Effect |
| --- | --- | --- | --- |
| `GameModule.hidden_info` | required | any seat has a secret | turns on the hidden-information checks; planners use `resample_hidden` |
| `resample_hidden(player, rng)` | absent | planners must play the game | needed for `bot:greedy1` on a game with secrets |
| `GameHooks.move_visibility(state, move)` | the mover only | some moves are public | returns `"public"`, `{"seats": [...]}` or `"reveal_later"` |
| `GameHooks.hidden_tokens(state, seat)` | none | your views contain words a seat must never see | T15 also searches the views for these strings |
| `last_ply_blocks_undo` (state attribute) | `False` | a move revealed something | interactive play refuses to undo it |

## Check it

- **T6**: after `resample_hidden`, the player's encoding, the public
  position and the player's legal moves are unchanged, and the game plays
  on to a valid end.
- **T9**: planning bots choose the same move before and after
  `resample_hidden`, so they cannot be reading the real secrets.
- **T15**: nothing a player is shown (views, descriptions, events) depends
  on what that player cannot see.
- **T13**: tensors declared `privileged` never reach the policy.

> [!WARNING]
> T6 does not check that everything hidden was redrawn, or with the right
> odds: a plain `clone()` passes, and planners would then see every
> secret. Test in your own suite that hidden cards change, that facts the
> player has observed stay true, and that the odds are right. mygame's
> `test_hidden_hands_are_redrawn` is an example.

## Pitfalls

- **A hidden order stored in the state.** A deck shuffled at setup is
  hidden state. Either draw late, or shuffle its unseen part in
  `resample_hidden`.
- **Legal moves that reveal secrets.** If the list of moves depends on a
  card the player cannot see, the network learns from the list. Offer the
  move and resolve it in the engine instead.
- **Per-seat blocks in absolute order.** They leak nothing but train
  wrong; see [Players, seats and roles](players_seats_roles.md).
- **Text views written from the true state.** Every view hook gets a
  `viewer`; use it.

## Reference

- [Game module reference](../reference/game_module.md): `resample_hidden`,
  `move_visibility`, `hidden_tokens`.
- [Conformance checks](../reference/conformance_checks.md): T6, T9, T13,
  T15.

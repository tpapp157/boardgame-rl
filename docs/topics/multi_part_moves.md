# Multi-part moves

[Map](../README.md) · Used in: [2. Encoder](../guide/02_encoder.md), [4. Check and play](../guide/04_check_and_play.md)

**Read this when** one move is made of several choices (a unit and its
destination, a card and its target and its mode), when a player picks
several items at once, or when an ability can be used at any time.
**Skip it when** every move is one choice from one list.

## The problem

The policy picks one cell per decision. A move with several parts must
either fit in one cell or be split into several decisions. Both work, but
each has a cost, and splitting brings a trap: a seat can start a move it
cannot finish, and the game reaches a decision with no legal move.

## How it works

The policy is one distribution over the legal cells of a decision. It is
not built from parts. So a multi-part move takes one of two shapes:

- **One cell per combination**, when the combinations are few: a pair head
  (card x pile, as in mygame), or a pointer or fixed head with extra
  channels.
- **Engine sub-phases**, when they are many: the seat chooses the first
  part, the engine enters a follow-up phase, and the same seat chooses the
  next part. Each part is its own decision, with its own encoding and
  network call. A part with only one legal option is skipped by `settle()`.

Sub-phases suit rare follow-ups. When the game's main action has several
parts, they multiply the decisions per game, which slows self-play and
stretches credit over more steps.

## How to use it

### Choosing several items

Discarding up to three cards, or splitting four units over three regions,
has the same two shapes:

| | Pick until done | One cell per combination |
| --- | --- | --- |
| Head | a pointer over the items, plus a "done" cell | `fixed`, over a constant list |
| Cells | n items + 1 | C(n, k) sets of k items; C(k + n - 1, n - 1) splits of k units over n places |
| Decisions | one per item, plus "done" | 1 |
| Use it when | the items vary, or the list would be long | the list is short and each entry always means the same |

```python
def legal_moves(self):                 # pick until done: 1 to 3 cards of the hand
    start = self.picked[-1] + 1 if self.picked else 0
    more = list(range(start, len(self.hand))) if len(self.picked) < 3 else []
    return more + (["done"] if self.picked else [])

SPLITS = [(a, b, 4 - a - b) for a in range(5) for b in range(5 - a)]   # 15 cells
```

Allow picks in increasing order only, as above; otherwise the same three
cards can be chosen in six orders. Encode which items are already picked.

### Abilities usable at any time

Do not offer them in every state. Choose the moments where they matter. At
each one, add the ability as extra cells to a decision the seat already
has, or open a short phase with a "pass" move. When the ability cannot be
used, "pass" is the only legal move and `settle()` removes the decision.

### Offer only options that can be completed

When a move is split into decisions, offer an option only if the rest of
the move is possible: do not offer "build" when no site is affordable.
There are two ways to know:

| | Exact test | Try it (`completable`) |
| --- | --- | --- |
| How | a rule such as `any(cost(s) <= self.money for s in self.sites)` | play the option on a clone and look for any way to finish |
| Cost | usually small | one clone and at least one `apply()` per option, at every such decision |
| Risk | the rule must match the real rules, also after a change | slow when a move has many parts |
| Use it when | you can state the condition | the parts interact, and the search is short |

`bgrl.core.completable` does the second for you. Put it on `legal_moves()`
and write only the plain rules of each decision:

```python
from bgrl.core import completable

class State:
    @completable(only=lambda m: m in ("build", "town", "road"),    # default: every move
                 can_finish=lambda s: False if s.money < 1 else None,
                 done=lambda s: s.phase == "main")
    def legal_moves(self):
        if self.phase == "main":
            return ["pass", "build"]
        if self.phase == "kind":
            return ["town", "road"]
        return [s for s in self.sites if self.cost(self.kind, s) <= self.money]
```

Here "build" disappears when neither a town nor a road has an affordable
site, and "town" disappears when only a road has one.

## Options

`completable` takes these arguments:

| Argument | Default | Use it when | Effect |
| --- | --- | --- | --- |
| `only(move)` | every move | most moves are always completable | only these options are searched |
| `can_finish(state)` | none | you can test part of the chain exactly | `True` / `False` ends the search there; `None` continues |
| `done(state)` | turn or player change | a turn holds several actions | marks where one action ends |
| `key(state)` | none | moves can lead back to an earlier position ("undo") | avoids searching a position twice |
| `max_steps` | 2000 | a chain is legitimately long | a longer search is an error |
| `on_limit` | error | you prefer to keep the option at the limit | `"keep"` keeps it |

The search always stops when the turn or the player changes, at a chance
node, and at the end of the game.

## Check it

- **T1 dead ends**: T1 reports any decision with no legal move, the
  earlier decision that offered the bad option, and a position you can
  paste into `GameHooks.fixture_states`
  ([chapter 4](../guide/04_check_and_play.md#rare-phases-and-dead-ends)).
- **T4**: every combination still gets its own cell.

## Pitfalls

- **Slow `legal_moves`.** It is called several times per decision, and
  `completable` searches each time. Narrow `only`, give `can_finish`, and
  cache the result until the next `apply()` if it is still slow.
- **Hidden information in the search.** The list of legal moves must not
  reveal secrets. When the chain draws from `RngStreams`, the search stops
  and keeps the option. With other random sources, or when a rule in the
  chain reads hidden cards, stop before that step with `done`.
- **Many orders for one set.** Picking in any order multiplies decisions
  and splits the network's preference over equal moves.

## Reference

- [Encoder schema reference](../reference/encoder_schema.md): head kinds.
- The docstring of `bgrl/core/completion.py`.

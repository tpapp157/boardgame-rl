# Row sampling and rare decisions

[Map](../README.md) · Guide: [9. The learner](../guide/09_learner.md)

**Read this when** games have many decisions per seat, or the decisions
that matter most are rare (one "end the round" choice among a hundred
ordinary moves).
**Skip it when** a seat makes a few dozen decisions per game, all of a
similar kind.

## The problem

The learner trains on rows: single decisions sampled from the round's
games. Plain sampling has two weak spots:

- **Long games crowd out short ones.** The decisions of one game share one
  result, so many rows from one game teach little more than a few.
- **Rare decisions are rarely trained.** A decision that occurs once per
  game is a tiny share of every batch, so it is learned slowly, even when
  it decides the game.

## How it works

- **Caps.** `learner.cap` limits the rows one game (or, with
  `learner.cap_unit=seat`, one learner seat) contributes per epoch. Rows
  over the cap are dropped at random.
- **Balance.** `learner.balance` groups decisions by kind (the phase and
  the head of the chosen move), draws rare kinds more often and common
  kinds less often, and weights each row so the average update is
  unchanged. Only the noise moves: rare decisions get a less noisy
  estimate, common ones a slightly noisier one.

## How to use it

**Choose a cap.** Set `learner.cap_unit` to `seat` and `learner.cap` near
the number of decisions one seat makes in a game. Do not go far above 256:
rows of one seat and game are strongly correlated.

**More rows per game means fewer games.** Self-play stops at a row quota
(`selfplay.target_rows`), so when each game yields more rows, fewer games
are played. The round is shorter, but the epoch sees fewer independent
results. To keep the number of games, raise `selfplay.min_games`.

**Try balance** when rare kinds matter:

```bash
--set learner.balance.mode=log
```

## Options

| Key in `learner.balance` | Default | Meaning |
| --- | --- | --- |
| `mode` | `off` | `log` (recommended): large differences in frequency shrink a lot, small ones a little. `temperature`: all differences shrink by the same power. `inverse`: equal shares, with many repeats of the rarest rows |
| `n0` | 1.0 | strength of `log`, in decisions per seat and game; smaller is stronger |
| `tau` | 0.5 | strength of `temperature`: 0 keeps the natural mix, 1 equals `inverse` |
| `by_seat` | false | also treat each seat as its own kind, for games whose seats play very different roles |
| `min_rows` | 8 | kinds with fewer rows in the window are not boosted |
| `weight_cap` | null | largest row weight; lowers noise but favors rare decisions in the average |
| `value_rows` | `uniform` | `balanced` also boosts rare decisions for the value head |

For four kinds with 1000, 100, 10 and 1 rows per seat and game, the target
shares of a batch are:

| | 1000 | 100 | 10 | 1 |
| --- | --- | --- | --- | --- |
| `off` | 90.0% | 9.0% | 0.9% | 0.1% |
| `temperature`, `tau` 0.5 | 69.1% | 21.8% | 6.9% | 2.2% |
| `log`, `n0` 1 | 47.3% | 31.6% | 16.4% | 4.7% |
| `inverse` | 25.0% | 25.0% | 25.0% | 25.0% |

The real shares stay below the target. Rows are exchanged only within a
game (or a seat, with `cap_unit=seat`), and the value rows
(`learner.value_rows_per_seat_game`, 12 per seat) are never exchanged.

## Check it

- The **epoch draw** line of the cycle report gives the games the epoch
  drew from and the share of eligible rows it never drew. In
  `report.alarms` they are `ep_games` and `disc`.
- With balance on, the cycle report adds one line per kind of decision,
  rarest first: natural and trained rows and shares, the weight range, and
  `repeat` (draws per distinct row). The trained share of rare kinds should
  be clearly above the natural share.

## Pitfalls

- `repeat` above about 4: the epoch reuses the same few decisions and can
  overfit them. Raise `n0`, use `log` instead of `inverse`, or play more
  games.
- Weights far above 5: single rows dominate a batch. Use a milder setting
  or a `weight_cap`.
- With a cap per game, keep `learner.cap` well above 12 times the number of
  learner seats; if the value rows fill the cap, balance has no effect.
- A cap drops rows at random, so changing it does not change the share of
  rare decisions; only balance does.

## Reference

[Config reference](../reference/config.md#learner): `learner.cap`,
`learner.cap_unit`, `learner.other_cap`, `learner.phase_cap`,
`learner.balance`.

# 9. The learner

[Map](../README.md) · Previous: [8. Self-play setup](08_selfplay.md) · Next: [10. Evaluation](10_evaluation.md)

By the end of this chapter you know what training does with each round of
games, and which few settings to look at first.
Before this: [5. First training run](05_first_run.md).

**At a glance**

- Each cycle, the learner trains the model on the newest games: a **policy**
  (which move to play) and a **value** per reward stream (how the game is
  likely to end).
- The defaults are a sound start. The first setting to choose is
  `learner.stream_weights`: which streams move the policy.
- The policy update is regularized: it is pulled toward a slowly moving
  average of its own past policies, which keeps self-play from cycling.
- Two checks guard each epoch: the trust-region probe and the KL alarms in
  the cycle report.

## Why

In self-play the opponent is the model itself, so every improvement
changes the problem. A plain policy-gradient learner then tends to chase
its own tail: it learns to beat its current self, forgets how to beat
older selves, and cycles. bgrl's learner adds a pull toward a slowly
changing reference policy, which damps this cycling, and it corrects for
the difference between the policy that played the games and the one being
trained.

## How it works

One train stage (one epoch, by default) does this:

```mermaid
flowchart LR
    S[("newest shards")] --> T["targets per stream<br/>(how good was each move?)"]
    T --> R["rows: sampled decisions,<br/>capped per game"]
    R --> U["optimizer steps"]
    U --> C[("checkpoint")]
```

1. **Targets.** For each decision and stream, the learner estimates how
   much better the chosen move turned out than expected (the advantage),
   from the game's result and the value head's estimates along the way.
   The default method, V-trace, also corrects for the policy having
   changed since the game was played.
2. **Rows.** It samples decisions from the games, at most `learner.cap`
   per game, so long games do not dominate.
3. **Steps.** It runs `learner.steps_per_epoch` optimizer steps of
   `learner.batch_size` rows.
4. **Checkpoint.** It saves the model; the next round of self-play uses it.

The policy update has two parts, in plain words:

- **The operator** (default `neurd`) raises moves with a positive advantage
  and lowers the others, directly on the network's scores, and stops
  raising a score that is already high (`learner.neurd_beta`). This keeps
  the policy able to change its mind.
- **The magnet** (`learner.refs`, default an average of recent policies)
  adds a penalty for moving far from that reference. Because the reference
  follows the policy slowly, the policy still improves, but it cannot swing
  back and forth between strategies.

The value heads learn each stream's result: a probability for `win`, a
number for `margin`.

These are established methods; this page describes only what you need to
use them. Their papers are the place to study them in depth.

**Interfaces.** The learner reads the newest shards and the latest
checkpoint. It writes a new checkpoint, and the metrics of the epoch that
the cycle report and the dashboard show.

## The minimum: the defaults, plus stream weights

By default only the primary stream (`win`) moves the policy; the others
train a value head but do not change which moves are chosen. The train log
says so:

```
streams with a value head but no policy weight: margin (learner.stream_weights unset: first stream only)
```

To let the margin count too, give each stream a weight:

```json
"learner.stream_weights": {"win": 1.0, "margin": 0.5}
```

A margin adds signal in games that are rarely close: the model learns to
win by more, which usually means winning more often. Keep `win` as the
main weight, so the model does not trade wins for points.

## The settings most games tune

| Setting | What it does | Use it when | Default |
| --- | --- | --- | --- |
| `learner.stream_weights` | how much each stream's advantage moves the policy | always, when the game has a second stream | primary stream only |
| `learner.lr` | the learning rate | lower it when the KL alarms stay on or strength falls; raise it when learning is slow and stable | 5e-4 |
| `learner.lam` | per stream, how far the targets look ahead before trusting the value head (1 = the real result) | long games: a value below 1 (such as 0.9) lowers the noise once the value head is good | 1.0 per stream |
| `learner.targets` | `vtrace`, `gae` or `mc` (the plain result) | leave the default unless comparing | `vtrace` |
| `learner.steps_per_epoch`, `learner.batch_size` | the amount of training per cycle | bigger models and longer runs | 2000, 256 |
| `learner.gamma` | discounting per step | games where sooner is better; it also changes what the value means | 1.0 |

`selfplay.target_rows` follows the epoch size by default, so one round of
self-play produces about the rows one epoch uses.

## Rows per game

`learner.cap` (64) limits how many decisions of one game an epoch uses.
Decisions of one game share one result, so they teach less than decisions
from different games. Raise it for games with many decisions per seat, and
switch `learner.cap_unit` to `seat` so each learner seat gets its own cap.
More rows per game means fewer games per round; see
[Row sampling and rare decisions](../topics/row_sampling.md).

## Stability

| Guard | What it does | Default |
| --- | --- | --- |
| trust-region probe (`learner.ratio_tol`) | checks, before training, that the model still matches the policy that played the games | 0.02 |
| `probe_kl_max` alarm | fires when an epoch moved the policy far (KL above 1) from where it started | on |
| `ratio_p95_max` alarm | fires when trained rows are far off the playing policy | on |
| `learner.kl_stop` | stops the epoch, or cuts the learning rate, when the policy moves too far | off |

An alarm that comes and goes is normal. One that stays on for many cycles
while strength falls means the learner is moving too fast: lower
`learner.lr`, or turn on `learner.kl_stop`
([chapter 6](06_reading_a_run.md#alarms)).

## Going further

- If games are long and the result comes only at the end:
  [Long games](../topics/long_games.md).
- If decisive decisions are rare:
  [Row sampling and rare decisions](../topics/row_sampling.md).
- If the model should also predict other things:
  [Aux heads](../topics/aux_heads.md).
- To see inside the network during training:
  [Learner diagnostics](../topics/learner_diagnostics.md).
- Other operators (`ppo_mmd`, `pg`), other reference policies, the
  entropy floor, and the exact loss:
  [Learning algorithm reference](../reference/learning_algorithm.md).

## Reference

- [Learning algorithm reference](../reference/learning_algorithm.md).
- [Config reference](../reference/config.md#learner): every
  `learner.*` setting.

## Next

[10. Evaluation](10_evaluation.md): measure how strong a checkpoint is.

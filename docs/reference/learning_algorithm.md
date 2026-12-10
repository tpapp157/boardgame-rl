# Learning algorithm: reference

[Map](../README.md) · Guide: [9. The learner](../guide/09_learner.md)

The parts of the learner and the settings that choose between them. This
page names the methods; their papers explain them in depth. The loss
itself is `bgrl/nn/loss.py`.

## The loss

The training loss is a sum of these terms:

| Term | Setting | Default |
| --- | --- | --- |
| policy operator | `learner.operator` | `neurd` |
| KL to each reference policy, weight `alpha` | `learner.refs` | one EMA magnet, alpha 0.05 |
| value loss per stream | `model.value_family`, `learner.value_coef`, `learner.value_loss` | see below |
| proximal KL to the epoch's starting policy | `learner.prox` | off |
| entropy floor per phase | `learner.entropy_floor` | off |
| aux losses | `model.aux` | none |

## Policy operators

| `learner.operator` | What it is | Settings |
| --- | --- | --- |
| `neurd` | Neural Replicator Dynamics: the advantage is applied to the logits directly; a logit stops rising above `neurd_beta` | `neurd_beta` (2.0), `neurd_clip` |
| `ppo_mmd` | a clipped policy-gradient step with a KL to the references (magnetic mirror descent) | `ppo_clip` |
| `pg` | plain policy gradient with importance weights | `pg_rho_bar` |

`learner.adv_norm` normalizes advantages per batch (`batch`, `batch_scale`;
off by default). `learner.stream_weights` combines the streams' advantages.

## Reference policies

Each entry of `learner.refs` is `{kind, name, alpha, ...}`; `alpha` may be
a schedule.

| `kind` | The reference is | Keys |
| --- | --- | --- |
| `ema` | an exponential moving average of the model's weights | `lag` (`{unit: steps\|epochs\|rows, value}`, default 2000 steps) |
| `rnad_discrete` | a copy of the model, replaced every few epochs | `every`, `tol` |
| `mix` | another reference (or uniform), mixed by `eps` | `base`, `eps` |
| `frozen` | a fixed checkpoint | `ckpt` |
| `teacher` | a bot's move probabilities, logged during self-play | `bot`, `eps_teacher` |

## Targets

| `learner.targets` | Method | Settings |
| --- | --- | --- |
| `vtrace` | V-trace: off-policy-corrected returns | `lam`, `rho_bar`, `c_bar` |
| `gae` | generalized advantage estimation | `lam` |
| `mc` | the game's result (Monte Carlo) | |

`learner.gamma` discounts; `learner.time_unit` sets what lambda and gamma
count in ([Long games](../topics/long_games.md)). `learner.k_shape` adds
potential-based reward shaping to the advantage.

## Value heads

| `model.value_family` | Output | Default for |
| --- | --- | --- |
| `sigmoid_scalar` | one probability, binary cross-entropy | `prob` streams |
| `real_scalar` | one number, MSE or Huber | `real` streams |
| `hlgauss` | a histogram over a range (`model.hlgauss`) | |
| `seat_vector` | one value per seat | |

## Off-policy guards

| Guard | Setting | Default |
| --- | --- | --- |
| step-0 check that the model matches the policy that played | `learner.ratio_tol` | 0.02 |
| rows played at a temperature other than 1 | `learner.tempered` | `correct` (ratio-corrected); `exclude` drops them |
| stop or cut the learning rate when the probe KL passes a target | `learner.kl_stop` | off |
| alarms on the probe KL and the ratio quantiles | `learner.alarms` | `probe_kl_max` 1.0, `ratio_p95_max` 2.5 |

## Data window

`learner.window` sets which shards an epoch draws from (by default, the
current config segment). `learner.cross_segment` lets the window span
segments whose changed settings are declared compatible. When self-play
supplies too few rows, the learner takes the fallbacks of the shortfall
ladder (admit truncated games, raise the cap, sample with replacement) and
the `shortfall` alarm names them.

Every setting: [config reference](config.md#learner).

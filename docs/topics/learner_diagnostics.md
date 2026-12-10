# Learner diagnostics

[Map](../README.md) · Guide: [9. The learner](../guide/09_learner.md)

**Read this when** the `token_std_min` alarm fires, or a run learns slowly
and you want to see inside the network.
**Skip it when** the run learns well; these numbers explain problems, they
do not predict strength.

## The problem

The cycle report shows what the learner did, not what the network has
become. A network can lose information on the way through its blocks: for
example, the tokens of an entity set can become nearly identical, so a head
that points at one of them can no longer tell them apart. Play may still
look fine for a while.

## How it works

At the end of each epoch, the learner runs the network on a fixed set of
states (the **probe set**) and records three groups of numbers in the
epoch event of `logs/metrics.jsonl`. The dashboard charts them.

**Token distinctness** (`metrics.tokens.<set>`, per entity set and grid):

| Number | Meaning |
| --- | --- |
| `token_std` | the spread between a state's tokens where the heads read them, divided by their size; 0 means all tokens are the same vector |
| `token_std_in` | the same, where the tokens enter the network |

**Inside the trunk** (`metrics.trunk.<block>.<set>`, reference trunk only):

| Number | Meaning |
| --- | --- |
| `resid_rms` | size of the stream after the block |
| `resid_growth` | last block only: its `resid_rms` divided by the first block's |
| `self_entropy`, `bridge_entropy`, `relation_entropy` | how evenly a token attends within its set, to the other sets and grids, or to a related set: 1 = evenly, 0 = one token |
| `self_query_diff`, `bridge_query_diff`, `relation_query_diff` | how much that attention differs between tokens: 0 = every token reads the same mix |

**Policy width** (`metrics.policy_width.<phase>.<head>.<width>`, by number
of legal moves: `2-4`, `5-8`, `9-16`, `17-32`, `33+`, `all`):

| Number | Meaning |
| --- | --- |
| `p_top`, `p_top_p90` | probability of the most likely move (mean, 90th percentile) |
| `logit_std` | spread of the scores over the legal moves |
| `gate_top` | with the `neurd` operator: share of states whose top move has reached `learner.neurd_beta` |

## How to use it

- **`token_std_min` fires** (default 0.02, only for states whose tokens
  entered distinct): the network has lost the set. Check the encoder first:
  does each entity carry features that tell it apart? A `resid_rms` grown
  into the hundreds or thousands often comes with it. Use the trunk numbers
  to find the block where the spread drops.
- **Wide decisions learn slowly**: a high `gate_top` with a low `p_top` in
  the wide buckets can mean the operator's gate holds learning back, or
  that the policy is rightly mixed. Only a comparison run with a larger
  `learner.neurd_beta` tells them apart.

## Options

| Setting | Meaning | Default |
| --- | --- | --- |
| `learner.alarms.token_std_min` | the alarm threshold; `null` turns it off | 0.02 |
| `learner.probe_rows` | size of the probe set | 1024 |

## Check it

The dashboard's health views chart every number over the run
([11. Dashboard](../guide/11_dashboard.md)).

## Pitfalls

- Nothing is reported for a game without entity sets or grids, or for a
  custom model that does not return `token_streams`
  ([Custom models](custom_models.md)).
- Identical inputs, such as a row of empty slots, never fire the alarm: it
  counts only states whose tokens entered distinct.

## Reference

- [Metrics and events reference](../reference/metrics_and_events.md).
- [Config reference](../reference/config.md#learner).

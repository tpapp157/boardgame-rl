"""The dashboard's help text: ONE source for every info icon.

Every named thing a page shows -- a chart or card title, a table column, a
status word, a picker row, a control whose effect is not obvious -- has a
short text here, written for a reader who knows the basics of RL (policy,
value, entropy, KL, self-play, Elo) but may need a reminder:

  * what the thing measures, then how to read it: which direction is good,
    a typical value, a warning sign;
  * one sentence preferred, two normally the most (MAX_SENTENCES,
    MAX_CHARS); a longer text needs an entry in LONG_OK saying why;
  * plain words, abbreviations spelled out, no internal ids.

Three tables:

  METRICS  logged metric keys (the base key, without its split dimensions)
           -> text. key_help() adds PREFIXES (families of keys such as
           parts_median.L_v:<stream>) and lets a game's declaration win:
           GameHooks.dash labels {glob: {..., "help": "..."}}.
  UI       page items -> text, ids "<view>.<item>" (common.* for columns
           that several views share). Views use them two ways: a payload's
           "help" dict is section(<view>) (server side), and the page looks
           an id up in the map /api/help serves (lib.js hx / tip / thx).
  LONG_OK  ids allowed past the length rule, each with its reason.

Torch-free; no game names (bgrl/ stays game-agnostic).
"""

from __future__ import annotations

import re
from fnmatch import fnmatchcase
from typing import Any, Mapping

MAX_SENTENCES = 2
MAX_CHARS = 250

# ---- metric keys -----------------------------------------------------------------------
METRICS: dict[str, str] = {
    # self-play round
    "games": "Self-play games finished this round. It should stay near the planned number; "
             "a drop means slow or failing actors.",
    "resolved_frac": "Share of self-play games that reached a real end instead of being cut off "
                     "at the move cap. Near 100% is healthy; a falling share means games stall or "
                     "loop.",
    "abandoned": "Games lost to an engine or agent error, each leaving a crash dump. It should "
                 "always be 0; the Run page's Replays card lists them.",
    "rows_usable": "Training rows this round produced for the learner (learner seats, after "
                   "the row cap). It should reach the round's row target.",
    "rows_eligible": "Learner rows this round before the row cap. Much more than usable rows "
                     "means games hit the cap, set per game or per seat.",
    "rows_truncated": "Rows from games cut off at the move cap, whose outcome is unknown. A "
                      "growing number means games stall.",
    "rows_other": "Rows from non-learner seats (bots or older policies) that the learner may "
                  "also train on. They never count towards the row target.",
    "steps_logged": "Decisions written to the round's game logs. It grows with games and game "
                    "length.",
    "decisions_per_turn.max": "Most decisions one seat made in a single turn this round. A jump "
                              "can mean a turn that never ends.",
    "decisions_per_turn.p99": "99th percentile of decisions per turn. A slow rise can mean the "
                              "policy learned to stall inside its turn.",
    "action_mix": "Share of all decisions made by each policy head. A head whose share collapses "
                  "to 0 has stopped being used.",
    "entropy_norm": "Policy entropy per phase divided by its maximum (log of the legal move "
                    "count): 1 is uniform, 0 is one fixed move. It should fall slowly; a sudden "
                    "drop to near 0 means the phase collapsed.",
    "per_phase.decisions_frac": "Share of all decisions that fall in each game phase.",
    "per_phase.legal_mean": "Mean number of legal moves per decision in each phase. Large values "
                            "make a phase hard to learn.",
    "per_phase.encode_ms": "Mean time to encode one state for the network, per phase, in ms.",
    "per_phase.apply_ms": "Mean time for the game engine to apply one move, per phase, in ms.",
    "per_phase.cells_ms": "Mean time to list the legal moves of one state, per phase, in ms.",
    "behavior_prob.mean": "Mean probability the playing policy gave the move it chose. Near 1 "
                          "means almost no exploration.",
    "behavior_prob.p05": "5th percentile of the chosen move's probability. Very small values are "
                         "rare exploratory moves that can destabilise off-policy training.",
    "behavior_prob.p95": "95th percentile of the chosen move's probability.",
    "per_family.games": "Games per spec family (a named group of game settings in the run file's "
                        "spec mixture).",
    "per_family.rows": "Training rows per spec family.",
    "per_family.median_len": "Median game length per spec family, in logged decisions. A steady "
                             "rise can mean stalling; a sudden drop, early resignations.",
    "per_family.p10_len": "10th percentile of game length per spec family, in logged decisions: "
                          "how short the short games are.",
    "per_family.p90_len": "90th percentile of game length per spec family, in logged decisions. A "
                          "rise with a steady median means some games drag on.",
    "per_family.tie_frac": "Share of finished games per spec family whose best result was shared "
                           "by two or more players. Not logged for cooperative games.",
    "per_family.resolved": "Share of games per spec family that reached a real end.",
    "per_entry.games": "Games per seating entry (who sits at the table: all learners, or a "
                       "learner among bots).",
    "per_entry.rows": "Training rows per seating entry.",
    "per_entry.result_mean": "Mean result of the learner seats per seating entry, 0 to 1. Against "
                             "bots it should rise over training.",
    "per_entry.margin_mean": "Mean score margin of the learner seats per seating entry. Against "
                             "bots it should rise with strength.",
    "per_entry.decisions_mean": "Mean decisions per game per seating entry. A fall against bots "
                                "can mean the policy retreats into passing.",
    "per_other_agent.games": "Games against each non-learner agent (bot or older checkpoint).",
    "per_other_agent.rows": "Training rows from games against each non-learner agent.",
    "per_other_agent.result_mean": "Learner's mean result against each non-learner agent, 0 to "
                                   "1. It should rise; 0.5 means even.",
    "per_other_agent.margin_mean": "Learner's mean score margin against each non-learner agent.",
    "per_other_agent.decisions_mean": "Mean decisions per game against each non-learner agent.",
    "per_role.result_mean": "Learner's mean result per game role (side) in self-play, 0 to 1. "
                            "In an asymmetric game it shows how balanced the sides are.",
    "per_role.games": "Learner seats per game role in finished games.",
    "mixture": "Weight of each spec family in this round's game mix.",
    "seating": "Weight of each seating entry (learners only, or learners with bots) in this "
               "round.",
    "pairs.groups": "Groups of paired games (the same deal played from every seat) started this "
                    "round.",
    "pairs.complete": "Paired groups whose games all finished. Pairing cancels luck only when "
                      "the group is complete.",
    "pairs.incomplete": "Paired groups cut short by a crash or the round end. It should stay "
                        "small.",
    "minutes": "Wall minutes the self-play round took.",
    "steady_s": "Seconds of the round after the actors warmed up, used for the throughput rate.",
    "target_rows": "Training rows the round aims to produce (learner steps × batch size × "
                   "margin).",
    "min_games": "Fewest games a round plays even when the row target is met early.",
    "issued": "Games handed to actors this round, finished or not.",
    "surplus": "Finished games beyond what the round needed, kept for the next round.",
    "actors": "Self-play worker processes.",
    "k": "Games each actor plays at once, so the inference server gets full batches.",
    # inference server and bots
    "perf.server.reqs": "Requests the inference server received this round (one per actor "
                        "batch).",
    "perf.server.items": "States the inference server evaluated this round.",
    "perf.server.forwards": "Network forward passes the inference server ran this round.",
    "perf.server.reps": "Replies the inference server sent back to actors.",
    "perf.server.passes": "Times the server's loop ran. Many passes with few forwards means it "
                          "waited idle.",
    "perf.server.fill": "Forward passes per batch-size bucket (powers of 2). Mostly small buckets "
                        "mean the GPU runs half empty.",
    "perf.server.errs": "Inference requests that failed. It should be 0.",
    "perf.server.dropped": "Queued states dropped because their actor exited. It should be 0 "
                           "outside shutdown.",
    "perf.server.actors_gone": "Actors that disconnected from the inference server. It should be "
                               "0 outside shutdown.",
    "perf.server.pending": "Requests still waiting for a reply when the round ended.",
    "perf.server.queued": "States still queued for a forward pass when the round ended.",
    "perf.bots.calls": "Moves the scripted bots chose this round.",
    "perf.bots.mean_ms": "Mean time a scripted bot takes per move, in ms.",
    "perf.bots.p99_ms": "99th percentile of a scripted bot's time per move, in ms. Slow bots slow "
                        "the whole round.",
    # learner: sampling plan
    "plan.rung": "Step of the data-shortfall ladder the learner took (0 means enough fresh "
                 "rows). Higher steps admit truncated games, sample with replacement or widen the "
                 "window; it should be 0.",
    "plan.cap": "Most learner rows one game may give to an epoch, or one seat of a game when "
                "the cap counts per seat.",
    "plan.games_drawn": "Games the epoch drew rows from. Fewer games means fewer independent "
                        "outcomes to learn from, even with the same number of rows.",
    "plan.eligible_rows": "Learner rows in the admitted games before any cap.",
    "plan.discarded_frac": "Share of the eligible learner rows the plan never drew because of "
                           "the caps. A high share means played decisions go unused; raise the "
                           "cap or count it per seat.",
    "plan.rows": "Rows the epoch's sampling plan drew.",
    "plan.shortfall": "Rows the plan wanted but could not find. It should be 0.",
    "plan.pool_games": "Games in the sampling window the plan looked at.",
    "plan.admitted_games": "Games the plan admitted (finished games, plus truncated ones on a "
                           "shortfall).",
    "plan.admit_truncated": "1 when the plan had to admit truncated games to fill the epoch.",
    "plan.with_replacement": "1 when the plan had to draw rows more than once to fill the epoch.",
    "plan.widened_window": "1 when the plan had to reach further back than the window to fill the "
                           "epoch.",
    "plan.window_shards_used": "Self-play shards (one per round) the epoch sampled from.",
    "derived.window_coverage.median": "Median share of each shard's rows the learner sampled. "
                                      "Near 1 means the window's data is used fully.",
    "derived.window_coverage.p10": "10th percentile of the share of each shard the learner "
                                   "sampled. Well above 0 is healthy; near 0 means some data was "
                                   "barely trained on.",
    "derived.window_coverage.p90": "90th percentile of the share of each shard the learner "
                                   "sampled.",
    "derived.window_coverage.overall": "Share of all eligible rows in the window that the epoch "
                                       "sampled.",
    "derived.window_coverage.per_family": "Share of the window's rows sampled, per spec family.",
    "derived.admitted_fraction": "Share of the window's games the plan admitted. A low share "
                                 "means many games were truncated.",
    "derived.lifetime_presentations_est": "Estimated times one row is trained on before it leaves "
                                          "the window. Much above a few risks overfitting old "
                                          "data.",
    "derived.value_presentations_per_seat_game": "Value-head rows trained per seat and game in "
                                                 "this epoch. High values mean the value head "
                                                 "reuses the same outcomes many times.",
    "derived.value_rows": "Rows that trained the value head this epoch.",
    "derived.median_logged_length": "Median game length in the window, in logged decisions, per "
                                    "spec family.",
    "derived.rows_by_family": "Sampled rows per spec family.",
    "derived.rows_by_phase": "Sampled rows per game phase.",
    "derived.rows_by_role": "Sampled rows from learner seats and from other seats.",
    "counters.rows": "Training rows the epoch built.",
    "counters.games_drawn": "Games the epoch drew rows from.",
    "counters.forwarded_games": "Games whose targets needed a fresh network pass.",
    "counters.forward_rows": "Rows re-evaluated by the network to build targets.",
    "counters.no_value_games": "Drawn games without a usable value target. It should be 0.",
    "counters.logged_games": "Games in the window with a usable log.",
    "counters.pool_games": "Distinct games the epoch's rows came from.",
    "counters.probe_rows": "States in the fixed probe set used for the KL measurements.",
    "metrics.balance.natural_rows": "Learner decisions of one kind (phase and chosen head) in the "
                                    "window, before any cap. Logged with balanced sampling on.",
    "metrics.balance.natural_share": "Share of this kind of decision among the learner decisions "
                                     "in the window: about what it would get without balanced "
                                     "sampling.",
    "metrics.balance.drawn_rows": "Rows of this kind of decision in the epoch's balanced draw, "
                                  "repeats included.",
    "metrics.balance.trained_rows": "Rows of this kind of decision in the batches the epoch "
                                    "trained on, repeats included.",
    "metrics.balance.trained_share": "Share of this kind of decision among the trained learner "
                                     "policy rows. Compare it with the natural share: rare kinds "
                                     "should be well above theirs.",
    "metrics.balance.weight_min": "Smallest importance weight of this kind's rows. Kinds drawn "
                                  "more often than natural have weights below 1.",
    "metrics.balance.weight_max": "Largest importance weight of this kind's rows. Values far "
                                  "above 5 let single rows dominate a batch: use a milder "
                                  "setting or a weight cap.",
    "metrics.balance.repeat": "Draws per distinct row of this kind. Near 1 is ideal; above "
                              "about 4 the epoch reuses the same few decisions and can overfit "
                              "them.",
    "metrics.trained_rows.by_family": "Rows trained per spec family.",
    "metrics.trained_rows.by_phase": "Rows trained per game phase.",
    "metrics.trained_rows.by_role": "Rows trained from learner seats and from other seats.",
    # learner: optimisation
    "steps": "Training steps (gradient updates) in this epoch.",
    "parts_median.loss": "Median total loss over the epoch. Its level means little; watch for "
                         "spikes and steady climbs.",
    "parts_median.L_pol": "Median policy loss over the epoch. Spikes can mean bad advantages or "
                          "stale rows.",
    "parts_median.n_all_illegal": "Training rows where every move of a head was masked illegal. "
                                  "It should be 0; anything else is an encoder or mask bug.",
    "parts_median.neurd_clip_frac": "Share of legal moves whose policy logit hit the NeuRD clip. "
                                    "A high share means the policy is pushed to the edge.",
    "parts_median.neurd_gate_frac": "Share of legal moves whose update was gated off because the "
                                    "logit was already at the clip.",
    "metrics.neurd.neurd_clip_frac": "Share of legal moves whose policy logit hit the NeuRD clip "
                                     "(mean over steps). A high share means the policy is pushed "
                                     "to the edge.",
    "metrics.neurd.neurd_gate_frac": "Share of legal moves whose update was gated off at the "
                                     "logit clip (mean over steps).",
    "grad_norm.median": "Median gradient norm over the epoch.",
    "grad_norm.p99": "99th percentile of the gradient norm over the epoch. Spikes well above its "
                     "usual level warn of unstable updates.",
    "grad_norm.sd": "Standard deviation of the gradient norm over the epoch.",
    "ratio.mean": "Mean importance ratio π/μ on trained rows (π the current policy, μ the "
                  "one that played). Near 1 is healthy.",
    "ratio.p95": "95th percentile of the importance ratio π/μ on trained rows. Near 1 is healthy; "
                 "a rise means the data is getting stale (off-policy).",
    "ratio.p05": "5th percentile of the importance ratio π/μ on trained rows. Near 0 means stale "
                 "or over-tempered rows the policy would no longer play.",
    "ratio.n": "Rows behind the importance-ratio statistics.",
    "metrics.probe_kl_end": "How far the policy moved in one epoch: KL divergence from its "
                            "start to its end on fixed probe states. Small and steady is "
                            "healthy; spikes mean big jumps.",
    "kl_stop.kl_target": "Trust region: an epoch stops early once the probe KL passes this "
                         "target. Health draws the probe KL as a multiple of it.",
    "metrics.ref_kl": "KL divergence from the policy to its magnet, the reference policy a "
                      "regulariser pulls towards. Small and steady is healthy.",
    "metrics.effective_lag": "Magnet KL divided by the KL to the previous checkpoint: how many "
                             "epochs of drift the magnet lags. About 1 means one epoch behind.",
    "metrics.entropy": "Normalised policy entropy per phase and head on the probe set: 1 is "
                       "uniform, 0 is one fixed move.",
    "metrics.tokens.token_std": "How different an item's tokens still are when the heads read "
                                "them, per entity set or grid: 0 means all tokens are the same "
                                "vector, so a pointer head cannot tell its options apart.",
    "metrics.tokens.token_std_in": "The same spread where the tokens enter the network. Low here "
                                   "means the options look alike in the input: not a collapse.",
    "metrics.tokens.token_std_distinct": "Token spread at the heads, only over items whose tokens "
                                         "entered distinct. Near 0 means the network collapsed "
                                         "them; the alarm token_std_min reads this.",
    "metrics.tokens.resid_rms": "Size of a token stream before its final norm. Growth by orders "
                                "of magnitude often comes with collapsed tokens.",
    "metrics.tokens.items": "Probe states with at least two tokens in the set.",
    "metrics.tokens.items_distinct": "Probe states whose tokens entered the network distinct.",
    "metrics.trunk.resid_rms": "Size of a token stream after this block of the network. It may "
                               "grow from block to block, but should level off over training.",
    "metrics.trunk.resid_growth": "Size of the stream after the last block divided by its size "
                                  "after the first.",
    "metrics.trunk.self_entropy": "How evenly a token attends within its own set: 1 is the same "
                                  "weight on everything, 0 is one token only.",
    "metrics.trunk.self_query_diff": "How much attention within the set differs between tokens. "
                                     "Near 0 every token reads the same mix, which makes them "
                                     "alike.",
    "metrics.trunk.bridge_entropy": "How evenly a token attends to the other sets and grids: 1 is "
                                    "the same weight on everything, 0 is one token only.",
    "metrics.trunk.bridge_query_diff": "How much attention to the other sets and grids differs "
                                       "between tokens. Near 0 every token reads the same mix.",
    "metrics.trunk.relation_entropy": "How evenly a token attends to the set it has a relation "
                                      "with: 1 is the same weight on everything, 0 is one token "
                                      "only.",
    "metrics.trunk.relation_query_diff": "How much attention to the related set differs between "
                                         "tokens. Near 0 every token reads the same mix.",
    "metrics.policy_width.logit_std": "Spread of the logits over the legal moves, mean over "
                                      "states. Near 0 the head cannot tell its moves apart.",
    "metrics.policy_width.n": "Probe states behind the policy-width numbers.",
    "metrics.policy_width.p_top": "Mean probability of the most likely move on the probe set, per "
                                  "phase, head and number of legal moves.",
    "metrics.policy_width.p_top_p90": "90th percentile of the most likely move's probability.",
    "metrics.policy_width.gate_top": "Share of states whose top move has reached the NeuRD "
                                     "threshold, where its logit is no longer raised directly. "
                                     "Not a cap, but it slows learning when many moves are "
                                     "legal: high with a low top probability is worth a test.",
    "metrics.policy_width.legal_median": "Median number of legal moves on the probe set.",
    "metrics.policy_width.legal_p90": "90th percentile of the number of legal moves.",
    "metrics.sign_agreement.agreement": "Share of moves whose advantage sign agrees between two "
                                        "random halves of the data. Near 0.5 means the policy "
                                        "gradient is mostly noise.",
    "metrics.sign_agreement.groups": "Move groups compared by the sign-agreement test.",
    "metrics.sign_agreement.rows": "Rows behind the sign-agreement test.",
    "timing.plan_s": "Seconds the epoch spent planning which rows to draw.",
    "timing.targets_s": "Seconds the epoch spent building advantage and value targets.",
    "timing.probe_setup_s": "Seconds the epoch spent setting up the probe set.",
    "timing.train_s": "Seconds of gradient steps in the epoch.",
    "timing.end_metrics_s": "Seconds the epoch spent on end-of-epoch measurements.",
    # value head
    "held_out.win.brier": "Brier score of the win head on held-out rows: mean squared error of "
                          "the predicted win chance. Lower is better.",
    "held_out.win.bss": "Brier skill score of the win head on held-out rows: 0 is no better than "
                        "the base rate, 1 is perfect. Above 0 and rising is healthy.",
    "held_out.win.bss_by_decile": "Brier skill score of the win head per tenth of the game "
                                  "(0 is the first tenth). Late tenths should be high; early "
                                  "ones near 0 are normal.",
    "held_out.win.n": "Held-out rows behind the win-head scores.",
    "held_out.margin.explained_variance": "Explained variance of the margin head on held-out "
                                          "rows: 0 is no better than the mean, 1 is perfect. "
                                          "Above 0 and rising is healthy.",
    "held_out.margin.n": "Held-out rows behind the margin-head score.",
    # held_out.<stream>.<metric> of any stream (key_help drops the stream)
    "held_out.bias": "Mean value prediction minus the actual outcome on held-out rows. Near 0 is "
                     "healthy; a steady offset means the value head is over- or under-confident.",
    "held_out.bias_by_n": "Mean value prediction minus the actual outcome per table size. "
                          "Opposite signs mean the head mixes up the base rates of the sizes.",
    "held_out.bias_by_role": "Mean value prediction minus the actual outcome per game role. "
                             "Opposite signs mean the head misjudges the balance between roles.",
    "held_out.bss_stratified": "Brier skill score against the mean outcome of the same table "
                               "size and role: 0 means the head knows no more than that base "
                               "rate. With mixed table sizes, trust it over the pooled score.",
    "held_out.groups_skipped": "Table size and role groups with fewer than 2 held-out games, "
                               "left out of the stratified score. It should be 0.",
    "held_out.calibration.v": "Mean predicted chance per forecast bin (10 equal bins from 0 to "
                              "1) on held-out rows.",
    "held_out.calibration.y": "Observed outcome rate per forecast bin on held-out rows. Close to "
                              "the bin's mean prediction is well calibrated.",
    "held_out.calibration.n": "Held-out rows per forecast bin. Bins with few rows are noisy.",
}

# key prefix -> text, for families of keys whose last part names a stream,
# reference or game-defined metric (first match wins)
PREFIXES: tuple[tuple[str, str], ...] = (
    ("parts_median.L_v:", "Median value loss of one value stream (win, margin, ...) over the "
                          "epoch. A sudden climb means the outcomes changed faster than the head."),
    ("parts_median.L_ref:", "Median loss of the regulariser that pulls the policy towards one "
                            "reference policy."),
    ("parts_median.L_ref", "Median loss of the regulariser that pulls the policy towards its "
                           "reference policies."),
    ("parts_median.kl:", "Median KL divergence from the policy to one reference policy over the "
                         "epoch."),
    ("parts_median.L_aux:", "Median loss of one auxiliary prediction head the game declared."),
    ("parts_median.", "Median of one part of the training loss over the epoch."),
    ("adv_scales.", "Factor that rescaled one stream's advantages to a common size this epoch. "
                    "Large swings mean that stream's returns changed scale."),
    ("derived.shaping.k_shape", "Strength of the reward shaping this epoch, for all streams or "
                                "for one. 0 means off."),
    ("derived.shaping.share.", "Share of one stream's advantage that the reward shaping moved. "
                               "It should fall to 0 as the shaping is annealed."),
    ("held_out.", "A value-head score on held-out rows (rows the learner never trained on)."),
    ("timing.", "Seconds one part of the training epoch took."),
    ("perf.", "A self-play throughput counter."),
    ("game_diag.", "A game-specific measurement from the game's own round summary. The game can "
                   "describe it in its dashboard declaration."),
)

# ---- page items ------------------------------------------------------------------------
UI: dict[str, str] = {
    # shared columns and words
    "common.n": "Table size N: the number of players at the table.",
    "common.step": "Training step: gradient updates the learner had made at that point.",
    "common.cycle": "Cycle: one self-play round followed by one training epoch.",
    "common.games": "Games behind the number. Few games means a wide confidence interval.",
    "common.ci95": "95% confidence interval: the range the true value lies in with 95% "
                   "confidence.",
    "common.elo": "Elo rating on this table's scale; 100 points apart means the higher one wins "
                  "about 64% of two-player games.",
    "common.rank": "Position by Elo on this scale, 1 = best.",
    "common.checkpoint": "A saved snapshot of the policy, named by its training step and cycle.",
    "common.design": "How the evaluation seats the learner: one learner among bots, or one bot "
                     "among learners.",
    "common.trend": "Direction of the recent trend; an arrow only when its confidence interval "
                    "excludes 0.",
    "common.drawdown": "Down from peak: the median of the last 3 cycles is more than 3 standard "
                       "errors below the series' best. The policy may have got worse.",
    "common.fit":"State of the rating fit: up to date, fitting, stale (new games since) or "
                  "failed.",
    "runbar.label": "The runs this page shows: click a run to add or remove it. Pages that show "
                    "one run mark it ◉; the other selected runs stay as greyed context.",
    # Runs
    "runs.recent": "The runs with the newest activity (an event or a log write).",
    "runs.all": "Every run in this game package. Click a row to open the run; tick 2 to 4 runs "
                "to compare them.",
    "runs.card.strength": "Newest fair-share score per table size N with its 95% CI: 1.0 is a "
                          "fair share, higher is stronger. An arrow marks a significant recent "
                          "trend.",
    "runs.card.stability": "Instability ratio of the headline score: about 1 means its changes "
                           "between cycles are measurement noise; well above 1 means the policy "
                           "itself swings.",
    "runs.card.return_ratio": "Policy distance to two checkpoints back divided by the distance "
                              "to the previous one. Below 1 the policy returns to where it was "
                              "(cycling); about 1 or more is steady drift.",
    "runs.card.alarms": "Active alarm episodes: filled marks are new, hollow ones chronic "
                        "(long-standing and soft). Chronic soft alarms never turn a run red.",
    "runs.card.gpu": "Peak shared GPU memory (system RAM used as GPU memory) in the latest "
                     "cycle. Above about 200 MB the run spills out of video memory and slows "
                     "down.",
    "runs.card.since": "What changed since you last pressed Mark seen: new cycles, checkpoints "
                       "and alarms.",
    "runs.design.learner_vs_bots": "Score of one learner seat among bot seats: 1.0 is a fair "
                                   "share at any table size, higher is stronger.",
    "runs.design.bot_vs_learners": "Score of the learner seats with one bot at the table: 1.0 is "
                                   "a fair share against it, higher is stronger.",
    "runs.col.run": "The run's name; click it to open the run, tick the box to compare it.",
    "runs.col.games": "Self-play games the run has finished so far.",
    "runs.toggle.variations": "Add one column per configuration value that differs between the "
                              "listed runs.",
    "runs.toggle.lineage": "Add a column naming the run each run was forked from.",
    "runs.col.update": "Time since the run last logged an event or wrote to a log.",
    "runs.col.strength": "Headline strength score with its 95% CI, a trend arrow when the recent "
                         "trend is significant, and a sparkline of recent values.",
    "runs.col.alarms": "Active alarm episodes; hover or focus the cell for each alarm.",
    "runs.col.gpu": "Peak shared GPU memory per cycle; red means the run spilled out of video "
                    "memory into system RAM.",
    "runs.col.notes": "Data-quality notes about the run's logs; open the chip for each note and "
                      "its fix.",
    "runs.col.tags": "Tags from the run file, for grouping and filtering.",
    "runs.col.seed_group": "Runs with the same configuration apart from the random seed.",
    "runs.col.parent": "The run this run was forked from.",
    "runs.col.facet": "A configuration value that differs between runs; * means it changed after "
                      "the run started.",
    # Run page
    "run.health": "One cell per Health area with its status and its worst fact. Click a cell to "
                  "open that area on the Health page.",
    "run.strength": "Fair-share scores per table size N and design: 1.0 is a fair share, higher "
                    "is stronger. The Elo uses this run's own scale, so never compare it across "
                    "runs.",
    "run.alarms": "Active alarm episodes with a hint on what to check. Chronic soft alarms never "
                  "turn the run red.",
    "run.checkpoints": "The newest checkpoints of the run; pruned ones are listed but their "
                       "weights are gone.",
    "run.since": "What changed since you last pressed Mark seen, and data-quality warnings about "
                 "the run's logs.",
    "run.events": "One mark per lifecycle event: config change, fork, rollback, resume or "
                  "failure. Hover a mark for what changed; List names every event.",
    "run.escalation": "An alarm escalates when its latest value is more than 3 robust standard "
                      "deviations beyond its earlier values in 2 of the last 3 cycles.",
    "run.ckpt.hash":"Short hash of the checkpoint's weights; equal hashes mean identical "
                     "weights.",
    "run.ckpt.present": "Whether the checkpoint's weights are still on disk; pruned ones cannot "
                        "be loaded.",
    "run.ckpt.created": "When the checkpoint was written, in local time.",
    "run.ckpt.elo": "The checkpoint's Elo in the run's latest refit, with its 95% CI. Only "
                    "comparable within this run.",
    "run.notes": "Your notes on this run, a checkpoint or a cycle, each linked to the page it "
                 "was written on. Edits and deletes keep the old version in the notes file.",
    "run.replays": "Games that crashed or were cut off at the move cap, with a command to draw "
                   "each one frame by frame (CPU).",
    # Health
    "health.about": "Each cell is one area of one run: its status and its worst fact. Click a "
                    "cell or a column head to see that area's charts below.",
    "health.col.run": "One row per selected run; each cell is that run's status in one area.",
    "health.collapsed": "Every series of this area stays within bounds and is steady, so the "
                        "area shows one line with sparklines instead of charts.",
    "health.glossary":"Short definitions of the abbreviations the Health titles use.",
    "health.ratio_axis": "How the ratio panels draw y: log (default, as their limit is a "
                         "ratio), linear, or linear clipped at the 99th percentile.",
    "health.area.strength": "Strength against fixed bots, from the mini-evaluations after each "
                            "cycle. Fair-share scores near or above 1.0 and rising are healthy.",
    "health.area.data": "Whether self-play produces enough clean games: finished games, "
                        "truncation, sampling coverage, game length, ties and seat balance.",
    "health.area.learner": "Whether training updates stay controlled: KL per epoch, importance "
                           "ratios, advantage quality and distance to the magnet policy.",
    "health.area.value": "How well the value head predicts outcomes on held-out rows. Skill "
                         "scores above 0 and rising are healthy.",
    "health.area.policy": "How the policy behaves: entropy per phase, how much its move mix "
                          "changes, retreat into passive moves, and its score against the "
                          "previous checkpoint.",
    "health.area.system": "Throughput and resources: games per minute, inference batch size, "
                          "data reuse, GPU memory and time per stage.",
    "health.area.more": "Further learner detail: loss parts, gradient norm and time per phase.",
    "health.sub.anchor_vs_bot": "Fair share of the learner seats with the strongest bot at the "
                                "table: 1.0 holds even, higher is stronger.",
    "health.sub.anchor_among_bots": "Fair share of one learner seat among bots: 1.0 is a fair "
                                    "share, higher is stronger.",
    "health.sub.resolved": "Share of self-play games that reached a real end. Near 100% is "
                           "healthy; the band marks the alarm level.",
    "health.sub.truncated": "Share of games cut off at the move cap, per table size. It should "
                            "stay near 0.",
    "health.sub.coverage_p10": "10th percentile of the share of each shard the learner sampled. "
                               "Near 0 means some data was barely trained on.",
    "health.sub.rung": "Step of the data-shortfall ladder the learner took; 0 means enough fresh "
                       "rows.",
    "health.sub.game_length": "Median game length per table size, in logged decisions. A steady "
                              "rise can mean stalling.",
    "health.sub.length_spread": "90th over 10th percentile of game length per table size. A "
                                "growing spread means some games drag on.",
    "health.sub.ties": "Share of finished games that ended in a tie, per table size. A rise can "
                       "mean the policy settles for draws.",
    "health.sub.seat_share": "Wins per seat times N, from the game's declared per-seat keys: 1 "
                             "is fair. A seat far from 1 points to a seating advantage.",
    "health.sub.role_share": "Self-play wins per game role times N: 1 is an equal share. In an "
                             "asymmetric game it measures side balance.",
    "health.sub.probe_kl": "KL per epoch on the probe states as a multiple of the trust-region "
                           "target. Below 1 is healthy; often above 1 means the updates are too "
                           "large.",
    "health.sub.ratio_p95": "95th percentile of the importance ratio π/μ on trained rows. Near 1 "
                            "is healthy; a rise means the data is getting stale.",
    "health.sub.ratio_p05": "5th percentile of the importance ratio π/μ. Near 0 means stale or "
                            "over-tempered rows the policy would no longer play.",
    "health.sub.sign_agreement": "Share of moves whose advantage sign agrees between two halves "
                                 "of the data. Near 0.5 means the policy gradient is mostly "
                                 "noise.",
    "health.sub.token_std": "How different the tokens of the worst entity set or grid still are "
                            "when the heads read them. Near 0 means the network made them all "
                            "alike; the alarm names the set.",
    "health.sub.magnet_kl": "KL divergence from the policy to its magnet (the reference policy "
                            "the regulariser pulls towards). Small and steady is healthy.",
    "health.sub.effective_lag": "How many epochs of drift the magnet trails the policy. About 1 "
                                "means one epoch behind.",
    "health.sub.bss": "Brier skill score of the win prediction on held-out rows: 0 is no better "
                      "than the base rate, 1 is perfect. Above 0 and rising is healthy.",
    "health.sub.bss_early_late": "Brier skill score early versus late in the game. Late should be "
                                 "high; early near 0 is normal.",
    "health.sub.ev": "Explained variance of real-valued predictions (such as the margin) on "
                     "held-out rows. Above 0 and rising is healthy.",
    "health.sub.value_bias": "Mean prediction minus the actual outcome on held-out rows. Near 0 "
                             "is healthy; a steady offset means over- or under-confidence.",
    "health.sub.entropy": "Policy entropy per phase divided by its maximum: 1 is uniform, 0 one "
                          "fixed move. It should fall slowly; a sudden drop to near 0 is "
                          "collapse.",
    "health.sub.action_tv": "How much the mix of moves changed since the previous cycle (total "
                            "variation, 0 to 1). Steady small values are healthy; large swings "
                            "mean the policy jumps.",
    "health.sub.passive": "Share of decisions that are the moves the game declared passive "
                          "(pass, stop). A steady rise means the policy retreats into doing "
                          "nothing.",
    "health.sub.entry_decisions": "Mean decisions per game per seating entry. A fall against "
                                  "bots can mean the policy retreats into passing.",
    "health.sub.entry_margin": "Mean score margin per game per seating entry. Against bots it "
                               "should rise.",
    "health.sub.vs_prev": "Score of the newest checkpoint against the previous one: 1.0 means as "
                          "strong. Below 1 for several evaluations in a row means the run is "
                          "getting worse.",
    "health.sub.games_per_min": "Self-play games per minute, over the round and over the whole "
                                "cycle. A drop means something slowed down.",
    "health.sub.batch": "Mean states per network forward pass on the inference server. Small "
                        "batches mean the GPU runs half empty.",
    "health.sub.reuse": "Value-head rows trained per seat and game. High values mean the value "
                        "head reuses the same outcomes many times.",
    "health.sub.gpu_dedicated": "Most video memory the run used per cycle.",
    "health.sub.gpu_shared": "Most shared GPU memory (system RAM) the run used per cycle. Above "
                             "about 200 MB the run spills out of video memory and slows down.",
    "health.sub.loss_parts": "Median of each part of the training loss over the epoch. Watch for "
                             "spikes and steady climbs, not the level.",
    "health.sub.grad_norm": "99th percentile of the gradient norm per epoch. Spikes well above "
                            "its usual level warn of unstable updates.",
    "health.sub.phase_ms": "Time per decision spent encoding, applying moves and listing legal "
                           "moves, per phase, in ms.",
    "health.extra.value_reliability": "Predicted win chance against how often those positions "
                                      "were won, in 10 bins. Points on the diagonal mean "
                                      "well-calibrated predictions.",
    "health.extra.stage_time": "Minutes from one epoch's end to the next: self-play, training, "
                               "the evaluation and dashboard stages in between, and the rest "
                               "(start-up). Runs without logged stage times count those two "
                               "under other.",
    "health.extra.roles": "Self-play win share times N per game role and cycle, as a heatmap: 1 "
                          "is an equal share.",
    # Strength
    "strength.elo_mode": "Latest refit rates every checkpoint on today's scale; As estimated "
                         "then shows what each evaluation reported at the time.",
    "strength.elo_refit": "Every checkpoint re-rated by the latest evaluation fit, so all points "
                          "share one scale. Each run has its own scale: compare runs on the "
                          "anchor scores instead.",
    "strength.elo_asof": "Each evaluation's newest checkpoint as rated at the time. Old points "
                         "are not on today's scale; use it to see what the run reported then.",
    "strength.anchors": "Fair-share score against each bot per table size N: 1.0 is a fair "
                        "share, higher is stronger. The dashed line is the highest possible "
                        "score.",
    "strength.col.anchor": "The bot the checkpoint was scored against, and the table size N.",
    "strength.col.now": "Newest score with its 95% CI.",
    "strength.col.recent_trend": "Trend over the last 10 cycles (or 25% of steps), with an "
                                 "arrow only when significant; the whole-run trend follows. "
                                 "\"Down from peak\" means well below its best.",
    "strength.col.instability": "Changes between cycles in units of measurement noise: about 1 "
                                "is noise, well above 1 means the policy itself moves.",
    "strength.roles": "Score of one game role (side) against a bot, per table size. The dotted "
                      "line is that role's fair share in self-play, as sides need not be "
                      "equal.",
    "strength.col.role": "Game role, bot and table size N of the row.",
    "strength.col.fair": "The role's fair share: its self-play share × N, or 1.0 when no per-role "
                         "self-play is logged.",
    "strength.context_gap": "Score of N-1 learner copies against the strongest bot minus the "
                            "score of one learner among bots. A gap that grows while the second "
                            "score falls means copies help each other rather than getting "
                            "stronger.",
    "strength.vs_prev": "Score of the newest checkpoint against the previous one. As strong is "
                        "1.0 on a fair-share panel (below 1 for 3 or more evaluations in a row is "
                        "flagged) and 0.5 on a 2-seat or rank-score panel.",
    "strength.vs_prev_rank": "How often a seat of the newest checkpoint finishes ahead of the "
                             "previous one's at tables of 3 or more, a tie counting half: 0.5 "
                             "is even, higher is stronger. It uses every finishing place, so it "
                             "is not a win rate.",
    "strength.coop": "Mean return of the newest checkpoint per evaluation, for cooperative "
                     "games. Higher is better.",
    "strength.pooled": "The evaluation Elo is fitted over all table sizes together. The anchor "
                       "scores below and the Elo lines of the cycle report are per table size.",
    "strength.dots": "Each dot is one checkpoint's estimate with its error bar; the line is a "
                     "rolling median and the band the spread across checkpoints. Nothing is "
                     "smoothed.",
    # Pick checkpoint
    "pick.scale": "The rating scale to rank on: the run's own evaluation refit, or a study or "
                  "pool that played its checkpoints.",
    "pick.table": "The run's checkpoints on one scale and table size, best first, each with "
                  "its Elo and 95% CI. Checkpoints in the shaded tied block cannot be told apart "
                  "by the data; open dots can no longer be loaded.",
    "pick.col.p_best": "Share of bootstrap resamples in which this checkpoint has the run's "
                       "highest Elo. It sums to 1; use it when confidence intervals overlap.",
    "pick.col.tied": "Its 95% CI reaches the lower end of #1's, so the data cannot order them.",
    "pick.col.vs_bot": "Finished-ahead score against this bot over shared games: 1 ahead every "
                       "time, 0.5 level, 0 behind.",
    "pick.col.archive": "The checkpoint's weights hash, or why it can no longer be loaded.",
    "pick.col.gallery": "Link to the checkpoint in the Gallery, once it has gallery results.",
    "pick.confirm": "The top of many noisy estimates is biased upward (the winner's curse). "
                    "Copy these commands to replay the candidates on fresh games; the dashboard "
                    "never runs them.",
    "pick.rollback": "Where to roll back to if the run went wrong: the peak before a drop, a "
                     "significant downward trend or an alarm. Restarts and forks give no "
                     "candidate.",
    "pick.col.why": "Why this checkpoint is a rollback candidate.",
    "pick.caterpillar": "Every checkpoint on this scale, best first: a dot at its Elo with its "
                        "95% CI. The shaded block holds the checkpoints tied with #1; open dots "
                        "can no longer be loaded.",
    # Compare
    "compare.differs": "Every configuration value that differs between the runs, then lineage, "
                       "code versions and descriptions. Runs that differ only in seed form a "
                       "seed group.",
    "compare.verdict": "Strength of the row run minus the column run, by the best comparison "
                       "available: head to head, through shared bots, or none across different "
                       "rules. Bold differences are significant; click a cell for details.",
    "compare.glyphs": "⇄ head to head: the runs' checkpoints can play each other, so a study "
                      "that rated both decides. ◇ through shared bots: same rules but another "
                      "network, so their scores against the same bots are compared. ∅ different "
                      "rules: strength is not comparable. ≈ replicates (same configuration).",
    "compare.anchor": "Fair-share score of each run against a bot at the matched step (the "
                      "shorter run's last), per table size and design. The difference is first "
                      "run minus second, with a 95% CI.",
    "compare.corner":"Each cell is the row run minus the column run.",
    "compare.h2h": "Elo difference from the studies that rated both runs, per table size. "
                   "Best vs best is inflated by luck; the latest median is steadier.",
    "compare.col.study": "The study or pool the numbers come from.",
    "compare.col.best": "Elo of each run's best checkpoint, first run minus second. Picking two "
                        "maxima inflates it.",
    "compare.col.latest": "Median Elo of each run's last 3 checkpoints, first minus second.",
    "compare.col.context": "Whether one run's score against the other depends on who else sits "
                           "at the table (chi-square test, q adjusted for many pairs).",
    "compare.col.anchor": "The bot both runs were scored against.",
    "compare.col.diff": "First run minus second at the matched step, with a 95% CI. Bold when it "
                        "excludes 0.",
    "compare.matched": "Each Health metric at an equal training budget B (the shorter run's). "
                       "These differences describe; they are not significance tests.",
    "compare.budget": "What counts as an equal budget: training steps, self-play games or wall "
                      "hours.",
    "compare.col.metric": "A Health metric and its area.",
    "compare.col.at_b": "Median of the last 5 cycles at or before budget B, with their spread "
                        "(interquartile range).",
    "compare.col.value_b": "The single cycle's value at budget B.",
    "compare.col.best_b": "Highest 5-cycle rolling median up to B; for a lower-is-better metric "
                          "read it as the worst.",
    "compare.col.delta": "This run's median minus the first run's.",
    "compare.col.latest_value": "The run's newest value, whatever its budget.",
    "compare.multiples": "The Health charts of these runs on one step axis, folded until opened. "
                         "Use the tables above for the comparison.",
    # Cycling
    "cycling.about": "Looks for strength that zigzags between cycles (negative lag-1), the sign of policies "
                     "chasing each other's best responses. Statistics come from the logged "
                     "cycles; no jobs needed.",
    "cycling.ranking": "Every logged series of the run, ranked by swing. Findings come first; "
                       "series that look like noise are folded below.",
    "cycling.col.series": "The logged series (a game measurement or an anchor score).",
    "cycling.col.n": "Cycles in the series.",
    "cycling.col.lag1": "Lag-1 autocorrelation: below 0 the series zigzags cycle to cycle, near 0 "
                        "is noise, above 0 is slow drift.",
    "cycling.volatility": "Volatility index: SD divided by |lag-1|, negative when lag-1 is. It "
                          "blows up as lag-1 nears 0, so the ranking uses swing instead.",
    "cycling.col.ci":"95% confidence interval of the lag-1 autocorrelation (block bootstrap).",
    "cycling.col.q": "Lag-1 p-value adjusted for testing many series (Benjamini-Hochberg). A "
                     "finding needs q below 0.1.",
    "cycling.col.reading": "What the statistics say: oscillating, drifting, or noise; a ? means "
                           "suggestive but not significant.",
    "cycling.col.swing": "Relative size of the swings that revert (relative SD × −lag-1). Larger "
                         "means stronger oscillation.",
    "cycling.col.range": "Smallest and largest value of the series.",
    "cycling.col.recent": "The series over the latest cycles.",
    "cycling.anchors": "Instability of each anchor score: its changes between cycles in units of "
                       "measurement noise. About 1 is noise; well above 1 means the policy moves.",
    "cycling.col.instability": "Changes between cycles in units of measurement noise; the tick "
                               "marks 1 (noise) and the bar is full at 8.",
    "cycling.col.turns": "How often the score moved significantly and then moved back.",
    "cycling.lookback": "Scores of the newest checkpoint against its own earlier checkpoints.",
    "cycling.coverage": "Probe records are each checkpoint's policy on a fixed set of logged "
                        "states. The job computes missing ones on the CPU in the background.",
    "cycling.recurrence": "Policy distance between every two checkpoints on the probe states. "
                          "Drift shows as a smooth gradient; cycling as bands or a checkerboard.",
    "cycling.metric": "TV is total variation, 0 (same policy) to 1 (disjoint), symmetric. KL is "
                      "the KL divergence of the row from the column, in nats, not symmetric.",
    "cycling.return_ratio": "Distance to two checkpoints back divided by the distance to the "
                            "previous one. Below 1 the policy returns (cycling); 1 or above it "
                            "keeps moving away.",
    "cycling.probe_charts": "Recurrence matrix and return ratio from the probe records, once "
                            "they are computed.",
    "cycling.contested": "The probe states the last checkpoints disagree on most: what an "
                         "oscillation is about. Freeze them as a set for the Gallery.",
    "cycling.phase": "Measure the distances on the states of one game phase only, or on all "
                     "states.",
    "cycling.col.phase":"The game phase of the state.",
    "cycling.col.max_tv": "Largest policy difference (total variation) between any two of the "
                          "checkpoints on this state.",
    "cycling.col.between": "The two checkpoints that differ most on this state.",
    "cycling.col.logged_at": "The game log the state was taken from.",
    "cycling.col.family": "The spec family of the game the state came from.",
    "cycling.crossplay": "A round robin of the run's last checkpoints against each other. The "
                         "matrix and its rock-paper-scissors audit are on the study's page.",
    "cycling.reading_scale": "Readings from weakest to strongest evidence of oscillation.",
    # Studies
    "studies.pools": "A pool rates many studies as one ladder, counting each game once. Define "
                     "pools in the dashboard settings file.",
    "studies.col.pool": "The pool's name.",
    "studies.col.studies": "Studies the pool includes.",
    "studies.col.size": "Games and entrants in the pool.",
    "studies.col.include": "Name patterns of the studies the pool takes in, minus those it leaves "
                           "out.",
    "studies.list": "Every tournament the dashboard found, from evaluation folders and each run's "
                    "own evaluations. Click one to rate it.",
    "studies.col.study": "The study: one tournament folder of rated games.",
    "studies.col.root": "Where the study lives: an evaluation folder or a run.",
    "studies.col.games": "Distinct games in the study's fit (– before a fit).",
    "studies.col.modified": "When the study's games last changed, in local time.",
    "studies.col.kind": "A typed study (a special kind of tournament) is rated on its own, never "
                        "pooled.",
    "studies.provenance": "What this fit read: every study folder, how many rows it held and how "
                          "many were new games.",
    "studies.col.status": "Whether the fit used the folder's games or skipped them.",
    "studies.col.rows": "Game rows in the folder.",
    "studies.col.unique": "Rows that were new games, not copies of games already counted.",
    "studies.col.dropped": "Rows left out (duplicates or unreadable).",
    "studies.health": "Per-seat scores with rotated seating: every seat should read 0.5 within "
                      "its CI. In an asymmetric game with fixed roles they show side balance "
                      "instead.",
    "studies.col.seat": "Seat position at the table (or its fixed role).",
    "studies.col.score": "Mean finished-ahead score of the seat: 1 ahead of everyone, 0.5 fair.",
    "studies.col.role": "Game role (side).",
    "studies.col.entrant": "A player in the study: a checkpoint or a bot.",
    "studies.col.mean": "Mean primary return of the entrant in this role.",
    "studies.ratings": "Elo of every entrant on this study's own scale, with the anchor at 0. A > "
                       "or < marks an entrant that never lost or never won, so its Elo is only a "
                       "bound.",
    "studies.col.d_elo": "Change in Elo from the run's previous checkpoint in the study.",
    "studies.col.d_se": "That change in standard errors; beyond ±1.96 is a significant shift.",
    "studies.vs_step": "Each run's checkpoints on the study's scale by training step, with 95% "
                       "CIs; bots are the labelled lines.",
    "studies.pairwise": "Row entrant's finished-ahead score against the column entrant (1 ahead, "
                        "0.5 level). Cells marked x never met; they show the fit's prediction.",
    "studies.context": "A's score against B split by who else sat at the table. Many pairs that "
                       "differ by table mean strength is not one number here.",
    "studies.col.a": "First entrant of the pair.",
    "studies.col.b": "Second entrant of the pair.",
    "studies.col.score_ab": "A's mean finished-ahead score against B.",
    "studies.col.p": "Chi-square p-value: does A's score depend on the other players?",
    "studies.col.q": "The p-value adjusted for testing many pairs (Benjamini-Hochberg).",
    "studies.col.by_table": "A's score against B for each set of other players: games, then "
                            "score.",
    "studies.audit": "Counts rock-paper-scissors triangles (A beats B beats C beats A) and "
                     "compares them with a transitive ladder. A small p means more cycles than "
                     "ratings can explain.",
    # Gallery
    "gallery.about": "What each checkpoint's policy does in fixed positions. The run is the run "
                     "bar's focus run (◉); side by side and A − B use the next selected run.",
    "gallery.sets": "Fixed positions taken from logged or declared games. Each checkpoint's "
                    "policy is computed on them once, so the slider shows how it changed.",
    "gallery.order": "Sort the positions by recent policy change, by instability or by name. "
                     "Each card's strip shows the change to the previous checkpoint (0 same, 1 "
                     "disjoint).",
    "gallery.strip": "Policy change to the previous computed checkpoint (total variation): 0 "
                     "the same policy, 1 disjoint.",
    "gallery.badges": "Each card shows the phase, the acting seat, H (the policy's normalised "
                      "entropy: 1 uniform, 0 one move) and top (the top move's probability).",
    "gallery.mode": "Single shows one checkpoint; side by side adds the next selected run; A − B "
                    "shows where their policies differ.",
    "gallery.keys": "Arrow keys step through the computed checkpoints.",
    "gallery.viewer": "Boards show all hidden information; the policy itself only ever sees what "
                      "the acting seat sees.",
    "gallery.labelled": "Positions with a known good or bad move. Blunder: the top move is a "
                        "dominated or unexpected one; suspect: the game flags the top move.",
    "gallery.value": "The value head on one frozen set of positions for every checkpoint. The gap "
                     "between games it trained on and games it did not shows memorisation.",
    "gallery.moves": "The acting seat's moves by probability, each with a fixed colour across "
                     "checkpoints.",
    "gallery.col.move": "A legal move in this position.",
    "gallery.col.prob": "The policy's probability for the move.",
    "gallery.col.head": "The policy head the move belongs to.",
    "gallery.values": "The value head's predicted outcome for each seat, from the acting seat's "
                      "view.",
    "gallery.slot0": "This value head predicts the acting seat's value only; other seats' "
                     "numbers are derived or missing.",
    "gallery.diff": "Policy of A minus policy of B, on the board and per move.",
    "gallery.col.a": "Probability in checkpoint A.",
    "gallery.col.b": "Probability in checkpoint B.",
    "gallery.col.a_b": "A minus B; positive means A plays it more.",
    "gallery.top_moves": "Probability of each move that was ever in a checkpoint's top 5, across "
                         "checkpoints.",
    "gallery.value_per_seat": "Predicted value for each seat across checkpoints.",
    "gallery.entropy": "Policy entropy in this position across checkpoints, divided by its "
                       "maximum: 1 is uniform, 0 one fixed move.",
    # Game
    "game.checklist": "What this game declares to the dashboard and which optional hooks it has. "
                      "Every view works without them; each one adds something.",
    "game.col.check": "A declaration or hook the dashboard can use.",
    "game.panels": "The game's own charts, declared in its dashboard declaration.",
    "game.panel": "A chart the game declared.",
    "game.metrics": "A table computed by one of the game's declared functions.",
    "game.figures": "A figure drawn by one of the game's declared functions.",
    "game.col.series": "A logged series the panel matched.",
    "game.col.run": "The run the value comes from.",
    "game.col.latest": "The series' newest value.",
    "game.col.mean": "Mean over the whole run.",
    "game.col.min": "Smallest value over the run.",
    "game.col.max": "Largest value over the run.",
    "game.col.n": "Values logged.",
    # Curves
    "curves.unusual": "Keys whose newest value is far from that run's own history, in standard "
                      "deviations (σ). ±3σ or more is highlighted.",
    "curves.constant": "Keys whose value never changed in the selected runs.",
    "curves.smoothing": "Exponential moving average of the values; the number is its weight and "
                        "off shows raw values. It is never applied to estimates with a confidence "
                        "interval.",
    "curves.split": "Draw one line per value of a dimension the key is logged by (such as phase "
                    "or table size), or their mean.",
    "curves.key": "A logged key without a description yet.",
    # row headers and group names that do not explain themselves (the plain
    # ones, e.g. Games, Ties, Learner, GPU, have no icon)
    "curves.group.value": "Keys about the value head: its loss and how well it predicts "
                          "outcomes on held-out games.",
    "curves.group.seating": "Results split by who sits at the table: per seating entry, per "
                            "seat and per opponent.",
    "curves.group.game": "The game's own measurements from its round summaries; the game "
                         "declares their names and meaning.",
    "studies.row.truncated": "Games cut off at the move cap, so they have no real result. A "
                             "high share makes the scores less reliable.",
    "studies.row.median_length": "Median game length, in turns and in decisions (a turn can "
                                 "hold several decisions).",
    "compare.group.module": "The game package module the run trains on.",
    "compare.group.encoder": "How game states become network inputs; a different encoder schema "
                             "means checkpoints cannot be swapped between runs.",
    "compare.group.specs": "Self-play settings: the table sizes, the mix between them and how "
                           "the games were played.",
    "compare.group.seating": "Who sits at the self-play table: learners only, or learners "
                             "with bots, and how often each.",
    "compare.group.lineage": "Where each run came from (forked from which run, at which step) "
                             "and the framework and game code versions it ran.",
}

# id -> why it may be longer than MAX_SENTENCES / MAX_CHARS
LONG_OK: dict[str, str] = {
    "compare.glyphs": "a legend of four symbols, one short sentence each; splitting it would "
                      "leave a symbol unexplained",
}

# ---- lookups ---------------------------------------------------------------------------


def ui(id_: str) -> str:
    """The text of a page item ('' for an unknown id; the coverage test
    lists the ids the pages use)."""
    return UI.get(id_, "")


def section(prefix: str) -> dict[str, str]:
    """{item: text} of every UI id under '<prefix>.' (one level kept as the
    key: 'pick.col.tied' -> 'col.tied'), for a payload's "help" dict."""
    p = prefix + "."
    return {k[len(p):]: v for k, v in UI.items() if k.startswith(p)}


def _label_help(key: str, labels: Mapping[str, Any] | None) -> str:
    for glob, lab in (labels or {}).items():
        if "=" in glob or not fnmatchcase(key, glob):
            continue
        get = lab.get if isinstance(lab, Mapping) else (lambda k: getattr(lab, k, None))
        h = get("help")
        if h:
            return str(h)
    return ""


def key_help(key: str, labels: Mapping[str, Any] | None = None) -> str:
    """Help of a metric key: the game's declared label help, else METRICS
    (held_out.<stream>.<metric> also without its stream), else the first
    PREFIXES match, else ''."""
    base = key[len("learner."):] if key.startswith("learner.") else key
    return (_label_help(base, labels) or METRICS.get(base)
            or METRICS.get(re.sub(r"^held_out\.[^.]+\.", "held_out.", base))
            or next((t for p, t in PREFIXES if base.startswith(p)), ""))


def is_generic(text: str) -> bool:
    """True for a key family's shared text (PREFIXES): it says what kind of
    key it is, not which one, so it never names a chart or a picker row."""
    return bool(text) and text in {t for _p, t in PREFIXES}


def client() -> dict[str, Any]:
    """What /api/help serves: the page items and the metric texts."""
    return {"ui": dict(UI), "metrics": dict(METRICS),
            "prefixes": [list(p) for p in PREFIXES]}


# ---- the length rule ----------------------------------------------------------------------
_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[^a-z\s])")


def sentences(text: str) -> int:
    """Sentences in a help text (a '.', '!' or '?' followed by a space and
    anything but a lower-case letter starts a new one)."""
    t = text.strip()
    return 0 if not t else len(_SPLIT.split(t))


def too_long(text: str) -> bool:
    return sentences(text) > MAX_SENTENCES or len(text) > MAX_CHARS


def length_violations() -> list[str]:
    """Ids / keys over the length rule and not in LONG_OK."""
    out = [f"ui:{k}" for k, t in UI.items() if too_long(t) and k not in LONG_OK]
    out += [f"metric:{k}" for k, t in METRICS.items() if too_long(t) and k not in LONG_OK]
    out += [f"prefix:{p}" for p, t in PREFIXES if too_long(t) and p not in LONG_OK]
    return out


__all__ = ["METRICS", "PREFIXES", "UI", "LONG_OK", "MAX_SENTENCES", "MAX_CHARS", "ui",
           "section", "key_help", "is_generic", "client", "sentences", "too_long", "length_violations"]

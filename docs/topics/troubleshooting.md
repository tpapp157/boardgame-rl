# Troubleshooting

[Map](../README.md)

**Read this when** something fails or looks wrong and you want the likely
cause. Each entry gives the symptom, the usual cause, the fix and the page
that explains it.
**Skip it when** you are looking for how a feature works: start at the
[map](../README.md).

## Building a game

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `bgrl-test` T4 fails: two legal moves share a cell | `move_to_cell` maps different moves to one cell | give each legal move its own cell ([2. Encoder](../guide/02_encoder.md#mapping-moves-to-cells)) |
| T1 reports a dead end | an earlier decision offered an option the seat cannot complete | offer only completable options ([Multi-part moves](multi_part_moves.md#offer-only-options-that-can-be-completed)) |
| T1 lists unreached phases | random play seldom reaches a rare phase | add positions in `GameHooks.fixture_states` ([4. Check and play](../guide/04_check_and_play.md#rare-phases-and-dead-ends)) |
| T6 warns about random streams | `resample_hidden` keeps the original streams, so planners see the real future | reseed the streams there ([Randomness and replay](randomness_and_replay.md#chance-and-planners)) |
| T23 warns: identical logits | two legal cells look the same to the model, such as grid cells without their row and column | add the identity to the features, unless the options really are the same ([Boards and maps](boards_and_maps.md#square-boards)) |
| T24 fails | seat blocks are in absolute seat order | order them relative to the player ([2. Encoder](../guide/02_encoder.md#seats-relative-to-the-player), [Players, seats and roles](players_seats_roles.md#declaring-seat-tensors)) |
| Loading the game fails with a version range error | the game's `requires_bgrl` does not include the installed bgrl | update the range, or reinstall bgrl after an update ([Install](../start/install.md#after-updating-bgrl)) |
| `bgrl-play` shows the legal moves but no position | the game has no `view_json` | add it ([12. Rendering and UI](../guide/12_rendering_and_ui.md#showing-the-position)) |
| Other players' moves read "P1 acts in main" | a hidden-information game without `move_visibility` | declare what is public ([12. Rendering and UI](../guide/12_rendering_and_ui.md#what-each-viewer-sees)) |
| The browser shows text instead of a board | the game has no `render` hook | add one ([12. Rendering and UI](../guide/12_rendering_and_ui.md#drawing-the-board)) |

## Training

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `bgrl-run` fails: "device 'cuda' requested but CUDA is not available" | a CPU-only machine or torch build | run on the CPU with the `--set` lines of [5. First training run](../guide/05_first_run.md#common-options) |
| Resume refused: "STRUCTURAL config change refused" | a `model.*` setting changed | start a new run with the new setting ([7. Managing runs](../guide/07_managing_runs.md#which-settings-can-change)) |
| Strength flat while the score margin improves | the learner trains on the margin stream, not the win stream | set `learner.stream_weights` ([9. Learner](../guide/09_learner.md#the-minimum-the-defaults-plus-stream-weights)) |
| `probe_kl_max` or `ratio_p95_max` fire for many cycles and strength falls | policy updates too large | lower `learner.lr`, or set a KL stop ([6. Reading a run](../guide/06_reading_a_run.md#alarms), [9. Learner](../guide/09_learner.md#stability)) |
| `token_std_min` fires | the encoder gives the model identical inputs for different positions | find the missing features ([Learner diagnostics](learner_diagnostics.md)) |
| The run is very slow | slow engine or encoder, many legal cells, too few actors | read the timings per phase ([Performance](performance.md)) |
| The machine slows down but nothing runs out of memory | GPU memory spilling into shared system memory (`shMB` grows) | cap memory per process with `*.memory_fraction`; keep analysis on the CPU ([Performance](performance.md#pitfalls)) |
| A `code_drift` warning | bgrl or the game changed during the run (an editable install) | expected after an edit; develop in a separate clone ([7. Managing runs](../guide/07_managing_runs.md#editing-code-during-a-run)) |
| Shards of earlier cycles are not trained on | a data setting changed, which starts a new segment | expected ([7. Managing runs](../guide/07_managing_runs.md#which-settings-can-change)) |
| The report counts `abandoned` games | the engine crashed in self-play | replay the crash dump with `bgrl-replay --crash FILE --text` ([6. Reading a run](../guide/06_reading_a_run.md#alarms)) |

## Assessing

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| An Elo is shown as `>` or `<` | the entrant never lost, or never won | add a stronger or weaker entrant ([10. Evaluation](../guide/10_evaluation.md#reading-the-output)) |
| The mini-eval cannot tell two checkpoints apart | too few games for the difference | run a match with more games ([10. Evaluation](../guide/10_evaluation.md#picking-a-checkpoint), [Evaluation statistics](../reference/eval_statistics.md#planning-games)) |
| The dashboard shows 0 runs | `--runs-root` points at the folder of run files, not of run directories | point it at the runs root ([11. Dashboard](../guide/11_dashboard.md#check-it)) |
| The dashboard ignores an edited `GameHooks.dash` | the server loaded the game module at start | restart `bgrl-dash serve` ([11. Dashboard](../guide/11_dashboard.md#questions)) |
| The Cycling view is empty | the probe job has not run for the run's checkpoints | compute it ([11. Dashboard](../guide/11_dashboard.md#watching-a-run)) |

## Playing

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| An `agent:` seat is refused in `bgrl-play` | a local terminal session has no model server | use `bgrl-serve`, then `bgrl-play --url` ([13. Play and inspect](../guide/13_play_and_inspect.md#who-plays-each-seat)) |
| `bgrl-play --vs bot:random legal` fails | `--vs` takes several values and swallows the command | put `--vs` before `--game` ([13. Play and inspect](../guide/13_play_and_inspect.md#play-in-the-terminal)) |
| A program player times out | it does not flush after each line, or prints other text on stdout | flush, and write debug output to stderr ([External agents](external_agents.md#pitfalls)) |

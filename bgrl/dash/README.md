# bgrl.dash

The training dashboard: a local browser page over a game package's runs.
It shows run health, strength, curves and cycling, helps pick a
checkpoint, and compares runs. It monitors runs; it does not manage them.
It reads run directories and ledgers and never writes into them. This page maps the code for [contributors](../../docs/contributing/README.md);
to use it, read [11. Dashboard](../../docs/guide/11_dashboard.md).

This page is for working on the dashboard's code. To use it, read the
[guide](../../docs/guide/11_dashboard.md) and the [reference](../../docs/reference/dashboard.md).

## Entry points

| Command | What it does |
| --- | --- |
| `bgrl-dash serve --game PKG` | the live dashboard on localhost |
| `bgrl-dash export --game PKG [--view V] [--runs a,b] [--out FILE\|DIR]` | one self-contained, read-only HTML snapshot of a view (every view but Gallery) |
| `bgrl-dash status --game PKG [RUN] [--json]` | the Runs view as text or JSON |
| `bgrl-dash compute RUN --game PKG [--jobs ...] [--steps ...\|--missing]` | checkpoint jobs on demand (probe, value, gallery), CPU by default |
| `bgrl-dash states sample\|freeze\|verify\|list RUN --game PKG` | gallery state sets |
| `bgrl-dash panels --check --game PKG` | check the game's `GameHooks.dash` |
| `bgrl-dash replays RUN --game PKG [--round R]` | replay commands for crash dumps and truncated games; `--round` scans one shard |
| `bgrl-dash gc --game PKG [--dry-run]` | prune the computed store (checkpoint results and study fits) |

## Where it sits

- **Layering.** `bgrl.dash` is above every other bgrl package and may
  import any of them. Nothing imports it, and games never do: a game
  describes itself through `GameHooks.dash`, plain data validated by
  `bgrl.core.dashdecl` (see [Dashboard declarations](../../docs/topics/dashboard_declarations.md)).
- **No torch at module scope.** The collector, server and figures never
  touch torch. Checkpoint jobs import `bgrl.nn` inside the job and run
  CPU-only unless given `--gpu`.
- **Its own store.** It writes only under
  `<runs_root>/_dash/<pkg>/{derived,computed,user}`.

## Modules

| Module | Contents |
| --- | --- |
| `scope.py` | `resolve_scope(--game)`. A package (`mygame`) means every run whose `state.json` game is in that package; a module (`mygame.variant`) or one game (`mygame.variant:GAME`) narrows that. The store always belongs to the package. `display_name(scope, games, decl_for)` is the page header's game name: the first declared `GameHooks.dash` `display_name` among the scope's games, else the first GameModule `name`, else `Scope.display` = the package as written (no title-casing). |
| `store.py` | `Store(runs_root, pkg)`: `derived/` (rebuilt at will; `rebuild()` drops only this), `computed/` (job results, pruned by `gc`), `user/` (`dash.json`, notes, state sets; never dropped). `$BGRL_DASH_STORE=<dir>` moves the store to `<dir>/<pkg>`, for acceptance runs and tests. `dash.json` holds `eval_roots`, `pools`, `module_groups`, `saved_views`, `run_colours`, `last_seen`, `pinned` and `acks` (hand-edited only); unknown keys are kept. |
| `notes.py` | free-text notes: `user/notes.jsonl`, append-only (`core.io.append_line`), `make_record` (validation; no decisions / tags / acks), `live` (supersede chains, latest wins, tombstones hide a chain), `NoteBook` (re-read on mtime/size; `current_version()` keys every ETag) |
| `replays.py` | replay links: `listing` (crash dumps, abandoned without a dump, truncated rounds from the shard summaries; greyed when pruned), `scan_round` (one shard's unfinished games -> `derived/runs/<run>/replays.json`, keyed by shard size + mtime), `replay_command` |
| `views/notes.py` | `POST /api/notes`, payloads `notes/list`, `notes/views`, `notes/replays`; actions `views/save`, `views/delete` (saved views in `dash.json`) |
| `meta.py` | `RunMeta` per run dir, from its small files only. It holds the module, schema hash, the latest config flattened to dotted keys, and `changed_mid_run` (config changes after training started; a fork's setup at its first cycle does not count). Also the fork parent and step, `*seed*` keys, `run_file.json` `_doc` / `tags`, and `kind`. An ABR exploiter run (`abr.json` or an `abr_` id) is attached to its target run's `abr_runs` and left out of the run list. Dirs starting with `.` or `_` are skipped. |
| `collect.py` | `Collector(store).collect_run(run) -> ChangeSet`: incremental and read-only. See the collector section below |
| `helptext.py` | the dashboard's help text, ONE source for every info icon: `METRICS` (metric key -> text), `PREFIXES` (key families), `UI` (page items, ids `<view>.<item>`), `LONG_OK` (ids allowed past the length rule, with the reason). `key_help(key, labels)` (a declared label help wins), `ui(id)`, `section(view)`, `client()` (served at `/api/help`). See "Help text" below |
| `keys.py` | `normalise(event, allow=, fanout=)`: a round / epoch event as `(key, dims, value)` scalars (see "Metric keys" below). `FANOUT` (container -> dimension names, longest prefix wins), `DENY`, `LIST_DIMS`, `SPLIT_DIMS`; `declared_fanout(triple, fanout)` applies a game's declared fan-out. Also `group_of`, `help_of`, `scale_of` |
| `tables.py` | `TableBuilder(allow=, fanout=)`: per-run tables from the fold; the server passes the game's declared `allow` / `fanout` and rebuilds the builder when the declaration changes. `cycles` (one row per cycle, dimensionless keys), `dims` (long, keys with fan-out dimensions), `probe_kl` (long: phase x head per probe entry), `events`, `gpu`, and `keys` (the catalogue: source, dims, group, scale, help). Only changed cycles are re-normalized. Tables are held in memory only (rebuilt from the persisted fold; no `tables.json`). `degenerate_splits` finds split fields whose only value is `None` |
| `strength.py` | `strength(run, fold, config=, studies=, outcome=, primary=)` (the server passes the GameModule's outcome and primary stream; `teams` gives only `unsupported`) returns: the refit table (latest mini-eval refit, rolling median / IQR), the as-of series, anchor scores per (anchor, N, design) with trend verdicts and instability ratios (saturated series marked), coop means, 2-seat vs-previous scores as logged (`vs_prev`, event kind `head_to_head` or none), per N > 2 the logged rank scores (`vs_prev_rank`, kind `rank_score`, 0.5 = even, scale `rank_score:prev:<N>p`), `vs_prev_n`: per N > 2 the newest checkpoint's fair share vs its predecessor from the mini ledgers' {newest: N-1, previous: 1} cells (scale `anchor_score:prev:<N>p:learners_vs_prev`, kept apart from `anchors`) with `below_streak` (upper CI < 1 at >= `STREAK_MIN` evals in a row), and (`roles=` = `Decl.roles` when the game declares `role_of`) `roles`: `{names, seat_roles, anchors: {scales.role_score id: {anchor, n, design, role, points, fair, fair_from, **series stats}}}` -- per (anchor, N, design, role) the newest checkpoint's seats of that role vs a bot (`study_role_scores`; seats mapped by `row_roles`: a slot's logged role, else `role_of` on the row's spec), each point with the role's fair share (`role_fair`: self-play `per_role` result_mean x N of the same cycle for a one-N run, else 1.0 'equal'; an approximation); absent without `role_of`. `StrengthCache` keeps per-study anchor results in `derived/` and re-reads a mini ledger only when it changed; `use_roles(roles)` drops cached studies computed the other way (the file records `roles`) |
| `roles.py` | the role axis: a role is what `GameModule.role_of` returns. `spec_params(config)`, `seat_roles(specs, roles)` / `ledger_seat_roles(rows)` (`{seat: role}` when each seat has one fixed role, else None; role names), Health's `role_share(v, x)` (win share x N per role from `per_role`, Wilson band, `role · family` levels for several families; `{}` past `MAX_FACETS`), `role_matrix` (heatmap input), `health_extras(ctx, cell)` (the Data cell's heatmap extra past 4 roles), Strength's `role_cell` / `role_table`, and `runs_card_row(strength, head)` (the Runs card's per-role row). Nothing for a game without `role_of` |
| `figures/roles.py` | per-role figures: `facet_or_heatmap(n_roles)` (`multiples` up to `MAX_FACETS`=4, else `heatmap`), `role_estimates` (dots + CI + rolling median, no smoothing), `heatmap(per_run, x)` (role x cycle, diverging scale centered on 1). Color = run; seat colors are never used |
| `views/roles.py` | panels `strength/roles` (rows = (anchor, N), columns = role, runs overlaid, the role's fair line and the ceiling; past 4 roles one heatmap per (run, anchor, N) of score / fair) and `health/roles` (the role x cycle win-share heatmap, one per run). `views/strength.py` lists `roles` in the summary and adds `role_table` + `help.roles` only when a run has per-role scores; `views/health.py` adds the per-role Data sub-panel; `views/runs.py` adds the card's `roles` row; `views/studies.py` `role_rows` relabels the seat check "Faction balance" and lists `by_role` |
| `cycling.py` | oscillation statistics from logged data: `lag1`, `lag1_ci` (vectorised moving-block bootstrap), `volatility` (SD / \|lag-1\|, sign kept), `swing` (relative SD × max(0, −lag-1), the ranking score), `alternating` (significant turns of an anchor score), `instability_note`; `cycling_stats(tables, strength)` ranks every anchor score and `game_diag` series (overall, per family / split). Each row has `p` (`P_METHOD='perm'`: `eval.stats.lag1_perm_null`, 999 shuffles; 'boot' = `boot_p` of `lag1_boot`) and `q` (`family_verdicts`: BH over the run's rows); a finding needs its CI to clear 0 AND q < `Q_MAX` (0.1); `verdict_raw` / `fdr_note` keep the per-series reading |
| `views/cycling.py` | Cycling tab: payloads `cycling/stats` (ranking, anchor rows with instability reading, `lookback` None) and `cycling/probe` (coverage, probe set, job progress, return ratio, contested items with provenance, crossplay studies + pairwise figure); panels `cycling/anchors`, `cycling/recurrence` (metric tv / kl, phase; uncomputed checkpoints marked), `cycling/return_ratio`; action `cycling/freeze_contested`; `probe_summary()` for the Runs card. Probe panels put the record set in `meta._etag` (the figure route adds it to the ETag: records change without a run version bump) |
| `jobs_probe.py` | the probe job: `ProbeJob` (`inputs`: find or build the frozen probe set; `run`: `analysis.probe.probe_policies` via `analysis.infer` on the guard's device, one model resident), `find_probe` (run's `probe/` else `computed/sets/<module>/<schema12>/probe_n256_s0.pkl.gz`, built with `stratify='phase'`), `current_inputs` (view side, never builds) |
| `views/gallery.py` | the Gallery view: payloads `sets` (coverage, estimate, one-click sample offer, value coverage), `grid` (thumbnails, TV strips, orders), `state` (per run: snapped step, hollow steps, payload with FIXED move colors, viewers, role-labeled seats; `side` needs one module + schema, `check_pair`; `diff` = `diff_block`); figures `top_moves`, `values`, `entropy`, `labelled`, `value_health`; `board_response` behind `GET /api/gallery/board`; action `sample` |
| `jobs_gallery.py` | the gallery job: `GalleryJob` (`inputs_list`: one `InputsSpec` per state set of the run's module + schema, declared set frozen first, `[]` + `empty_reason` when there is none; `run`: `play.analyzer.Analyzer` per entry for the acting seat -> payload with move keys, top-k, values + per-stream `value_seats` vector/slot0, mass, extras, label scores), `score_labels` / `summarise_labels` (expected / dominated / suspect mass, blunder, suspect top), `current_inputs` (view side), `load_results` |
| `jobs_value.py` | the value job: `build_value_set` (fixed set, 64 finished games / <= 2048 rows with inputs + outcomes, `computed/sets/<module>/<schema12>/value_g64_s0.pkl.gz`), `ValueJob` (fixed set + on-policy shard + the shard before it, `analysis.value_health` metrics, compacted, NaN -> null), `gap` (memorisation gap per stream), `current_inputs`, `load_results` |
| `boards.py` | gallery boards: `ensure_board` (render once per (state, viewer) into `computed/boards/<set_hash>/<name>__<viewer>.svg` + anchors `.json`; text board without `render`), `load_board`, `overlay_board` (heat over the cached board, cached in `derived/overlays/`), `diff_heat` (A-B on the diverging scale) |
| `states.py` | gallery state sets: set file format + content hash, `sample` (stratified draw from the run's shards: n split hierarchically phase -> progress -> num_players -> family, frozen to `computed/sets/<module>/<schema12>/`), `freeze_declared` (`GameHooks.dash.states` normalized), `resolve_items` (probe items -> entries from their shard; used by Cycling's freeze), `verify` (replay; diverged marked, never fatal), `list_sets` (module + schema keyed) |
| `recurrence.py` | read-time relations from probe records (numpy): `records`, `grid` (≤ 48, newest kept), `matrix` (tv / kl, phase), `return_ratio` (fixed stride), `contested` (max pairwise TV over the last W) |
| `views/health.py` | Health tab: panels `health/<cell>` for `strength`, `data`, `learner`, `value`, `policy`, `system` and `more` (`?runs=&x=step\|cycle`). Each cell's sub-panels are stacked with `multiples.combine`, one scale each, and every cell shares one x range. Thresholds are out-of-bounds bands (logged threshold, then `learner.alarms.*`, then a copy of `nn.metrics.DEFAULT_ALARMS`), and episodes tint their own sub-panel. Payload `health/grid` gives one subtitle line per run (current value + status: hard/new/chronic) plus notes. Helpers `action_tv`, `gpu_series`, the cell table `CELLS` (Compare reads it); series access is `series.py`. Cells carry `notes` (keys the shown runs do not log, the value spec-mix note) and `extras` (panels `health/value_reliability`, `health/stage_time`); helpers `seat_share` (share x N + Wilson, games in the hover), `game_length`, `length_spread`, `tie_share`, `batch_fill`, `cycle_wall_s`, `stage_seconds`, `calibration`, `value_mix_note`, `vs_prev_flags`; the Policy cell adds one vs-previous sub-panel per N > 2 and turns amber on a below-1 streak. `elo_headline(strength)` (the Strength headline: rolling median of the last 5 rated checkpoints + IQR, never the newest), `area_fact(cid, v, status, summary)` (each grid line's `fact` = the matrix cell's `reason`: worst sub-metric vs its threshold via `episode_fact`, the gated Strength verdict, else the first current value); the matrix cell's `detail` = subtitle + status word |
| `views/strength.py` | Strength tab: panels `strength/elo?mode=refit\|asof` (one sub-panel per run, dots + CI, rolling median, "checkpoint spread" IQR band, anchor bots as labeled lines, "refit @ c<k>" and "pooled over N" in the title), `strength/anchors` (one sub-panel per (anchor, N, design), runs overlaid, fair-share and ceiling lines, trend / instability in the title), `strength/vs_prev` (one panel per N > 2 from `vs_prev_n`, runs overlaid, streak flags in the title; then per N > 2 the logged rank score; 2-seat runs as logged), `strength/coop`. Every trace is `no_smooth`. Payload `strength/summary` (what applies per run, help text) |
| `episodes.py` | one alarm episode per (run, alarm), with state NEW / CHRONIC / CLEARED / ACKED, escalation, HARD vs SOFT tier, the report's "what to read" hint and a `kl_stop off` badge. `status_light` turns red only for an active HARD episode. Escalation = 3 robust SD over the values before the last 3 cycles AND 2 of the last 3 cycles (`escalated_at`; `Episode.escalations` counts its onsets; `status_light()["escalations"]`); CHRONIC beyond 3× its threshold gets `grade='standing'`; `with_ancestry(fold, parent_fold, fork_step)` stitches a fork's parent prefix in front (the server passes the collector's parent fold) and `segment_starts` names the first cycle of each segment, so episodes carry `inherited` / `segment_start` / `onset_note`; `gpu_spill` uses the run's own pids (`shared_by_pid`) when logged, else adapter-wide with `where` saying so |
| `gating.py` | family-gated verdicts: `strength_verdict(strength)` (amber only for the primary series down -- learner among bots at the most-played N, else the headline bot -- or a family series down with BH q < 0.05; else "k of n series down (expected by chance: x)"), `primary_series`, `p_down` (one-sided p from the recent-trend CI and the drawdown z), `synthesis(strength, episodes, kl_x)` (the Run page's trust-region line). Used by `views/health.py` (Strength cell and subtitle) and `views/run.py` |
| `activity.py` | `activity(fold, now=, metrics_mtime=, logs_mtime=)` = `{age_s, cadence_s}`: time since the last activity and the typical cycle length. No run state is guessed |
| `quality.py` | data-quality warnings: degenerate split, eval families the run does not train on, the single-seed note. Each carries `plain` (`PLAIN` by code, the line the Runs page shows); `plain_of(w)` falls back to the technical text |
| `scales.py` | scale ids: `elo_mini(run, refit_cycle)` / `elo_mini(run, asof=True)`, `elo_study(fit)`, `anchor_score(anchor, n, design)`, `role_score(anchor, n, design, role)` (`<anchor_score>@role=<role>`), and generic ones (`prob`, `unit`, `count`, `ms`, `seconds`, `mb`, `game_units:<u>`, `key:<k>`). `compatible(a, b)` is true only when the ids are equal |
| `colours.py` | run colors on selection: `assign(selection, prefs)` -> (slot per selected run, preferences to record); pure, used by `figures.base.run_styles`, `runs/bar` and the Runs payloads. Preferences are recorded only by `POST /api/selection` (the run bar), never by a GET |
| `theme.py` | every color, font and size (light tokens; a dark set is declared and empty). `css()` gives the page's CSS custom properties; `plotly_template()` gives the one Plotly template. `palette_report()` recomputes the run palette's color-blind check |
| `xrange.py` | the x range control: `?xr=N` on `/api/figure/...` (x = step or cycle) keeps the last N cycles of the run that reaches furthest on x. `parse(v)`, `window(views, runs, n, x)` -> (lo, hi) or None (lead run not longer than N), `clip(fig, lo, hi)` (drops the points before lo of every scatter trace with `meta.run`, per-point arrays and error arrays included; sets every used x axis's range; `meta.x_window`), `apply(fig, views, runs, params)` (called by `panels.build`) |
| `fmt.py` | number formats applied in Python: Elo as a signed integer, probabilities as %, ms with 0-1 decimals, MB as an integer, counts with thin-space thousands, steps as `130k`, durations. `hover()` builds a tooltip template from pre-formatted values |
| `views/curves.py` | Curves tab: payload `curves/keys` (picker tree by group with 60-point sparklines, "unusual now" z-scores, split dims, x options incl. `sched:<path>`, the runs' schedules) and panels `curves/chart` (`?key=&x=step\|games\|cycle\|wall\|active\|sched:<path>&split=&value=&sm=`: fork prefix stitched with games / wall offsets; debiased EMA reset at segments, rollbacks and the fork, off below 100 points and on estimates, raw line faint) and `curves/schedules` (the schedule ribbon, per-cycle config from `config_history/`). `curves/key` in `panels.py` stays as the simple one-key panel |
| `views/runs.py` | Runs (landing): payloads `runs/cards` (one card for each of the `CARD_RUNS` most recently active runs: alarm light, last cycle vs typical, strength block per N x design with the strongest anchor, run-local Elo median, instability ratio, alarm episodes, GPU shared vs baseline, since-last-look) and `runs/table` (every run: unreadable first, pinned, then last activity; `variations` = the facet keys with per-row values, `facets` = their group and label, seed groups, `single_seed` note; lineage) and `runs/facets?runs=` (facets, seed groups, single-seed note, comparability matrix: the Compare view's input). Actions `runs/seen` (mark seen -> `last_seen`) and `runs/pin` (`pinned`), both through `settings.Settings`. A run whose refresh failed carries `error` (chip text, message, failing-for, last-good age), sorts first. `?anchor=` overrides the headline anchor. `runs/table` adds `strength_cols` (`strength_columns`: one per quantity, `quantity_of`), the headline's `col` and `spark_range` (end, min, max), `notes` (warnings shared by every row) and per-row `own_warnings` as `note_of` dicts (plain, text, fix); `table_caption` puts no warnings in the caption. `grouping(runs, facets, seed_groups)` -> `{options: [{id: "seed" \| "f:<facet key>", label, group_label}], groups: {id: [{label, runs}]}, of_run}` (a run outside a seed group is `NO_SEED_GROUP`), `search_text(run, facet_values, *extra)` (lower case: name, "label=value" per differing facet, seed group / parent / tags), `facet_text`; `runs/table` adds `grouping` {options, groups} and per row `groups` and `search`; `runs/bar` adds per run `search`, `facet_text`, `groups` and top-level `grouping.options` |
| `facets.py` | facets, seed groups, comparability. `values_of(meta, pkg)` = a run's facet values: config keys minus seeds and noise (paths, devices, worker / thread counts, `retention.*`, `gpumon.*`), plus derived `module`, `schema`, `specs.mix`, `specs.table_sizes` and `rules.<param>` (the indexed `selfplay.specs.N.*` keys are folded into these). `facets(metas)` = the differing ones, grouped (`GROUPS`), with a changed-mid-run flag; `seed_groups`, `single_seed_note`; `comparability(a, b, rules_a=, rules_b=, pkg=)` -> H2H / ANCHOR / NONE with the shared table sizes (the table-size mix is not a rule; undeclared: every spec param and `game.*` key is a rule, another module is ANCHOR); `matrix(metas)` |
| `studies.py` | studies. `discover(runs_root, run_dirs, eval_roots)` lists study dirs under each run's `eval/`, `<runs_root>/_eval` and the user eval roots by listing + `stat()` only (no ledger is opened; typed studies marked). `study_target` / `pool_targets` (dash.json `pools`: PoolSpec fields or `"file"`, plus fit options `anchor`, `n_boot`, `prior`, `truncated_as`, `cluster_by`). `fit_key(target, n_sim=)` hashes the selected ledgers' resolved paths, sizes and mtimes with the spec and options. `analyse(rows, prov)` per player count, never pooled: health (games, truncated, length, ties, per-seat score; with roles in the ledger slots also `seat_roles` (`{seat: role}` when every seat has one fixed role: the view then reads "Faction balance"), `role_names` and `by_role` (mean primary return per role and entrant, CI)), ratings (PL Elo + game-bootstrap CI, d(Elo) and d / SE between a run's consecutive checkpoints; per checkpoint P(best) within its run from the bootstrap draws, tied with the run's #1, finished-ahead score vs each bot), pairwise matrix (fit-filled cells flagged), context (score vs third-party mix, chi-square + BH q), audit (n_sim > 0) |
| `fitworker.py` | background study fits: `start(store, target, key, max_fits=, cycle=)` writes `computed/studies/<key>/job.json`, QUEUES the fit and pumps the queue, which spawns `python -m bgrl.dash.fitworker` detached at BELOW_NORMAL priority with `CUDA_VISIBLE_DEVICES=-1` and capped threads while fewer than `max_fits` (default 1, dash.json `fits.max_fits`) workers live. `fit.json` (written last) means done; `status.json` holds queued / running / failed; `targets/<hash>.json` points at a target's last completed fit (with the run's cycle for a run-local target). `pump(store)` (an O_EXCL `.queue.lock`) starts queued fits in start order; it runs on `start`, as a worker's last act, and when a queued key's state is read; a newer key of a target replaces its queued one. `job_state` -> done / queued (`ahead`) / running / failed / none; `state(store, target, key, cycle=, every=)` -> fresh / fitting (a queued one carries `queued`, `ahead`, `text` "queued (1 ahead)") / debounced (live run-local target, shown fit < `every` cycles old: "fit from c<k>; refits every 5 cycles") / stale / failed / none (a dead "running" process reads as failed). `spawn_detached(cmd, log)` is the shared detached spawn (also used by `jobs.start_compute`) |
| `jobs.py` | checkpoint jobs: `InputsSpec` (set hash, game source hash, viewer, extra; `.hash`), `CkptRef`, the `Job` protocol (`name`, `inputs(meta, store)`, `run(ckpt, inputs, guard) -> (record, arrays)`; optional `inputs_list(meta, store)` for a job with several inputs, `job_inputs()`), `JOBS` (plain dict: `probe`, `value`, `gallery`), `JobLock` (`<store>/jobs.lock` with pid + process creation time, exclusive create, a gone or reused pid is stale and taken over, never waits: `LockHeld`), `run_compute()` (cpu_guard first, BELOW_NORMAL, lock, idempotent skip, per-item failures non-fatal, `derived/jobs_status/<run>.json`), `start_compute()` (reserves the lock, then spawns `bgrl-dash compute RUN --missing` detached and hands the lock over; a second click on the same run answers `running`); `stride_steps` / `stride_missing` / `shell_command` and `stride=` on `run_compute`, `compute_command`, `start_compute` (every K-th archived checkpoint from the oldest) |
| `computed.py` | checkpoint results by identity: `computed/ckpt/<weights_hash[:16]>/<job>_<inputs_hash[:16]>.json` (+ `.npz`; JSON written last = complete); `ckpt_index(run_path)` reads `archive/*/meta.json` now; `coverage()`; `gc(store, keep, dry_run=)`; `gc_studies(store, dry_run=)` prunes `computed/studies/` (keeps pointer fits, the newest fit per target and audit flag, queued / running ones; removes superseded fits and failed / orphan dirs or dangling pointers older than 1 day) |
| `views/studies.py` | Studies tab: payloads `studies/list` (roots, pools, fit states; stat only) and `studies/study?id=s:<study id>\|r:<run>\|p:<pool>` (state, provenance header, per-N health / ratings / context / audit tables, `vs_step` and `pairwise` figures; `_etag` = fit state); action `studies/fit {id, audit?}` (always starts / queues: it is the explicit "Refit now"). The fit state lives in `dash/studies.py` (Pick, Compare and Cycling use it too): `fit_state(app, t)` applies the live debounce to `r:` targets of a running run (`fits.refit_every`, default 5; `run_cycle(app, t)`); `fit_option(app, name, default)` reads dash.json `fits`; `targets(app)` also holds each run's run-local refit `r:<run>` (`studies.run_target`: the run's `mini_c*` ledgers); `digest(obj)` is the payloads' `_etag`. The pairwise heatmap and the audit summary are `figures/pairwise.py` |
| `decl.py` | GameHooks.dash in the dashboard: `decl_for(game_ref)` imports the game (torch-free) and validates its declaration with `core.dashdecl.DashDecl`, cached; an import / validation error is kept in `Decl.error`, never raised. `Decl.checklist()`, `resolve('module:fn')` (lazy import), `call_isolated(fn, ctx)` -> (result, error), `DeclCtx` v2 (`DeclCtx.of(run, snapshot)`: `series(key, split)` -> `[{step, cycle, value, <dim>}]` on dash.series, `keys(glob)`, `config`, `spec_families`, `shards(cycle)`, `run_dir`, `api_version` 2; `ctx.tables` raises a ConfigError naming v2), `DeclRunner` (one per DashCore, `core.decl_runner`: WORKERS=2 daemon threads, each call in its own daemon thread waited on for the declaration's `timeout_s`, then `timed_out` and abandoned; late results discarded and logged once; one live abandoned call per run+function; jobs by caller key, MAX_JOBS=128), `match` / `suggest` (difflib) / `label_for` / `passive_match`. The server stores the run's Decl on `RunView.decl` and passes its labels to the key catalogue (scale, label, unit, kind columns). Loaded declarations (with the GameModule's `outcome` and `primary_stream`) and resolved callables live on a `DeclCache` per `DashCore` (`core.decls`), not in module globals; `set_decl` overrides are seen by every cache. `Decl.role_of` and `Decl.name` (from the GameModule), `Decl.roles(spec, n)` (`[role of seat 0..n-1]` via `role_of`, torch-free; None without it or on error, logged), `roles_declared`, `display_name` (declared, else the GameModule name). Restart the server after editing `GameHooks.dash` |
| `stage.py` | the `bgrl-run` 'dash' stage: after the mini-eval, computes the missing job results of the run's newest archived checkpoint (CPU guard first; the dashboard's store; skips with exit 0 while another job holds the lock) |
| `views/run.py` | the Run page: payload `run/page` (header, lifecycle segments, strength block, six-area health strip, alarms, recent checkpoints, warnings, since-last-look; an errored run's message and last-good age come first in `warnings`, code `collect_failed`, and in `error`). A segment without a step takes its cycle's step (`by_cycle`) or is `unplaced` |
| `views/game.py` | Game tab: payload `game/page` (per module: checklist, error, the declared metrics / figures listed per run; panel list; the panel promoted to Health), payload `game/declared?runs=&kind=&name=` (one declared function via `run_declared` on the core's DeclRunner; `{state: computing | done | timed_out, rows / figure / svg, error}`, the state in `_etag`; keyed by run, name, ref, cycle count and `decl.generation()`; a served core waits DECL_WAIT_S=0.25 s, a core without a refresher waits for the result), figure `game/panel?id=` (`build_panel`: globs matched in the key catalogue, kinds line / area / stacked / bar / heatmap / table / stat, `split_by` incl. num_players via families, x step / cycle / time, thresholds, per_seat_share drawn as share x N with a fair line, 0-match explanation with suggestions). `passive_share` / `entry_series` feed Health's Policy area when passive moves are declared |
| `panels_check.py` | `bgrl-dash panels --check`: per module the declaration's validity, per panel matched series per glob (unmatched: suggestions), label / passive globs matching nothing, refs that do not import; `check()` -> report, `render()` -> text |
| `views/compare.py` | Compare: payload `compare/page?runs=a,b[,c,d]&b=step\|games\|hours`: units (seed groups + single runs), `differs` (facets, lineage with ancestor-in-comparison, code.json versions, docs, single-seed note), `verdict` per run pair by class (H2H: `h2h_block` best-vs-best and latest-median d(Elo) from the last fit of pools / the runs' own studies / `_eval` and eval-root studies holding both, `context_q` (the studies' chi-square context test), `unfitted` (`h2h_evidence` -> (fitted, unfitted): candidates without a fit whose `plan.json` seats both runs, `study_runs` cached by file stat; `fit_ids` for the page's Fit button = POST `studies/fit`), `commands` (`match_command`: every composition via `pick.compositions(repeat=True)`, 2:1 contexts named); ANCHOR: `anchor_block` shared anchor scores at the matched step; NONE: text; replicate pairs skipped), each with a `cell` (`matrix_cell`: class glyph, headline delta + CI, unfitted, context) and `matrix` (runs, legend, bold rule: the page draws ONE runs x runs matrix), `matched` (`matched_table` / `at_budget`: every Health sub-series at the matched budget B as median + IQR of `WINDOW`=5 cycles, value at B, best so far at B (max rolling median), delta, latest; `collapsed` for a unit with nothing at or before B (a fork); rows-per-step / FDR notes), `multiples` (Health cells the page draws, folded until opened) |
| `views/pick.py` | Pick checkpoint: payload `pick/table?runs=<run>&scale=<target id>&n=<N>`: scales (run-local refit first, the run's non-mini studies, named pools), the ranked table (Elo, CI, games, P(best) and tied from `studies.analyse`, score vs each bot, archive present from the collector index), header sentence, confirmation commands (`commands()`: one `bgrl-eval match` per composition + the pooled refit; the generator `compositions(ids, n, filler=, repeat=)`, `arrangements`, `context_text`, `root_arg`, `match_lines` is shared with Compare, held-out line for a planned single study), rollback candidates. No decision records: the dashboard only monitors |
| `figures/` | figure builders returning plain Plotly dicts (`base`, `series`, `lane`, `multiples`, `downsample`, `pairwise`: a study fit's pairwise heatmap and audit summary; `caterpillar`: dot + CI per entrant, best first, tied block shaded (Pick); `dotplot`: latest anchor scores, rows = anchor x N, one dot + CI per run (Strength); `roles`: per-role multiples / heatmap (above)) |
| `series.py` | the model layer the views read tables through: `key_pts`, `dim_pts`, `cycle_x`, `family_n`, `by_n`, `ok`, `episode_spans`, `x_range`, `SPLIT_DIM`. `SeriesIndex` (built once per run version, on `RunView.series`): `{key: {dims string: numpy arrays (cycle, step, value)}}` over the finite rows, with the answers memoised; lookups return fresh lists. No view imports another view's privates (`test_views_do_not_import_views`) |
| `server.py`, `api.py`, `panels.py` | the server, its routes and the figure panels (see "Server and API"). `DashCore` is the server without a socket; `DashCore.get(url)` answers an `/api` GET in-process through the same router. `Refresher`: the background refresh; `views_for(ids)` / `view(run)` / `snapshots(ids, wait=)` are the request path; `api.answer()` / `cache_key()` / `AnswerMemo` the pre-handler ETags. `refresh(run)` (refresher and CLI only) publishes a new snapshot and isolates failures per run: any exception is logged with its traceback, the run keeps its last good tables / strength / episodes and gets `RunView.error` `{error, since, last_good_version, last_good_ts}` (a `BgrlError` keeps its message, anything else reads "collect failed: <type>: <msg>"); an errored run with unchanged data is retried after `RETRY_S`; a known run whose `state.json` turns unreadable stays listed with that error. `select_colours(sel, persist=)` writes only for `POST /api/selection` |
| `settings.py` | `Settings(store)`: the one writer of `user/dash.json` (`core.prefs`; `core.settings` is its current dict, read-only). Copy-on-write `current`, `snapshot()` (deep copy), `update(fn)` (lock; re-reads the file when its mtime or size moved, so hand edits survive; atomic write; monotonic `version`); `update_or_unavailable(app, fn)` for actions (503 on a failed write). `user/server.pid`: `claim_pid` on `DashApp.start` (pid, process creation time, port), `other_server` (a live other server -> WARNING + `/api/status` `banner`), `release_pid` on a clean exit (only if still ours) |
| `status.py` | `bgrl-dash status`: `status_payload(core, run=None)` = `/api/status` + `runs/cards` + `runs/table` + `evals` (checkpoints, newest mini-eval per run, from `/api/runs`) + `health/grid` for the runs shown in full; `render_text()` = one block per recent run (or the one run asked for) and one line per other run |
| `export.py` | `bgrl-dash export`: `snapshot(core, view, runs)` collects the answers the view's JS asks for (keyed by `snap_key(url)`: path + sorted decoded query pairs, as `lib.js` `snapKey`); `render_html()` inlines theme CSS, `style.css`, plotly.js, the page modules (import map of `data:` URLs) and the answers; `write()` prints the size, then `atomic_write_bytes` |
| `cli.py` | `bgrl-dash` and its subcommands (`serve`, `status`, `export`, `compute`, `gc`, `states`, `panels`, `replays`); exit codes 0 ok, 1 a checkpoint job failed / panels problems, 2 config error, 3 job lock held |

## Server and API

`server.DashApp` is a `play.httpcore.HttpApp`: 127.0.0.1 only, with the
launch-secret cookie and the Host / Origin / Content-Type checks. Run ids
are looked up in the scope's run set and are never used as paths.

Refreshing is separate from serving:

- **Refresher.** One daemon thread polls the scope every 2 s
  (`REFRESH_S`), or at once on `GET /api/refresh`. It submits every run to a
  small pool (`REFRESH_WORKERS` = 2 threads: collects are CPU-bound Python,
  so more threads only contend for the GIL and do not make the first
  snapshots faster);
  `refresh(run)` runs, in order,
  collector, table builder (changed cycles only), strength cache (changed
  mini ledgers only), episodes, activity, warnings and the run's
  `series.SeriesIndex`, then publishes a new `RunView` snapshot
  (copy-on-write: a reader never sees one change). A run already in flight
  is not submitted again, so one slow run never delays the others. The tick
  also starts queued study fits (`fitworker.pump`, only when the queue is
  not empty).
- **Requests never collect.** Handlers read the current snapshots
  (`DashCore.views_for`). They wait only for a run never read yet (up to
  `WAIT_S` = 60 s, then 503 "still being read"). `/api/runs` and the `runs` /
  `run` payloads wait at most 0.5 s and list a run not read yet as a
  `collecting` row (version -1) that fills in on the next poll; the page
  re-polls quietly while any row is `collecting`. `DashApp.start()` waits up
  to `ready_s` (default 30 s) for the first tick; `bgrl-dash serve` passes
  0, so the URL prints at once. Without a running refresher (`DashCore` for
  `status` / `export`, `DashApp(refresher=False)`) `views_for` refreshes
  synchronously.

| Route | Answer |
| --- | --- |
| `GET /api/status` | scope, store, run ids, scope notes (single seed), `errors` (runs whose last refresh failed), `other_server` / `banner` (another live server on the same store); `views` (the registry: id, label, built, nav, `group`, `arity` [min, max] or null) and `nav_groups` [{id, label}] |
| `GET /api/help` | the info-icon texts (`helptext.client()`: `ui`, `metrics`, `prefixes`), fetched once per page load |
| `GET /api/runs` | one card per run: metadata, `activity`, status light, episodes, strength summary, warnings, `error` (None, or the failed refresh: every all-runs payload lists such a run and keeps serving the others), `collecting` (not read yet: no data, version -1) |
| `GET /api/keys?runs=a,b` | key catalogue over the runs (group, dims, scale, help) |
| `GET /api/events?runs=` | lifecycle events per run |
| `GET /api/ckpts?run=` | checkpoint index |
| `GET /api/figure/<view>/<panel>?runs=&hl=&x=&key=&split=&value=&xr=` | a Plotly figure dict (`panels.py`), or one whose `meta.empty` says why there is nothing; `xr=N` (x = step / cycle) keeps the last N cycles (`xrange.py`) |
| `GET /api/refresh?since=a:3,b:7` | runs the refresher's tick now and waits for it (at most 30 s), then: new cycles / checkpoints / episodes per run since those versions |
| `POST /api/action/<view>/<name>` | a user action that writes `user/dash.json` (`views.action(view, name)`, `fn(app, body)`); e.g. `runs/seen {"runs": [..]}`, `runs/pin {"run", "pinned"}`. Every cache key holds the settings version, so the page sees the change. Writes go through `settings.Settings`; no GET writes `dash.json` |
| `POST /api/selection {runs}` | the run bar's selection changed: records a first-selected run's color slot (`run_colours`) -> `{slots}` |
| `GET /api/view/<view>/<name>?runs=` | a view payload (cards, tables, trees; see below) |
| `GET /api/gallery/board?run=&set=&name=&step=[&viewer=][&b_run=&b_step=]` | a Gallery board (SVG) with the policy overlay, or an A - B difference |
| `POST /api/notes {run, text, [step], [cycle], [view_url], [supersedes \| tombstone]}` | append a note to `user/notes.jsonl` (`views/notes.py`) |
| `POST /api/compute {run, jobs?}` / `GET /api/compute` | start `bgrl-dash compute RUN --missing` detached (409 while the job lock is held) / its progress |

**Cache keys.** Every cached route (`/api/runs`,
`keys`, `events`, `ckpts`, `figure`, `view`) declares what its answer is a
function of, and `api.answer()` hashes that into the ETag BEFORE the
handler runs:

| Input | Why |
| --- | --- |
| route and the sorted query | the request itself (`runs`, `hl`, `x`, `key`, ...) |
| per run read: version, error, `collecting` | the data (an errored run keeps its last good version, so its error is in too) |
| `Settings.version` | colors, pins, last-seen, pools, eval roots (a counter: no dict dump) |
| notes version | notes appear on figures and payloads |
| run-list version, process boot id, `bgrl.__version__` | a new run in scope; versions restart per process |
| a 60-s bucket of the clock: `/api/runs`, `runs/*`, `run/*` only | last activity and data age; no other answer moves with the clock |

A matching `If-None-Match` is a 304 without building anything (also after
a restart of the memo: the tag is the key). Built answers are memoised as
JSON bytes in `api.AnswerMemo` (LRU, 256 entries / 64 MB) on the same key,
so a warm 200 only sends bytes. Views that also read background state
(`studies`, `pick`, `compare`, `cycling`, `gallery`, `notes`: study fits,
probe / value / gallery jobs) are built on every request, with
that state in the tag (`_etag` / `meta._etag`), and never memoised.
`/theme.css` is generated from `theme.py`.

Typical warm timings on CPU: a 304 and a memoised 200 take under 1 ms on
every route, and a 200 rebuilt from the snapshots 1-60 ms (a 6-panel
Health tab about 30 ms).

`GET /api/view/<view>/<name>?runs=` serves non-figure view payloads (cards,
tables, picker trees). A view module under `views/` registers them with
`views.payload(view, name)` and its figure panels with
`panels.panel(view, name)`; `views.load_all()` imports every module there,
so a new view only adds its file.

## The page (static/)

No build step, no npm, no framework (there is no node on this machine, so
JS is not unit-tested: keep it thin and decide everything that matters in
Python).

| File | Contents |
| --- | --- |
| `index.html` | header (game display name, nav, data age · next cycle, Refresh, "Auto-refresh 60 s", Copy link, Save view), banner, `<main>`, toast; an import map `"bgrl-dash/" -> "/static/"`. Modules import each other only by these bare names (a test checks), so `bgrl-dash export` can map them to inlined `data:` URLs that load under `file://` |
| `app.js` | nav built from the server's view registry (`/api/status` `.views` = `bgrl/dash/views/__init__.py` `VIEWS`: id, label, built, group, arity; only built views are shown, `?all=1` shows the rest greyed; a built view loads `views/<id>.js`; grouped as `.nav_groups` (`.nav-group` spans with a label, `.nav-sep` between)), hash router, refresh and 60 s auto-poll (only while the tab is visible; on by default when `/api/runs` says `autorefresh`, the user's change kept in the hash as `ar=1` / `ar=0`), delta toast from `/api/refresh`, stale banner when the server is unreachable (the last data stays); `#view=<name>` swaps in a saved view's hash; the Save view popover |
| `lib.js` | helpers for views: `readState` / `writeState` (hash state `#v=health&r=a,b&x=step`), `api()` (ETag revalidation via `cache: 'no-cache'`), `h()` (DOM), `emptyState({why, next, command})`, `draw(el, fig)` (`Plotly.react`; a figure with `meta.empty` becomes an empty state), `chart(url)` (lazy via IntersectionObserver; until its first figure it holds `skeleton()`: axes + gridlines in `--axis` / `--grid` and a centered spinner shown after 300 ms by CSS), `loadingView(el, title)` (a view's title + one skeleton panel on its first mount), `reloadCharts()`, `toast()`; components `info(text)` ((?) popover: hover, keyboard focus or click; `aria-describedby` names its text; `position: fixed`, placed inside the window; `"@<id>"` texts come from `/api/help`), `tip(id)` / `thx(label, help)`, `titleRow(title, help)`, `chip(label, {on})` / `chipGroup(label, chips)` (selected = filled, `aria-pressed`), `sentence()`; `hideEmptyColumns(root)` (a `table.data` column whose body cells are all empty or "–" gets class `col-empty`, hidden; a MutationObserver applies it to every table a view renders, again when a render fills it; opt out with class `keep-cols`). Snapshot mode: `SNAPSHOT` (parsed from `<script id="bgrl-snapshot">` in an export, else null); `api()` then answers from `SNAPSHOT.answers[snapKey(url)]`, gives an empty-state figure or a "not in this snapshot" error for anything else and refuses POSTs; `serverOnly(el)` disables a control with a tooltip |
| `views/<id>.js` | one ES module per view; default export `{mount(el, state, shell), update?, refresh?}`. A view appears in the nav when its registry entry has `built=True` |
| `views/notes.js` | not a view: the Run page's Notes and Replays cards and the saved-view calls used by `app.js` |
| `runbar.js` | the shared run bar (one selection model for every view): `normalizeSelection(state, shell)` (known runs of `r=`, at most 4, default the 2 most recently active, written back to the hash; an old `pr=` becomes `cr=`), `focusRun(state, ids)` (`cr=` when selected, else the first), `arityOf(view)` and `renderBar(el, state, view)` (view = the registry entry; payload `runs/bar?sel=`: chips with color swatch, name, alarm light, x; grey chips or a "+ Add run" menu (search over `search`, grouping by `rg=`) for the rest). Arity (1, 1): radio chips (`role=radio`, `aria-checked`), the focus run ◉, other selected runs `.context` (greyed); choosing an unselected run adds it (or replaces the focus when 4 are selected) and focuses it. Arity (2, 4): a hint while fewer than 2 are selected. `app.js` renders it on every view whose registry entry has an arity; the views have no run pickers of their own (`#runbar` carries `data-view` / `data-arity`) |
| `style.css` | layout on tokens only: every color, font size, spacing step, radius and shadow is `var(--token)` from `/theme.css` (tests grep for hex / `rgb()` outside `vendor/` and for px font sizes) |
| (no copy) `/static/vendor/plotly.min.js` | served from the pinned `plotly` Python package (`dash` extra, `plotly==7.2.0` -> plotly.js 4.1.1) by `vendor.py`; a test checks the plotly.js major. Upgrade: bump the pin, `pip install -U plotly`, run `pytest tests/unit/dash` and `tools/dash_smoke.py` |

### View update contract

A view must keep the reader's place when its own controls change:

- `mount(el, state, shell)` runs on the first visit to a view; later hash
  changes while the view is shown call `update` (falling back to `mount`).
  `app.js` restores `window.scrollY` after a same-view update as a guard.
- In-view controls (checkboxes, pills, selects) write state with
  `setInView(patch)` = `writeState(patch, {replace: true, notify: true})`:
  no history entry per click. Switching views still pushes a history entry.
- Charts are KEYED: a view that rebuilds its tree takes
  `keep = keepCharts(el)` first and creates each chart with
  `chart(url, {key, keep})`, `key` stable for the same panel across
  renders. A kept element moves into the new tree as is (no blank, no
  re-fetch) and is re-drawn in place with `Plotly.react` only if its url
  changed. Unkeyed charts are re-created and re-fetched.
- Long-lived controls with their own state (the Curves picker: scroll, open
  groups, search) are kept as elements for a given run set; only their
  checked states are synced. They are rebuilt only when the run set changes.
- Chart containers reserve their height (CSS `min-height`) before loading,
  so the document never collapses while charts load.
- `refresh()` re-fetches through `reloadCharts()`; kept charts keep their url.

`tests/browser/test_state_preserved.py` checks these rules (page and picker
scroll, open groups, request counts, minimum chart heights).

Smoke: `python -I tools/dash_smoke.py <URL> <png prefix> [views] [--figure /api/figure/...]`
(the URL may also be an export, `file:///.../mygame_<date>_health.html`)
(headless Edge via playwright) visits views, draws figures and fails on
console errors.

## The collector: what is re-read when

| Source | Read |
| --- | --- |
| `logs/metrics.jsonl` | Only the bytes after the saved offset, up to the last complete line; a partial line waits for the next call. If the file shrank or its first line changed (`--fresh`), the run is re-read from 0 and `ChangeSet.reset` is set. Events feed the run's `CycleFold`. |
| `eval/mini_c*/results.jsonl` | One tail per ledger; new studies are found by listing. New rows are handed out in `ChangeSet.ledgers`, not kept: consumers keep their own aggregates. |
| `archive/<step>/meta.json` | Read once per new step. A step that retention pruned stays in the index with `present: false` and its weights hash. |
| `state.json`, `config.json`, `segments.json`, `clocks.json`, `latest.json`, `code.json`, `run_file.json` | Re-read when the mtime changes. |
| `logs/*.log` | Newest mtime only (for the last activity). Kept in memory: it is not persisted and never bumps the version. |

Persistence is incremental, under `derived/runs/<run>/`:

| File | Holds | Written |
| --- | --- | --- |
| `fold.jsonl` | an append-only journal: `CycleFold.delta()` records (changed / dropped cycles, new timeline events and digests), checkpoint-index entries and mini-ledger tails that changed; a record with `"full": true` replaces all before it | one record when the newest cycle moves (a new cycle began, or a rollback), 1 MiB of log passed since the last such checkpoint, a checkpoint appeared / was pruned, or a mini ledger got rows; a full rewrite on the first write, a new log (`--fresh`) or once it exceeds 3x its compacted size + 1 MiB |
| `head.json` | `version`, the metrics tail AT the last fold checkpoint, `journal_bytes`, `compacted_bytes` | after every journal record |

A call that only adds events to the open cycle writes nothing; a call
with no data writes nothing. A new process loads the journal (cutting a
torn tail past `journal_bytes`), then replays `metrics.jsonl` from the
checkpoint offset: the result equals a cold read. The small files are not
persisted (re-read on start). The version jumps on a restart by the bytes
replayed, so an ETag of the previous process is never reused for other
content. A `state.json` of the old layout (STATE_VERSION 1) is migrated
once. `Collector.bytes_written` / `RunState.bytes_written` count what this
process wrote; one new cycle typically writes tens of kB, and the rest
of the cycle nothing. Each data change bumps the run's
`version`, which the API's cache keys use. Calls for one run are
serialized, and different runs are collected in parallel by the server's
refresher. With logs of a few MB, a cold collect takes under 1 s per run
and a no-change call under 30 ms.

## Metric keys

- **Metadata is not a metric.** `kind`, `pid`, `stage`, `ts`, `step`,
  `clocks`, `cycle`, `round`, `config_segment`, shards and generator are
  dropped.
- **Denied by default.** Per-actor perf, `shutdown.*`, histograms other
  than `perf.server.fill`, `alarms` and the `probe_kl` list are skipped.
  The `probe_kl` list gets its own table instead. Pass `allow=` (a game's
  declared `allow`) to bring a denied subtree back.
- **Lists.** A list is dropped unless its path matches `LIST_DIMS`: then it
  is one key with the index as a dimension:
  `held_out.<stream>.bss_by_decile` (decile) and
  `held_out.<stream>.calibration.<field>` (bin). `perf.server.fill` (the
  inference batch-size histogram, power-of-2 bucket -> count) fans out by
  bucket.
- **Fan-out ids become dimensions, not keys.** `per_family.3p.games` is
  the key `per_family.games` with dims `{family: 3p}`. The same applies to
  `entropy_norm` and `per_phase` (phase), `metrics.entropy` (phase, head),
  `per_entry` / `seating` (entry), `per_other_agent` (agent), `action_mix`
  (move), `metrics.ref_kl` (ref) and `trunc_by_reason` (reason). The key
  set therefore does not grow with checkpoints, families or actors (about
  150 keys per run for a typical game). Every dimension is a split-by option.
- **Roles.** `per_role.<role>.*` (the game role,
  `GameModule.role_of`) fans out by `role` and is not denied.
  `metrics.trained_rows.by_role` and `derived.rows_by_role` (learner vs
  other rows) fan out by `row_role`, so `role` always means the game role.
  No key has a `seat` dimension.
- **Declared (GameHooks.dash).** `allow` globs un-deny subtrees (a glob
  matches a key or anything under it); `fanout {container glob: [dims]}`
  turns the ids under a game container into dimensions after the
  framework's own fan-out (`declared_fanout`; the longest glob over the
  key's leading segments wins).
- **`game_diag`.** `game_diag.all.<k>` is the cycle value of
  `game_diag.<k>`. `by_family.<f>.<k>` and `by_split.<field>.<v>.<k>` are
  its splits. A split field whose only value is `None` is reported by
  `degenerate_splits`: its summary-split key names no spec key.
- **Groups.** Keys are filed under Self-play, Learner, Value, Strength,
  Throughput, GPU, Game, Seating or Other.
- **Default scale.** A declared label kind (`GameHooks.dash` labels)
  wins. Otherwise generic rules apply: `*_frac` / mixtures / results ->
  `prob`; counts -> `count`; `*_ms` -> `ms`. Anything else gets
  `key:<key>`, which is comparable only with itself.

## Help text

Every name a page shows (a chart or card title, a table column, a Health
area and each of its charts, a control whose effect is not obvious) has an
info icon whose text comes from `helptext.py`:

- **One source.** Metric keys: `METRICS` / `PREFIXES` (`keys.help_of`
  and the key catalogue's `help` column read them). Page items: `UI`. A
  view's payload `help` dict is looked up there; the page fetches the whole
  map once from `/api/help` (inlined in an export) and `lib.js` resolves
  `"@<id>"` strings (`hx(id)`, `tip(id, label)`, `thx(label, help)` for a
  table header, `titleRow(title, "@id")`). An unknown id is recorded in
  `window.__bgrlMissingHelp`; the browser test fails on any.
- **Style.** Written for a reader who knows RL basics: what it measures,
  then how to read it (good direction, typical value, warning sign). One
  sentence preferred, two at most (`MAX_SENTENCES`, `MAX_CHARS`); a longer
  text needs a `LONG_OK` entry with its reason. Plain words, no internal
  ids. `tests/unit/dash/test_help_texts.py` enforces coverage and length.
- **A game's own keys.** `GameHooks.dash` labels take `help`:
  `labels={"game_diag.turns": {"label": "turns per game", "help": "..."}}`.
  It wins over the framework text for every key its glob matches (the
  catalogue, the Curves picker and its info icon). A panel's `help` is its
  card's text. A metrics / figures entry given as `{fn, title, help,
  columns}` (core/dashdecl.py FnDecl; `DashDecl.fn_decl(kind, name)`) puts
  `help` on its card and `columns` on its table's own columns; without
  `help` the card shows the generic `game.metrics` / `game.figures` text.
- **Opting out.** A header that is data (a run name, an empty corner, a
  game function's own column without declared help) carries `data-nohelp`.
- **Health charts.** Each sub-panel title of a Health area is HTML with its
  own icon: `multiples.combine(..., html_titles=True)` hides the title
  annotation (the layout and the PNG download keep it) and lists the titles
  in `meta.panel_titles` [{x, y, text, full, help}]; `lib.js` `draw()`
  places them over the gap above each plot area. The area's icon has only
  the area text.
- **Row headers and group names** get an icon only where the name does not
  explain itself (`curves.GROUP_HELP`, `compare.GROUP_HELP`, the Studies
  health rows); `tools/make_help_inventory.py` lists every choice.
- **Stacking.** The popover is `position: fixed; z-index: 40`, but a sticky
  element with a z-index (the Runs Run column, sticky table heads, the page
  header, the Curves picker) traps it: style.css lifts such an element to
  z-index 41 while its popover shows (`:has(.info:hover, ...)`). A new
  sticky element with a z-index joins that selector list.

## Design tokens and components

- **Type scale**: `--size-title` 20 (page title, `h1`), `--size-section` 15
  (card title, `h2`), `--size-body` 13, `--size-meta` 12 (captions, table
  heads). `style.css` sets font sizes only through these.
- **Spacing** `--space-1..5` = 4 / 8 / 12 / 16 / 24 px; `--radius`,
  `--radius-sm`; `--elevation` (cards), `--elevation-pop` (popovers, toast).
- **Interaction**: a selected control is a filled chip in `--accent` with
  `--on-accent` text (nav, run bar, toggles), never an underline; focus is a
  2 px `--focus` outline.
- **Borders**: `--border-control` (#8a8a8a, >= 3:1 on
  `--surface`, `--page` and `--hover`; WCAG 1.4.11) outlines every button,
  input, select and chip; the faint `--border` is only for card edges
  beside a shadow. `button.action` is the style of a button that starts
  work (Compute, Sample, Freeze). `tests/unit/dash/test_accessibility.py` checks
  the contrasts.
- **Boards**: `--paper` / `--rule` equal `bgrl.render.theme` PAPER /
  RULE; a board image (`img.gal-board`, `img.game-svg`) sits on paper in a
  rule frame.
- **Status glyphs**: `.st.ok` ●, `.warn` / `.serious` ▲, `.bad` ■, `.muted`
  ○; `.st.new` makes the glyph and words bold, `.st.chronic` is a regular
  ◐ (new vs chronic differ in shape and weight). Compare's class glyphs
  (⇄ ◇ ∅ ≈) are never status glyphs.
- **Dates**: `fmt.datetime` (Python, `DATETIME_FORMAT` "%Y-%m-%d %H:%M",
  local) and `lib.js datetime()` write the one format; no page module uses
  the browser's locale formats.
- **Responsive**: the header's controls fold into the "…" menu
  below 1400 px; the nav scrolls sideways (own row below 1000 px); grids
  are one column below 1000 px, and lib.js asks every figure and view
  payload with `narrow=1` there (`figures.multiples.NARROW`: an
  auto-column grid becomes one column; `panels.narrowed` sets it for
  panels and payloads). `main` is centered at 1680 px.
- **Text alternatives**: a figure with `meta.alt_table`
  (`figures.base.alt_table`: the caterpillar, the anchor dot plot) gets a
  folded "Data table" after the chart (`aria-details`); the Cycling
  instability bar carries its reading in an `.sr-only` span.
- **Charts**: `lib.js PLOT_CONFIG` shows the modebar on hover with reset +
  PNG only; `describeChart` makes each chart a `role=figure` labeled by
  its card title and described by the card's subtitle lines. A figure's
  `meta.notes` (the range guard's "y scales differ per panel", a constant
  series' range) is one `.chart-note` line above the chart.
- **Copy**: sentence case; explanations go in `info()` popovers next to the
  title; no internal ids (backlog / chunk / plan ids, file globs) in any
  page string or payload (`tests/unit/dash/test_copy.py`).
- **Empty states**: one line with an icon inside a card or chart; a block
  only when it is the whole view (`.view > .empty`).

## Theme and figure rules

- **Colors come only from `theme.py`.** Run colors are four highlight
  slots: blue, brown, teal and grape. Every pair stays at least 17
  (OKLab ΔE ×100) apart for normal vision and 11 under simulated color
  blindness. Each sits at least 15.9 from every status hue and has at
  least 4.1:1 contrast on white. Status colors (good, warning, serious,
  critical) are never run colors, and status always comes with a word
  or shape as well. The diverging scale is blue to orange with a grey
  midpoint; the sequential scale is one blue hue.
- **One scale per axis.** A figure records the scale id of each y axis.
  Adding a series with another scale raises `ScaleMismatch`; use
  `multiples.combine` for stacked panels that share x.
- **No smoothing of estimates.** Dots with error bars, rolling medians
  and IQR bands are tagged `no_smooth`. The page's optional EMA applies
  only to the other series.
- **Runs.** At most 4 runs are highlighted. The rest are 1 px light grey.
  Colors come from the SELECTION (`colours.assign`): a run gets
  one when first selected, from the slots free in that selection, and
  keeps it as a preference (`dash.json` `run_colours`); two selected runs
  never share one. Requests pass the selection as `?hl=` (default: the
  requested runs), so Cycling's single focus run keeps its selection
  color; `runs/bar` and the Runs payloads take it as `?sel=` and record
  first-selection preferences (`DashCore.select_colours`). Listing runs
  assigns nothing. A fork's inherited prefix is drawn in the parent's
  color at 40% opacity. Direct end labels (the run id only, in text ink)
  appear when 2 to 6 runs are drawn; a 1-run figure has none. Runs NEVER
  get a legend entry, the Game tab included: the view's run bar
  and the end labels name them.

### Figure layout (`figures/layout.py`)

- **Size hints, not heights.** No figure sends `layout.height`. It carries
  `meta.size`: `single` (aspect 2.4, 220..420 px), `grid` (rows x cols,
  panel aspect 3.6, panel 120..240 px + 64 px chrome) or `rows` (event
  lane: 28 px per run); any of them may add `lane_h` px (the lane row). `lib.js` `figHeight()` turns it into a height from
  the chart's width (a browser test checks it equals `layout.height_for`)
  and a `ResizeObserver` keeps it in step. `base.figure(height=)` and
  `combine(panel_height=)` set the minimum.
- **Many panels -> grid.** `multiples.combine` stacks up to 4 panels in one
  column and lays out more as a grid (2 columns up to 6, else 3). Every x
  axis matches the first; tick labels only at the bottom of each column.
  Y is shared when every panel has the same scale id (or per row /
  `y_groups`), but a scale id names a unit, not a range: the RANGE GUARD
  (`multiples._share_ok`) keeps one y per panel when a panel's data would
  fill less than `SHARE_MIN_FRAC` (25%) of the shared span (log axes
  compare decades), and adds the note "y scales differ per panel".
  Panels with an explicit y range always share. Game panels take a scale
  per metric, so only the split values of one metric can share.
  Panel titles are small annotations above each panel (wrapped to the
  column width, see "Panel titles"); the y title stays only as units.
- **No legend on multiples; an encoding key instead.** `meta.encoding` =
  `[{mark, label}]` (marks `dot`, `line`, `band`, `dashed`, `dotted`,
  `tint`, `ring`, `faint`), recorded by the series builders
  (`layout.add_key`) and merged by `combine`. `lib.js` draws it once in the
  card header. A single chart may keep a legend only for entries that are
  not runs, top right above the plot.
- **One label pass per panel.** Run end labels and reference /
  threshold / anchor labels (queued by `layout.queue_label`) are placed
  together by `layout.place_gutter`, called once per panel axis from
  `finalize` / `flush_labels` / `combine`. Labels live only in the right
  gutter (or the column gap of a grid), never inside the plot: stacked
  when closer than `LABEL_GAP_PX` (17 px) at the panel's minimum height,
  each with a leader to its value. The gutter is sized from the longest
  label (`gutter_for`: chars x 7 px at 13 px + leader + pad) and recorded
  as `meta.gutter_px`. In a grid each column gap holds the widest gutter
  plus the next column's y ticks; when that leaves a panel narrower than
  `MIN_PANEL_PX` (220 px of a `MIN_GRID_PX` = 900 px plot), `combine`
  uses fewer columns. A run ending more than 2% of
  the x span before x max (a fork parent, a stopped run) is labeled only
  when its slot is free; otherwise it goes to `meta.unlabelled` and the
  run bar is its key.
- **Facets, not order dashes.** Split dimensions (metric, N,
  family, phase) are facets: one panel per value. Where up to 3 split
  values must share a panel, `layout.dash_map` keys the dash by the VALUE
  in natural order (`solid`, `dash`, `dot`), so a value has the same dash
  in every run; `key_dashes` names them in `meta.encoding`. Past 3 values
  (`needs_facets`) the caller facets instead. Color is always the run.
- **Panel titles.** The varying part comes first
  ("3p · bot:clock"); what every panel shares goes in the card header.
  `layout.wrap_title` wraps a title that does not fit its column to 2
  lines at " · " (else a space), then middle-ellipsises; the full title is
  kept for the hover tooltip. Never tail-truncated. Strength's anchor
  multiples are a grid of rows = anchor, columns = N, a pooled series as
  its own "mixed N" row.
- **Shared x, log ratios, thin marks.** Every stacked chart of
  a page gets one x range (`layout.pad_range` over the page's runs). The
  x-target ratio panels (probe KL x kl_target, ratio p95) use a log y by
  default (threshold 1); `?ys=linear|clip` (Health's "Ratio axis" chips)
  switches to linear or linear clipped at p99. With more than 2 runs on a
  panel, `base.thin_marks` shrinks checkpoint dots and draws CI bars 1 px.
- **Hover.** A line / dot figure hovers `x unified` with an x
  spike; `base.hover_rules` sets the header (`xaxis.unifiedhovertitle`:
  "metric · step 180,000"). `lib.js` draws the same x spike on every chart
  of the view (view-wide hover sync). Bars and heatmaps keep their own
  hover.
- **Thresholds.** `series.threshold_band` draws the threshold as a dashed
  line and tints only the x ranges where the series is out of bounds. Out
  on more than 80% of points: line only, and `meta.notes` gets "above
  limit on 92% of points" (Health puts it in the sub-panel title).
  Alarm episode tints (`series.episode_tints`) are drawn once over the
  union of the runs' spans (`span_union`), so overlapping tints never
  stack; a union over more than 80% of the visible x range is not tinted
  and gives the note "alarm episode over N% of the range".
- **Ranges.** A constant series gets a tight range (value +- max(10%,
  1e-3)) and a "constant at 100%" note instead of Plotly's 0..200%.
- **Titles.** Curves titles a chart with the key's help text (first
  sentence) and puts the raw key in the small subtitle; no y title repeats
  it.
- **The x axis is the training step by default.**
- **Events.** The event lane draws one glyph per lifecycle event per run.
  The Run page has the full lane (`events/lane`, `lane.event_lane`).
  Every grid that shares the x axis gets a thin lane ROW on top:
  `lane.attach(fig, ctx, x, alarms=, place=)` after the
  grid is built (Health cells and `health/stage_time`, Curves `chart`,
  Strength `elo` and `anchors`; Compare draws the Health cell figures).
  `lane.lane_events` reads the views' `events` tables (so memoised answers
  stay right): kinds `LANE_KINDS` (config_change, fork, rollback, resume,
  stage_fail, code_change); an event without a step goes to its cycle's
  step (`by_cycle`), with neither it is unplaced ("unplaced (n)" above the
  lane, list on hover); x = games / wall / active place via a `place`
  callback (Curves' `lane_place`). `lane.add_lane` squeezes the panels'
  y domains, adds one lane axis pair per grid column (x `matches` the
  panels'), glyphs in the run color, the `alarms` episode spans as thin
  bars, and guides (`GRID_GUIDE_KINDS` config_change / fork /
  rollback of highlighted runs) as dotted shapes on every panel plus an
  invisible hover point per panel naming the event and changed keys.
  `meta.size.lane_h` adds the lane's px to the height (`height_for`,
  `figHeight`); `meta.lane` {px, gap, f0, axes, events, unplaced,
  guides} lets `lib.js` `laneDomains` keep the lane at its px as the
  chart grows. Lane traces carry roles `event` / `guide` (not series).
- **Long series.** Above 2,000 points a series is LTTB-downsampled. At
  most 4 WebGL traces are used per figure.
- **Adding dark mode later.** Fill `theme.DARK` with every key of `LIGHT`
  (`check_tokens` lists any missing), choose its own steps and check them
  against the dark surface, then add `"dark"` to `MODES`.

Library pieces it shares with the rest of bgrl:

- `runtime.report.CycleFold`: the metrics fold, shared with the cycle report.
- `eval.ledger.read_pool`: ledger pooling with each game counted once.
- `analysis.probe.probe_policies` and `policy_distance`: policy records
  and the distances between them.

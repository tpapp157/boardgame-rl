# Game module: reference

[Map](../README.md) · Guide: [1. Game engine](../guide/01_game_engine.md)

Every field of `GameModule`, every member of a game state, and every hook,
with signatures. The explanations are in the guide chapters and topics
linked in the last column. The source of truth is `bgrl/core/game.py`.

Import the contract from `bgrl.core`: `GameModule`, `GameHooks`,
`StreamSpec`, `AuxHook`, `EmptyGameConfig`. A game may import nothing from
bgrl above `bgrl.core` (checked by T8).

## GameModule

A frozen dataclass; all arguments are keywords. It checks its fields when
it is built and raises `ConfigError` on a bad value.

### Required

| Field | Type | Meaning | See |
| --- | --- | --- | --- |
| `name` | str | short id of the game | [ch. 1](../guide/01_game_engine.md#the-gamemodule) |
| `max_seats` | int >= 1 | the largest player count | [ch. 1](../guide/01_game_engine.md#the-gamemodule) |
| `outcome` | `"ffa"` / `"coop"` | every seat for itself, or one shared result (`"teams"` is not implemented) | [players](../topics/players_seats_roles.md#co-op-and-solo-games) |
| `streams` | tuple of `StreamSpec` | the reward streams; names unique | [ch. 1](../guide/01_game_engine.md#results-returns-and-reward-streams) |
| `phases` | tuple of str | every phase name; at most 127; names starting with `_` are reserved | [ch. 1](../guide/01_game_engine.md#how-it-works) |
| `hidden_info` | bool | any seat holds a secret | [hidden information](../topics/hidden_information.md) |
| `encoder` | object | the encoder ([encoder schema](encoder_schema.md)) | [ch. 2](../guide/02_encoder.md) |
| `new_state` | `(spec, seed, cfg) -> state` | builds a game | [ch. 1](../guide/01_game_engine.md#the-minimum-new_state-and-specs) |

### Optional

| Field | Type / default | Meaning | See |
| --- | --- | --- | --- |
| `primary_stream` | str / `"win"` | the stream that decides results; `"prob"` kind in `"ffa"` games | [ch. 1](../guide/01_game_engine.md#results-returns-and-reward-streams) |
| `has_chance` | bool / `False` | the game draws random values during play | [randomness](../topics/randomness_and_replay.md) |
| `simultaneous_phases` | tuple / `()` | phases in which seats choose without seeing each other's choice | [rules](../topics/rules_modeling.md#simultaneous-choices) |
| `max_decisions_per_turn` | int or None / None | the most decisions one turn holds; checked by T1 | [rules](../topics/rules_modeling.md#games-that-might-not-end) |
| `spec_generators` | `{name: (rng, params, cfg) -> spec}` / one giving `{}` | variants for self-play | [ch. 8](../guide/08_selfplay.md) |
| `eval_specs` | `(cfg) -> {family: [spec, ...]}` / `{"default": [{}]}` | variants for evaluation | [ch. 10](../guide/10_evaluation.md) |
| `turn_cap` | `(spec) -> int or None` / None | truncation turn | [rules](../topics/rules_modeling.md#games-that-might-not-end) |
| `decision_cap` | `(spec) -> int or None` / None | hard decision limit; passing it is an engine error | [rules](../topics/rules_modeling.md#games-that-might-not-end) |
| `role_of` | `(spec, seat) -> str` or None / None | the role of a seat in an asymmetric game | [players](../topics/players_seats_roles.md#asymmetric-sides) |
| `turn_unit` | str / `"player_turn"` | the name of the unit `state.turn` counts, shown in reports | - |
| `config_cls` | dataclass / `EmptyGameConfig` | game settings, set in runs as `game.*` | [config](config.md) |
| `defaults` | `{dotted path: value}` / `{}` | run settings for this game, such as `{"model.dim": 256}` | [ch. 3](../guide/03_model.md) |
| `bots` | `{name: (state, rng) -> move}` / `{}` | scripted players, used as `bot:<name>`; `random`, `greedy1`, `minimax_k` are reserved | [ch. 1](../guide/01_game_engine.md#common-options) |
| `hooks` | `GameHooks` / empty | optional hooks (below) | - |
| `requires_bgrl` | PEP 440 str or None / None | supported bgrl versions, checked on load | [ch. 1](../guide/01_game_engine.md#common-options) |

`defaults["model.builder"]` names a custom model builder
([custom models](../topics/custom_models.md)).

### Helpers on the module

| Member | Returns |
| --- | --- |
| `num_players(spec)` | `spec["num_players"]`, default `max_seats`; `ConfigError` outside 1 to `max_seats` |
| `roles(spec)` | the role of each seat, or None |
| `stream(name)`, `stream_index` | a `StreamSpec` by name; `{name: index}` |
| `phase_index(phase)` | the index of a phase; `"_chance"` gives -1 |

## StreamSpec

`StreamSpec(name, kind, scale=1.0, loss=None, lam=1.0)`

| Field | Meaning |
| --- | --- |
| `name` | the key in `returns()` |
| `kind` | `"prob"`: values in [0, 1]; `"real"`: game units |
| `scale` | `"real"` values are divided by it for training; choose it so typical values are near 1 |
| `loss` | `"bce"` for prob; `"mse"` or `"hlgauss"` for real. A declaration only: the value head is chosen with `model.value_family` ([ch. 3](../guide/03_model.md#value-heads-per-stream)) |
| `lam` | the per-stream lambda of the training targets, in [0, 1] ([learning algorithm](learning_algorithm.md)) |

## Game state

A state is any object with the required members; it need not import bgrl.
The framework reads the optional members with `getattr`.

### Required

| Member | Meaning |
| --- | --- |
| `num_players: int` | seats in this game |
| `current_player: int` | the seat to decide; -1 at an explicit chance node |
| `turn: int` | never decreases; out-of-turn decisions keep the turn that caused them |
| `phase: str` | a declared phase, or `"_chance"` |
| `legal_moves() -> list` | the current player's moves, in a stable order; `[]` at a terminal |
| `apply(move)` | plays a move in place; ends with `settle`; `EngineError` if illegal |
| `is_terminal() -> bool` | the game has ended |
| `returns() -> {stream: (n,) array} or None` | results at a terminal, else None |
| `clone() -> state` | an exact, independent copy, random streams included |

### Optional

| Member | Meaning | See |
| --- | --- | --- |
| `resample_hidden(player, rng) -> state` | a clone with everything `player` cannot see redrawn, and future chance reseeded; required by planners when `hidden_info` or `has_chance` | [hidden information](../topics/hidden_information.md#how-to-use-it) |
| `heuristic_value(player) -> {stream: (n,)}` | an estimate per seat; enables `bot:greedy1` and `bot:minimax_k` | [ch. 1](../guide/01_game_engine.md#common-options) |
| `raw_outcome() -> {name: (n,)}` | final results in game units; evaluation reports margins on the first entry; T11 uses all to find ties | [ch. 1](../guide/01_game_engine.md#common-options) |
| `state_digest() -> dict` | public facts after each move, stored in saved games | [randomness](../topics/randomness_and_replay.md#state-digests) |
| `rng_for(purpose) -> Generator` | a named random stream (from `RngStreams`) | [randomness](../topics/randomness_and_replay.md) |
| `chance_outcomes() -> [(outcome, prob)]`, `apply_chance(outcome)` | explicit chance nodes, for exact tree walks | [randomness](../topics/randomness_and_replay.md#exact-chance-nodes) |
| `is_truncated() -> bool` | the game was cut off by the engine itself | - |
| `game_time: float` | the game's clock: never decreases, depends only on past moves | [long games](../topics/long_games.md) |
| `trace: list or None` | an engine log of settled plies, shown in play tools | [ch. 12](../guide/12_rendering_and_ui.md) |
| `last_ply_blocks_undo: bool` | the last move revealed something; interactive undo is refused | [hidden information](../topics/hidden_information.md#options) |
| `move_blocks_undo(move) -> bool` | this move, once played, cannot be undone | [ch. 12](../guide/12_rendering_and_ui.md) |

## GameHooks

A frozen dataclass of optional hooks; every field defaults to None (the
framework's default behavior). A misspelled name fails when the module is
built. `kingmaking_diag` is reserved: setting it raises `ConfigError`.

### Pipeline

| Hook | Signature | Meaning | See |
| --- | --- | --- | --- |
| `diag_game` | `(state, record) -> dict` | per-game numbers, at the end of each self-play game | [ch. 6](../guide/06_reading_a_run.md) |
| `summarize_round` | `(diags: list[dict]) -> dict` | aggregates `diag_game` results per round, overall and per spec family | [ch. 6](../guide/06_reading_a_run.md) |
| `summary_splits` | list of spec keys (or a callable returning one) | also splits the round summary by these spec keys; checked by T26 | [ch. 6](../guide/06_reading_a_run.md) |
| `cycle_report_columns` | `[(key, fmt)]` | columns of the round summary shown in the cycle report | [ch. 6](../guide/06_reading_a_run.md) |
| `crash_context` | `(state) -> dict` | extra facts written into a crash dump | [ch. 6](../guide/06_reading_a_run.md) |
| `aux_targets` | `{name: fn or AuxHook}` | targets for aux heads | [aux heads](../topics/aux_heads.md) |
| `shaping_potential` | `(state) -> {stream: (n,)}` in game units | a dense estimate for reward shaping | [long games](../topics/long_games.md) |
| `rank_key` | `(state) -> [tuple per seat]` | the tie-break chain, higher is better | [players](../topics/players_seats_roles.md#tie-breaks) |
| `permute_seats` | `(spec, perm) -> spec` | the spec with seats permuted; lets T11 test seat swaps | [players](../topics/players_seats_roles.md#options) |

### Interactive

`describe_move` is required by the play tools; the rest are optional.
Chapter 12 explains them.

| Hook | Signature | Meaning |
| --- | --- | --- |
| `describe_move` | `(state, move, viewer=None, form="long") -> str` | a move in words; `form` is `"long"` or `"short"` |
| `move_visibility` | `(state, move) -> "public" / {"seats": [...]} / "reveal_later"` | who sees a move; default: public, or the mover only in a hidden-information game |
| `notation` | `(state, move) -> str` | a compact name players can type, unique among the legal moves |
| `parse` | `(state, text) -> move or None` | reads typed notation |
| `prompt` | `(state, viewer) -> str` | the question shown to the player; default: the phase |
| `text_view` | `(state, viewer, view) -> str` | the position as text |
| `view_json` | `(state, viewer) -> dict` | the position as JSON for clients |
| `rules_text` | `(spec) -> str` | the rules for a variant |
| `compact_legal` | `(state, viewer, legal) -> str` | a short legal-move list for language-model players |
| `spec_options` | `(config) -> {"presets": {name: spec}}` | named setups; default: the eval specs |
| `default_view` | `(spec, viewer) -> dict` | initial view settings |
| `render` | `(state, view) -> drawing` | the board as a drawing (SVG layers) |
| `render_static` | `(spec, view) -> drawing` | the parts of the drawing that never change |
| `render_size` | `(spec, view) -> (w, h)` | the drawing's fixed size; checked by T16 |
| `move_ui` | `(state, viewer, legal) -> [{anchor_paths, hints}]` | clickable moves, aligned with `legal`; see [Move UI hints](#move-ui-hints) |
| `describe_anchor` | `(state, anchor, viewer) -> str` | hover text for a part of the drawing |
| `anchor_of_entity` | `(state, seat, tensor, row) -> anchor or None` | the anchor of row `row` of the entity set `tensor` of `seat`'s encoding; the analyzer draws saliency there |
| `diff_events` | `(prev, move, cur) -> [event dict]` | events shown after a move; see [Events](#events) |
| `trace_to_events` | `(prev, move, cur, entries) -> [event dict]` | events from the engine trace |
| `reveal_ply` | `(prev, move, cur) -> bool` | this move reveals earlier `"reveal_later"` moves |
| `omniscient_kinds` | collection of event kinds | events only a revealing viewer sees |
| `queries` | `{name: {on, anchor_prefix, fn, label}}` | previews on hover or modifier-click; see [Queries](#queries) |
| `macros` | `(state, seat, anchor, auto) -> [macro]` | several plies in one gesture; default: `auto`, generated from `move_ui`; see [Macros](#macros) |
| `orientations` | sequence of str | board orientations a viewer can choose; the choice arrives as `view.orientation` |
| `legal_for` | `(state, seat) -> list` | a seat's moves in a simultaneous phase |
| `analyzer_extras` | `(state, seat, outputs) -> [{label, value or text}]` | extra rows in the analyzer |
| `hidden_tokens` | `(state, seat) -> tuple[str]` | strings a seat must never be shown; T15 searches for them |

#### Move UI hints

Each `move_ui` entry is `{"anchor_paths": [[anchor, ...], ...], "hints": {...}}`;
`{}` puts the move in the action bar. A path is the anchors clicked in order;
a move may have several paths.

| Hint | Value | Effect |
| --- | --- | --- |
| `blocks_undo` | bool | the move cannot be taken back; default: the state's `last_ply_blocks_undo` after it |
| `select` | `{"group", "key", "min", "max", "multiset"}` | the move adds `key` to a multi-select `group` |
| `select` | `{"group", "done": true}` | the move confirms the selection |
| `widget` | `{"kind": "number", "value"}` | moves of one group become a number input |
| `arrow`, `badge`, `detail` | | drawing hints for the client |

#### Events

An event dict from `diff_events` or `trace_to_events` has `kind` and
`text`, and optionally `seat`, `visibility` (as `move_visibility`),
`text_public` (what others read of a hidden event), `text_by_seat`
(`{seat: text}`), `text_full`, `auto`, `chance`, `data` and `pause_ms`.
Kinds listed in `omniscient_kinds` reach only viewers that may see
everything.

#### Queries

`queries = {name: {"on": "hover" | "modifier-click", "anchor_prefix": str,
"fn": fn, "label": str}}`, with
`fn(state, viewer, anchor, ctx) -> {"overlays": overlay, "text": str}`.
`ctx` holds the client's gesture state (`phase`, `selection`, `piece`,
`modifiers`). In a hidden-information game, `fn` runs on a state resampled
to the viewer's information, so a query cannot leak.

#### Macros

A macro is `{"id", "label", "cost", "steps": [{"move", "anchors", "label"}]}`.
The default lists every chain of the seat's own plies (up to 6) whose last
step ends on the clicked anchor; a chain stops at a move that blocks undo,
a chance event, the end of the game or another seat's turn. A game's
`macros(state, seat, anchor, auto)` receives that list as `auto` and
returns its own.

### Conformance and dashboard

| Hook | Signature | Meaning | See |
| --- | --- | --- | --- |
| `fixture_states` | `() -> [(spec, seed, moves)]` | positions that reach rare phases; joins the kit's checks | [ch. 4](../guide/04_check_and_play.md#rare-phases-and-dead-ends) |
| `dash` | dict | the game's names, metrics and panels in the dashboard; checked by T25 | [dashboard declarations](../topics/dashboard_declarations.md) |

## AuxHook

`AuxHook(fn, kind="per_step", form="step")`: an `aux_targets` entry with
options. A plain callable means `AuxHook(fn)`.

| Field | Values | Meaning |
| --- | --- | --- |
| `form` | `"step"` | `fn(record, t) -> (target, mask)`, once per step |
| | `"record"` | `fn(record, final_state) -> (targets, masks)`, once per record |
| `kind` | `"per_step"` | an ordinary target |
| | `"outcome"` | an outcome-like target, kept on value rows only |

See [Aux heads](../topics/aux_heads.md).

## Functions

| Function | Meaning |
| --- | --- |
| `settle(state, *, max_iter=10000, apply=None) -> int` | plays forced moves until a real choice, a chance node or a terminal; `NoLegalMovesError` at a dead end |
| `tie_split(scores) -> array` | win shares: the top scores split 1 equally |
| `load_game("module:attr") -> GameModule` | imports a game and checks `requires_bgrl` |
| `planning_state(gm, state, player, rng)` | what a planner may search: `resample_hidden` or a clone |
| `check_returns(gm, returns, n)` | checks a terminal's returns; `EngineError` on a violation |

All in `bgrl.core.game`. `completable` is in `bgrl.core`
([multi-part moves](../topics/multi_part_moves.md)).

## Errors

All in `bgrl.core.errors`; each carries a `context` dict that is copied into
crash dumps.

| Error | Raise it when |
| --- | --- |
| `EngineError` | the rules fail: an illegal move, an impossible state |
| `NoLegalMovesError` | (raised by `settle`) an unfinished game has no legal move |
| `ConfigError` | a spec or setting is invalid |
| `SchemaError` | data does not match the schema |
| `AgentError` | (raised by the framework) an agent failed to give a legal move |

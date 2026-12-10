# bgrl.play (and bgrl.render)

Interactive play for humans and programs, from one transport-free session
core (`bgrl.play`), and the shared rendering engine for the live UI,
replays and analysis frames (`bgrl.render`). Back to the
[main README](../../README.md).

## Entry points

| Command | Module | What it does |
| --- | --- | --- |
| `bgrl-play` | `cli.py` | terminal play, in-process (`--local`, default) or against a server (`--url`) |
| `bgrl-serve` | `http.py` | HTTP API + browser client (`web/`) for one game, bound to 127.0.0.1 |
| `bgrl-replay` | `replay_cli.py` | GameLog / shard record / crash dump -> PNG frames or GIF, or text frames |
| `bgrl-agent-check` | `agent_check.py` | protocol v1 conformance of an external agent program |
| `bgrl-fixture record / verify` | `fixtures.py` | canonical GameLog fixtures with per-ply snapshots |
| Python | `api.py` | `new_local_session(game, vs=[...])` and re-exports |

```bash
bgrl-play --game bgrl.games.goofspiel:GAME --vs bot:random
bgrl-serve --game mygame.game:GAME --port 0             # prints http://127.0.0.1:PORT/?k=SECRET
bgrl-agent-check python -I bgrl/play/reference_agent.py
```

### Controllers

Each seat is driven by a controller string (`controllers.py`):
`external:<name>` (a human or registered program), `bot:<name>`,
`agent:<checkpoint id>` (NN agent through `LocalInference`, wired by
`bgrl-serve`; a local `bgrl-play` session refuses it) and `py:<name>`
(trusted in-process registry; never accepted over HTTP).

## Key modules

| Module | Contents |
| --- | --- |
| `session.py` | the `Session`: one game, one writer, many principals; undo, branching, playback |
| `manager.py` | `SessionManager`: many sessions, tokens, autosave (`<runs_root>/sessions/`) and resume |
| `history.py`, `gamelog.py` | plies, keyframes, variations; viewer-redacted GameLogs and chance logs |
| `events.py`, `views.py` | events and move visibility; per-principal snapshots (the hidden-information guarantee) |
| `hooks.py` | resolved interactive hooks with defaults, move refs, capability check |
| `textview.py` | the text fallback: any game renders as text with no UI code |
| `macros.py`, `queries.py`, `overlays.py` | multi-ply gestures and set selection; hover queries; derived overlays |
| `analyzer.py` | policy / value diagnostics for one decision |
| `inference.py` | NN agents in sessions |
| `external.py`, `reference_agent.py`, `aec.py` | subprocess protocol v1, a stdlib reference agent, a PettingZoo-AEC-shaped script wrapper |
| `types.py`, `jsonschema.py`, `schemas/` | interactive types, error model, JSON Schemas (regenerate with `tools/make_play_schemas.py`) |
| `httpcore.py` | the local-HTTP core shared by `bgrl-serve` and `bgrl-dash` (stdlib only). `HttpApp` binds 127.0.0.1 and applies the security checks: Host header against DNS rebinding, the launch-secret cookie from `/?k=`, Origin and Content-Type on POST, a body size limit, static files only from fixed directories. Also `Router`, `Ctx`, `Cached` (ETag, `If-None-Match` -> 304), `Raw` (non-JSON results), `KeyedLock` (serialise work per key) and `check_id` (ids from a known set, never paths). `http.py`'s `PlayServer` is an `HttpApp` that uses `PlayError` |

## bgrl.render

Depends on `bgrl.core` only and never imports `play` or torch. PyMuPDF is
imported lazily (`play` extra).

| Module | Contents |
| --- | --- |
| `svg.py` | SVG builder with anchors; bundled DejaVu Sans in `fonts/` |
| `overlay.py`, `theme.py` | overlay primitives on anchor geometry; named and seat colours, heat scales |
| `raster.py` | SVG -> PNG (glyph-outline text) |
| `frame.py`, `panels.py`, `writer.py` | replay frame composer, report panels, palette-stable frame/GIF writer |
| `output.py`, `cache.py` | render value types; LRU render cache |

A game opts into graphics with the `render`, `render_static`,
`render_size`, `move_ui` and `describe_anchor` hooks (see
[Rendering and UI](../../docs/guide/12_rendering_and_ui.md)).

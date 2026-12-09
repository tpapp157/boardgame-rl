# Interactive play

[Docs index](README.md)

Any game can be played by humans in a terminal or a browser, and by
programs through the Python API or a subprocess protocol. All of these use
one session core (`bgrl.play.session`). The session filters hidden
information separately for each viewer.

## Terminal

```bash
bgrl-play --game bgrl.games.goofspiel:GAME --vs bot:random
bgrl-play --game bgrl.games.goofspiel:GAME --seats 0,1          # hot seat
bgrl-play --game bgrl.games.goofspiel:GAME --vs bot:random legal   # run one command and exit
```

`bgrl-play` reads commands from stdin:

- `state`, `view`, `legal`, `text`
- `move <id | notation | json>`, `undo`, `resign`
- `ai step [n]`, `ai turn`
- `history`, `branch <ply>`, `variation <n>`
- `save [name]`, `load <name>`, `saves`
- `diag`, `set ...`, `restart`
- `help`, `quit`

Other options:

- `--preset` / `--spec`: pick the game variant.
- `--seed`: fix the random seed.
- `--mode diagnostic`: start in diagnostic mode.
- `--json`: print one JSON object per line.
- `--session SID`: resume an autosaved session.

Local sessions autosave under `<runs_root>/sessions/<sid>/`.

## Browser

```bash
bgrl-serve --game mypkg.game:GAME --port 0
```

The server prints a URL such as `http://127.0.0.1:PORT/?k=SECRET`. Open it
to set up a game in the bundled web client. The client draws the board if
the game provides render hooks, and falls back to text otherwise. To play
the same server from the terminal:

```bash
bgrl-play --game mypkg.game:GAME --url "http://127.0.0.1:PORT/?k=SECRET"
```

Server options for trained agents and the board:

- `--per-run N`: how many checkpoints the setup dialog lists per run, newest
  first (default 5).
- `--agents run/step,...`: checkpoints pinned at the top of that list. Use it
  for a good checkpoint from the middle of a run. An unknown id stops the
  server at start-up.
- `--heat-style fade | flat`: how the policy heat is drawn. `fade` (default)
  makes strong moves opaque and leaves out anchors below 1% of the mass, so
  the board stays readable. `flat` is the old look with one constant opacity.
  `bgrl-replay` has the same option.

When a game ends, seats are ranked by the primary return. If the game has a
`rank_key` hook, it breaks ties, as in the evaluation ledger: in a 3-player
game with a 0/1 win stream, second and third place are then told apart.

The server is built for local use only:

- It binds to 127.0.0.1.
- It checks the Host and Origin headers.
- Every API call needs the launch secret.
- Players are identified by bearer tokens.
- It never accepts commands, module names or file paths from the client.

## Seat controllers

| Controller | Seat played by |
| --- | --- |
| `external:<name>` | a human or a registered program |
| `bot:<name>` | a free or game bot |
| `agent:<checkpoint id>` | a trained network, run through `LocalInference` (`bgrl-serve --device cpu\|cuda`) |
| `py:<name>` | a trusted in-process Python function or agent; never accepted over HTTP |

`agent:` controllers are wired up by `bgrl-serve`. A local `bgrl-play`
session has no network backend, so to play against a checkpoint, use
`bgrl-serve` in the browser or `bgrl-play --url`.

## Python API

```python
from bgrl.play.api import new_local_session

s, me = new_local_session("bgrl.games.goofspiel:GAME", vs=["bot:random"])
obs = s.observe(me)
s.submit(me, obs.snapshot.legal[0].id, obs.snapshot.version)
```

`bgrl.play.aec` wraps a session in a PettingZoo-AEC-like interface for
scripts.

## External agents

A program in any language can play through **subprocess protocol v1**: it
talks newline-delimited JSON over stdin and stdout. To check a program against the
protocol:

```bash
bgrl-agent-check python -I bgrl/play/reference_agent.py
```

`bgrl/play/reference_agent.py` is a standard-library random mover.
`docs/examples/llm_agent_sketch.py` sketches an LLM-backed agent. Register
programs for `bgrl-serve` with `--programs FILE`. They then appear as
`external:<name>` seats. The tournament engine does not accept external
entrants yet.

## Replays

```bash
bgrl-replay --gamelog game.json --out frames/ --gif
bgrl-replay --shard RUN_DIR/experience/shard_000003.bgrl.gz --game-idx 7 --out frames/
bgrl-replay --crash RUN_DIR/crash_logs/FILE.json --text
```

- `--viewer omniscient | spectator | seat:N` renders what one viewer saw.
- `--models` adds policy and value overlays from checkpoints.

PNG output needs the `play` extra.

## Analyzer and diagnostic mode

In diagnostic mode, a session can show an agent's policy and value for the
current decision (`bgrl.play.analyzer`). The overlays are drawn on the
board when the game renders.

**Heat of another seat.** By default the board shows the heat of your own
seat. `session.render(p, overlays=("mass",), seat=K)`, or `seat=K` on
`GET /render`, shows seat K's. The rules are those of `GET /diagnostics`:

| Who asks | A seat they hold | Any other seat |
| --- | --- | --- |
| a player, or the read-only link of an agent's seat | allowed | refused |
| a spectator | - | refused |
| the host | allowed | allowed, and marks the host as spoiled |

The board stays your own view. Heat that belongs to the other seat's private
zone, such as its hand, is never drawn on yours.

**Values are one seat's view.** The value table is titled *value as seen by
P{k}*: it is computed from seat k's encoding (its information set). For a
model whose value stream uses the `seat_vector` family, one forward gives
every seat's value: seat k's belief about each player's outcome. Without
it, only seat k's own value is shown (and, for a 2-player win
probability, the other seat as 1 - v). Two things to keep in mind:

- In a hidden-information game, seat k's estimate for another seat is a
  belief over that seat's hidden cards, not that seat's own estimate. The
  block depends only on what seat k can see, so it shows a seat-k viewer
  nothing new; another seat's own view stays behind the diagnostic reveal
  rules.
- Self-play trains the value head on the encoding of the seat that is to
  act. A view from a seat that is not to move is off that training
  distribution and can disagree with the acting seat's view; trust the
  acting seat's row most.

# External agents

[Map](../README.md) · Used in: [13. Play and inspect](../guide/13_play_and_inspect.md)

**Read this when** you want a program outside bgrl (a search engine, a
rule-based player, a language model) to play your game, or you want to
drive games from a Python script.
**Skip it when** people, bots and checkpoints are the only players.

## The problem

A comparison with another program, or a language model as an opponent,
needs that program to see the game the way a player does and to answer
with legal moves. Wiring it into the engine directly would give it the
whole state, secrets included, and would tie it to Python.

## How it works

bgrl offers two ways in, both built on the session of
[chapter 13](../guide/13_play_and_inspect.md), so each player receives
only its own view:

| Way | For | The player |
| --- | --- | --- |
| **protocol v1** | programs in any language | runs as a subprocess and talks JSON lines over stdin and stdout |
| **the Python API** | scripts, tests, experiments in Python | calls `Session.observe` and `Session.submit` |

A registered program plays as an `external:<name>` seat in `bgrl-serve`.
Programs report no move probabilities, so they never produce training
data, and `bgrl-eval` does not accept them as entrants.

## How to use it

**A program.** The program reads one JSON object per line and answers
`hello` and every `decide`. This is the whole of a random player
(`bgrl/play/reference_agent.py`, standard library only):

```python
for line in sys.stdin:
    msg = json.loads(line)
    kind = msg.get("type")
    if kind == "hello":
        send({"type": "hello", "protocol": 1, "name": "rand", "version": "1",
              "forms": ["json"], "multi_game": True, "wants_observe": False})
    elif kind == "decide":
        move = secrets.choice(msg["legal"])
        send({"type": "move", "game_id": msg["game_id"], "req_id": msg["req_id"],
              "id": move["id"]})
    elif kind == "quit":
        return 0
```

`send` writes one line of JSON and flushes. Check a program against the
protocol before using it:

```bash
bgrl-agent-check --game mygame.game:GAME python -I bgrl/play/reference_agent.py
```

```
check      result  detail
---------  ------  ------
handshake  PASS    rand v1 forms=['json'] multi_game=True wants_observe=False
games      PASS    3 games: 18 plies, returns [0.0, 1.0]; ...
timeout    PASS    answered within the 1 ms deadline (+ grace); ...
stale      PASS    stale reply dropped; new request matched (('play', 2, 0))
rewind     PASS    answered at ply 0 after rewind (('play', 10, 1))
PASS
```

Register it in a JSON file and start the server with it; it then appears
as `external:rand` in the setup dialog:

```json
{"rand": {"cmd": ["python", "-I", "bgrl/play/reference_agent.py"], "multi_game": true}}
```

```bash
bgrl-serve --game mygame.game:GAME --programs agents.json
```

Without `--programs`, the server reads `<runs_root>/agents.json` if it
exists. The registry is read only on the server side: a browser can
choose a registered program, never start a command.

**The messages.**

| From bgrl | Fields | The program answers |
| --- | --- | --- |
| `hello` | `protocol`, `game`, `framework_version`, `forms` offered, `rules_text` | `hello` with `protocol: 1`, `name`, `version`, the `forms` it wants, `multi_game`, `wants_observe` |
| `new_game` | `game_id`, `seat`, `spec_summary` | nothing |
| `decide` | `game_id`, `req_id`, `ply`, `obs`, `legal`, `deadline_ms` | `move` with `id` (or `notation`, or `move` as JSON), `resign`, or `error` |
| `observe` | `game_id`, `events` (only with `wants_observe`) | nothing |
| `rewind`, `sync` | `game_id`, `to_ply` / `history` (after an undo or a load) | nothing |
| `end` | `game_id`, `result` | nothing |
| `quit` | | exits |

Every reply to `decide` repeats its `game_id` and `req_id`. Each entry of
`legal` has `id`, `notation`, `label`, `group` and `move`. The observation
comes in the forms the program asked for:

| Form | `obs[...]` holds | Good for |
| --- | --- | --- |
| `json` | `ply`, `turn`, `phase`, `prompt`, `acting_seat`, `num_players`, and `view` (the game's `view_json` for this seat) | programs |
| `text` | the board as text, the prompt and a compact legal list | language models, one prompt per decision |
| `text_delta` | the events since the last decision, the changes to the private view, the legal list | language models that keep a transcript: far fewer tokens |

**A language model.** `docs/examples/llm_agent_sketch.py` shows the shape
of a language-model player: it asks for `text_delta`, keeps a transcript
per game, and answers with a notation. Connect `complete()` to your model's
API. The game's `rules_text` and `compact_legal` hooks
([chapter 12](../guide/12_rendering_and_ui.md#common-options)) decide how
much the model understands.

### From Python

```python
from bgrl.play.api import new_local_session

s, me = new_local_session("mygame.game:GAME", vs=["bot:high"], seed=1)
obs = s.observe(me)
s.submit(me, obs.snapshot.legal[0].id, obs.snapshot.version)
```

`observe` returns what that seat may see: the snapshot (position, legal
moves, who is awaited, the version) and the events. Every change needs
the snapshot's `version`, so a stale decision is refused instead of
applied to a newer position. With `playback="manual"` (the default), step
the bots with `s.step_agent(me, version, until="external")`.

`bgrl.play.aec.AECEnv(gm, spec)` wraps a game in an interface shaped like
PettingZoo's AEC: observations are the encoder's tensors and an action
mask, actions are flat cell indices. Use it for quick baselines from
existing scripts; it is not how bgrl trains.

## Options

| Option | Default | Use it when | Effect |
| --- | --- | --- | --- |
| `multi_game` (registry, hello) | true | the program cannot play several games at once | one process per game |
| `forms` (hello) | | always | the observation forms the program receives |
| `wants_observe` (hello) | false | the program tracks other seats' moves itself | `observe` messages with the events it may see |
| `cwd`, `env` (registry) | | the program needs a working folder or settings | passed to the process |
| `--deadline-s` (agent-check) | | testing a slow program | the decision deadline |
| `on_failure` (session setting) | | a program may crash or time out | per seat: `forfeit`, `random_move` or `abandon` |

## Check it

- `bgrl-agent-check` tests the handshake, full games, a missed deadline,
  a stale reply and a rewind.
- The program's stderr goes to a log file (`--log-dir`; `agent_logs/` in
  the server), never into the protocol.

## Pitfalls

- Print nothing else on stdout: every line must be one protocol message.
  Write debug output to stderr.
- Flush after every line, or bgrl waits until the deadline and counts a
  time-out.
- Do not keep state that an undo invalidates: after `rewind` or `sync`,
  the game continues from an earlier ply.
- A program restarts at most 3 times an hour, with growing pauses; after
  that its seat fails by its `on_failure` rule.

## Reference

- [Interactive API reference](../reference/interactive_api.md): sessions,
  the HTTP API and the security model.
- The docstrings of `bgrl/play/external.py` (protocol v1) and
  `bgrl/play/aec.py`.

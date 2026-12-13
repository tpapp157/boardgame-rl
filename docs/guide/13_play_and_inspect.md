# 13. Play and inspect

[Map](../README.md) · Previous: [12. Rendering and UI](12_rendering_and_ui.md)

By the end of this chapter you can play against your trained agent in the
browser, replay its self-play games, and see what it considered at each
decision.
Before this: [4. Check and play](04_check_and_play.md); a trained run
([chapter 5](05_first_run.md)).

**At a glance**

- `bgrl-play` plays in the terminal; `bgrl-serve` serves the game to a
  browser on your machine. Both run the same session.
- Each seat has a **controller**: you (`external:`), a bot (`bot:`), or a
  checkpoint (`agent:mg_v1/400`, in `bgrl-serve`).
- `bgrl-replay` turns a saved game, a self-play record or a crash dump
  into frames, a GIF or text, with the model's choices drawn on.
- In **diagnostic mode** a session shows a model's policy and value for
  the current decision.
- Sessions save themselves; undo, branches and saved games come with
  every game that replays exactly.

## Why

Numbers say how strong an agent is; playing it says how it plays: which
plans it found, which mistakes it repeats, whether it understood a rule.
Replays of self-play show what training actually practices, and the
model's view of a decision shows why it chose a move. These tools need no
code beyond the hooks of [chapter 12](12_rendering_and_ui.md).

## How it works

Every front end drives one **session**: a game with its history, the
seats' controllers, and the people or programs looking at it. The session
builds everything a viewer receives for that viewer only, so a player
never receives another seat's secrets, whatever the client.

```
bgrl-play (terminal) ─┐
web client (browser) ─┼─ HTTP ─ bgrl-serve ─┐
Python scripts ───────┘                     ├── session ── game module
                                            │      └── controllers: you, bots,
bgrl-replay ── game log / shard / crash dump┘          checkpoints, programs
```

**Interfaces.** Sessions read the game module and checkpoints (run on the
CPU by default). Local sessions autosave to `<runs_root>/sessions/`; saved
games go to `<runs_root>/saves/`.

## Play in the terminal

```bash
bgrl-play --game mygame.game:GAME --vs bot:high
```

You play seat 0; `--vs` names the other seats' controllers in seat order
(the last one repeats). The commands:

| Command | Does |
| --- | --- |
| `state`, `legal`, `view`, `text` | show the position, the numbered legal moves, the view as JSON, the text |
| `move <id \| notation \| json \| prefix>` | play a move: `move m3`, `move 9>2` |
| `undo`, `resign` | take back your last move; give up |
| `history`, `branch <ply>`, `variation <n>` | list the plies; continue from an earlier ply as a variation |
| `save [name]`, `load <name>`, `saves` | save and load games |
| `ai step [n]`, `ai turn` | step agent seats yourself |
| `diag` | toggle diagnostic mode |
| `restart`, `help`, `quit` | |

Other options: `--seats 0,1` (hot seat: you play both), `--spec` or
`--preset` (the variant), `--seed`, `--mode diagnostic`, `--json` (one JSON
object per line, for scripts) and `--session SID` (resume an autosave).
A command after the options runs once and exits; put options that take
several values, like `--vs`, before `--game`:

```bash
bgrl-play --vs bot:high --game mygame.game:GAME legal
```

## Play in the browser

```bash
bgrl-serve --game mygame.game:GAME --port 0
```

It prints a URL such as `http://127.0.0.1:60124/?k=...`; open it. The
setup dialog chooses the variant and each seat's controller. The newest
checkpoints of every run are listed as agents (`--per-run`, default 5);
`--agents mg_v1/300` pins others to the top. The board is the game's
`render` drawing, or its text view without one.

To play the server's game from the terminal, pass its URL:
`bgrl-play --game mygame.game:GAME --url "http://127.0.0.1:60124/?k=..."`.

The server is for your own machine: it listens on 127.0.0.1 only, checks
the Host and Origin headers, needs the secret in the URL, and accepts no
commands, module names or file paths from the browser.

## Who plays each seat

| Controller | The seat is played by | Where |
| --- | --- | --- |
| `external:<name>` | a person, or a registered program ([External agents](../topics/external_agents.md)) | everywhere |
| `bot:<name>` | a bot: `bot:random`, `bot:greedy1`, or one of the game's | everywhere |
| `agent:<run>/<step>` | a checkpoint | `bgrl-serve` (`--device cpu\|cuda`); a local `bgrl-play` has no model server |
| `py:<name>` | a Python function or agent, registered with `--py-controllers` | the server's registry; `module:attr` from Python |

Agents play their most likely move by default. The session setting
`temperatures` (one per seat, through the Python or HTTP API) makes them
sample.

## Replays

`bgrl-replay` draws a game as PNG frames (and a GIF), or as text:

```bash
bgrl-replay --shard runs/mg_v1/experience/shard_000003.bgrl.gz --game-idx 7 \
    --out frames --gif --models mg_v1/400 --viewer seat:0
```

![A replay frame: the board, the policy of mg_v1/400 over the legal moves, the value over the game, and the events](../examples/mygame/replay_frame.png)

| Source | Option |
| --- | --- |
| a saved game (a GameLog file) | `--gamelog FILE` |
| a self-play record | `--shard FILE --game-idx N` |
| a crash dump | `--crash FILE` |

- `--viewer seat:N`, `spectator` or `omniscient` draws what that viewer
  saw. Self-play records hold everything, so choose the viewer.
- `--models` adds the listed checkpoints' policy and value, computed on
  the CPU.
- `--text` writes text frames even for a game that renders; `--from` and
  `--to` limit the plies. PNG output needs the `play` extra.

A crash dump holds the game up to the move that failed, and the error:
`bgrl-replay --crash FILE --text` shows each ply up to it
([chapter 6](06_reading_a_run.md#alarms)).

## Looking inside a decision

In diagnostic mode (`diag` in the terminal, a switch in the browser) the
session shows, for the current decision, each legal move's probability
under a chosen checkpoint, the entropy, and the value of every stream.
On a rendered board the probabilities are drawn as **heat** on each
move's first anchor; `--heat-style flat` draws every move with one
opacity instead of fading weak ones.

Two things to keep in mind when reading it:

- **Values are one seat's view.** The value is computed from the encoding
  of one seat, so in a hidden-information game it is that seat's belief.
  A model with a `seat_vector` value head shows that seat's estimate of
  every seat's result.
- **Trust the seat to move most.** Self-play trains values on the
  encoding of the seat that is to act; another seat's view is off that
  distribution.

You may look at another seat's heat only if you hold that seat, or as the
host, which marks the session **spoiled** (you have seen a secret). Heat
over another seat's private zone, such as its hand, is never drawn on
your board.

## Going further

- If you want a program or a language model to play:
  [External agents](../topics/external_agents.md).
- If you want to drive sessions from Python, for tests or experiments:
  [External agents](../topics/external_agents.md#from-python).
- If you want fixed games to test the play tools against after code
  changes: `bgrl-fixture record` and `verify`
  ([Command line reference](../reference/cli.md#bgrl-fixture)).
- If you want to replay or analyze many games in a script:
  [Analysis tools](../topics/analysis_tools.md).

## Reference

- [Interactive API reference](../reference/interactive_api.md): sessions,
  controllers, the HTTP API and its security model.
- [Command line reference](../reference/cli.md#bgrl-play): every flag of
  `bgrl-play`, `bgrl-serve` and `bgrl-replay`.

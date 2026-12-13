# 12. Rendering and UI

[Map](../README.md) · Previous: [11. Dashboard](11_dashboard.md) · Next: [13. Play and inspect](13_play_and_inspect.md)

By the end of this chapter your game shows its position as text, takes
typed moves, draws its board in the browser and makes its moves
clickable.
Before this: [4. Check and play](04_check_and_play.md).

**At a glance**

- Every game can be played as text with one hook, `describe_move`.
- The **interactive hooks** in `GameHooks` add the rest, one at a time:
  `view_json` shows the position, `notation` makes moves typeable,
  `render` draws the board, `move_ui` makes moves clickable.
- A drawing is SVG built with `bgrl.render`. Its named parts, the
  **anchors**, are what clicks, highlights and policy heat attach to.
- `move_visibility` says who sees a move. The play tools filter
  everything else for each viewer.
- The same hooks serve the terminal, the browser, replays, the dashboard's
  Gallery and the analyzer. `bgrl-test` checks them (T14 to T22).

## Why

Playing your own game is the fastest way to find rules bugs, and playing
against your agent is the most direct way to judge it. Both need a view
of the position and a way to choose moves. bgrl draws nothing on its own
because it cannot know what your game looks like, but it does all the
rest: sessions, undo, saves, hidden-information filtering, the web client,
and overlays of the model's choices. Your hooks only describe the game.

## How it works

The hooks are plain functions in `GameHooks`, usually kept in a module of
their own (mygame's is [ui.py](../examples/mygame/mygame/ui.py)). The play
tools call them with the state and a **viewer**: a seat number, or None
for a spectator.

| You want | Hooks | Without them |
| --- | --- | --- |
| moves in words | `describe_move` (required) | the play tools refuse the game |
| the position as text or JSON | `view_json`, `prompt`, `text_view` | only the legal moves are shown |
| typeable moves | `notation`, `parse` | moves are typed by id (`m3`) or label |
| hidden moves stay hidden | `move_visibility` | in a hidden-information game, only the mover sees a move |
| a drawn board | `render`, `render_static`, `render_size` | the browser shows the text view |
| clickable moves | `move_ui`, `describe_anchor` | moves are buttons in an action bar |

**Interfaces.** The hooks are read by `bgrl-play`, `bgrl-serve` and its
web client, `bgrl-replay`, the dashboard's Gallery and the analyzer. They
receive states and must not change them; they import `bgrl.render` inside
the function, so loading the game stays light.

## What you get with no code

With only `describe_move` ([chapter 1](01_game_engine.md#the-gamemodule)),
`bgrl-play` lists the legal moves by name and accepts `move m3` or a
move's name. The position itself is not shown: the framework cannot read
your state.

## Showing the position

`view_json(state, viewer)` returns the position as JSON. The terminal
prints it as tables, the browser shows it beside the board, and program
players receive it. Put what only the viewer may see under `"private"`:

```python
def view_json(state: Any, viewer: Any) -> dict:
    view = {
        "players": [{"seat": s, "score": state.scores[s],
                     "cards": sum(state.hands[s].values())} for s in range(state.num_players)],
        "public": {"deck": sum(state.deck.values()),
                   "piles": [f"prize {prize}: " + (" ".join(f"P{s}:{c}" for s, c in pile) or "-")
                             if prize else "closed"
                             for prize, pile in zip(state.prizes, state.piles)]},
    }
    if isinstance(viewer, int) and 0 <= viewer < state.num_players:
        view["private"] = {"hand": sorted(state.hands[viewer].elements())}
    return view
```

```
players:
  seat  score  cards
  ----  -----  -----
  0     0      3
  1     0      3
public:
  deck   12
  piles  [prize 2: -, prize 5: P0:9 P1:10, prize 1: -]
private:
  hand  [2, 3, 4]
```

The terminal understands a few more keys: `_grid` (a labeled grid of
cells), `_table`, `_cards`. A game that wants full control of its text
gives `text_view(state, viewer, view)` instead. `prompt(state, viewer)`
replaces the default prompt, the phase name, with a question.

## Readable moves

`notation(state, move)` gives each move a short name that players type,
unique among the legal moves:

```python
def notation(state: Any, move: Any) -> str:
    move = tuple(move)
    return "swap" if move == engine.SWAP else f"{move[1]}>{move[2] + 1}"
```

`move 9>2` then plays a 9 on pile 2. A typed move is matched in this
order: an id (`m3`), a notation, `parse(state, text)` if the game has it
(to accept other spellings), the move as JSON, and finally a unique
prefix of a move's label.

## What each viewer sees

`move_visibility(state, move)` says who sees a move about to be played:
`"public"`, `{"seats": [...]}`, or `"reveal_later"` (hidden until a later
move reveals it, such as sealed bids). The default is public in a game
without hidden information, and only the mover otherwise, so other
players read "P1 acts in main". mygame plays every card face up:

```python
def move_visibility(state: Any, move: Any) -> str:
    return "public"
```

Everything a viewer receives (views, events, renders, analyses) is built
for that viewer only. Your hooks must follow the same rule: use `viewer`,
and never put another seat's secrets outside `"private"`.
[Hidden information](../topics/hidden_information.md) explains the rest.

## Drawing the board

`render(state, view)` draws the position as SVG with `bgrl.render.svg.Svg`
and returns a `RenderOutput`. `view` says who looks: `view.seats` are the
seats the viewer holds, and `view.reveal` is True when the viewer may see
everything (a replay, the host after the game). mygame draws its own hand
face up and every other hand as backs:

```python
s = Svg(w, h)
with s.layer("dynamic"):
    ...
        if seat in held or view.reveal:
            for k, card in enumerate(sorted(hand)):
                x = LEFT + k * (CARD_W + GAP)
                if seat == me:
                    s.anchor(f"card:{card}")
                s.rect(x, y + 4, CARD_W, CARD_H, fill="#ffffff",
                       stroke=T.seat_color(seat), sw=2, rx=4)
        else:
            for k in range(sum(hand.values())):
                s.rect(LEFT + k * (CARD_W + GAP), y + 4, CARD_W, CARD_H, fill=T.MUTED,
                       stroke=T.INK, rx=4)
return RenderOutput("svg", s.tostring(), w, h, s.get_anchors())
```

![mygame's board: three piles with prizes, the viewer's hand face up and two hands as backs](../examples/mygame/board.png)

- **Anchors.** `s.anchor("card:7")` names the next element. Anchor ids
  are your own; pick a scheme like `kind:key`. They are what clicks,
  highlights and heat attach to, so give every clickable thing one.
- **Static layer.** `render_static(spec, view)` draws what never changes
  in a game (the paper, the pile frames); it is drawn once and cached.
  mygame's pile anchors live there.
- **Fixed size.** `render_size(spec, view)` returns the drawing's width
  and height, which may depend on the spec but not on the position (T16).
- **Colors.** `bgrl.render.theme` has the paper, ink and muted colors and
  one color per seat (`seat_color(seat)`), which the overlays also use.

## Clickable moves

`move_ui(state, viewer, legal)` returns one entry per legal move: the
anchors to click, in order. mygame's play is two clicks, a card and then a
pile; a swap has no place on the board and becomes a button:

```python
def move_ui(state: Any, viewer: Any, legal: list) -> list[dict]:
    out = []
    for move in legal:
        move = tuple(move)
        if move == engine.SWAP:
            out.append({})
        else:
            out.append({"anchor_paths": [[f"card:{move[1]}", f"pile:{move[2]}"]]})
    return out
```

After the first click the client highlights the anchors that continue a
legal path, so the player sees which piles a card can go to. A move may
list several paths, and `hints` can mark it (`blocks_undo`), or group
moves into a multi-select or a number input. `describe_anchor(state,
anchor, viewer)` gives the hover text of an anchor.

## Overlays come free

Once moves have anchors, the play tools draw on the board without more
code: the last move, the legal targets, the current selection, and in
diagnostic mode the model's **policy heat**: each move's probability on
its first anchor ([chapter 13](13_play_and_inspect.md#looking-inside-a-decision)).
`anchor_of_entity(state, seat, tensor, row)` maps a row of an entity set
of your encoding to an anchor, which lets the analyzer draw which pieces
the value head relies on.

## Check it

```bash
bgrl-test --game mygame.game:GAME --only T15,T16,T19,T20
```

| Check | Tests |
| --- | --- |
| T15 | no secret of another seat in anything a viewer is shown |
| T16 | anchors exist and lie inside the drawing; every move's path names real anchors; the size never changes |
| T17, T18 | saves, loads and undo |
| T19 | games finish through the terminal and the Python client |
| T20 | hooks do not consume randomness; every legal move can be described |

To look at the drawing, open the game in `bgrl-serve`
([chapter 13](13_play_and_inspect.md)), or write frames of a game with
`bgrl-replay`.

## Common options

| Hook | What it gives | Use it when |
| --- | --- | --- |
| `spec_options(config)` | named setups in the browser's setup dialog | the game has variants worth a name; default: the `eval_specs` |
| `rules_text(spec)` | the rules as text, shown in the client and sent to program players | always, for language-model players |
| `compact_legal(state, viewer, legal)` | a short legal-move list for language-model players | the default (one line per phase) is long |
| `default_view(spec, viewer)` | the initial view options | the board has display options |
| `describe_anchor(state, anchor, viewer)` | hover text | the board has things worth explaining |

## Going further

- If moves are chosen at the same time (sealed bids), give `legal_for`:
  see [Modeling tricky rules](../topics/rules_modeling.md#simultaneous-choices)
  and `bgrl/games/goofspiel_ui.py`.
- If a move reveals something only later, or the engine logs what
  happened (dice, draws): `trace_to_events`, `reveal_ply`, `diff_events`
  and `omniscient_kinds` turn it into the event log
  ([Game module reference](../reference/game_module.md#interactive)).
- If a hover should preview something (reach, threats): `queries`.
- If one gesture should play several moves (drag a piece along a path):
  `macros`; by default they are generated from `move_ui`.
- If the board can be turned (each player sees it from their side):
  `orientations`.
- If the analyzer should show more for a decision: `analyzer_extras`.
- If a secret could leak as text the kit cannot recognize: `hidden_tokens`
  names strings T15 searches for.

`bgrl/games/goofspiel_ui.py` and `kuhn_ui.py` are complete, small
examples.

## Reference

- [Game module reference](../reference/game_module.md#interactive): every
  interactive hook, its signature and data shapes.
- [Interactive API reference](../reference/interactive_api.md): sessions,
  views and the web client's API.
- The docstrings of `bgrl/render/svg.py` (the drawing API) and
  `bgrl/render/overlay.py`.

## Next

[13. Play and inspect](13_play_and_inspect.md): play your agent, replay
games and look inside its decisions.

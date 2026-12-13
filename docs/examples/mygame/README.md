# mygame: the bgrl tutorial game

A small card game used as the running example of the
[bgrl documentation](../../README.md). It is complete: rules, two encoders,
a bot, tests and a run file.

```bash
pip install -e docs/examples/mygame
bgrl-test --game mygame.game:GAME
bgrl-play --game mygame.game:GAME --vs bot:high
```

The rules are at the top of [`mygame/engine.py`](mygame/engine.py).

| File | Contents | Explained in |
| --- | --- | --- |
| `mygame/engine.py` | the rules: `State` and `new_state` | [1. Game engine](../../guide/01_game_engine.md) |
| `mygame/encoder_basic.py` | the minimal encoder | [2. Encoder](../../guide/02_encoder.md) |
| `mygame/encoder.py` | the encoder it trains with | [2. Encoder](../../guide/02_encoder.md) |
| `mygame/bots.py` | a scripted player | [1. Game engine](../../guide/01_game_engine.md) |
| `mygame/game.py` | the `GameModule`s `GAME` and `GAME_BASIC` | [1. Game engine](../../guide/01_game_engine.md) |
| `mygame/ui.py` | the interactive hooks: views, notation, drawing, clickable moves | [12. Rendering and UI](../../guide/12_rendering_and_ui.md) |
| `board.png`, `replay_frame.png` | the pictures of chapters 12 and 13 | |
| `tests/test_mygame.py` | the conformance kit and rules tests | [4. Check and play](../../guide/04_check_and_play.md) |
| `runs/mg_v1.json` | a run file | [5. First training run](../../guide/05_first_run.md) |

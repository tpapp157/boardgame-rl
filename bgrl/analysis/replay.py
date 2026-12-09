"""Replay render of any self-play record: GameRecord -> GameLog -> bgrl-replay
frames through the shared rendering engine and Analyzer.

    python -m bgrl.analysis.replay SHARD GAME_IDX [--out DIR] [--viewer V]
                                   [--models id,...] [--gif] [--from K --to K]

No second converter: record_to_gamelog is core.gamelog's and the frames are
bgrl.play.replay_cli's. The CLI forwards to bgrl-replay --shard. CPU only.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from bgrl.analysis.cpu import cpu_guard
from bgrl.core.gamelog import GameLog, record_to_gamelog  # noqa: F401 (re-export)
from bgrl.core.game import load_game


def gamelog_of(shard: str | os.PathLike, game_idx: int, gm: Any = None) -> GameLog:
    """The GameLog of record `game_idx` of a shard (digests + labels when the
    game module is known; it is loaded from the shard header otherwise)."""
    from bgrl.core.records import ShardReader
    from bgrl.play.replay_cli import load_input
    if gm is None:
        gm = load_game(ShardReader(shard).header["game"])
    return load_input(shard=shard, game_idx=game_idx, gm=gm)


def replay_record(record: Mapping[str, Any], gm: Any, out_dir: str | os.PathLike, *,
                  game: str | None = None, **kw: Any) -> Any:
    """Frames for an in-memory record (kw: bgrl.play.replay_cli.replay
    options -- viewer, forward, models, gif, ply_from, ply_to, text)."""
    from bgrl.play.replay_cli import replay
    return replay(gm, record_to_gamelog(record, gm, game=game), out_dir, **kw)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m bgrl.analysis.replay",
                                 description="replay one shard record (-> bgrl-replay)")
    ap.add_argument("shard")
    ap.add_argument("game_idx", type=int)
    a, rest = ap.parse_known_args(argv)
    cpu_guard()
    from bgrl.play.replay_cli import main as replay_main
    return replay_main(["--shard", a.shard, "--game-idx", str(a.game_idx), *rest])


if __name__ == "__main__":
    sys.exit(main())

__all__ = ["record_to_gamelog", "gamelog_of", "replay_record", "main"]

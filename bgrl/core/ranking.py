"""Final placing of the seats: the primary return, then the game's rank_key.

The one definition eval (ledger rows, ratings) and play (Over.ranking)
share. hooks.rank_key(final state) gives one tuple per seat, compared
lexicographically, higher is better. It breaks ties of the primary stream
and never overrides it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from bgrl.core.errors import SchemaError

TIE_EPS = 1e-9


def tie_blocks(primary: Sequence[Any], rank_key: Sequence[Sequence[Any]] | None = None
               ) -> list[tuple[int, ...]]:
    """Tie blocks of seat indices, best first. Seats equal on the primary
    return and on rank_key (None: no tie-break) form one block."""
    prim = [float(x) for x in primary]
    n = len(prim)
    if rank_key is not None and len(rank_key) != n:
        raise SchemaError("rank_key length differs from the seat count",
                          context={"rank_key": len(rank_key), "seats": n})
    tail = [tuple(rank_key[s]) if rank_key is not None else () for s in range(n)]
    order = sorted(range(n), key=lambda s: (-prim[s],) + tuple(_neg(x) for x in tail[s]))
    blocks: list[list[int]] = []
    for s in order:
        if blocks:
            r = blocks[-1][0]
            if abs(prim[s] - prim[r]) <= TIE_EPS and tail[s] == tail[r]:
                blocks[-1].append(s)
                continue
        blocks.append([s])
    return [tuple(sorted(b)) for b in blocks]


def _neg(x: Any) -> Any:
    if isinstance(x, bool):
        return -int(x)
    if isinstance(x, (int, float)):
        return -x
    raise SchemaError("rank_key entries must be numbers", context={"value": repr(x)})


def rank_keys(gm: Any, state: Any) -> list[list] | None:
    """hooks.rank_key(state) as one list of plain numbers per seat; None for
    a game without the hook."""
    hook = getattr(getattr(gm, "hooks", None), "rank_key", None)
    if hook is None:
        return None
    return [[x.item() if isinstance(x, np.generic) else x for x in k]
            if isinstance(k, (list, tuple)) else np.asarray(k).reshape(-1).tolist()
            for k in hook(state)]


__all__ = ["TIE_EPS", "tie_blocks", "rank_keys"]

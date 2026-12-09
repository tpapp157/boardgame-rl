"""Model scoring of logged states for the analysis tools.

States come back from records with core.records.step_view (enc + head-shaped
legal masks), are sent through nn.local.LocalInference in batches, and the
replies are the server's {'priors': {head: flat probs}, 'values': {stream:
model-unit value}}. The device comes from the analysis Guard (CPU unless
--gpu); LocalInference applies the Guard's cache policy after every forward.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from bgrl.analysis.cpu import Guard, cpu_guard
from bgrl.core.agents import InferRequest
from bgrl.core.records import RecordIndex, step_view
from bgrl.core.resolve import resolve

DEFAULT_BATCH = 256


def make_local(gm: Any, guard: Guard | None = None, *,
               runs_root_: str | os.PathLike | None = None, max_models: int = 4) -> Any:
    """A LocalInference that loads checkpoint ids ('<run>/<step>',
    '<run>/latest') on demand through core.resolve."""
    guard = guard or cpu_guard()

    def resolver(model_id: str) -> Any:
        return resolve(model_id, runs_root_).path
    return guard.local_inference(gm=gm, max_models=max_models, resolver=resolver)


def step_inputs(table: Any, idx: Sequence[int] | np.ndarray, gm: Any) -> list[dict]:
    """[{enc, legal, sizes, phase, player, player_count}] for rows idx of a
    RowTable with records (enc cast to the schema dtypes, legal head-shaped)."""
    schema, actions = gm.encoder.schema, gm.encoder.actions
    cache: dict[int, RecordIndex] = {}
    out = []
    for i in np.asarray(idx, dtype=np.int64):
        g = int(table.cols["game"][i])
        rec = table.records[g]
        ix = cache.get(g)
        if ix is None:
            ix = cache[g] = RecordIndex(rec)
        v = step_view(rec, int(table.cols["t"][i]), schema=schema, actions=actions, index=ix)
        out.append({"enc": v["enc"], "legal": v["legal"], "sizes": v["sizes"],
                    "phase": v["phase"], "player": v["player"],
                    "player_count": int(rec["meta"]["num_players"])})
    return out


def forward(local: Any, model_id: str, inputs: Sequence[dict], *,
            batch: int = DEFAULT_BATCH, want: str = "policy+value") -> list[dict]:
    """Replies for inputs (step_inputs items), batch by batch, input order."""
    out: list[dict] = []
    for a in range(0, len(inputs), batch):
        reqs = [InferRequest(model_id, it["enc"], it["legal"], want=want,
                             player_count=it["player_count"])
                for it in inputs[a:a + batch]]
        out.extend(local.forward(model_id, reqs))
    return out


__all__ = ["make_local", "step_inputs", "forward", "DEFAULT_BATCH"]

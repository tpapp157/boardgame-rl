"""Model-level conformance hooks (the model parts of checks T7, T13 and
T23). bgrl.testing.conformance imports this module only when torch is
available.

  check_padding_model(gm, ...)     T7: every item's forward ALONE equals its
                                   slice of the padded batch forward (logits
                                   of every head, value logits, privileged
                                   value logits), atol 1e-5.
  check_privileged_model(gm, ...)  T13: permuting / rescaling the privileged
                                   inputs leaves every policy logit and value
                                   logit BIT-identical, and the privileged
                                   view gives the same policy outputs as the
                                   infoset view.

Both return a list of failure messages (empty = pass); they never raise for
a failed check (a model that cannot even be built or run raises). Items are
sampled from random playouts of the game (explicit chance nodes resolved
at random) unless the caller passes `items` / `legal` (unbatched encodings
and head-shaped legal masks, as core.policy.observe returns them). CPU,
no grad; the model defaults to the one training builds (game_model_config:
the game's defaults['model.*'], builder included, at a small width).

  check_distinct_cells_model(gm, ...)  T23: on a freshly initialised model,
                                   two distinct legal cells of one head
                                   should not get bit-identical logits; ties
                                   mean the model cannot tell the cells apart.
                                   Returns a report dict (warnings only).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from bgrl.core.batching import collate
from bgrl.core.game import CHANCE_PLAYER
from bgrl.core.policy import observe
from bgrl.nn.model import build_for_game
from bgrl.nn.model_config import ModelConfig

SMALL_CFG = ModelConfig(dim=16, blocks=1, heads=2)


def sample_items(gm: Any, *, view: str = "infoset", n_games: int = 3, max_items: int = 16,
                 max_plies: int = 400, seed: int = 0
                 ) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]]]:
    """(items, legal) from random playouts: one item per decision, at most
    max_items, spread over n_games games of the game's first spec
    generator."""
    rng = np.random.default_rng(seed)
    cfg = gm.config_cls()
    gen = next(iter(gm.spec_generators.values()))
    items: list[dict[str, np.ndarray]] = []
    legal: list[dict[str, np.ndarray]] = []
    per_game = max(1, -(-max_items // n_games))
    for g in range(n_games):
        spec = dict(gen(rng, {}, cfg))
        state = gm.new_state(spec, int(seed) * 1000 + g, cfg)
        taken = 0
        for _ in range(max_plies):
            if state.is_terminal() or taken >= per_game or len(items) >= max_items:
                break
            if state.current_player == CHANCE_PLAYER:
                outs = state.chance_outcomes()
                state.apply_chance(outs[int(rng.integers(len(outs)))][0])
                continue
            obs = observe(gm, state, int(state.current_player), view)
            items.append({k: np.asarray(v) for k, v in obs.enc.items()})
            legal.append({k: np.asarray(v) for k, v in obs.legal.items()})
            taken += 1
            state.apply(obs.moves[int(rng.integers(len(obs.moves)))])
    return items, legal


SMALL_FIELDS = {"dim": 16, "blocks": 1, "heads": 2}


def game_model_config(gm: Any, *, small: bool = True) -> ModelConfig:
    """The ModelConfig training would use for this game with no --set:
    ModelConfig() + the game's defaults['model.<field>'] (builder, kernel,
    grid_kernel, aux, ...), at a small width when `small` (dim 16, 1 block,
    2 heads). One model seam: the conformance model
    parts test the model the run trains."""
    fields = {f.name for f in dataclasses.fields(ModelConfig)}
    over = {k.split(".", 1)[1]: v for k, v in dict(getattr(gm, "defaults", {}) or {}).items()
            if k.startswith("model.") and k.split(".", 1)[1] in fields}
    if small:
        over.update(SMALL_FIELDS)
    return dataclasses.replace(ModelConfig(), **over)


def _model(gm: Any, model: Any, cfg: ModelConfig | None) -> Any:
    if model is not None:
        return model.eval()
    torch.manual_seed(0)
    cfg = game_model_config(gm) if cfg is None else cfg
    return build_for_game(gm, cfg).eval()


def _value_keys(out: dict) -> list[str]:
    return [k for k in ("value_logits", "privileged_value_logits") if k in out]


def check_padding_model(gm: Any, *, model: Any = None, cfg: ModelConfig | None = None,
                        items: Sequence[dict] | None = None,
                        legal: Sequence[dict] | None = None, view: str = "infoset",
                        seed: int = 0, atol: float = 1e-5) -> list[str]:
    """T7 model part: forward(item alone) == forward(padded batch)[item],
    for every head (own unpadded cells), every value and privileged value.
    Returns failure messages (empty = pass)."""
    enc = gm.encoder
    schema, actions = enc.schema, enc.actions
    if items is None:
        items, legal = sample_items(gm, view=view, seed=seed)
    if not items:
        return []
    m = _model(gm, model, cfg)
    batch, sizes = collate(schema, list(items), view=view,
                           legal=None if legal is None else list(legal), actions=actions)
    fails: list[str] = []
    with torch.no_grad():
        full = m(batch)
        for i, item in enumerate(items):
            one, _ = collate(schema, [item], view=view,
                             legal=None if legal is None else [legal[i]], actions=actions)
            alone = m(one)
            own_sizes = {a: v[i] for a, v in sizes.items()}
            for hi, h in enumerate(actions.heads):
                own = actions.head_shape(hi, own_sizes)
                a = alone["logits"][h.name][(0,) + tuple(slice(0, n) for n in own)]
                b = full["logits"][h.name][(i,) + tuple(slice(0, n) for n in own)]
                if not torch.allclose(a, b, atol=atol):
                    fails.append(f"item {i}: head {h.name!r} differs alone vs padded batch "
                                 f"(max {float((a - b).abs().max()):.3g})")
            for key in _value_keys(full):
                for s, v in full[key].items():
                    a, b = alone[key][s][0], v[i]
                    if not torch.allclose(a, b, atol=atol):
                        fails.append(f"item {i}: {key}[{s!r}] differs alone vs padded "
                                     f"batch (max {float((a - b).abs().max()):.3g})")
    return fails


def check_privileged_model(gm: Any, *, model: Any = None, cfg: ModelConfig | None = None,
                           items: Sequence[dict] | None = None,
                           legal: Sequence[dict] | None = None, seed: int = 0
                           ) -> list[str]:
    """T13 model part: on privileged-view items, permuting (batch order
    reversed), rescaling and shifting every privileged tensor leaves all
    policy logits and value logits bit-identical; the infoset view (the
    privileged tensors dropped) gives the same policy logits too. A schema
    without privileged tensors passes trivially. Returns failure messages."""
    enc = gm.encoder
    schema, actions = enc.schema, enc.actions
    priv = [t.name for t in schema.tensors if t.role == "privileged"]
    if not priv:
        return []
    if items is None:
        items, legal = sample_items(gm, view="privileged", seed=seed)
    if not items:
        return []
    m = _model(gm, model, cfg)
    lg = None if legal is None else list(legal)
    batch, _ = collate(schema, list(items), view="privileged", legal=lg, actions=actions)
    rng = np.random.default_rng(seed)
    pert = dict(batch)
    for n in priv:
        a = np.asarray(batch[n])
        noise = rng.normal(size=a.shape).astype(a.dtype) if a.dtype.kind == "f" else 1
        pert[n] = (a[::-1] * 3 + noise).astype(a.dtype)
    info_items = [{k: v for k, v in it.items() if k not in priv} for it in items]
    ib, _ = collate(schema, info_items, view="infoset", legal=lg, actions=actions)
    fails: list[str] = []
    with torch.no_grad():
        a, b, c = m(batch), m(pert), m(ib)
    for h in a["logits"]:
        if not torch.equal(a["logits"][h], b["logits"][h]):
            fails.append(f"policy head {h!r} changes when privileged inputs change "
                         f"(privileged information reaches the policy)")
        if not torch.equal(a["logits"][h], c["logits"][h]):
            fails.append(f"policy head {h!r} differs between the privileged and infoset "
                         f"views")
    for s in a.get("value_logits", {}):
        if not torch.equal(a["value_logits"][s], b["value_logits"][s]):
            fails.append(f"value {s!r} changes when privileged inputs change (the infoset "
                         f"value is a bootstrap target)")
    return fails


def check_distinct_cells_model(gm: Any, *, model: Any = None, cfg: ModelConfig | None = None,
                               items: Sequence[dict] | None = None,
                               legal: Sequence[dict] | None = None, seed: int = 0,
                               max_examples: int = 5) -> dict:
    """T23: on a freshly initialised model (random weights), count decisions
    where two DISTINCT legal cells of one head get bit-identical logits. A
    random model separates any two cells whose inputs differ, so a tie means
    the model receives identical inputs for both: e.g. a grid stream whose
    cells do not carry the identity of their row / column entities, or two
    hand slots with identical features. Ties can be legitimate (two
    indistinguishable copies of a card), so this reports, never fails.
    Returns {'decisions', 'tied_decisions', 'tied_pairs', 'examples'}."""
    enc = gm.encoder
    schema, actions = enc.schema, enc.actions
    if items is None:
        items, legal = sample_items(gm, seed=seed, n_games=4, max_items=32)
    out = {"decisions": len(items), "tied_decisions": 0, "tied_pairs": 0, "examples": []}
    if not items or legal is None:
        return out
    m = _model(gm, model, cfg)
    batch, sizes = collate(schema, list(items), legal=list(legal), actions=actions)
    with torch.no_grad():
        res = m(batch)
    for i in range(len(items)):
        own_sizes = {a: v[i] for a, v in sizes.items()}
        tied = 0
        for hi, h in enumerate(actions.heads):
            shape = actions.head_shape(hi, own_sizes)
            mask = np.asarray(legal[i].get(h.name, np.zeros(shape, bool)), bool).reshape(-1)
            if mask.sum() < 2:
                continue
            lg = res["logits"][h.name][(i,) + tuple(slice(0, n) for n in shape)]
            vals = lg.reshape(-1).double().cpu().numpy()[mask]
            cells = np.flatnonzero(mask)
            _, inv, counts = np.unique(vals, return_inverse=True, return_counts=True)
            for g in np.flatnonzero(counts > 1):
                group = cells[inv == g]
                tied += int(counts[g] * (counts[g] - 1) // 2)
                if len(out["examples"]) < max_examples:
                    idx = [tuple(int(x) for x in np.unravel_index(c, shape)) for c in group[:4]]
                    out["examples"].append(f"item {i}: head {h.name!r} cells {idx} share one "
                                           f"logit")
        if tied:
            out["tied_decisions"] += 1
            out["tied_pairs"] += tied
    return out


__all__ = ["check_padding_model", "check_privileged_model", "check_distinct_cells_model",
           "game_model_config", "sample_items", "SMALL_CFG"]

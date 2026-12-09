"""The model-level conformance hooks bgrl.nn.testing (T7 / T13 model
parts) on the toy games, and that they catch a leaky / padding-unsafe
model."""

import pytest
import torch
from torch import nn

from bgrl.games.goofspiel import GOOFSPIEL, GOOFSPIEL_PTR
from bgrl.games.kuhn import KUHN2, KUHN3
from bgrl.games.leduc import LEDUC
from bgrl.nn.model import build_for_game
from bgrl.nn.testing import check_padding_model, check_privileged_model, sample_items

GAMES = {"goofspiel": GOOFSPIEL, "goofspiel_ptr": GOOFSPIEL_PTR, "kuhn2": KUHN2,
         "kuhn3": KUHN3, "leduc": LEDUC}


@pytest.mark.parametrize("name", sorted(GAMES))
def test_hooks_pass_on_toys(name):
    gm = GAMES[name]
    items, legal = sample_items(gm, view="privileged", seed=1)
    assert items and len(items) == len(legal)
    assert check_padding_model(gm, seed=1) == []
    assert check_privileged_model(gm, seed=1) == []


class _Leaky(nn.Module):
    """Wraps a reference model and adds the privileged tensor's sum to every
    logit (a privileged-information leak) -- and a padding-dependent term."""

    def __init__(self, inner, pad_leak=False):
        super().__init__()
        self.inner = inner
        self.pad_leak = pad_leak

    def forward(self, batch):
        out = self.inner(batch)
        if self.pad_leak:
            w = float(next(iter(torch.as_tensor(batch["hand_mask"]).shape[1:])))
            out["logits"] = {h: z + w for h, z in out["logits"].items()}
        elif "opp_bids" in batch:
            s = torch.as_tensor(batch["opp_bids"]).reshape(len(batch["opp_bids"]), -1).sum(1)
            out["logits"] = {h: z + s.reshape(-1, *([1] * (z.dim() - 1)))
                             for h, z in out["logits"].items()}
        return out


def test_hooks_catch_bad_models():
    torch.manual_seed(0)
    from bgrl.nn.testing import SMALL_CFG
    inner = build_for_game(GOOFSPIEL_PTR, SMALL_CFG)
    fails = check_privileged_model(GOOFSPIEL_PTR, model=_Leaky(inner), seed=2)
    assert fails and "privileged" in fails[0]
    fails = check_padding_model(GOOFSPIEL_PTR, model=_Leaky(inner, pad_leak=True), seed=2)
    assert fails and "alone vs padded" in fails[0]


def test_distinct_cells_check_reports_identical_tokens():
    """T23: hand tokens with identical features -> identical pointer logits
    for distinct legal cells, reported with examples; real items -> none."""
    import numpy as np
    from bgrl.nn.testing import check_distinct_cells_model
    items, legal = sample_items(GOOFSPIEL_PTR, view="infoset")
    clean = check_distinct_cells_model(GOOFSPIEL_PTR, items=items, legal=legal)
    assert clean["decisions"] == len(items) and clean["tied_decisions"] == 0
    flat = [{**it, "hand_x": np.zeros_like(it["hand_x"])} for it in items]
    r = check_distinct_cells_model(GOOFSPIEL_PTR, items=flat, legal=legal)
    assert r["tied_decisions"] > 0 and r["tied_pairs"] > 0 and "share one logit" in r["examples"][0]

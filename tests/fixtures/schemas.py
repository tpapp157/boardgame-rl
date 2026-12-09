"""Schemas of an imaginary game on a graph whose size differs per board:
ragged node, edge and hand axes, static tensors, a privileged tensor, pointer
and fixed heads. No engine; make_item fills the tensors with random values.
Reused by the core and play tests."""

import numpy as np

from bgrl.core.schema import (ActionSchema, AxisSpec, HeadSpec, TensorSchema,
                              TensorSpec)

SCHEMA = TensorSchema(
    axes=(AxisSpec("node"), AxisSpec("edge"), AxisSpec("hand"), AxisSpec("opp_card")),
    tensors=(
        TensorSpec("node_x", ("node", 12), "float32", store_dtype="float16",
                   role="entities:node"),
        TensorSpec("edge_x", ("edge", 8), "float32", role="entities:edge"),
        TensorSpec("edge_ends", ("edge", 2), "int32", static=True,
                   role="index_into:node"),
        TensorSpec("adj", ("node", "node"), "uint8", static=True,
                   role="relation:node->node"),
        TensorSpec("hand_x", ("hand", 9), "float32", role="entities:hand"),
        TensorSpec("global", (20,), "float32", role="global"),
        TensorSpec("opp_x", ("opp_card", 9), "float32", role="privileged"),
    ))

ACTIONS = ActionSchema(heads=(
    HeadSpec("claim", "pointer", ("edge",), source="edge"),
    HeadSpec("discard", "pointer", ("hand",), source="hand"),
    HeadSpec("draw", "fixed", (6,), source="global"),
))

ENCODER_VERSION = "o2-example-1"


def make_item(n_node, n_edge, n_hand, n_opp=None, seed=0):
    rng = np.random.default_rng(seed)
    item = {
        "node_x": rng.random((n_node, 12), dtype=np.float32),
        "edge_x": rng.random((n_edge, 8), dtype=np.float32),
        "edge_ends": rng.integers(0, n_node, size=(n_edge, 2), dtype=np.int32),
        "adj": (rng.random((n_node, n_node)) < 0.1).astype(np.uint8),
        "hand_x": rng.random((n_hand, 9), dtype=np.float32),
        "global": rng.random(20, dtype=np.float32),
    }
    if n_opp is not None:
        item["opp_x"] = rng.random((n_opp, 9), dtype=np.float32)
    return item


ITEM_A = dict(n_node=36, n_edge=78, n_hand=7)    # the smaller board
ITEM_B = dict(n_node=44, n_edge=95, n_hand=0)    # a larger board, empty hand

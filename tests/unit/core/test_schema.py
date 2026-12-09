import dataclasses
import subprocess
import sys

import numpy as np
import pytest

from bgrl.core import schema as S
from bgrl.core.errors import SchemaError
from fixtures import schemas as F


@pytest.mark.parametrize("tensors,axes,match", [
    ((S.TensorSpec("x", ("hand", 3)),), (), "axis 'hand' is not declared"),
    ((S.TensorSpec("x", ("a+b", 3)),), (S.AxisSpec("a"), S.AxisSpec("b")), "derived"),
    ((S.TensorSpec("i", ("e", 2), "float32", role="index_into:e"),), (S.AxisSpec("e"),),
     "integer dtype"),
    ((S.TensorSpec("i", ("e", 2), "int32", role="index_into:zz"),), (S.AxisSpec("e"),),
     "'zz' is not a declared axis"),
    ((S.TensorSpec("p", (3,), static=True, role="privileged"),), (), "'p'.*static"),
    ((S.TensorSpec("x", (3,)), S.TensorSpec("x", (4,))), (), "duplicate tensor"),
    ((S.TensorSpec("x", (3,), role="entity:node"),), (), "bad role"),
    ((S.TensorSpec("x", (3,), store="zip"),), (), "store mode"),
    ((S.TensorSpec("x", (3,), dtype="float33"),), (), "bad dtype"),
])
def test_schema_validation(tensors, axes, match):
    with pytest.raises(SchemaError, match=match):
        S.TensorSchema(tensors=tensors, axes=axes)


def test_head_validation():
    with pytest.raises(SchemaError, match="pointer"):
        S.HeadSpec("p", "pointer", (3,))
    with pytest.raises(SchemaError, match="fixed"):
        S.HeadSpec("f", "fixed", ("hand",))
    with pytest.raises(SchemaError, match="max_seats"):
        S.ActionSchema(heads=(S.HeadSpec("s", "seat"),))
    with pytest.raises(SchemaError, match="not in schema"):
        S.ActionSchema(heads=(S.HeadSpec("p", "pointer", ("colour",)),)
                       ).validate_against(F.SCHEMA)


def test_head_shapes_and_flat_round_trip():
    acts = S.ActionSchema(max_seats=5, heads=(
        S.HeadSpec("claim", "pointer", ("edge",)),
        S.HeadSpec("move", "grid", ("H", "W", 5)),
        S.HeadSpec("target", "seat"),
        S.HeadSpec("draw", "fixed", (6,))))
    sizes = {"edge": 78, "H": 9, "W": 13}
    assert acts.head_shape(0, sizes) == (78,)
    assert acts.head_shape(1, sizes) == (9, 13, 5) and acts.head_size(1, sizes) == 585
    assert acts.head_shape(2) == (4,)
    assert acts.head_size(3) == 6
    shape = (9, 13, 5)
    for flat in (0, 7, 584):
        assert S.flat_index(shape, S.unflat(shape, flat)) == flat
    F.ACTIONS.validate_against(F.SCHEMA)


def test_schema_hash_stable_and_sensitive():
    h = S.schema_hash(F.SCHEMA, F.ACTIONS, F.ENCODER_VERSION)
    assert len(h) == 64 and S.short_hash(h) == h[:16]
    assert S.canonical_json({"b": 1, "a": (1, 2)}) == S.canonical_json({"a": [1, 2], "b": 1})
    assert S.schema_hash(F.SCHEMA, F.ACTIONS, "o2-example-2") != h
    t0 = F.SCHEMA.tensors[0]
    for change in [dict(shape=("node", 13)), dict(dtype="float64"),
                   dict(role="entities:other"), dict(store="dedup")]:
        alt = dataclasses.replace(F.SCHEMA, tensors=(dataclasses.replace(t0, **change),)
                                  + F.SCHEMA.tensors[1:])
        assert S.schema_hash(alt, F.ACTIONS, F.ENCODER_VERSION) != h


def test_schema_hash_equal_across_processes():
    code = ("import sys; sys.path.insert(0, sys.argv[1]);"
            "from fixtures import schemas as F; from bgrl.core.schema import schema_hash;"
            "print(schema_hash(F.SCHEMA, F.ACTIONS, F.ENCODER_VERSION))")
    import os
    tests_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    outs = {subprocess.run([sys.executable, "-c", code, tests_dir], capture_output=True,
                           text=True, check=True).stdout.strip() for _ in range(2)}
    assert outs == {S.schema_hash(F.SCHEMA, F.ACTIONS, F.ENCODER_VERSION)}


def test_item_sizes():
    a = F.make_item(**F.ITEM_A)
    b = F.make_item(**F.ITEM_B, seed=1)
    assert S.item_sizes(F.SCHEMA, a) == {"node": 36, "edge": 78, "hand": 7}
    assert S.validate_item(F.SCHEMA, b) == {"node": 44, "edge": 95, "hand": 0}
    bad = dict(a, adj=np.zeros((35, 36), np.uint8))
    with pytest.raises(SchemaError, match="axis 'node'"):
        S.item_sizes(F.SCHEMA, bad)


def test_validate_item_checks():
    a = F.make_item(**F.ITEM_A)
    with pytest.raises(SchemaError, match="lacks"):
        S.validate_item(F.SCHEMA, {k: v for k, v in a.items() if k != "global"})
    with pytest.raises(SchemaError, match="undeclared"):
        S.validate_item(F.SCHEMA, dict(a, opp_x=np.zeros((3, 9), np.float32)))
    priv = F.make_item(**F.ITEM_A, n_opp=5)
    assert S.validate_item(F.SCHEMA, priv, view="privileged")["opp_card"] == 5
    with pytest.raises(SchemaError, match="'global': dim 0 is 19"):
        S.validate_item(F.SCHEMA, {**a, "global": np.zeros(19, np.float32)})
    oob = dict(a, edge_ends=np.full((78, 2), 36, np.int32))
    with pytest.raises(SchemaError, match="index out of"):
        S.validate_item(F.SCHEMA, oob)
    with pytest.raises(SchemaError, match="castable"):
        S.validate_item(F.SCHEMA, dict(a, edge_ends=a["edge_ends"].astype(np.float32)))

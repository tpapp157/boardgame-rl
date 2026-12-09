"""Schema generation, the subset validator, committed schemas, and the
play/render layering rules."""

import copy
import importlib.util
import json
import os
import subprocess
import sys

import pytest

from bgrl.play import jsonschema as js
from bgrl.play import types as T
from bgrl.testing import layering

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

# instances per committed schema type, reused from test_types
_spec = importlib.util.spec_from_file_location(
    "_play_test_types", os.path.join(os.path.dirname(__file__), "test_types.py"))
_tt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tt)
INSTANCES = _tt._instances()


@pytest.mark.parametrize("obj", INSTANCES, ids=lambda o: type(o).__name__)
def test_schema_valid(obj):
    schema = js.schema_for(type(obj))
    assert js.validate(obj.to_json(), schema) == []


def test_schema_rejects_missing_extra_wrong_type():
    snap = _tt._snapshot().to_json()
    schema = T.Snapshot.json_schema()

    d = copy.deepcopy(snap)
    del d["version"]
    assert any("missing required field 'version'" in e
               for e in js.validate(d, schema))

    d = copy.deepcopy(snap)
    d["surprise"] = 1
    assert any("unexpected field 'surprise'" in e
               for e in js.validate(d, schema))

    d = copy.deepcopy(snap)
    d["version"] = "7"
    assert any(e.startswith("$.version:") for e in js.validate(d, schema))

    d = copy.deepcopy(snap)
    d["version"] = True                     # bool is not an integer
    assert js.validate(d, schema)

    d = copy.deepcopy(snap)                 # nested, through $ref + items
    d["legal"][0]["anchor_paths"] = [["a", 3]]
    assert any(e.startswith("$.legal[0].anchor_paths[0][1]:")
               for e in js.validate(d, schema))

    d = copy.deepcopy(snap)
    d["awaiting"]["kind"] = "sleeping"      # enum
    assert any("not in" in e for e in js.validate(d, schema))

    d = copy.deepcopy(snap)                 # Optional[dataclass] via anyOf
    d["over"] = {"returns": {"primary": ["x"]}}
    assert any("anyOf" in e for e in js.validate(d, schema))
    d["over"] = {"returns": {"primary": [1, 0.5]}}
    assert js.validate(d, schema) == []


def test_validator_subset_basics():
    s = {"type": "object", "properties": {"a": {"type": "number"}},
         "required": ["a"], "additionalProperties": {"type": "string"}}
    assert js.validate({"a": 1, "b": "x"}, s) == []
    assert js.validate({"a": 1.5}, s) == []
    assert js.validate({"a": 1, "b": 2}, s)
    assert js.validate([], s)
    assert js.validate(None, {"type": ["null", "string"]}) == []
    assert js.validate(3, {}) == []
    assert js.validate(1, {"$ref": "#/$defs/Nope"})


def test_schema_shape():
    s = T.Snapshot.json_schema()
    assert s["$schema"] == js.DIALECT and s["additionalProperties"] is False
    assert set(s["$defs"]) == {"Awaiting", "SlotView", "Playback",
                               "LegalMoveView", "Event", "Over",
                               "Capabilities", "Submission"}
    assert "viewing_past" not in s["required"]          # has a default
    assert "legal" in s["required"]


def test_schemas_current():
    proc = subprocess.run(
        [sys.executable, "-I", os.path.join(ROOT, "tools", "make_play_schemas.py"),
         "--check"], capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, ("run `python -I tools/make_play_schemas.py`"
                                  "\n" + proc.stderr)
    for stem, schema in T.all_schemas().items():
        assert js.load_schema(stem) == schema


def test_cross_check_with_pypi_jsonschema():
    jsonschema = pytest.importorskip("jsonschema")
    for obj in INSTANCES:
        jsonschema.validate(obj.to_json(), js.schema_for(type(obj)))
    for schema in T.all_schemas().values():
        jsonschema.Draft202012Validator.check_schema(schema)


def test_schemas_are_plain_json():
    for schema in T.all_schemas().values():
        assert json.loads(json.dumps(schema)) == schema


# ------------------------------------------------------------- layering

def test_layering_play():
    assert "bgrl.play" in layering.LAYER_RULES["bgrl.render"]
    for pkg in ("bgrl.render", "bgrl.play"):
        assert "torch" in layering.LAYER_RULES[pkg]
    for pkg in ("bgrl.learn", "bgrl.nn", "bgrl.runtime"):
        assert {"bgrl.play", "bgrl.render"} <= set(layering.LAYER_RULES[pkg])
    for pkg in ("bgrl.render", "bgrl.play"):
        v = layering.check_module(pkg, layering.LAYER_RULES[pkg])
        assert v == [], "\n".join(map(str, v))

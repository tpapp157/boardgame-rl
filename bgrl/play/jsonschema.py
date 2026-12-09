"""Dataclass -> JSON Schema, a subset validator, and the JSON codec (JSON
only at the edge: inside, the play layer uses the dataclasses).

Supported type hints (all the play types use): str, int, float, bool,
None, Any, Literal[...] (of strings), X | Y, tuple[X, ...],
frozenset[X], dict, dict[str, X], and nested frozen dataclasses.

Schemas use a draft 2020-12 subset: type (string or list), properties,
required, enum, items, additionalProperties (false or a schema), $defs,
$ref ("#/$defs/<Name>") and anyOf (needed for `Dataclass | None`).
validate() supports exactly that subset; the PyPI jsonschema package is
not required.

Fields with a dataclass default are optional in the schema (inbound
payloads may omit them); to_json always emits every field.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import os
import types
import typing
from pathlib import Path
from typing import Any, Literal, Union

DIALECT = "https://json-schema.org/draft/2020-12/schema"
SCHEMA_DIR = Path(os.path.dirname(os.path.abspath(__file__))) / "schemas"

_PRIMS: dict[type, str] = {str: "string", int: "integer", float: "number",
                           bool: "boolean", type(None): "null"}


@functools.cache
def _hints(cls: type) -> dict[str, Any]:
    return typing.get_type_hints(cls)


def fields_of(cls: type) -> list[tuple[str, Any, bool]]:
    """[(name, type hint, has_default)] in declaration order."""
    hints = _hints(cls)
    out = []
    for f in dataclasses.fields(cls):
        has_default = (f.default is not dataclasses.MISSING
                       or f.default_factory is not dataclasses.MISSING)
        out.append((f.name, hints[f.name], has_default))
    return out


def _is_union(tp: Any) -> bool:
    return typing.get_origin(tp) in (Union, types.UnionType)


# --------------------------------------------------------------- schema

def _schema(tp: Any, defs: dict[str, Any]) -> dict[str, Any]:
    if tp is Any:
        return {}
    if tp in _PRIMS:
        return {"type": _PRIMS[tp]}
    if dataclasses.is_dataclass(tp):
        name = tp.__name__
        if name not in defs:
            defs[name] = {}                     # placeholder: recursion guard
            defs[name] = _object_schema(tp, defs)
        return {"$ref": f"#/$defs/{name}"}
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin is Literal:
        return {"type": "string", "enum": list(args)}
    if _is_union(tp):
        subs = [_schema(a, defs) for a in args]
        if all(set(s) == {"type"} and isinstance(s["type"], str) for s in subs):
            return {"type": [s["type"] for s in subs]}
        return {"anyOf": subs}
    if origin in (tuple, frozenset, list):
        item = args[0] if args else Any
        return {"type": "array", "items": _schema(item, defs)}
    if tp is dict or origin is dict:
        val = args[1] if args else Any
        sub = _schema(val, defs)
        return {"type": "object", "additionalProperties": sub} if sub else \
            {"type": "object"}
    raise TypeError(f"unsupported type hint for JSON schema: {tp!r}")


def _object_schema(cls: type, defs: dict[str, Any]) -> dict[str, Any]:
    props, required = {}, []
    for name, tp, has_default in fields_of(cls):
        props[name] = _schema(tp, defs)
        if not has_default:
            required.append(name)
    return {"type": "object", "properties": props, "required": required,
            "additionalProperties": False}


def schema_for(cls: type) -> dict[str, Any]:
    """JSON Schema of a dataclass; nested dataclasses go in $defs."""
    defs: dict[str, Any] = {}
    body = _object_schema(cls, defs)
    out: dict[str, Any] = {"$schema": DIALECT, "title": cls.__name__}
    out.update(body)
    defs.pop(cls.__name__, None)
    if defs:
        out["$defs"] = {k: defs[k] for k in sorted(defs)}
    return out


# ------------------------------------------------------------ validator

_JSON_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: (isinstance(v, (int, float))
                         and not isinstance(v, bool)),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate(obj: Any, schema: dict[str, Any]) -> list[str]:
    """Errors of `obj` against `schema` (the subset above), as
    '<json path>: <problem>' strings; [] means valid."""
    errors: list[str] = []
    _check(obj, schema, schema, "$", errors)
    return errors


def _check(v: Any, s: dict[str, Any], root: dict[str, Any], path: str,
           errors: list[str]) -> None:
    if "$ref" in s:
        ref = s["$ref"]
        prefix = "#/$defs/"
        if not ref.startswith(prefix) or ref[len(prefix):] not in root.get("$defs", {}):
            errors.append(f"{path}: unresolvable $ref {ref}")
            return
        _check(v, root["$defs"][ref[len(prefix):]], root, path, errors)
        return
    if "anyOf" in s:
        for sub in s["anyOf"]:
            trial: list[str] = []
            _check(v, sub, root, path, trial)
            if not trial:
                break
        else:
            errors.append(f"{path}: matches no alternative of anyOf")
        return
    if "type" in s:
        allowed = s["type"] if isinstance(s["type"], list) else [s["type"]]
        if not any(_JSON_TYPES[t](v) for t in allowed):
            errors.append(f"{path}: expected {'|'.join(allowed)}, "
                          f"got {type(v).__name__}")
            return
    if "enum" in s and v not in s["enum"]:
        errors.append(f"{path}: {v!r} not in {s['enum']}")
    if isinstance(v, dict):
        props = s.get("properties", {})
        for name in s.get("required", []):
            if name not in v:
                errors.append(f"{path}: missing required field {name!r}")
        extra = s.get("additionalProperties", True)
        for k, item in v.items():
            if k in props:
                _check(item, props[k], root, f"{path}.{k}", errors)
            elif extra is False:
                errors.append(f"{path}: unexpected field {k!r}")
            elif isinstance(extra, dict):
                _check(item, extra, root, f"{path}.{k}", errors)
    elif isinstance(v, list) and "items" in s:
        for i, item in enumerate(v):
            _check(item, s["items"], root, f"{path}[{i}]", errors)


# ---------------------------------------------------------------- codec

def encode(value: Any, tp: Any = Any) -> Any:
    """Python value -> JSON primitives, guided by its type hint."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {name: encode(getattr(value, name), ftp)
                for name, ftp, _ in fields_of(type(value))}
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if isinstance(value, (tuple, list, frozenset, set)):
        item = args[0] if origin in (tuple, frozenset, list) and args else Any
        seq = sorted(value) if isinstance(value, (frozenset, set)) else value
        return [encode(x, item) for x in seq]
    if isinstance(value, dict):
        val = args[1] if origin is dict and args else Any
        return {str(k): encode(x, val) for k, x in value.items()}
    return value


def decode(value: Any, tp: Any) -> Any:
    """JSON primitives -> Python value of type `tp` (the inverse of
    encode). Assumes `value` already validated against schema_for."""
    if value is None or tp is Any:
        return value
    if dataclasses.is_dataclass(tp):
        return tp(**{name: decode(value[name], ftp)
                     for name, ftp, _ in fields_of(tp) if name in value})
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if _is_union(tp):
        for a in args:
            if a is type(None):
                continue
            if dataclasses.is_dataclass(a):
                if isinstance(value, dict):
                    return decode(value, a)
                continue
            if _matches(value, a):
                return decode(value, a)
        return value
    if origin is tuple:
        return tuple(decode(x, args[0] if args else Any) for x in value)
    if origin is frozenset:
        return frozenset(decode(x, args[0] if args else Any) for x in value)
    if origin is dict:
        return {k: decode(x, args[1]) for k, x in value.items()}
    if tp is float and isinstance(value, int):
        return float(value)
    return value


def _matches(value: Any, tp: Any) -> bool:
    s = _schema(tp, {})
    return not validate(value, s) if "$ref" not in s else isinstance(value, dict)


# --------------------------------------------------------------- files

def schema_text(cls_or_schema: Any) -> str:
    """Canonical file text of a schema (stable key order, LF, trailing
    newline) -- what tools/make_play_schemas.py writes and the currency
    test compares."""
    s = cls_or_schema if isinstance(cls_or_schema, dict) else schema_for(cls_or_schema)
    return json.dumps(s, indent=1, sort_keys=False) + "\n"


def load_schema(name: str) -> dict[str, Any]:
    """A committed schema from bgrl/play/schemas/<name>.json."""
    with open(SCHEMA_DIR / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


__all__ = ["DIALECT", "SCHEMA_DIR", "schema_for", "validate", "encode",
           "decode", "fields_of", "schema_text", "load_schema"]

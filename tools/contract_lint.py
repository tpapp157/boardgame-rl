"""Lint the web client against the snapshot schemas. No JS runtime: every
`snapshot.<field>[.<sub>]` and `view.<field>` property path in
bgrl/play/web/*.js must exist in bgrl/play/schemas (Snapshot + its $defs)
or the view_json conventions (VIEW_KEYS).

    python -I tools/contract_lint.py      prints unknown paths; exit 1 if any
"""

from __future__ import annotations

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "bgrl", "play", "web")
SCHEMAS = os.path.join(ROOT, "bgrl", "play", "schemas")
VIEW_KEYS = {"players", "columns", "public", "private", "prompt", "_grid", "_table", "_cards",
             "_layout", "_revealed"}
PATH = re.compile(r"\b(snapshot|view)\.([A-Za-z_]\w*)(?:\.([A-Za-z_]\w*))?")
JS_BUILTINS = {"length", "map", "filter", "find", "some", "every", "includes", "forEach",
               "indexOf", "join", "slice", "concat", "keys", "values", "entries"}


def _resolve(schema: dict, node: dict) -> dict:
    """Follow $ref / anyOf (nullable) down to an object schema."""
    while True:
        if "$ref" in node:
            node = schema["$defs"][node["$ref"].split("/")[-1]]
        elif "anyOf" in node:
            objs = [n for n in node["anyOf"] if n.get("type") != "null"]
            node = objs[0] if objs else {}
        elif node.get("type") == "array" and "items" in node:
            node = node["items"]
        else:
            return node


def lint(web_dir: str = WEB) -> list[str]:
    with open(os.path.join(SCHEMAS, "Snapshot.json"), encoding="utf-8") as fh:
        snap = json.load(fh)
    props = snap["properties"]
    bad = []
    for name in sorted(os.listdir(web_dir)):
        if not name.endswith(".js"):
            continue
        with open(os.path.join(web_dir, name), encoding="utf-8") as fh:
            for i, line in enumerate(fh, 1):
                for root, f, sub in PATH.findall(line):
                    where = f"{name}:{i}: {root}.{f}{'.' + sub if sub else ''}"
                    if root == "view":
                        if f not in VIEW_KEYS:
                            bad.append(where + " (not a view_json convention key)")
                        continue
                    if f not in props:
                        bad.append(where + " (no such Snapshot field)")
                        continue
                    if sub and sub not in JS_BUILTINS:
                        node = _resolve(snap, props[f])
                        if node.get("type") == "object" and "properties" in node and \
                                sub not in node["properties"]:
                            bad.append(where + f" (no field {sub!r} in {f})")
    return bad


def js_lines(web_dir: str = WEB) -> int:
    n = 0
    for name in os.listdir(web_dir):
        if name.endswith(".js"):
            with open(os.path.join(web_dir, name), encoding="utf-8") as fh:
                n += sum(1 for _ in fh)
    return n


def main() -> int:
    bad = lint()
    for b in bad:
        print(b)
    print(f"{len(bad)} unknown paths; {js_lines()} lines of JS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

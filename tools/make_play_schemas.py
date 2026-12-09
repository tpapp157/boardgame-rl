"""Write the interactive JSON Schemas to bgrl/play/schemas/*.json.
The files are committed; a test asserts they
are current, so rerun this after changing a type in bgrl/play/types.py.

  python -I tools/make_play_schemas.py           write / update the files
  python -I tools/make_play_schemas.py --check   exit 1 if any is stale
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bgrl.core.io import atomic_write_bytes  # noqa: E402
from bgrl.play.jsonschema import SCHEMA_DIR, schema_text  # noqa: E402
from bgrl.play.types import all_schemas  # noqa: E402


def stale() -> list[str]:
    """Stems whose committed file differs from the regenerated text, plus
    stray *.json files no type produces."""
    want = all_schemas()
    out = []
    for stem, schema in want.items():
        p = SCHEMA_DIR / f"{stem}.json"
        if not p.exists() or p.read_bytes() != schema_text(schema).encode("utf-8"):
            out.append(stem)
    if SCHEMA_DIR.exists():
        out += sorted(p.stem for p in SCHEMA_DIR.glob("*.json")
                      if p.stem not in want)
    return out


def main(argv: list[str]) -> int:
    if "--check" in argv:
        bad = stale()
        for stem in bad:
            sys.stderr.write(f"stale schema: {stem}.json\n")
        return 1 if bad else 0
    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    for stem, schema in all_schemas().items():
        atomic_write_bytes(SCHEMA_DIR / f"{stem}.json",
                           schema_text(schema).encode("utf-8"))
    sys.stdout.write(f"wrote {len(all_schemas())} schemas to {SCHEMA_DIR}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

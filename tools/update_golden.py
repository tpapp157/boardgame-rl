"""Check or regenerate the golden text files and golden SVGs.

  python -I tools/update_golden.py            exit 1 if any golden file differs
  python -I tools/update_golden.py --update   (re)write tests/golden/...

The cases live in tests/fixtures/golden_text.py and golden_svg.py (shared
with the tests). Review the diff of the rewritten files before committing them.
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from bgrl.core.io import atomic_write_bytes, ensure_dir  # noqa: E402
from fixtures import golden_svg, golden_text  # noqa: E402


def main(argv: list[str]) -> int:
    update = "--update" in argv
    bad = []
    for p, text in [(m.path(case), text) for m in (golden_text, golden_svg)
                    for case, text in m.cases().items()]:
        data = text.encode("utf-8")
        if p.exists() and p.read_bytes() == data:
            continue
        if update:
            ensure_dir(p.parent)
            atomic_write_bytes(p, data)
            sys.stdout.write(f"wrote {p}\n")
        else:
            bad.append(p)
    for p in bad:
        sys.stdout.write(f"stale golden file: {p}\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

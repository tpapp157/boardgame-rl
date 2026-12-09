"""Every relative link and #anchor in bgrl's markdown resolves
(tools/check_doc_links.py)."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_no_dead_doc_links():
    spec = importlib.util.spec_from_file_location("check_doc_links",
                                                  ROOT / "tools" / "check_doc_links.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.check(ROOT) == []

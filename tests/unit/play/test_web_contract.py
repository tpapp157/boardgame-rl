"""Web client contract (no JS runtime): fixtures validate against
the Snapshot schema, the JS reads only schema fields, the JS line budget,
module imports resolve, curtain fixtures carry nothing private."""

import json
import os
import re
import sys
from pathlib import Path

import pytest

from bgrl.play.jsonschema import load_schema, validate

ROOT = Path(__file__).resolve().parents[3]
FIX = ROOT / "tests" / "fixtures" / "web_contract"
WEB = ROOT / "bgrl" / "play" / "web"
sys.path.insert(0, str(ROOT / "tools"))
import contract_lint  # noqa: E402

CASES = sorted(FIX.glob("*/*.json"))
BUDGET = 1800


def test_fixtures_exist_per_game_and_situation():
    games = {p.parent.name for p in CASES}
    assert {"goofspiel", "kuhn"} <= games
    for g in games:
        names = {p.stem for p in CASES if p.parent.name == g}
        assert {"start_seat0", "over", "past", "diagnostic", "spoiled", "curtain"} <= names, g


@pytest.mark.parametrize("path", CASES, ids=[f"{p.parent.name}/{p.stem}" for p in CASES])
def test_fixture_validates(path):
    snap = json.loads(path.read_text(encoding="utf-8"))
    errs = validate(snap, load_schema("Snapshot"))
    assert not errs, errs[:5]
    if path.stem == "curtain":
        assert snap["curtain"] and snap["legal"] == [] and "private" not in snap["view"]
    if path.stem == "past":
        assert snap["viewing_past"] and snap["legal"] == []
    if path.stem == "spoiled":
        assert snap["spoiled"] and "_revealed" in snap["view"]


def test_contract_lint_clean_and_catches_unknown(tmp_path):
    assert contract_lint.lint() == []
    (tmp_path / "x.js").write_text("const a = snapshot.not_a_field;\n"
                                   "const b = snapshot.awaiting.nope;\nview.secret;\n"
                                   "snapshot.legal.length;\n", encoding="utf-8")
    bad = contract_lint.lint(str(tmp_path))
    assert len(bad) == 3 and "not_a_field" in bad[0]


def test_js_line_budget():
    n = contract_lint.js_lines()
    assert n <= BUDGET, f"{n} lines of JS > {BUDGET} allowed"


def test_module_imports_resolve():
    files = {p.name for p in WEB.iterdir()}
    html = (WEB / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r'"/web/([\w.-]+)"', html)
    for js in WEB.glob("*.js"):
        refs += re.findall(r'from "/web/([\w.-]+)"', js.read_text(encoding="utf-8"))
    assert refs and set(refs) <= files, set(refs) - files
    css = (WEB / "style.css").read_text(encoding="utf-8")
    for font in re.findall(r'url\("/fonts/([\w.-]+)"\)', css):
        assert (ROOT / "bgrl" / "render" / "fonts" / font).is_file()


def test_fixtures_current():
    import make_web_contract
    files = make_web_contract.render_all(str(FIX))
    stale = [os.path.relpath(p, ROOT) for p, t in files.items()
             if not os.path.exists(p) or open(p, encoding="utf-8").read() != t]
    assert not stale, f"rerun tools/make_web_contract.py: {stale[:3]}"

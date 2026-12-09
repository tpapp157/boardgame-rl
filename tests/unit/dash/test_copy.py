"""Copy rules: no internal ids (task or plan ids, file globs like mini_c*) in
anything the page shows -- the static page's strings and every view payload /
figure of the fixture runs_root -- and the nav is the server's view
registry."""

import re
from pathlib import Path

import pytest

from bgrl.dash import panels
from bgrl.dash import views as dash_views
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import STATIC_DIR, DashCore
from bgrl.dash.store import Store
from bgrl.play.httpcore import HttpError

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "tests" / "fixtures" / "dash" / "runs"
INTERNAL = re.compile(r"\bB\d\d\b|DASH-\d|IMPL_0|mini_c\*|\(D\d\)")
NOW = 1795400000.0


@pytest.fixture(scope="module")
def core(tmp_path_factory):
    return DashCore(RUNS, resolve_scope("hexrailway"),
                    store=Store(RUNS, "hexrailway", override=tmp_path_factory.mktemp("store")),
                    clock=lambda: NOW)


def _strip_js_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    # a // comment starts a line or follows whitespace (keeps "http://..." in strings)
    return "\n".join(re.split(r"(?:^|\s)//", line, maxsplit=1)[0] for line in text.splitlines())


def _strings(obj, out):
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _strings(v, out)
    return out


def test_no_internal_ids_in_static():
    bad = []
    for p in sorted([*STATIC_DIR.glob("*.js"), *STATIC_DIR.glob("*.html"),
                     *(STATIC_DIR / "views").glob("*.js")]):
        text = p.read_text(encoding="utf-8")
        if p.suffix == ".js":
            text = _strip_js_comments(text)
        else:
            text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
        bad += [f"{p.name}: {m.group(0)}" for m in INTERNAL.finditer(text)]
    assert not bad, bad


def test_no_internal_ids_in_payloads_and_figures(core):
    dash_views.load_all()
    runs = ",".join(core.get("/api/status")["runs"])
    texts: list[str] = []
    seen = []
    for (view, name) in sorted(dash_views.PAYLOADS):
        for q in (f"?runs={runs}", ""):
            try:
                texts += _strings(core.get(f"/api/view/{view}/{name}{q}"), [])
                seen.append(f"{view}/{name}")
                break
            except HttpError:
                continue
    keys = core.get(f"/api/view/curves/keys?runs={runs}")
    some_keys = [e["key"] for g in keys["groups"] for e in g["keys"]][:5]
    for (view, name) in sorted(panels.PANELS):
        for q in (f"?runs={runs}", *(f"?runs={runs}&key={k}" for k in some_keys)):
            try:
                fig = core.get(f"/api/figure/{view}/{name}{q}")
            except HttpError:
                continue
            # titles, annotations, axis titles, empty states, meta -- not trace data
            texts += _strings({k: v for k, v in fig.items() if k != "data"}, [])
            texts += [tr.get("name", "") for tr in fig.get("data", [])]
            seen.append(f"fig {view}/{name}")
    assert len(seen) >= 10, seen
    texts += _strings(core.get("/api/status"), [])
    bad = sorted({m.group(0) + " in " + t[:80] for t in texts for m in INTERNAL.finditer(t)})
    assert not bad, bad


def test_nav_registry_order_and_built_flags(core):
    st = core.get("/api/status")
    ids = [v["id"] for v in st["views"]]
    built = [v["id"] for v in st["views"] if v["built"] and v.get("nav", True)]
    # the Run page is built but reached from run names only
    assert {"id": "run", "label": "Run", "built": True, "nav": False, "group": None,
            "arity": None} in st["views"]
    # grouped Monitor | Decide | Inspect; unbuilt views stay hidden
    assert built == ["runs", "health", "strength", "cycling", "curves", "pick", "compare",
                     "studies", "gallery", "game"]
    assert [g["id"] for g in st["nav_groups"]] == ["monitor", "decide", "inspect"]
    assert ids[:5] == built[:5]
    assert [i for i in ids if i in built] == built
    for v in built:                                # every built view has its module
        assert (STATIC_DIR / "views" / f"{v}.js").is_file()
    # a GameModule name; which one depends on what is loaded already
    assert st["display"] in ("hexrailway", "Hex Railway")
    assert resolve_scope("lotso_cards").display == "lotso_cards"   # as written

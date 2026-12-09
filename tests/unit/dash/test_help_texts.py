"""One help source (bgrl/dash/helptext.py) for every info icon.

Every name a page shows has a text, every text keeps to the length rule
(or is allowlisted with a reason), and a game's declared label help wins
for its keys. The browser half (an icon on every header, hover and focus)
is in the browser tests (tests/browser). CPU only; fixture runs, store in tmp.
"""

import json
import re
from pathlib import Path

import pytest

from bgrl.core.dashdecl import LabelDecl
from bgrl.core.errors import ConfigError
from bgrl.dash import helptext as H
from bgrl.dash import keys as K
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import STATIC_DIR, DashCore
from bgrl.dash.store import Store

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash"
RUNS = FIX / "runs"
NOW = 1795400000.0


@pytest.fixture
def core(tmp_path):
    return DashCore(RUNS, resolve_scope("hexrailway"),
                    store=Store(RUNS, "hexrailway", override=tmp_path / "store"),
                    clock=lambda: NOW)


def _js() -> str:
    return "\n".join(p.read_text(encoding="utf-8")
                     for p in [*STATIC_DIR.glob("*.js"), *(STATIC_DIR / "views").glob("*.js")])


# ---- every visible name has help ---------------------------------------------------------
def test_every_visible_name_has_help(core):
    js = _js()
    # 1. every id a page names: "@<id>" strings and tip("<id>", ...)
    ids = set(re.findall(r'"@([a-z0-9_]+\.[a-z0-9_.]*[a-z0-9_])"', js))
    ids |= set(re.findall(r'\btip\("([a-z0-9_.]+)"', js))
    assert len(ids) > 80
    ids = {i for i in ids if not i.endswith(".")}        # a prefix: checked below
    missing = sorted(i for i in ids if not H.ui(i))
    assert not missing, f"ids with no text in helptext.UI: {missing}"
    # ids built from a prefix + a data value: every value the pages can meet
    from bgrl.dash.views import health as HV
    built = [f"health.area.{c}" for c in (*HV.GRID, "more")]
    built += [f"health.extra.{i}" for c in HV.CELLS.values() for i, _t in c.extras]
    built += ["health.extra.roles", "runs.design.learner_vs_bots", "runs.design.bot_vs_learners"]
    built += [f"game.col.{c}" for c in ("run", "series", "latest", "mean", "min", "max", "n")]
    # row headers and group names with an icon (the rest are plain words: no icon)
    from bgrl.dash.views import compare as CMP
    from bgrl.dash.views import curves as CUR
    f4 = ["curves.group.value", "curves.group.seating", "curves.group.game",
          "studies.row.truncated", "studies.row.median_length", "compare.group.module",
          "compare.group.encoder", "compare.group.specs", "compare.group.seating",
          "compare.group.lineage"]
    assert sorted(i[1:] for i in CUR.GROUP_HELP.values()) == sorted(
        i for i in f4 if i.startswith("curves.group."))
    assert sorted(CMP.GROUP_HELP.values()) == sorted(
        i for i in f4 if i.startswith("compare.group.") and i != "compare.group.lineage")
    built += f4
    for prefix in re.findall(r'"@?([a-z_]+\.[a-z_.]+\.)" *\+', js):
        assert any(b.startswith(prefix) for b in built), f"untested id prefix {prefix!r}"
    assert not [b for b in built if not H.ui(b)]
    # 2. every Health sub-panel title (literal ones in the source, and the
    #    shapes of the built ones) maps to a text
    src = Path(HV.__file__).read_text(encoding="utf-8")
    titles = re.findall(r'\bSub\("([^"]+)"', src)
    titles += ["fair share vs bot:greedy · 3p", "fair share among bots · 2p (learner vs bots)",
               "vs previous checkpoint (fair = 1) · 3p"]
    assert len(titles) > 25
    assert not [t for t in titles if not HV.sub_help(t)]
    # 3. the Health grid of the fixture runs: each area and each of its charts
    runs = ",".join(core.get("/api/status")["runs"])
    grid = core.get(f"/api/view/health/grid?runs={runs}")
    for c in grid["cells"]:
        assert c["help"] == {"text": H.ui(f"health.area.{c['id']}")}, c["id"]   # area text only
        fig = core.get(f"/api/figure/health/{c['id']}?runs={runs}")
        pts = fig["meta"].get("panel_titles") or []      # one icon per chart
        assert fig["meta"].get("empty") or pts, c["id"]
        for p in pts:        # (a per-level copy "auction · ..." keeps its sub's id)
            assert p["help"] and p["help"].startswith("@health.sub."), (c["id"], p)
            assert H.ui(p["help"][1:]), (c["id"], p)
    # 4. every framework metric key of the golden key set
    keyset = json.loads((FIX / "keyset_hx.json").read_text(encoding="utf-8"))
    no_help = sorted(k for k in keyset if not K.help_of(k))
    assert not no_help, f"framework keys without help: {no_help}"
    # 5. the payload help dicts the views send (all from helptext)
    from bgrl.dash import cycling, replays
    from bgrl.dash.views import compare, gallery, game, notes, pick, strength, studies
    from bgrl.dash.views import cycling as CV
    for d in (pick.HELP, studies.HELP, compare.HELP, gallery.HELP, game.HELP, strength.HELP,
              CV.HELP2, cycling.INTERPRET):
        assert d and all(isinstance(v, str) and v for v in d.values()), d
    assert notes.HELP and replays.HELP and strength.CONTEXT_GAP_HELP[0] and strength.ROLES_HELP[0]


def test_api_help_served_and_exported(core):
    d = core.get("/api/help")
    assert d["ui"] == H.UI and d["metrics"] == H.METRICS and d["prefixes"]
    from bgrl.dash import export
    snap = export.snapshot(core, "runs")
    assert "/api/help" in snap.answers


# ---- the length rule ----------------------------------------------------------------------
def test_help_length_or_allowlisted():
    assert H.sentences("One. Two (2). Three") == 3
    assert H.sentences("Near 0.5 means noise, e.g. a coin.") == 1
    assert H.length_violations() == []
    for k, why in H.LONG_OK.items():
        text = H.UI.get(k) or H.METRICS.get(k) or dict(H.PREFIXES).get(k)
        assert text and why, k                    # an allowlisted id exists and says why
        assert H.too_long(text), f"{k} is allowlisted but no longer too long"
    for t in [*H.UI.values(), *H.METRICS.values(), *(t for _p, t in H.PREFIXES)]:
        assert t.strip() == t and not t[0].islower(), t       # a sentence: starts upper-case
        assert "good:" not in t and "GameHooks" not in t and "DASH-" not in t, t


# ---- a game's declaration wins ----------------------------------------------------------------
def test_declared_label_help_overrides():
    lab = LabelDecl.parse({"label": "Rounds won", "help": "Rounds this seat won. Higher is better."},
                          "labels.x")
    assert lab.help == "Rounds this seat won. Higher is better."
    with pytest.raises(ConfigError):
        LabelDecl.parse({"label": "x", "help": 3}, "labels.x")
    labels = {"game_diag.rounds*": lab, "ratio.p95": {"label": "r", "help": "Our own reading."}}
    assert K.help_of("game_diag.rounds_won", labels) == lab.help
    assert K.help_of("ratio.p95", labels) == "Our own reading."          # framework key too
    assert K.help_of("ratio.p95") == H.METRICS["ratio.p95"]              # without it: the registry
    assert K.help_of("game_diag.other", labels) == dict(H.PREFIXES)["game_diag."]
    # the key catalogue carries the declared text
    from bgrl.dash.tables import TableBuilder
    cat = {k: [] for k in ("key", "source", "dims", "group", "scale", "help", "label", "unit",
                           "kind")}
    TableBuilder._cat(cat, "game_diag.rounds_won", "round", [], labels)
    assert cat["help"] == [lab.help] and cat["label"] == ["Rounds won"]

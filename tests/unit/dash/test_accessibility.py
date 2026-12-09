"""Accessibility, narrow pages and copy: the contrast of the tokens, the one
date format, the glossary payload, the new / chronic kinds and the
split-value labels. The page behaviour is checked in the browser tests
(tests/browser). CPU only."""

import re
import time
from types import SimpleNamespace

from bgrl.dash import decl as D
from bgrl.dash import fmt, theme
from bgrl.dash.server import STATIC_DIR
from bgrl.dash.views import compare as C
from bgrl.dash.views import cycling as CY
from bgrl.dash.views import health as H
from bgrl.dash.views import runs as R

CSS = re.sub(r"/\*.*?\*/", "", (STATIC_DIR / "style.css").read_text(encoding="utf-8"), flags=re.S)
JS_FILES = [*STATIC_DIR.glob("*.js"), *(STATIC_DIR / "views").glob("*.js")]


def test_border_token_contrast_3to1():
    """Interactive outlines (buttons, inputs, chips) have >= 3:1 against the
    card surface AND the page plane (WCAG 1.4.11), and style.css uses the
    token for them (the 0.10-alpha `border` stays for card edges)."""
    t = theme.tokens("light")
    for bg in ("surface", "page", "hover"):
        assert theme.contrast(t["border_control"], t[bg]) >= 3.0, bg
    assert "--border-control: #" in theme.css("light")
    for sel in ("\nbutton {", "\n.chip {", '\nselect, input[type="search"]'):
        i = CSS.index(sel)
        assert "var(--border-control)" in CSS[i:CSS.index("}", i)], sel


def test_text_contrast_of_dense_marks():
    """Contrast of small marks: secondary text on every plane it sits on
    (nav group labels, context chips, captions) >= 4.5:1; the level-3 reading chip (text on --serious) >= 4.5:1; the spinner's
    moving arc (--text2) >= 3:1 on the surface."""
    t = theme.tokens("light")
    for bg in ("surface", "page", "hover"):
        assert theme.contrast(t["text2"], t[bg]) >= 4.5, bg
    assert theme.contrast(t["text"], t["serious"]) >= 4.5        # .lvl.lvl-3
    assert theme.contrast(t["text2"], t["surface"]) >= 3.0       # .sk-spin arc


def test_paper_and_rule_tokens_match_render():
    """Boards sit on bgrl.render's paper with its rule as the frame."""
    from bgrl.render import theme as RT
    t = theme.tokens("light")
    assert (t["paper"], t["rule"]) == (RT.PAPER, RT.RULE)
    i = CSS.index("img.gal-board, img.game-svg {")
    block = CSS[i:CSS.index("}", i)]
    assert "var(--paper)" in block and "var(--rule)" in block


def test_fmt_datetime_single_format():
    """One date format: fmt.datetime writes local 'YYYY-MM-DD HH:MM'; lib.js
    datetime() mirrors it; no page module calls toLocaleString /
    toLocaleTimeString / toLocaleDateString (or slices an ISO string)."""
    ts = 1795400000.0
    s = fmt.datetime(ts)
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d", s)
    assert s == time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))
    assert fmt.DATETIME_FORMAT == "%Y-%m-%d %H:%M"
    assert fmt.datetime(None) == fmt.MISSING and fmt.datetime(float("nan")) == fmt.MISSING
    bad = [p.name for p in JS_FILES
           if re.search(r"toLocale(String|TimeString|DateString)|toISOString\(\)",
                        p.read_text(encoding="utf-8"))]
    assert not bad, bad
    lib = (STATIC_DIR / "lib.js").read_text(encoding="utf-8")
    assert "export function datetime(" in lib
    # the mirror writes year-month-day hour:minute from local getters
    for part in ("getFullYear()", "getMonth() + 1", "getDate()", "getHours()", "getMinutes()"):
        assert part in lib, part
    # Python call sites go through fmt.datetime (export banner, status, notes)
    from bgrl.dash import export, status
    from bgrl.dash.views import notes
    for mod in (export, status, notes):
        src = open(mod.__file__, encoding="utf-8").read()
        assert '"%Y-%m-%d %H:%M"' not in src, mod.__name__


def test_plotly_modebar_quiet():
    lib = (STATIC_DIR / "lib.js").read_text(encoding="utf-8")
    m = re.search(r"PLOT_CONFIG = \{(.*?)\};", lib, re.S)
    assert m and 'displayModeBar: "hover"' in m.group(1)
    assert 'modeBarButtons: [["resetScale2d", "toImage"]]' in m.group(1)


def test_comparability_glyphs_are_neutral():
    """A comparability class never borrows a status / alarm glyph:
    none of Compare's class glyphs is drawn by a .st status class."""
    st = set(re.findall(r'\.st[.\w]*::before \{ content: "(.)"', CSS))
    assert {"●", "▲", "■", "○", "◐"} <= st
    assert not st & set(C.GLYPH.values())
    assert not set(C.GLYPH.values()) & {"△", "⚠"}


def test_new_and_chronic_glyphs_differ(monkeypatch):
    """new = filled triangle / square + bold words; chronic = a half-filled
    circle in regular weight: shape AND weight. The payloads carry the kind."""
    assert re.search(r'\.st\.chronic::before \{ content: "◐"; font-weight: 400; \}', CSS)
    assert re.search(r"\.st\.new \{ font-weight: var\(--weight-strong\); \}", CSS)
    assert re.search(r"\.st\.new::before \{ font-weight: 700; \}", CSS)
    ep = lambda state, tier="soft": SimpleNamespace(  # noqa: E731
        alarm="probe_kl_max", state=state, tier=tier, hint="", badges=[], worst_ratio=None,
        current_ratio=None, where="", grade="", onset_note="", escalations=0, first_step=0,
        first_cycle=0, last_cycle=0, threshold=0.1)
    monkeypatch.setattr(R, "alarm_line", lambda e: e.alarm)       # the line is not under test
    items = R.alarms_block([ep("NEW"), ep("CHRONIC")], {"new": 1, "chronic": 1})["items"]
    assert [i["kind"] for i in items] == ["new", "chronic"]
    v = SimpleNamespace(episodes=[ep("NEW")])
    assert H.cell_status(v, ("probe_kl",))["kind"] == "new"
    v = SimpleNamespace(episodes=[SimpleNamespace(**{**vars(ep("CHRONIC")), "grade": "standing",
                                                     "worst_ratio": 5.0})])
    assert H.cell_status(v, ("probe_kl",))["kind"] == "chronic"


def test_health_glossary_from_picker_labels():
    """The glossary names kl_stop, BSS, EV, rung, coverage p10 and magnet, each
    defined by its key's Curves picker label."""
    from bgrl.dash.views.curves import picker_label
    from bgrl.dash import keys as K
    g = H.glossary()
    assert [x["term"] for x in g] == ["kl_stop", "BSS", "EV", "rung", "coverage p10", "magnet"]
    for x in g:
        assert x["text"], x
        assert x["text"] == picker_label({"key": x["key"], "help": K.help_of(x["key"])})["label"]
        assert "good:" not in x["text"]                 # the first sentence only


def test_split_value_labels_through_declaration():
    """A split value reads through the declaration's '<dim>=<value>' label
    glob, else '<value> · <dim>' (value first, as facet titles): never
    'family=5p_aug'."""
    assert D.split_label("family", "5p_aug") == "5p_aug · family"
    d = SimpleNamespace(labels={"family=5p_*": SimpleNamespace(label="five players, augmented"),
                                "game_diag.*": SimpleNamespace(label="a key label")})
    assert D.split_label("family", "5p_aug", d) == "five players, augmented"
    assert D.split_label("family", "3p", d) == "3p · family"
    assert D.split_label("phase", "build", d) == "build · phase"   # key globs never match
    row = {"key": "game_diag.premium", "split": "family=3p|phase=x", "source": "game_diag",
           "label": "premium [family=3p, phase=x]"}
    CY._named(row, lambda dim, v: D.split_label(dim, v, d))
    assert row["label"] == "premium [3p · family, x · phase]" and row["split"] == "family=3p|phase=x"
    views = {"run_a": SimpleNamespace(decl=SimpleNamespace(labels=d.labels), meta=None)}
    assert D.split_namer(views, ["run_a"])("family", "5p_x") == "five players, augmented"
    # the declaration accepts such a glob
    from bgrl.core.dashdecl import DashDecl
    dd = DashDecl.from_value({"labels": {"family=5p_*": "five players"}})
    assert dd.labels["family=5p_*"].label == "five players"


def test_narrow_grid_one_column():
    """?narrow=1 (a page under 1000 px): an auto-column grid of small
    multiples is ONE column; explicit cols are kept."""
    from bgrl.dash.figures import base, multiples

    def figs(n):
        out = []
        for i in range(n):
            f = base.figure(x="step", y_title="v", scale=f"s{i}")
            out.append(f)
        return out
    t = list("abcdef")
    assert multiples.combine(figs(6), titles=t)["meta"]["grid"]["cols"] == 2
    tok = multiples.NARROW.set(True)
    try:
        assert multiples.combine(figs(6), titles=t)["meta"]["grid"]["cols"] == 1
        assert multiples.combine(figs(6), titles=t, cols=2)["meta"]["grid"]["cols"] == 2
    finally:
        multiples.NARROW.reset(tok)


def test_export_banner_uses_display_name():
    from bgrl.dash import export
    s = export.Snapshot("health", ["run_a"], "mygame", "mygame", 1795400000.0, {},
                        display="My Game")
    assert export.banner_text(s).startswith("Snapshot of My Game · ")
    s2 = export.Snapshot("health", ["run_a"], "mygame", "mygame", 1795400000.0, {})
    assert export.banner_text(s2).startswith("Snapshot of mygame · ")

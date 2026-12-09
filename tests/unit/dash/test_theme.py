"""Design tokens: the page type scale, spacing and interaction
tokens exist in /theme.css, style.css sets font sizes only through them, and
the selected / focus colours are legible."""

import re

from bgrl.dash import theme
from bgrl.dash.server import STATIC_DIR

CSS = re.sub(r"/\*.*?\*/", "", (STATIC_DIR / "style.css").read_text(encoding="utf-8"),
             flags=re.S)


def test_type_scale_and_tokens_in_theme_css():
    t = theme.tokens("light")
    assert (t["size_title"], t["size_section"], t["size_body"], t["size_meta"]) == (20, 15, 13, 12)
    css = theme.css("light")
    for name in ("--size-title: 20px;", "--size-body: 13px;", "--space-1: 4px;",
                 "--space-5: 24px;", "--radius:", "--accent:", "--on-accent:", "--focus:",
                 "--elevation:"):
        assert name in css, name
    assert "--weight-strong: 600;" in css                 # unitless, not 600px


def test_theme_type_scale_tokens_used():
    sizes = re.findall(r"font-size\s*:\s*([^;}]+)", CSS)
    assert sizes
    bad = [s for s in sizes if not re.fullmatch(r"\s*var\(--size-(title|section|body|meta)\)\s*", s)]
    assert not bad, bad
    # every token style.css reads is defined by theme.css
    used = set(re.findall(r"var\(--([a-z0-9-]+)\)", CSS))
    defined = set(re.findall(r"--([a-z0-9-]+):", theme.css("light")))
    assert used <= defined, used - defined


def test_dashed_borders_only_for_drop_zones():
    for m in re.finditer(r"([^{}]+)\{([^}]*)\}", CSS):
        sel, body = m.group(1), m.group(2)
        if "dashed" in body:
            assert "drop" in sel, sel.strip()


def test_selected_and_focus_contrast():
    t = theme.tokens("light")
    assert theme.contrast(t["on_accent"], t["accent"]) >= 7.0     # selected chip text
    assert theme.contrast(t["accent"], t["surface"]) >= 3.0       # filled chip vs card
    assert theme.contrast(t["focus"], t["surface"]) >= 3.0        # focus ring (WCAG 1.4.11)

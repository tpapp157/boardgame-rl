"""Shared browser-test helpers (importable; tests/browser/conftest.py is not
under --import-mode=importlib). Playwright pages only; no bgrl imports."""

from __future__ import annotations


def scroll_settle(page, v: str, ms: int = 300, step: int = 600, rounds: int = 200) -> int:
    """Load every lazy chart of view v and wait until the page stops changing
    height; return that height. Charts load as they enter the
    viewport and a skeleton is taller or shorter than its chart, so one jump
    to the bottom misses charts and a height read right after it is
    timing-sensitive. Walks down in steps (re-reading the height, which grows
    as charts load), waits until no RENDERED chart of the view is loading or
    holds a skeleton (charts in a closed <details> never load), then until
    scrollHeight is the same on two reads ms apart."""
    page.wait_for_selector(f'section.view[data-view="{v}"]:not([hidden])', timeout=15000)
    y = 0
    for _ in range(rounds):
        page.evaluate(f"window.scrollTo(0, {y})")
        page.wait_for_timeout(120)
        if page.evaluate("window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2"):
            break
        y += step
    page.wait_for_function(
        f"""() => ![...document.querySelectorAll('section.view[data-view="{v}"] .chart')]
              .some(c => !c.closest('details:not([open])') && c.offsetParent !== null &&
                         (c.classList.contains('loading') || c.querySelector('.skeleton')))""",
        timeout=30000)
    last = -1
    for _ in range(50):
        h = page.evaluate("document.documentElement.scrollHeight")
        if h == last:
            return h
        last = h
        page.wait_for_timeout(ms)
    return last

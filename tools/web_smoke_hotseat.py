"""Headless Edge smoke: hot-seat with the curtain, both seats human.
    python -I tools/web_smoke_hotseat.py <bgrl-serve URL> <png prefix>"""
import sys
import time

from playwright.sync_api import sync_playwright

URL, OUT = sys.argv[1], sys.argv[2]
errors, events = [], []
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    page = b.new_page(viewport={"width": 1100, "height": 760})
    page.on("console", lambda m: errors.append(f"{m.type}: {m.text}") if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.goto(URL)
    page.wait_for_selector("dialog#setup[open]", timeout=10000)
    page.select_option("#su-seats select[data-seat='1']", "external:human")
    page.select_option("#su-handoff", "curtain")
    page.click("#su-go")
    t0 = time.time()
    while time.time() - t0 < 40:
        if page.query_selector(".banner.over"):
            break
        cur = page.query_selector("#curtain:not([hidden]) button")
        if cur:
            leaked = page.eval_on_selector("#info", "e => e.textContent.includes('private')")
            pre = page.eval_on_selector("#board", "e => e.textContent")
            events.append(("curtain", cur.text_content(), "private" if leaked else "no-private",
                           "card shown" if "card" in pre.lower() else "board-ok"))
            if len(events) == 1:
                page.screenshot(path=OUT + "_curtain.png")
            cur.click()
            page.wait_for_timeout(400)
            continue
        try:
            page.click("#actionbar .group button >> nth=0", timeout=2000)
            events.append(("move",))
        except Exception:
            page.wait_for_timeout(300)
        page.wait_for_timeout(400)
    page.screenshot(path=OUT + "_end.png")
    over = bool(page.query_selector(".banner.over"))
    b.close()
print({"over": over, "events": events})
print("console:", errors or "clean")

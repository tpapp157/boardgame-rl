"""Headless Edge smoke of the bgrl web client: setup dialog -> play to the end
(board clicks first, action bar after), report console errors. Not run by pytest:
    python -I tools/web_smoke.py <bgrl-serve URL> <png prefix>   (needs playwright + Edge)"""
import sys
import time

from playwright.sync_api import sync_playwright

URL = sys.argv[1]
OUT = sys.argv[2]
errors = []
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    page = b.new_page(viewport={"width": 1200, "height": 800})
    page.on("console", lambda m: errors.append(f"{m.type}: {m.text}") if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.goto(URL)
    page.wait_for_selector("dialog#setup[open]", timeout=10000)
    page.screenshot(path=OUT + "_setup.png")
    page.click("#su-go")
    page.wait_for_selector("#board svg", timeout=10000)
    page.wait_for_timeout(500)
    page.screenshot(path=OUT + "_start.png")
    clicks_board = clicks_bar = 0
    t0 = time.time()
    while time.time() - t0 < 300:
        if page.query_selector(".banner.over"):
            break
        btns = page.query_selector_all("#actionbar button")
        if not btns:
            page.wait_for_timeout(300)
            continue
        if clicks_board < 4:
            # click legal (dashed) anchors until a move is submitted (paths may be 2 clicks)
            v0 = page.eval_on_selector("#status", "e => e.textContent")
            for _ in range(3):
                box = page.eval_on_selector("#board", """el => {
                    const ids = [...el._prefer]; const a = el._anchors[ids[ids.length - 1]];
                    const r = el.getBoundingClientRect(); const [w, h] = el._size;
                    return {x: r.left + (a.bbox[0] + a.bbox[2] / 2) * r.width / w,
                            y: r.top + (a.bbox[1] + a.bbox[3] / 2) * r.height / h}; }""")
                page.mouse.click(box["x"], box["y"])
                clicks_board += 1
                try:
                    page.wait_for_function("v => document.querySelector('#status').textContent"
                                           " !== v", arg=v0, timeout=1500)
                    break
                except Exception:
                    continue
        else:
            try:
                page.click("#actionbar .group button >> nth=0", timeout=3000)
            except Exception:
                continue
            clicks_bar += 1
        page.wait_for_timeout(250)
    page.wait_for_timeout(500)
    page.screenshot(path=OUT + "_end.png")
    over = bool(page.query_selector(".banner.over"))
    log_items = len(page.query_selector_all("#log li"))
    plies = len(page.query_selector_all("#historybar .ply")) - 1
    # tooltip on the prize/score anchor + past view via history bar
    page.click("#historybar .ply >> nth=0")
    page.wait_for_selector(".banner.past", timeout=5000)
    past = page.eval_on_selector(".banner.past", "e => e.textContent")
    page.screenshot(path=OUT + "_past.png")
    b.close()
print({"over": over, "board_clicks": clicks_board, "bar_clicks": clicks_bar, "log": log_items,
       "plies": plies, "past_banner": past})
print("console:", errors or "clean")

"""Before / after screenshots of every dashboard view, to compare a change.

Serves the dashboard in-process on the fixture runs_root
(tests/fixtures/dash/runs, store in a tmp dir, the fixture's clock), opens
each view in headless Edge, scrolls to the bottom so lazily loaded charts
load, then takes a full-page screenshot per view and width.

  python -I tools/dash_shots.py OUT_PREFIX [--widths 1400,1000] [--views runs,health]
         [--hash "r=RUN_A,RUN_B"]

Writes OUT_PREFIX_<view>_<width>.png and prints console errors (exit 1 if any).
CPU only; needs playwright + Microsoft Edge.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "tests" / "fixtures" / "dash" / "runs"
NOW = 1795400000.0                      # same clock as tests/browser/conftest.py
FIXTURE_GAME = "hexrailway"             # the package the fixture runs belong to


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--widths", default="1400")
    ap.add_argument("--views", default="runs,health,cycling,strength,curves")
    ap.add_argument("--hash", default="r=hx_ts_mixaug,hx_v1_3p")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from playwright.sync_api import sync_playwright

    from bgrl.dash.scope import resolve_scope
    from bgrl.dash.server import DashApp
    from bgrl.dash.store import Store

    errors: list[str] = []
    with tempfile.TemporaryDirectory() as tmp, \
            DashApp(RUNS, resolve_scope(FIXTURE_GAME),
                    store=Store(RUNS, FIXTURE_GAME, override=Path(tmp)),
                    clock=lambda: NOW) as app, sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        for w in [int(x) for x in a.widths.split(",")]:
            for v in a.views.split(","):
                page = b.new_page(viewport={"width": w, "height": 900})
                page.on("console", lambda m: errors.append(f"{m.type}: {m.text}")
                        if m.type in ("error", "warning") else None)
                page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
                hash_ = f"v={v}" + (f"&{a.hash}" if a.hash and v != "runs" else "")
                page.goto(app.url + "#" + hash_)
                page.wait_for_selector(f'section.view[data-view="{v}"]', timeout=15000)
                page.wait_for_timeout(600)
                # scroll down in steps so every lazy chart enters the viewport
                for _ in range(40):
                    if page.evaluate("window.scrollY + innerHeight >= document.body.scrollHeight - 2"):
                        break
                    page.evaluate("window.scrollBy(0, innerHeight * 0.8)")
                    page.wait_for_timeout(250)
                page.wait_for_function("!document.querySelector('.chart.loading')", timeout=30000)
                page.wait_for_timeout(400)
                page.evaluate("window.scrollTo(0, 0)")
                path = f"{a.out}_{v}_{w}.png"
                page.screenshot(path=path, full_page=True)
                print(path)
                page.close()
        b.close()
    for e in errors:
        print("CONSOLE", e)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

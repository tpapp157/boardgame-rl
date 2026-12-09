"""Headless Edge smoke of the bgrl-dash page: open the
tokenised URL, visit each view through the nav bar, draw a few server figures
with Plotly, screenshot, report console errors. Exit 1 on any error.
Not run by pytest (needs playwright + Edge and a running server):
    python -I tools/dash_smoke.py <bgrl-dash URL> <png prefix> [view,view,...]
        [--figure /api/figure/curves/key?runs=a&key=k ...]
The URL may also be a `bgrl-dash export` file (file:///...html): the views
are visited the same way and the (disabled) Refresh button is skipped.
"""
import sys

from playwright.sync_api import sync_playwright

args = sys.argv[1:]
figs = []
while "--figure" in args:
    i = args.index("--figure")
    figs.append(args[i + 1])
    del args[i:i + 2]
URL, OUT = args[0], args[1]
VIEWS = args[2].split(",") if len(args) > 2 else None

errors = []
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    page = b.new_page(viewport={"width": 1400, "height": 900})
    page.on("console", lambda m: errors.append(f"{m.type}: {m.text}")
            if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.goto(URL)
    page.wait_for_selector("#nav a", timeout=10000)
    page.wait_for_function("document.getElementById('asof').textContent.length > 0",
                           timeout=10000)
    views = VIEWS or page.eval_on_selector_all("#nav a", "as => as.map(a => a.dataset.view)")
    print("header:", page.inner_text("#game"), "|", page.inner_text("#asof"))
    for v in views:
        page.click(f'#nav a[data-view="{v}"]')
        page.wait_for_selector(f'section.view[data-view="{v}"]:not([hidden])', timeout=10000)
        page.wait_for_timeout(1500)
        page.wait_for_function("!document.querySelector('.chart.loading')", timeout=20000)
        sec = page.query_selector(f'section.view[data-view="{v}"]')
        n_plots = len(sec.query_selector_all(".js-plotly-plot"))
        n_empty = len(sec.query_selector_all(".empty"))
        print(f"view {v}: plots={n_plots} empty_states={n_empty} hash={page.url.split('#')[-1]}")
        page.screenshot(path=f"{OUT}_{v}.png", full_page=True)
    for k, f in enumerate(figs):
        ok = page.evaluate("""async (url) => {
            const lib = await import('bgrl-dash/lib.js');
            const el = document.createElement('div');
            el.style.width = '900px'; el.style.height = '360px';
            document.getElementById('main').prepend(el);
            lib.draw(el, await lib.api(url));
            el.scrollIntoView();
            return el.classList.contains('js-plotly-plot') ? 'plot' :
                   (el.querySelector('.empty') ? 'empty' : 'nothing');
        }""", f)
        page.wait_for_timeout(800)
        print(f"figure {f}: {ok}")
        page.screenshot(path=f"{OUT}_fig{k}.png")
    if page.is_enabled("#refresh"):
        page.click("#refresh")
        page.wait_for_timeout(1500)
        print("toast:", page.inner_text("#toast") if page.is_visible("#toast") else "(none)")
    else:
        print("snapshot:", page.inner_text("#snapshot-banner"),
              "| refresh:", page.get_attribute("#refresh", "title"))
    b.close()

print("console errors:", len(errors))
for e in errors:
    print("  ", e)
sys.exit(1 if errors else 0)

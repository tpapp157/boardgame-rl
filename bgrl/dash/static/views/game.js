// Game tab. What the game declares to the dashboard (GameHooks.dash), decided
// in bgrl/dash/views/game.py:
// per game module of the selected runs an integration checklist and the
// declaration error if any; then the declared panels (charts; table / stat
// panels as tables), the declared metrics (tables) and figures (Plotly or
// SVG, the SVG shown as an image so it cannot run script). A declared
// function that failed shows its error in its card. Declared functions run
// off the request thread: each card polls game/declared while it says "Computing…", then shows the result or "timed out after N s".
import { api, h, qs, chart, keepCharts, emptyState, errorBox, draw, titleRow,
         reloadCharts, thx } from "bgrl-dash/lib.js";
import { pickRuns } from "bgrl-dash/views/health.js";

function checklist(m, help) {
  return h("section", { class: "panel", "data-module": m.game },
    // the game's display name (DashDecl display_name), the module id beside it
    titleRow(`Integration: ${m.title || m.game}`, help.checklist,
             m.title && m.title !== m.game ? h("span", { class: "meta mono", text: m.game }) : null),
    m.error ? errorBox(m.error) : null,
    !m.declared && !m.error ? h("p", { class: "meta",
      text: "This game declares nothing to the dashboard (GameHooks.dash): every view still works from what the runs log." }) : null,
    h("ul", { class: "checklist" }, ...m.checklist.map(c => h("li", { class: c.ok ? "ok" : "muted" },
      h("span", { class: "st " + (c.ok ? "ok" : "muted"), text: c.ok ? "yes" : "no" }), " ",
      h("strong", { text: c.id }), h("span", { class: "meta", text: " · " + c.what })))),
    h("p", { class: "meta" }, `Runs: ${m.runs.join(", ")}. Check the declarations with `,
      h("code", { text: `bgrl-dash panels --check --game ${m.game.split(".")[0]}` })));
}

// Two or more game modules: one integration table, rows = check, columns =
// module, instead of a near-identical card per module. A module's
// declaration error still shows above the table.
function integrationTable(ig, modules, help) {
  const cell = ok => h("td", {}, h("span", { class: "st " + (ok ? "ok" : "muted"), text: ok ? "yes" : "no" }));
  return h("section", { class: "panel", "data-integration": "table" },
    titleRow("Integration", help.checklist),
    ...modules.filter(m => m.error).map(m => h("div", {}, h("p", { class: "meta mono", text: m.game }), errorBox(m.error))),
    h("p", { class: "meta", text: ig.same ? `All ${ig.modules.length} game modules declare the same.`
                                          : "The game modules differ in what they declare." }),
    h("div", { class: "table-wrap" }, h("table", { class: "data compact integration-table" },
      h("thead", {}, h("tr", {}, thx("Check", "@game.col.check"),
        ...ig.modules.map((g, i) => h("th", { title: `${g} · runs: ${ig.runs[i].join(", ")}`, "data-nohelp": "" },
          (ig.titles || [])[i] || g,      // the module id is in the hover
          h("div", { class: "meta", text: ig.runs[i].join(", ") }))))),
      h("tbody", {}, ...ig.rows.map(r => h("tr", { "data-check": r.id },
        h("td", {}, h("strong", { text: r.id }), h("span", { class: "meta", text: " · " + r.what })),
        ...r.ok.map(cell)))))),
    h("p", { class: "meta" }, "Check the declarations with ",
      h("code", { text: `bgrl-dash panels --check --game ${ig.modules[0].split(".")[0]}` })));
}

// Inline SVG sparkline; stroke / fill only via CSS classes (theme tokens).
function spark(ys) {
  const pts = (ys || []).map((y, i) => [i, y]).filter(p => p[1] !== null);
  const W = 120, H = 22, P = 2;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "spark");
  if (pts.length < 2) return svg;
  const n = ys.length - 1 || 1;
  let lo = Math.min(...pts.map(p => p[1])), hi = Math.max(...pts.map(p => p[1]));
  if (hi === lo) { hi += 1; lo -= 1; }
  const X = i => P + (W - 2 * P) * i / n;
  const Y = y => H - P - (H - 2 * P) * (y - lo) / (hi - lo);
  const line = document.createElementNS(svg.namespaceURI, "polyline");
  line.setAttribute("points", pts.map(p => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" "));
  svg.append(line);
  const last = pts[pts.length - 1];
  const dot = document.createElementNS(svg.namespaceURI, "circle");
  dot.setAttribute("cx", X(last[0]).toFixed(1)); dot.setAttribute("cy", Y(last[1]).toFixed(1));
  dot.setAttribute("r", "2");
  svg.append(dot);
  return svg;
}

// A declared table panel in wide form: rows = series, columns = run, each
// cell the latest value and a sparkline.
function wideTable(w) {
  return h("div", { class: "table-wrap table-scroll" }, h("table", { class: "data compact wide-table" },
    h("thead", {}, h("tr", {}, thx("Series", "@game.col.series"),
      ...w.runs.map(r => h("th", { class: "mono", text: r, "data-nohelp": "" })))),
    h("tbody", {}, ...w.rows.map(row => h("tr", {}, h("td", { text: row.series }),
      ...w.runs.map(r => {
        const c = row.cells[r];
        if (!c) return h("td", { class: "muted", text: "–" });
        return h("td", { class: "wide-cell", title: c.at ? `latest at ${c.at}` : null },
          h("span", { class: "num wide-latest", text: c.latest }), spark(c.spark));
      }))))));
}

// generic: the framework's summary columns (each with its info icon); a declared
// function's own columns get an icon only where its declaration gives the
// column's help (colHelp {column: text})
function tableOf(columns, rows, generic = false, colHelp = {}) {
  const th = c => generic ? thx(c, "@game.col." + c)
    : (colHelp || {})[c] ? thx(c, colHelp[c]) : h("th", { text: c, "data-nohelp": "" });
  return h("div", { class: "table-wrap table-scroll" }, h("table", { class: "data compact" },
    h("thead", {}, h("tr", {}, ...columns.map(th))),
    h("tbody", {}, ...rows.map(r => h("tr", {}, ...columns.map(c =>
      h("td", { text: r[c] == null ? "–" : String(r[c]) })))))));
}

function panelTable(fig) {
  const rows = (fig.meta && (fig.meta.table || fig.meta.stat)) || [];
  if (fig.meta && fig.meta.stat) {
    return h("div", { class: "stat-row" }, ...rows.map(r => h("div", { class: "stat" },
      h("div", { class: "stat-value", text: r.latest }),
      h("div", { class: "meta", text: `${r.series}` + (rows.some(x => x.run !== r.run) ? ` · ${r.run}` : "") +
        (r.at ? ` · at ${r.at}` : "") }))));
  }
  if (fig.meta && fig.meta.wide) return wideTable(fig.meta.wide);
  return tableOf(["run", "series", "latest", "mean", "min", "max", "n"], rows, true);
}

function panelCard(p, runs, state, keep) {
  const url = "/api/figure/game/panel?" + qs({ runs, id: p.id, x: state.x });
  const sec = h("section", { class: "panel", "data-panel": p.id },
    titleRow(p.title, p.help || "@game.panel",
      p.tab === "health" ? h("span", { class: "badge", text: "also on Health" }) : null));
  if (p.kind === "table" || p.kind === "stat") {
    const box = h("div", { class: "muted", text: "Loading…" });
    sec.append(box);
    api(url).then(fig => box.replaceWith(fig.meta && fig.meta.empty ? emptyState(fig.meta.empty)
                                                                     : panelTable(fig)))
            .catch(e => box.replaceWith(errorBox(e)));
  } else {
    sec.append(chart(url, { key: "panel:" + p.id, keep }));
  }
  return sec;
}

// Summary panels (bar / heatmap / table / stat: latest values, no shared step
// axis) pair up two to a row; time-series panels keep the full width so their
// x axes line up down the page.
const SUMMARY_KINDS = new Set(["bar", "heatmap", "table", "stat"]);
function panelRows(panels, state, keep) {
  const out = [];
  let run = [];
  const flush = () => {
    if (run.length === 1) out.push(run[0]);
    else if (run.length) out.push(h("div", { class: "grid g2 panel-row" }, ...run));
    run = [];
  };
  for (const x of panels) {
    const card = panelCard(x, x.runs, state, keep);
    if (!SUMMARY_KINDS.has(x.kind)) { flush(); out.push(card); continue; }
    run.push(card);
    if (run.length === 2) flush();
  }
  flush();
  return out;
}

// A declared function's result (game/declared): rows, an SVG, a Plotly
// figure, or its error (a failure or "timed out after N s").
function fnBody(kind, r, colHelp) {
  if (r.error) return errorBox(r.error);
  if (kind === "metrics") {
    return r.rows.length ? tableOf(r.columns, r.rows, false, colHelp)
                         : h("p", { class: "meta", text: "No rows." });
  }
  if (r.svg) {
    return h("img", { class: "game-svg", alt: r.name,
                      src: "data:image/svg+xml;charset=utf-8," + encodeURIComponent(r.svg) });
  }
  const el = h("div", { class: "chart", "data-key": "fn:" + r.name + ":" + r.run });
  queueMicrotask(() => draw(el, r.figure));
  return el;
}

// Declared functions run off the server's request thread: the card shows
// "Computing…" and polls its URL (ETag: a 304 while nothing changed) until
// the state is done or timed_out. A re-render stops the old polls.
const POLL_MS = 1000;
let renderGen = 0;

const FN_HELP = { metrics: "@game.metrics", figures: "@game.figures" };

// One card per declared function: its title from the declaration ("Visit
// heat", not visit_heat), the selected runs' results side by side in a grid
// row (boards in a row), each cell polling on its own.
// The info icon shows the entry's declared help, else the generic text.
function fnGroup(kind, fs) {
  const f0 = fs[0];
  const help = f0.help || FN_HELP[kind];
  if (fs.length === 1) {
    return h("section", { class: "panel", "data-fn-group": f0.name },
      titleRow(`${f0.title || f0.name} · ${f0.run}`, help), fnCard(kind, f0, false));
  }
  const cols = Math.min(fs.length, 4);
  return h("section", { class: "panel", "data-fn-group": f0.name },
    titleRow(f0.title || f0.name, help),
    h("div", { class: `grid fn-row g${cols}` }, ...fs.map(f => fnCard(kind, f, true))));
}

function fnCard(kind, f, labelled) {
  const gen = renderGen;
  const box = h("div", { class: "muted", text: "Computing…" });
  const sec = h("div", { class: "fn-cell", "data-fn": f.name, "data-run": f.run,
                         "data-state": "computing" },
    labelled ? h("div", { class: "fn-run mono", text: f.run }) : null, box);
  const url = "/api/view/game/declared?" + qs({ runs: f.run, kind, name: f.name });
  const t0 = Date.now();
  const poll = async () => {
    if (gen !== renderGen) return;
    let r;
    try { r = await api(url); }
    catch (e) { sec.dataset.state = "error"; box.replaceWith(errorBox(e)); return; }
    if (gen !== renderGen) return;
    if (r.state === "computing") {
      const s = Math.round((Date.now() - t0) / 1000);
      box.textContent = (s ? `Computing… ${s} s` : "Computing…") + ` (stops after ${r.timeout_s} s)`;
      setTimeout(poll, POLL_MS);
      return;
    }
    sec.dataset.state = r.state;
    box.replaceWith(fnBody(kind, r, f.columns));
  };
  poll();
  return sec;
}

async function render(el, state, shell) {
  const runs = pickRuns(state, shell);
  if (!runs.length) {
    el.replaceChildren(h("h1", { text: "Game" }), emptyState({
      why: "No runs in this game package yet.", command: "bgrl-run <run file>" }));
    return;
  }
  let p;
  const gen = ++renderGen;
  try { p = await api("/api/view/game/page?" + qs({ runs })); }
  catch (e) { el.replaceChildren(h("h1", { text: "Game" }), errorBox(e)); return; }
  if (gen !== renderGen) return;                   // a newer render owns the view
  const keep = keepCharts(el);
  const parts = [h("div", { class: "view-head" }, h("h1", { text: "Game" }))];
  if (p.integration) parts.push(integrationTable(p.integration, p.modules, p.help));
  else parts.push(...p.modules.map(m => checklist(m, p.help)));
  parts.push(...p.notes.map(n => h("p", { class: "note", text: n })));
  const panels = p.panels;
  if (panels.length) parts.push(...panelRows(panels, state, keep));
  else parts.push(h("section", { class: "panel" }, titleRow("Panels", p.help.panels),
    emptyState({ why: "The game declares no panels.",
                 next: "Add GameHooks.dash panels (docs/adding_a_game.md, 'Dashboard declarations')." })));
  // declared functions grouped by name across the runs (and modules)
  for (const kind of ["metrics", "figures"]) {
    const groups = new Map();
    for (const m of p.modules) for (const f of m[kind]) {
      if (!groups.has(f.name)) groups.set(f.name, []);
      groups.get(f.name).push(f);
    }
    for (const fs of groups.values()) parts.push(fnGroup(kind, fs));
  }
  el.replaceChildren(...parts);
}

export default {
  mount: render,
  update: render,
  async refresh(el, state, shell) { await render(el, state, shell); reloadCharts(el); },
};

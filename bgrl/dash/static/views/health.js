// Health view: a status matrix (runs x areas) first, then the charts of ONE
// area (ha=, default the worst). Figures, subtitles, statuses, reasons and
// the collapsed OK lines come from bgrl/dash/views/health.py.
import { api, h, chart, keepCharts, qs, emptyState, errorBox, setInView,
         reloadCharts, chip, chipGroup, info, titleRow, loadingView, serverOnly, tip, thx, hx } from "bgrl-dash/lib.js";
import { normalizeSelection } from "bgrl-dash/runbar.js";

// Runs to show: the shared selection (the run bar under the header; app.js
// normalizes r= before a run view updates).
export function pickRuns(state, shell) {
  return normalizeSelection(state, shell);
}

export function xToggle(state, view) {
  const x = state.x === "cycle" ? "cycle" : "step";
  return chipGroup("x axis", [["step", "Step"], ["cycle", "Cycle"]].map(([id, label]) =>
    chip(label, { on: x === id, onclick: () => setInView({ v: view, x: id }) })));
}

// The x range control (for long runs) on every shared-x page: all, the last
// 20 or the last 50 cycles of the run that reaches furthest (xr= in the hash;
// the server clips the figures, bgrl/dash/xrange.py).
export const X_RANGES = [["", "All"], ["20", "Last 20 cycles"], ["50", "Last 50"]];
export function xRangeOf(state) {
  return X_RANGES.some(([id]) => id && id === state.xr) ? state.xr : "";
}
export function xRange(state) {
  const xr = xRangeOf(state);
  return chipGroup("x range", X_RANGES.map(([id, label]) =>
    serverOnly(chip(label, { on: xr === id, cls: "xr-chip",
      title: id ? `Show the last ${id} cycles of the run that reaches furthest` : "Show every cycle",
      onclick: () => setInView({ xr: id }) }))));
}

// ---- synced x zoom across the area's charts ---------------------------------
// (the synced hover x is in lib.js, for every view)
function syncCharts(root) {
  let busy = false;
  const plots = () => [...root.querySelectorAll(".js-plotly-plot")];
  const hook = gd => {
    if (gd._hsync) return;
    gd._hsync = true;
    gd.on("plotly_relayout", ev => {
      if (busy || !ev) return;
      const upd = {};
      if ("xaxis.range[0]" in ev) {
        upd["xaxis.range"] = [ev["xaxis.range[0]"], ev["xaxis.range[1]"]];
      } else if (ev["xaxis.range"]) {
        upd["xaxis.range"] = ev["xaxis.range"];
      } else if (ev["xaxis.autorange"]) {
        upd["xaxis.autorange"] = true;
      } else return;
      busy = true;
      Promise.all(plots().filter(o => o !== gd).map(o => Plotly.relayout(o, upd)))
        .finally(() => { busy = false; });
    });
  };
  const mo = new MutationObserver(() => plots().forEach(hook));
  mo.observe(root, { childList: true, subtree: true });
  return mo;
}

function statusSpan(st) {
  return h("span", { class: "st " + (st.level || "muted") + (st.kind ? " " + st.kind : ""),
                     text: st.word || "" });
}

// ---- the status matrix ---------------------------------------------------------
// rows = selected runs, columns = the six areas; a cell = shape + colour + a
// one-line reason. Clicking a cell or a column head opens that area below.
function matrixTable(m, area) {
  const open = id => setInView({ v: "health", ha: id });
  const head = h("tr", {}, thx("Run", "@health.col.run"),
    ...m.areas.map(a => h("th", { class: a.id === area ? "on" : "" },
      h("button", { type: "button", class: "area-head", text: a.title,
                    "aria-pressed": a.id === area ? "true" : "false",
                    onclick: () => open(a.id) }), tip("health.area." + a.id, a.title))));
  const rows = m.rows.map(r => h("tr", { "data-run": r.run },
    h("th", { scope: "row", class: "run" }, r.run),
    ...m.areas.map(a => {
      const c = r.cells[a.id];
      return h("td", { class: "mcell" + (a.id === area ? " on" : ""), "data-area": a.id },
        h("button", { type: "button", class: "mcell-btn", title: c.detail || c.reason,
                      onclick: () => open(a.id) },
          h("span", { class: "st " + c.level + (c.kind ? " " + c.kind : ""),
                      "aria-label": c.kind ? `${c.level}, ${c.kind}` : c.level }),
          h("span", { class: "mreason", text: c.reason })));
    })));
  return h("div", { class: "table-wrap" },
    h("table", { class: "data health-matrix" }, h("thead", {}, head), h("tbody", {}, ...rows)));
}

const SVGNS = "http://www.w3.org/2000/svg";
function spark(ys) {
  const W = 80, H = 18, P = 2;
  const svg = document.createElementNS(SVGNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "spark mini");
  const pts = (ys || []).map((y, i) => [i, y]).filter(p => p[1] !== null && isFinite(p[1]));
  if (pts.length < 2) return svg;
  const n = ys.length - 1 || 1;
  let lo = Math.min(...pts.map(p => p[1])), hi = Math.max(...pts.map(p => p[1]));
  if (hi === lo) { hi += 1; lo -= 1; }
  const line = document.createElementNS(SVGNS, "polyline");
  line.setAttribute("points", pts.map(([i, y]) =>
    `${(P + (W - 2 * P) * i / n).toFixed(1)},${(H - P - (H - 2 * P) * (y - lo) / (hi - lo)).toFixed(1)}`).join(" "));
  svg.append(line);
  return svg;
}

// The y axis of the x-target ratio panels (probe KL x kl_target, ratio p95):
// log by default (the threshold is a ratio), linear, or clipped at p99.
const YS_LABEL = { log: "Log", linear: "Linear", clip: "Clip p99" };
function ysToggle(state, scales) {
  const ys = scales.includes(state.ys) ? state.ys : "log";
  const g = chipGroup("Ratio axis", scales.map(id => chip(YS_LABEL[id] || id, {
    on: ys === id, onclick: () => setInView({ v: "health", ys: id === "log" ? "" : id }) })));
  g.append(tip("health.ratio_axis", "Ratio axis"));
  return g;
}

function areaPanel(cell, runs, state, keep, notes = null, ratio = null) {
  const many = cell.lines.length > 1;
  const subs = cell.lines.map(l => h("div", { class: "panel-sub health-sub" },
    many ? h("span", { class: "health-run", text: l.run }) : null,
    h("span", { text: l.text }), " ", l.status && l.status.word ? statusSpan(l.status) : null));
  const body = cell.collapsed
    // within bounds and constant: one OK line with sparklines instead of charts
    ? h("div", { class: "area-ok" },
        h("p", {}, h("span", { class: "st ok" }), " ", cell.collapsed.line, " ",
          tip("health.collapsed", "the OK line")),
        h("div", { class: "area-sparks" }, ...cell.collapsed.sparks.map(s =>
          h("span", { class: "area-spark", title: `${s.run} · ${s.label}` },
            spark(s.spark), h("span", { class: "meta", text: many ? `${s.label} · ${s.run}` : s.label })))))
    : chart("/api/figure/health/" + cell.id + "?" + qs({ runs, x: state.x, xr: xRangeOf(state),
                                                        ys: ratio ? state.ys : null }),
            { cls: "chart health-chart", key: "cell:" + cell.id, keep });
  // the cell's notes (panels waiting for logging, the data-mix caveat)
  // and its extra figures (reliability, stage wall times) under the charts
  const cnotes = (cell.notes || []).map(t => h("p", { class: "meta health-note", text: t }));
  const extras = (cell.extras || []).map(e => h("div", { class: "health-extra", "data-extra": e.id },
    h("h3", { class: "panel-subtitle" }, e.title, " ", tip("health.extra." + e.id, e.title)),
    chart("/api/figure/health/" + e.id + "?" + qs({ runs, x: state.x, xr: xRangeOf(state) }),
          { cls: "chart health-chart", key: "extra:" + e.id, keep })));
  return h("section", { class: "panel health-cell", "data-cell": cell.id },
    h("div", { class: "panel-head" }, h("h2", { class: "panel-title", text: cell.title }),
      areaInfo(cell, cell.id === "strength" ? notes : null),
      ratio && !cell.collapsed ? ratio : null), ...subs, body, ...cnotes, ...extras);
}

// The area's info: what the area covers; notes (strength) last. Each chart
// has its own icon on its HTML title (lib.js panelTitles).
function areaInfo(cell, notes) {
  const help = cell.help || {};
  return info([help.text || "@health.area." + cell.id, ...(notes || [])],
              { label: "About " + cell.title });
}

// The glossary: the abbreviations of the subtitles (kl_stop, BSS, EV, rung,
// coverage p10, magnet), each defined by its key's help text
// (bgrl/dash/views/health.py GLOSSARY, via the Curves picker label).
function glossaryPop(items) {
  if (!items || !items.length) return null;
  const pop = info("Glossary", { label: "Glossary of the Health abbreviations" });
  pop.classList.add("glossary");
  // terms keep their case (info() would sentence-case "kl_stop")
  pop.querySelector(".info-pop").replaceChildren(h("span", { class: "info-p", text: hx("health.glossary") }),
    h("dl", { class: "glossary-list" },
    ...items.flatMap(g => [h("dt", { class: "mono", text: g.term, title: g.key }),
                           h("dd", { text: g.text || g.key })])));
  const btn = pop.querySelector(".info-btn");
  btn.textContent = "Glossary";
  btn.classList.add("glossary-btn");
  return pop;
}

let observer = null;

async function render(el, state, shell) {
  const runs = pickRuns(state, shell);
  if (observer) { observer.disconnect(); observer = null; }
  if (!runs.length) {
    el.replaceChildren(h("h1", { text: "Health" }), emptyState({
      why: "No runs in this game package yet.",
      next: "Start a run; it appears here after its first cycle.",
      command: "bgrl-run <run file>" }));
    return;
  }
  let grid;
  loadingView(el, "Health");           // the title + a skeleton until the grid arrives
  try {
    grid = await api("/api/view/health/grid?" + qs({ runs }));
  } catch (e) {
    el.replaceChildren(h("h1", { text: "Health" }), errorBox(e));
    return;
  }
  const keep = keepCharts(el);
  const ids = grid.cells.map(c => c.id);
  // one area at a time: ha= in the hash, default the worst area
  const area = ids.includes(state.ha) ? state.ha : (grid.matrix.worst || ids[0]);
  const cell = grid.cells.find(c => c.id === area);
  const notes = (grid.notes || []).length ? grid.notes : null;
  // the grid header selects the area (no Area chips repeating it); the "More health" fold has no column, so it gets its own toggle
  const more = grid.cells.find(c => c.more);
  const moreBtn = more ? h("div", { class: "matrix-more" }, chip(more.title, {
    on: area === more.id, cls: "more-health",
    title: "Loss parts, grad norm p99, per-phase timing",
    onclick: () => setInView({ v: "health", ha: area === more.id ? "" : more.id }) })) : null;
  el.replaceChildren(
    h("div", { class: "view-head" }, h("h1", { text: "Health" }),
      info("@health.about", { label: "About Health" }),
      glossaryPop(grid.glossary), xToggle(state, "health"), xRange(state)),
    h("section", { class: "panel" }, matrixTable(grid.matrix, area), moreBtn),
    areaPanel(cell, runs, state, keep, notes,
              (grid.ratio_areas || []).includes(area) ? ysToggle(state, grid.yscales || ["log"]) : null),
    // the game's panel promoted to Health (GameHooks.dash, tab 'health');
    // spread, as replaceChildren turns a null into the text "null"
    ...(grid.game_panel ? [h("section", { class: "panel", "data-game-panel": grid.game_panel.id },
      titleRow(grid.game_panel.title, grid.game_panel.help || "@game.panel"),
      chart("/api/figure/game/panel?" + qs({ runs, id: grid.game_panel.id, x: state.x }),
            { key: "game:" + grid.game_panel.id, keep }))] : []));
  observer = syncCharts(el);
}

export default {
  mount: render,
  update: render,
  // kept charts keep their url, so a refresh re-fetches them explicitly
  async refresh(el, state, shell) { await render(el, state, shell); reloadCharts(el); },
};
